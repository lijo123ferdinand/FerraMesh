"""Per-API-key spend budgets: reserve before the call, settle after it.

Why reserve/settle rather than "check then add": the cost is only known after
the call. With a plain check, N concurrent requests across N pods all see the
same remaining budget and all pass. Holding a worst-case amount atomically in
Redis means spent + held never exceeds the limit at admission time.

The guarantee has stated edges. Spend can exceed a limit if (a) a provider
bills more than the worst-case estimate, (b) a call outlives the reservation
TTL with no heartbeat, or (c) `fail_open` is on while Redis is unreachable.

Redis down: FAIL CLOSED by default. A rate limiter that fails open costs some
capacity; a budget that fails open costs money with no upper bound. Operators
who prefer availability set `fail_open=True`. Settle and release never raise:
the caller already has (or has lost) the answer, so an error there helps nobody.

Abandoned reservations (pod died) are returned to the budget after the TTL.
The upstream may still bill that call, so this can under-count by the calls
that were in flight on a dead pod. The alternative, charging the worst case,
would let one crash loop consume a tenant's whole budget.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
import uuid
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from importlib import resources
from typing import Any, Literal

from redis.asyncio import Redis

from gateway.budget.pricing import (
    Price,
    input_tokens_typical,
    input_tokens_upper_bound,
    max_price,
    usd_to_micros,
)
from gateway.observability.logging import get_logger
from gateway.providers.models import ChatChunk, ChatRequest, TokenUsage

log = get_logger("gateway.budget")

WindowName = Literal["daily", "monthly"]
_WINDOWS: tuple[WindowName, ...] = ("daily", "monthly")


@dataclass(frozen=True)
class BudgetLimits:
    """Limits in micro-USD. None means unlimited."""

    daily_micros: int | None = None
    monthly_micros: int | None = None

    @classmethod
    def from_usd(cls, daily: float | None = None, monthly: float | None = None) -> BudgetLimits:
        return cls(
            None if daily is None else usd_to_micros(daily),
            None if monthly is None else usd_to_micros(monthly),
        )

    @property
    def unlimited(self) -> bool:
        return self.daily_micros is None and self.monthly_micros is None


class BudgetError(Exception):
    pass


class BudgetExceeded(BudgetError):
    def __init__(
        self,
        *,
        window: WindowName,
        limit_micros: int,
        spent_micros: int,
        reserved_micros: int,
        requested_micros: int,
        retry_after_sec: int,
    ) -> None:
        super().__init__(f"{window} spend budget exceeded")
        self.window = window
        self.limit_micros = limit_micros
        self.spent_micros = spent_micros
        self.reserved_micros = reserved_micros
        self.requested_micros = requested_micros
        # True when only in-flight holds block this request, so a retry soon may
        # succeed. Otherwise nothing changes until the window resets.
        self.transient = spent_micros + requested_micros <= limit_micros
        self.retry_after_sec = 1 if self.transient else retry_after_sec


class BudgetUnavailable(BudgetError):
    """Redis could not be reached and the governor is fail-closed."""


@dataclass(frozen=True)
class WindowStatus:
    window: WindowName
    spent_micros: int
    reserved_micros: int
    limit_micros: int | None


@dataclass(frozen=True)
class _Window:
    ident: str
    end: datetime


def _windows_at(now: datetime) -> tuple[_Window, _Window]:
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    month = day.replace(day=1)
    next_month = (month + timedelta(days=32)).replace(day=1)
    return (
        _Window(f"d:{day:%Y-%m-%d}", day + timedelta(days=1)),
        _Window(f"m:{month:%Y-%m}", next_month),
    )


class BudgetGovernor:
    def __init__(
        self,
        redis: Redis,
        *,
        prices: Mapping[str, Price],
        default_limits: BudgetLimits | None = None,
        fail_open: bool = False,
        reservation_ttl_sec: int = 900,
        default_max_output_tokens: int = 4096,
        missing_usage: Literal["estimate", "reserved"] = "estimate",
        op_timeout_sec: float = 1.0,
        retention_sec: int = 7 * 86400,
        key_prefix: str = "ferramesh:budget:",
        clock: Callable[[], float] = time.time,
        on_event: Callable[[str, int], None] | None = None,
    ) -> None:
        self._redis = redis
        self._prices = dict(prices)
        self._ceiling = max_price(self._prices.values())
        self._default_limits = default_limits or BudgetLimits()
        self._fail_open = fail_open
        self._ttl_sec = reservation_ttl_sec
        self._default_max_output = default_max_output_tokens
        self._missing_usage = missing_usage
        self._op_timeout = op_timeout_sec
        self._retention = retention_sec
        self._prefix = key_prefix
        self._clock = clock
        self._on_event = on_event
        # asyncio keeps only weak refs to tasks; hold them until they finish.
        self._pending: set[asyncio.Task] = set()

        files = resources.files("gateway.budget")
        self._reserve_script = redis.register_script(files.joinpath("reserve.lua").read_text())
        self._settle_script = redis.register_script(files.joinpath("settle.lua").read_text())
        self._extend_script = redis.register_script(files.joinpath("extend.lua").read_text())

    # ---- public -----------------------------------------------------------

    def charge(
        self,
        api_key: str,
        request: ChatRequest,
        *,
        limits: BudgetLimits | None = None,
        response_format: Any = None,
    ) -> Charge:
        """Create the spend handle for one request. No I/O until `reserve()`."""
        return Charge(
            self,
            api_key,
            request,
            limits if limits is not None else self._default_limits,
            response_format
            if response_format is not None
            else getattr(request, "response_format", None),
        )

    def cap_request(self, request: ChatRequest) -> ChatRequest:
        """Give an open-ended request the output cap the reservation assumes.

        Without it a provider may generate past the worst case we held, and the
        budget would not be a budget. Apply to budgeted keys only.
        """
        if request.max_tokens is not None:
            return request
        return request.model_copy(update={"max_tokens": self._default_max_output})

    async def status(self, api_key: str, limits: BudgetLimits | None = None) -> list[WindowStatus]:
        """Current spend for both windows. Raises BudgetUnavailable on Redis errors."""
        limits = limits or self._default_limits
        now = self._clock()
        windows = _windows_at(datetime.fromtimestamp(now, UTC))
        base = self._base(api_key)
        try:
            out = await self._bounded(
                self._reserve_script(
                    keys=[f"{base}:done:peek", *self._window_keys(base, windows)],
                    args=[int(now * 1000), "", 0, 0, -1, 0, -1, 0],
                )
            )
        except Exception as exc:
            raise BudgetUnavailable(str(exc)) from exc
        caps = (limits.daily_micros, limits.monthly_micros)
        return [
            WindowStatus(name, int(out[1 + 2 * i]), int(out[2 + 2 * i]), caps[i])
            for i, name in enumerate(_WINDOWS)
        ]

    async def aclose(self) -> None:
        """Wait for in-flight settlements. Call BEFORE closing Redis."""
        while self._pending:
            await asyncio.gather(*list(self._pending), return_exceptions=True)

    # ---- internals shared with Charge --------------------------------------

    def _base(self, api_key: str) -> str:
        # The raw key is a credential; it must not appear in KEYS, MONITOR or
        # RDB dumps. The {hash tag} keeps one tenant's keys on one cluster slot.
        digest = hashlib.sha256(api_key.encode()).hexdigest()[:32]
        return f"{self._prefix}{{{digest}}}"

    @staticmethod
    def _window_keys(base: str, windows: tuple[_Window, ...]) -> list[str]:
        return [f"{base}:{w.ident}{suffix}" for w in windows for suffix in ("", ":res", ":exp")]

    def _expire_at(self, window: _Window) -> int:
        return int(window.end.timestamp()) + self._retention

    async def _bounded(self, awaitable: Any) -> Any:
        # Tighter than the shared client's socket timeout, and it also bounds
        # time spent waiting for a free pooled connection.
        return await asyncio.wait_for(awaitable, self._op_timeout)

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task:
        task = asyncio.get_running_loop().create_task(coro)
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)
        return task

    def _emit(self, event: str, micros: int = 0) -> None:
        if self._on_event is not None:
            self._on_event(event, micros)


class Charge:
    """Spend handle for one request.

    Lifecycle: `reserve()`, then exactly one of `settle()`, `release()` or
    `finish()`. Later calls are no-ops, so layered cleanup is safe. All three
    run shielded: a client disconnect cancels the request task, and without the
    shield the settlement would be cancelled with it.

    As a context manager, leaving the block without settling calls `finish()`,
    with `failed=True` for an ordinary exception.
    """

    def __init__(
        self,
        governor: BudgetGovernor,
        api_key: str,
        request: ChatRequest,
        limits: BudgetLimits,
        response_format: Any,
    ) -> None:
        self._gov = governor
        self._limits = limits
        self.enabled = not limits.unlimited
        self.reservation_id = uuid.uuid4().hex
        self.reserved_micros = 0
        self.settled_micros: int | None = None
        self._api_key = api_key
        self._request = request
        self._response_format = response_format
        self._open = False
        self._keys: list[str] = []
        self._expire_ats: list[int] = []
        self._last_beat = 0.0
        self._provider: str | None = None
        self._usage: TokenUsage | None = None
        self._cached = 0
        self._cache_write = 0
        self._deltas = 0
        self._out_bytes = 0

    def cap_request(self, request: ChatRequest) -> ChatRequest:
        """The request to send upstream: see BudgetGovernor.cap_request."""
        return self._gov.cap_request(request) if self.enabled else request

    # ---- reserve ----------------------------------------------------------

    async def reserve(self) -> None:
        """Hold the worst-case cost. Raises BudgetExceeded or BudgetUnavailable."""
        if not self.enabled or self._open or self.settled_micros is not None:
            return
        gov = self._gov
        now = gov._clock()
        # Windows are fixed here and reused at settle time, so a call that
        # crosses midnight is billed to the day whose budget admitted it.
        windows = _windows_at(datetime.fromtimestamp(now, UTC))
        base = gov._base(self._api_key)
        self._keys = [f"{base}:done:{self.reservation_id}", *gov._window_keys(base, windows)]
        self._expire_ats = [gov._expire_at(w) for w in windows]
        self.reserved_micros = gov._ceiling.worst_case_micros(
            input_tokens_upper_bound(self._request, self._response_format),
            self._request.max_tokens or gov._default_max_output,
        )
        caps = (self._limits.daily_micros, self._limits.monthly_micros)
        args: list[Any] = [
            int(now * 1000),
            self.reservation_id,
            self.reserved_micros,
            int((now + gov._ttl_sec) * 1000),
        ]
        for cap, expire_at in zip(caps, self._expire_ats, strict=True):
            args += [-1 if cap is None else cap, expire_at]

        task = gov._spawn(gov._bounded(gov._reserve_script(keys=self._keys, args=args)))
        try:
            out = await asyncio.shield(task)
        except asyncio.CancelledError:
            # The script may still succeed after the caller has gone.
            gov._spawn(self._undo_after(task))
            raise
        except Exception as exc:
            gov._emit("unavailable")
            log.error("budget.reserve_unavailable", error=repr(exc), fail_open=gov._fail_open)
            if not gov._fail_open:
                # A timeout does not say whether the script ran. Release in case it
                # did; reserve.lua ignores a reservation that was released first.
                gov._spawn(self._write(0))
                raise BudgetUnavailable("budget store unavailable") from exc
            # Stay open: if Redis is back by settle time the spend is recorded.
            self._open = True
            self._last_beat = now
            return

        if int(out[0]) != 1:
            i = int(out[1])
            gov._emit("rejected", self.reserved_micros)
            raise BudgetExceeded(
                window=_WINDOWS[i],
                limit_micros=int(out[2]),
                spent_micros=int(out[3]),
                reserved_micros=int(out[4]),
                requested_micros=self.reserved_micros,
                retry_after_sec=max(1, int(windows[i].end.timestamp() - now) + 1),
            )
        self._open = True
        self._last_beat = now
        gov._emit("reserved", self.reserved_micros)

    async def _undo_after(self, reserve_task: asyncio.Task) -> None:
        try:
            await reserve_task
        except Exception:
            return
        await self._write(0)

    # ---- streaming ----------------------------------------------------------

    def set_provider(self, provider: str) -> None:
        """Name the provider about to be called (again on each fallback), so a
        disconnect before the first chunk is billed at its price, not the ceiling."""
        self._provider = provider

    async def observe(
        self,
        chunk: ChatChunk,
        *,
        provider: str | None = None,
        cached_input_tokens: int | None = None,
        cache_write_tokens: int | None = None,
    ) -> None:
        """Record one streamed chunk and keep the reservation alive."""
        if not self._open:
            return
        self._provider = provider or self._provider
        pieces = [chunk.delta_content]
        for delta in chunk.tool_calls or ():
            pieces += (delta.name or "", delta.arguments)
        size = sum(len(p.encode("utf-8", "surrogatepass")) for p in pieces)
        if size:
            self._deltas += 1
            self._out_bytes += size
        if chunk.usage is not None:
            self._note_usage(chunk.usage, cached_input_tokens, cache_write_tokens)
        await self.heartbeat()

    async def heartbeat(self) -> None:
        """Extend the hold, at most once per third of the TTL. Never raises."""
        gov = self._gov
        now = gov._clock()
        if not self._open or now - self._last_beat < gov._ttl_sec / 3:
            return
        self._last_beat = now
        try:
            await gov._bounded(
                gov._extend_script(
                    keys=self._keys[3::3],
                    args=[self.reservation_id, int((now + gov._ttl_sec) * 1000)],
                )
            )
        except Exception as exc:
            log.warning("budget.heartbeat_failed", error=repr(exc))

    # ---- closing -----------------------------------------------------------

    async def settle(
        self,
        usage: TokenUsage | None = None,
        provider: str | None = None,
        *,
        cached_input_tokens: int | None = None,
        cache_write_tokens: int | None = None,
    ) -> None:
        """Replace the hold with the actual cost of a completed call.

        Without usable usage (and nothing observed) the whole hold is charged:
        a completed call of unknown size must not be free.
        """
        if not self._open:
            return
        self._provider = provider or self._provider
        if usage is not None:
            self._note_usage(usage, cached_input_tokens, cache_write_tokens)
        known = self._usage is not None or self._deltas
        await self._close(self._actual_micros() if known else self.reserved_micros)

    async def release(self) -> None:
        """Return the hold uncharged: nothing billable happened (cache hit,
        or the request never reached a provider)."""
        if self._open:
            await self._close(0)

    async def finish(self, *, failed: bool = False) -> None:
        """Close a stream, or any request that did not reach `settle()`.

        - usage reported: bill it.
        - failed with no output: release; a rejected call is not billed.
        - otherwise (client disconnect, mid-stream error, provider omitted
          usage): bill the input plus the output seen so far. The upstream has
          processed the prompt even if no byte reached us. Tokens generated but
          not yet delivered, and hidden reasoning tokens, are invisible here;
          `missing_usage="reserved"` bills the worst case instead.
        """
        if not self._open:
            return
        if failed and self._usage is None and not self._deltas:
            await self._close(0)
        else:
            await self._close(self._actual_micros())

    async def __aenter__(self) -> Charge:
        await self.reserve()
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, *_: object) -> None:
        await self.finish(failed=exc_type is not None and issubclass(exc_type, Exception))

    # ---- internals ---------------------------------------------------------

    def _note_usage(self, usage: TokenUsage, cached: int | None, cache_write: int | None) -> None:
        # All-zero usage means "not reported", not "free".
        if not (usage.prompt_tokens or usage.completion_tokens):
            return
        self._usage = usage
        self._cached = cached if cached is not None else usage.cached_tokens
        self._cache_write = cache_write if cache_write is not None else usage.cache_write_tokens

    def _actual_micros(self) -> int:
        gov = self._gov
        # Unknown provider: bill at the ceiling rather than guess low.
        price = gov._prices.get(self._provider or "", gov._ceiling)
        if self._usage is not None:
            return price.cost_micros(
                self._usage.prompt_tokens,
                self._usage.completion_tokens,
                cached_input_tokens=self._cached,
                cache_write_tokens=self._cache_write,
            )
        if gov._missing_usage == "reserved":
            return self.reserved_micros
        # A delta carries at least one token, so chunk count is a floor.
        output = max(self._deltas, -(-self._out_bytes // 4))
        return price.cost_micros(input_tokens_typical(self._request, self._response_format), output)

    async def _close(self, micros: int) -> None:
        # Flip state before the first await so a second closer is a no-op.
        self._open = False
        self.settled_micros = micros
        await asyncio.shield(self._gov._spawn(self._write(micros)))

    async def _write(self, micros: int) -> bool:
        gov = self._gov
        error = ""
        # Safe to retry because settle.lua is idempotent.
        for _ in range(2):
            try:
                applied = await gov._bounded(
                    gov._settle_script(
                        keys=self._keys,
                        args=[self.reservation_id, micros, 86400, *self._expire_ats],
                    )
                )
            except Exception as exc:
                error = repr(exc)
                continue
            if int(applied):
                gov._emit("settled" if micros else "released", micros)
            return True
        gov._emit("settle_failed", micros)
        # The amount is logged so it can be reconciled by hand; the hold itself
        # expires on its own.
        log.error(
            "budget.settle_failed",
            reservation_id=self.reservation_id,
            micros=micros,
            error=error,
        )
        return False
