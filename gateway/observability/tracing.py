"""OpenTelemetry tracing that follows the GenAI semantic conventions.

Spec: github.com/open-telemetry/semantic-conventions-genai (checked 2026-12-22).
Every `gen_ai.*` attribute there is still at "Development" stability, so names
can change under us; `error.type` is Stable. Attributes the spec does not define
are namespaced `ferramesh.*`.

Span tree for one request:

    chat {model}              SERVER    what the caller saw, retries included
      cache.lookup            INTERNAL
      chat {model}            CLIENT    one per provider attempt
      chat {model}            CLIENT    (retry or fallback)

`gen_ai.usage.*` goes only on the CLIENT spans, so summing tokens across a
trace counts each provider call once, and a cache hit counts nothing.

Two deliberate choices:

  - Spans are never made "current". Parents are passed explicitly, so there is no
    context token to detach. A token attached in an async generator cannot be
    detached when the generator is finalised from another context (a client that
    disconnects mid-stream), which OTel reports as an error.
  - The TracerProvider is per instance and never registered globally, for the
    same reason the Prometheus registry is per app: two apps in one process
    (every test run) must not share or overwrite each other's telemetry.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from gateway.observability.logging import get_logger
from gateway.providers.models import ChatChunk, ChatMessage, ChatRequest, ChatResponse, TokenUsage

# OTel is an optional dependency: a gateway with tracing off must run without it.
try:
    from opentelemetry import trace as otel_trace
    from opentelemetry.context import Context
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
    from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    _OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised in a subprocess test
    _OTEL_AVAILABLE = False

log = get_logger("gateway.tracing")

_OPERATION = "chat"
# The caller going away is not a failure of the gateway or the provider.
_INTERRUPTIONS = (GeneratorExit, asyncio.CancelledError)


def _cache_tokens(usage: Any, read: int | None, write: int | None) -> tuple[int, int]:
    """Explicit arguments win; otherwise take the fields from `usage` if it has
    them. TokenUsage gains cache fields separately, so they are optional here."""
    if read is None:
        read = getattr(usage, "cache_read_input_tokens", None) or getattr(
            usage, "cached_tokens", None
        )
    if write is None:
        write = getattr(usage, "cache_write_input_tokens", None) or getattr(
            usage, "cache_write_tokens", None
        )
    return read or 0, write or 0


def _output_type(response_format: Any) -> str | None:
    if response_format is None:
        return None
    if isinstance(response_format, Mapping):
        kind = response_format.get("type")
    else:
        kind = getattr(response_format, "type", None)
    if kind in ("json_object", "json_schema"):
        return "json"
    return "text" if kind == "text" else None


def _has_output(chunk: ChatChunk) -> bool:
    """The spec's definition of a "chunk": new output. Role-only, id-only and
    usage-only events must not count towards time-to-first-chunk."""
    return bool(chunk.delta_content) or any(c.name or c.arguments for c in chunk.tool_calls or ())


def _message_json(message: ChatMessage) -> dict[str, Any]:
    if message.role == "tool":
        parts: list[dict[str, Any]] = [
            {"type": "tool_call_response", "id": message.tool_call_id, "response": message.content}
        ]
    else:
        parts = [{"type": "text", "content": message.content}] if message.content else []
        parts += [
            {"type": "tool_call", "id": c.id, "name": c.name, "arguments": c.arguments}
            for c in message.tool_calls or ()
        ]
    return {"role": message.role, "parts": parts}


class _Output:
    """What one span has seen of the response."""

    def __init__(self, capture: bool) -> None:
        self.response_id: str | None = None
        self.model: str | None = None
        self.finish_reason: str | None = None
        self.ttft: float | None = None
        self.capture = capture
        self.text: list[str] = []
        self.tool_calls: dict[int, dict[str, Any]] = {}

    def add_chunk(self, chunk: ChatChunk, started: float) -> None:
        self.response_id = chunk.id or self.response_id
        self.model = chunk.model or self.model
        self.finish_reason = chunk.finish_reason or self.finish_reason
        if not _has_output(chunk):
            return
        if self.ttft is None:
            self.ttft = time.monotonic() - started
        if not self.capture:
            return
        if chunk.delta_content:
            self.text.append(chunk.delta_content)
        for delta in chunk.tool_calls or ():
            call = self.tool_calls.setdefault(
                delta.index, {"type": "tool_call", "id": None, "name": "", "arguments": ""}
            )
            call["id"] = delta.id or call["id"]
            call["name"] = delta.name or call["name"]
            call["arguments"] += delta.arguments

    def add_response(self, response: ChatResponse) -> None:
        self.response_id = response.id
        self.model = response.model
        self.finish_reason = response.finish_reason
        if not self.capture:
            return
        self.text = [response.content] if response.content else []
        self.tool_calls = {
            i: {"type": "tool_call", "id": c.id, "name": c.name, "arguments": c.arguments}
            for i, c in enumerate(response.tool_calls or ())
        }

    def message_json(self, finish_reason: str) -> str | None:
        parts: list[dict[str, Any]] = []
        if self.text:
            parts.append({"type": "text", "content": "".join(self.text)})
        parts += [self.tool_calls[i] for i in sorted(self.tool_calls)]
        if not parts:
            return None
        # The message schema spells it "tool_call"; OpenAI says "tool_calls".
        reason = "tool_call" if finish_reason == "tool_calls" else finish_reason
        return json.dumps([{"role": "assistant", "parts": parts, "finish_reason": reason}])


class _GenAiSpan:
    """Shared end-of-span logic. A `with` block ends it; `end` is idempotent."""

    def __init__(
        self, span: Any, *, stream: bool, capture: bool, capture_output: bool = True
    ) -> None:
        self._span = span
        self._stream = stream
        self._capture = capture and span.is_recording()
        self._started = time.monotonic()
        self._out = _Output(self._capture and capture_output)
        self._error: tuple[str, str | None] | None = None
        self._ended = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.end(exc)  # returns None: never swallow the caller's exception

    def fail(self, error: BaseException | str) -> None:
        """Mark the span failed. Pass a short low-cardinality string for failures
        that are not exceptions, e.g. "empty_stream"."""
        if isinstance(error, str):
            self._error = (error, None)
        else:
            self._error = (type(error).__name__, str(error))

    def end(self, exc: BaseException | None = None) -> None:
        if self._ended:
            return
        self._ended = True
        interrupted = isinstance(exc, _INTERRUPTIONS)
        if exc is not None and not interrupted:
            self.fail(exc)
        self._finalize(exc)

        span, out = self._span, self._out
        reason = out.finish_reason
        if self._error is not None:
            error_type, message = self._error
            reason = reason or "error"
            span.set_attribute("error.type", error_type)
            # Provider error messages can echo the prompt back, so the text is
            # content and follows the same opt-in.
            span.set_status(
                otel_trace.StatusCode.ERROR, message if self._capture and message else None
            )
        elif interrupted:
            reason = reason or "interrupted"
        if reason:
            span.set_attribute("gen_ai.response.finish_reasons", [reason])
        if out.response_id:
            span.set_attribute("gen_ai.response.id", out.response_id)
        if out.model:
            span.set_attribute("gen_ai.response.model", out.model)
        if self._stream and out.ttft is not None:
            span.set_attribute("gen_ai.response.time_to_first_chunk", out.ttft)
        span.end()

    def _finalize(self, exc: BaseException | None) -> None:
        raise NotImplementedError


class AttemptSpan(_GenAiSpan):
    """One call to one provider."""

    def __init__(self, span: Any, parent: RequestTrace, provider_name: str) -> None:
        super().__init__(
            span,
            stream=parent._stream,
            capture=parent._capture,
            capture_output=parent._out.capture,
        )
        self._parent = parent
        self._provider_name = provider_name

    def chunk(
        self,
        chunk: ChatChunk,
        *,
        cache_read_input_tokens: int | None = None,
        cache_write_input_tokens: int | None = None,
    ) -> None:
        """Call for every streamed chunk, before yielding it to the client."""
        if self._ended:
            return
        self._out.add_chunk(chunk, self._started)
        # Request TTFT runs from the start of the request, so it includes failed
        # attempts and backoff.
        if self._parent._out.ttft is None and _has_output(chunk):
            self._parent._out.ttft = time.monotonic() - self._parent._started
        if chunk.usage is not None:
            self.usage(
                chunk.usage,
                cache_read_input_tokens=cache_read_input_tokens,
                cache_write_input_tokens=cache_write_input_tokens,
            )

    def response(
        self,
        response: ChatResponse,
        *,
        cache_read_input_tokens: int | None = None,
        cache_write_input_tokens: int | None = None,
    ) -> None:
        """Call with a successful non-streaming response."""
        if self._ended:
            return
        self._out.add_response(response)
        self.usage(
            response.usage,
            cache_read_input_tokens=cache_read_input_tokens,
            cache_write_input_tokens=cache_write_input_tokens,
        )

    def usage(
        self,
        usage: TokenUsage,
        *,
        cache_read_input_tokens: int | None = None,
        cache_write_input_tokens: int | None = None,
    ) -> None:
        """`usage.prompt_tokens` must already include cached tokens, as the spec
        requires of gen_ai.usage.input_tokens."""
        if self._ended:
            return
        read, write = _cache_tokens(usage, cache_read_input_tokens, cache_write_input_tokens)
        self._span.set_attribute("gen_ai.usage.input_tokens", usage.prompt_tokens)
        self._span.set_attribute("gen_ai.usage.output_tokens", usage.completion_tokens)
        if read:
            self._span.set_attribute("gen_ai.usage.cache_read.input_tokens", read)
        if write:
            self._span.set_attribute("gen_ai.usage.cache_write.input_tokens", write)

    def _finalize(self, exc: BaseException | None) -> None:
        failed = self._error is not None
        if failed and exc is None:
            return  # handled failure: a fallback may still serve the request
        if exc is not None and not isinstance(exc, _INTERRUPTIONS):
            return  # propagates to the request span, or a retry follows
        if exc is None and self._stream and self._out.finish_reason is None:
            self.fail("incomplete_stream")
            self._parent.fail("incomplete_stream")
        # This attempt is the one the caller got: copy its result up.
        mine, theirs = self._out, self._parent._out
        theirs.response_id = mine.response_id
        theirs.model = mine.model
        theirs.finish_reason = mine.finish_reason
        theirs.text = mine.text
        theirs.tool_calls = mine.tool_calls
        self._parent._span.set_attribute("ferramesh.provider.name", self._provider_name)


class CacheSpan:
    def __init__(self, span: Any) -> None:
        self._span = span

    def __enter__(self) -> CacheSpan:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is not None and not isinstance(exc, _INTERRUPTIONS):
            self._span.set_attribute("error.type", type(exc).__name__)
            self._span.set_status(otel_trace.StatusCode.ERROR)
        self._span.end()

    def result(self, hit: bool, tier: str | None = None) -> None:
        self._span.set_attribute("ferramesh.cache.hit", hit)
        if hit and tier:
            self._span.set_attribute("ferramesh.cache.tier", tier)


class RequestTrace(_GenAiSpan):
    """The span for one inbound request, and the factory for its children."""

    def __init__(
        self, tracing: Tracing, span: Any, *, stream: bool, request: ChatRequest, model: str
    ) -> None:
        super().__init__(
            span,
            stream=stream,
            capture=tracing._capture_content,
            capture_output=tracing._capture_output,
        )
        self._tracing = tracing
        self._model = model
        self._request = request
        self._context = otel_trace.set_span_in_context(span, Context())
        self._open: list[AttemptSpan] = []
        self._attempts = 0
        self._last_provider: str | None = None
        if self._capture:
            span.set_attribute(
                "gen_ai.input.messages", json.dumps([_message_json(m) for m in request.messages])
            )

    def cache_lookup(self) -> CacheSpan:
        return CacheSpan(self._tracing._tracer.start_span("cache.lookup", context=self._context))

    def cache_hit(self, response: ChatResponse) -> None:
        """The whole response came from the gateway cache: no tokens were spent,
        so no usage is recorded."""
        self._span.set_attribute("gen_ai.response.cached", True)
        self._out.add_response(response)
        if self._stream:
            self._out.ttft = time.monotonic() - self._started

    def attempt(self, provider_name: str) -> AttemptSpan:
        """Start a child span for one provider call. Use as a context manager."""
        self._attempts += 1
        if self._last_provider is None:
            kind = "initial"
        else:
            kind = "retry" if self._last_provider == provider_name else "fallback"
        self._last_provider = provider_name

        attributes = _request_attributes(self._request, self._model)
        # The spec wants the provider *kind* ("openai", "anthropic"), not the
        # operator's name for one configured instance of it.
        attributes["gen_ai.provider.name"] = self._tracing._provider_types.get(
            provider_name, provider_name
        )
        attributes["ferramesh.provider.name"] = provider_name
        attributes["ferramesh.attempt.number"] = self._attempts
        attributes["ferramesh.attempt.kind"] = kind
        span = self._tracing._tracer.start_span(
            f"{_OPERATION} {self._model}",
            context=self._context,
            kind=otel_trace.SpanKind.CLIENT,
            attributes=attributes,
        )
        attempt = AttemptSpan(span, self, provider_name)
        self._open.append(attempt)
        return attempt

    async def call(
        self, provider_name: str, fn: Callable[[], Awaitable[ChatResponse]]
    ) -> ChatResponse:
        """Run one non-streaming attempt. Put this inside the retried callable so
        that every retry gets its own span."""
        with self.attempt(provider_name) as attempt:
            response = await fn()
            attempt.response(response)
            return response

    def _finalize(self, exc: BaseException | None) -> None:
        # A stream closed by the client can end this span while the generator
        # holding the attempt is still waiting to be finalised. Close children
        # now so none outlives its parent or is lost at shutdown.
        for attempt in self._open:
            attempt.end(exc)
        if self._out.capture:
            output = self._out.message_json(
                self._out.finish_reason or ("error" if self._error or exc else "stop")
            )
            if output:
                self._span.set_attribute("gen_ai.output.messages", output)


def _request_attributes(
    request: ChatRequest, model: str, response_format: Any = None
) -> dict[str, Any]:
    attributes: dict[str, Any] = {
        "gen_ai.operation.name": _OPERATION,
        "gen_ai.request.model": model,
    }
    if request.stream:
        attributes["gen_ai.request.stream"] = True
    optional = {
        "gen_ai.request.max_tokens": request.max_tokens,
        "gen_ai.request.temperature": request.temperature,
        "gen_ai.request.top_p": request.top_p,
        "gen_ai.request.stop_sequences": request.stop,
        "gen_ai.output.type": _output_type(
            response_format or getattr(request, "response_format", None)
        ),
    }
    attributes.update({k: v for k, v in optional.items() if v is not None})
    return attributes


class _Noop:
    """Stands in for every span type when tracing is off. One shared instance, so
    the disabled path allocates nothing."""

    def __enter__(self) -> _Noop:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def cache_lookup(self) -> _Noop:
        return self

    def attempt(self, provider_name: str) -> _Noop:
        return self

    async def call(self, provider_name: str, fn: Callable[[], Awaitable[Any]]) -> Any:
        return await fn()

    def _ignore(self, *args: Any, **kwargs: Any) -> None:
        return None

    result = cache_hit = chunk = response = usage = fail = end = _ignore


_NOOP = _Noop()


class Tracing:
    """Per-app tracing facade. Disabled by default."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        service_name: str = "ferramesh",
        otlp_endpoint: str | None = None,
        sample_ratio: float = 1.0,
        capture_content: bool = False,
        capture_output: bool = True,
        provider_types: Mapping[str, str] | None = None,
        exporter: Any = None,
        batch: bool = True,
    ) -> None:
        self._capture_content = capture_content
        # Off when output guardrails are on: spans see the provider's answer
        # BEFORE redaction, and telemetry must not be the way around it.
        self._capture_output = capture_output
        self._provider_types = dict(provider_types or {})
        self._provider: Any = None
        self._tracer: Any = None
        if not enabled:
            return
        if not _OTEL_AVAILABLE:
            log.warning("tracing.disabled", reason="opentelemetry-sdk is not installed")
            return
        if exporter is None:
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            except ImportError:
                log.warning("tracing.disabled", reason="OTLP HTTP exporter is not installed")
                return
            # None lets the exporter read the standard OTEL_EXPORTER_OTLP_* env vars.
            exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
        self._provider = TracerProvider(
            resource=Resource.create({"service.name": service_name}),
            # ParentBased: respect the caller's sampling decision so their
            # traces don't arrive with our part missing.
            sampler=ParentBased(TraceIdRatioBased(sample_ratio)),
            shutdown_on_exit=False,  # the app lifespan owns shutdown
        )
        processor = BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter)
        self._provider.add_span_processor(processor)
        self._tracer = self._provider.get_tracer("gateway")

    @property
    def enabled(self) -> bool:
        return self._tracer is not None

    def extract_context(self, headers: Mapping[str, str] | None) -> Any:
        """W3C traceparent/tracestate from inbound request headers. Returns an
        opaque value for start_request; None when disabled or without headers."""
        if not self.enabled or headers is None:
            return None
        return TraceContextTextMapPropagator().extract(headers, context=Context())

    def start_request(
        self,
        request: ChatRequest,
        *,
        parent: Any = None,
        response_format: Any = None,
    ) -> RequestTrace | _Noop:
        """Start the request span. Use the result as a context manager around the
        whole request, including every `yield` of a stream."""
        if not self.enabled:
            return _NOOP
        span = self._tracer.start_span(
            f"{_OPERATION} {request.model}",
            # An empty Context rather than None: never adopt an ambient span.
            context=parent if parent is not None else Context(),
            kind=otel_trace.SpanKind.SERVER,
            attributes=_request_attributes(request, request.model, response_format),
        )
        return RequestTrace(self, span, stream=request.stream, request=request, model=request.model)

    def shutdown(self) -> None:
        """Flush buffered spans and stop the export thread. Blocking."""
        if self._provider is not None:
            self._provider.shutdown()

    async def aclose(self) -> None:
        # Flushing to an unreachable collector blocks for its timeout; keep that
        # off the event loop so the rest of shutdown proceeds.
        await asyncio.to_thread(self.shutdown)
