"""The pipeline the gateway calls: input checks, output checks, stream guard.

Nothing here logs, returns or raises the matched value. A `Finding` says which
rule fired and where; that is all an operator needs and all that is safe to keep.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

from gateway.guardrails.config import Action, GuardrailsConfig
from gateway.guardrails.detectors import Span
from gateway.guardrails.engine import Channel, placeholder
from gateway.guardrails.injection import score_injection
from gateway.observability.logging import get_logger
from gateway.providers.models import (
    ChatChunk,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ResponseFormat,
    Tool,
    ToolCall,
    ToolCallDelta,
)

log = get_logger("gateway.guardrails")


@dataclass(frozen=True)
class Finding:
    category: str  # "pii" | "secret" | "injection"
    rule: str
    action: str  # "block" | "redact" | "flag"
    direction: str  # "input" | "output"
    location: str  # "message[2]:tool", "content", "tool_call[0].arguments"


class GuardrailBlocked(Exception):
    """A block rule fired. Safe to show the caller: it names rules, never values."""

    def __init__(self, findings: list[Finding]) -> None:
        self.findings = findings
        self.direction = findings[0].direction
        names = sorted({f"{f.category}/{f.rule}" for f in findings})
        kind = "request" if self.direction == "input" else "response"
        super().__init__(f"{kind} blocked by guardrail: {', '.join(names)}")


@dataclass(frozen=True)
class InputResult:
    request: ChatRequest  # the SAME object when nothing was redacted
    findings: list[Finding]


@dataclass(frozen=True)
class OutputResult:
    response: ChatResponse
    findings: list[Finding]


class _Pairs(list):
    """A JSON object as parsed, duplicate keys included."""


class GuardrailPipeline:
    def __init__(
        self,
        config: GuardrailsConfig,
        *,
        on_finding: Callable[[Finding], None] | None = None,
    ) -> None:
        self._config = config
        self._on_finding = on_finding

    # ---- shared helpers ----------------------------------------------------

    def _report(self, finding: Finding, sink: list[Finding]) -> None:
        sink.append(finding)
        log.warning(
            "guardrail.finding",
            category=finding.category,
            rule=finding.rule,
            action=finding.action,
            direction=finding.direction,
            location=finding.location,
        )
        if self._on_finding is not None:
            self._on_finding(finding)

    def _channel(
        self,
        direction: str,
        location: str,
        sink: list[Finding],
        *,
        json_text: bool = False,
    ) -> Channel:
        def policy(category: str) -> Action:
            chosen = self._config.pii if category == "pii" else self._config.secrets
            return chosen.input if direction == "input" else chosen.output

        def on_hit(span: Span, action: Action) -> None:
            finding = Finding(span.category, span.rule, action, direction, location)
            self._report(finding, sink)
            # On output, stop at once: nothing further may reach the client. On
            # input we finish scanning so the caller sees every problem at once.
            if action == "block" and direction == "output":
                raise GuardrailBlocked([finding])

        return Channel(
            policy,
            on_hit,
            holdback=self._config.stream_holdback_chars,
            json_text=json_text,
        )

    def _text(self, text: str, direction: str, location: str, sink: list[Finding]) -> str:
        if not text:
            return text
        return self._channel(direction, location, sink).feed(text, final=True)

    def _json_text(self, text: str, direction: str, location: str, sink: list[Finding]) -> str:
        """Redact a complete JSON document without breaking it.

        Walking the parsed value also sees through \\u escapes, and turns a
        redacted bare number into a string instead of invalid JSON. Text that
        doesn't parse (models do emit that) is scanned as plain text.
        """
        if not text:
            return text

        def as_text() -> str:
            channel = self._channel(direction, location, sink, json_text=True)
            return channel.feed(text, final=True)

        try:
            # Keep every pair: the default parser drops all but the last of a
            # duplicated key, while the original text (all of them) is passed on.
            parsed = json.loads(text, object_pairs_hook=_Pairs)
        except (ValueError, RecursionError):
            return as_text()

        changed = False

        def walk(value: Any) -> Any:
            nonlocal changed
            if isinstance(value, _Pairs):
                return {walk(k): walk(v) for k, v in value}
            if isinstance(value, list):
                return [walk(v) for v in value]
            if isinstance(value, bool) or not isinstance(value, str | int | float):
                return value
            shown = value if isinstance(value, str) else str(value)
            redacted = self._text(shown, direction, location, sink)
            if redacted == shown:
                return value
            changed = True
            return redacted

        try:
            walked = walk(parsed)
        except RecursionError:
            return as_text()
        return json.dumps(walked, ensure_ascii=False) if changed else text

    def _calls(
        self, calls: list[ToolCall] | None, direction: str, prefix: str, sink: list[Finding]
    ) -> list[ToolCall] | None:
        if not calls:
            return calls
        out = []
        for i, call in enumerate(calls):
            location = f"{prefix}tool_call[{i}].arguments"
            arguments = self._json_text(call.arguments, direction, location, sink)
            out.append(call.model_copy(update={"arguments": arguments}))
        return out

    # ---- input -------------------------------------------------------------

    def _schema(
        self, schema: dict[str, Any] | None, location: str, sink: list[Finding]
    ) -> dict[str, Any] | None:
        if schema is None:
            return None
        text = json.dumps(schema, ensure_ascii=False)
        redacted = self._json_text(text, "input", location, sink)
        return schema if redacted == text else json.loads(redacted)

    def _description(self, text: str | None, location: str, sink: list[Finding]) -> str | None:
        return None if text is None else self._text(text, "input", location, sink)

    def _tools(self, tools: list[Tool] | None, sink: list[Finding]) -> list[Tool] | None:
        """Tool definitions reach the provider as much as messages do."""
        if not tools:
            return tools
        out = []
        for i, tool in enumerate(tools):
            update = {
                "description": self._description(tool.description, f"tool[{i}].description", sink),
                "parameters": self._schema(tool.parameters, f"tool[{i}].parameters", sink),
            }
            out.append(tool.model_copy(update=update))
        return out

    def _response_format(
        self, fmt: ResponseFormat | None, sink: list[Finding]
    ) -> ResponseFormat | None:
        if fmt is None or fmt.json_schema is None:
            return fmt
        spec = fmt.json_schema
        update = {
            "description": self._description(spec.description, "response_format.description", sink),
            "schema_": self._schema(spec.schema_, "response_format.schema", sink),
        }
        return fmt.model_copy(update={"json_schema": spec.model_copy(update=update)})

    def _injection(self, message: ChatMessage, location: str, sink: list[Finding]) -> str | None:
        """Returns the action taken, if the message scored over its threshold."""
        policy = self._config.injection
        # System text is the operator's own. Assistant turns are not inspected.
        if message.role == "user":
            action, threshold = policy.user_action, policy.user_threshold
        elif message.role == "tool":
            action, threshold = policy.tool_action, policy.tool_threshold
        else:
            return None
        if action == "off":
            return None
        result = score_injection(message.content)
        if result.score < threshold:
            return None
        rule = "+".join(result.rules)
        self._report(Finding("injection", rule, action, "input", location), sink)
        return action

    def check_input(self, request: ChatRequest) -> InputResult:
        """Scan every message, tool definition and response schema. Raises GuardrailBlocked if any block rule fired."""
        findings: list[Finding] = []
        messages: list[ChatMessage] = []
        changed = False
        for i, message in enumerate(request.messages):
            location = f"message[{i}]:{message.role}"
            if self._injection(message, location, findings) == "redact":
                # No reliable way to cut out "the injected part", so withhold the
                # whole message.
                content = placeholder("prompt_injection")
                # Still scan it, so a secret inside is reported and can block.
                self._text(message.content, "input", location, findings)
            else:
                content = self._text(message.content, "input", location, findings)
            calls = self._calls(message.tool_calls, "input", f"{location}.", findings)
            if content != message.content or calls != message.tool_calls:
                changed = True
                message = message.model_copy(update={"content": content, "tool_calls": calls})
            messages.append(message)

        tools = self._tools(request.tools, findings)
        response_format = self._response_format(request.response_format, findings)

        blocking = [f for f in findings if f.action == "block"]
        if blocking:
            raise GuardrailBlocked(blocking)
        update: dict[str, Any] = {"messages": messages} if changed else {}
        if tools != request.tools:
            update["tools"] = tools
        if response_format != request.response_format:
            update["response_format"] = response_format
        if update:
            request = request.model_copy(update=update)
        return InputResult(request, findings)

    # ---- output ------------------------------------------------------------

    def check_output(self, response: ChatResponse, *, json_output: bool = False) -> OutputResult:
        """`json_output`: the content is a JSON document (structured outputs)."""
        findings: list[Finding] = []
        redact = self._json_text if json_output else self._text
        content = redact(response.content, "output", "content", findings)
        calls = self._calls(response.tool_calls, "output", "", findings)
        if content != response.content or calls != response.tool_calls:
            response = response.model_copy(update={"content": content, "tool_calls": calls})
        return OutputResult(response, findings)

    async def guard_stream(
        self,
        chunks: AsyncIterator[ChatChunk],
        *,
        json_output: bool = False,
        findings: list[Finding] | None = None,
    ) -> AsyncIterator[ChatChunk]:
        """Wrap a provider/orchestrator stream with the output checks.

        Raises GuardrailBlocked mid-iteration. Held text is flushed before the
        finish chunk. If the upstream raises, held text is dropped: it has not
        been cleared and may be the front half of a value.
        """
        sink: list[Finding] = [] if findings is None else findings
        content = self._channel("output", "content", sink, json_text=json_output)
        arguments: dict[int, Channel] = {}
        last_id, last_model = "", ""

        def flush() -> ChatChunk | None:
            text = content.feed("", final=True)
            deltas = []
            for index, channel in sorted(arguments.items()):
                if rest := channel.feed("", final=True):
                    deltas.append(ToolCallDelta(index=index, arguments=rest))
            if not text and not deltas:
                return None
            return ChatChunk(
                id=last_id, model=last_model, delta_content=text, tool_calls=deltas or None
            )

        finished = False
        try:
            async for chunk in chunks:
                last_id, last_model = chunk.id, chunk.model
                text = content.feed(chunk.delta_content) if chunk.delta_content else ""
                deltas: list[ToolCallDelta] = []
                for delta in chunk.tool_calls or ():
                    channel = arguments.get(delta.index)
                    if channel is None:
                        channel = arguments[delta.index] = self._channel(
                            "output",
                            f"tool_call[{delta.index}].arguments",
                            sink,
                            json_text=True,
                        )
                    piece = channel.feed(delta.arguments) if delta.arguments else ""
                    # id and name arrive once and must not be delayed or lost.
                    if piece or delta.id or delta.name:
                        deltas.append(delta.model_copy(update={"arguments": piece}))

                if chunk.finish_reason is not None:
                    # Own chunk first: some clients ignore deltas on the chunk
                    # that carries finish_reason.
                    if text or deltas:
                        yield ChatChunk(
                            id=last_id,
                            model=last_model,
                            delta_content=text,
                            tool_calls=deltas or None,
                        )
                    finished = True
                    if tail := flush():
                        yield tail
                    yield chunk.model_copy(update={"delta_content": "", "tool_calls": None})
                elif text or deltas or chunk.usage is not None:
                    yield chunk.model_copy(
                        update={"delta_content": text, "tool_calls": deltas or None}
                    )
            if not finished and (tail := flush()):
                yield tail
        finally:
            # After a block, stop the upstream generator now rather than at garbage
            # collection; it also means a blocked answer is never cached mid-stream.
            aclose = getattr(chunks, "aclose", None)
            if aclose is not None:
                await aclose()


def build_guardrails(
    config: GuardrailsConfig, *, on_finding: Callable[[Finding], None] | None = None
) -> GuardrailPipeline | None:
    """None when disabled, so the call sites cost nothing by default."""
    return GuardrailPipeline(config, on_finding=on_finding) if config.enabled else None
