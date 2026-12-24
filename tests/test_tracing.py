"""Tracing: GenAI attributes, attempt spans, stream teardown, no-op paths."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from gateway.observability import tracing as tracing_module
from gateway.observability.tracing import Tracing
from gateway.providers.errors import ProviderInvalidRequest, ProviderUnavailable
from gateway.providers.models import (
    ChatChunk,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    TokenUsage,
    ToolCallDelta,
)
from gateway.resilience.retry import RetryPolicy, retry_async

SECRET = "the-secret-prompt"


def _request(**kw) -> ChatRequest:
    return ChatRequest(model="m1", messages=[ChatMessage(role="user", content=SECRET)], **kw)


def _response(**kw) -> ChatResponse:
    kw.setdefault("usage", TokenUsage(prompt_tokens=10, completion_tokens=3, total_tokens=13))
    return ChatResponse(id="r1", model="m1-2026", content="the-secret-answer", **kw)


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


def _tracing(exporter, **kw) -> Tracing:
    return Tracing(enabled=True, exporter=exporter, batch=False, **kw)


def _split(exporter):
    spans = exporter.get_finished_spans()
    (root,) = [s for s in spans if s.kind is SpanKind.SERVER]
    attempts = [s for s in spans if s.kind is SpanKind.CLIENT]
    return root, sorted(attempts, key=lambda s: s.attributes["ferramesh.attempt.number"])


def _everything(exporter) -> str:
    return "".join(s.to_json() for s in exporter.get_finished_spans())


async def _chunks():
    yield ChatChunk(id="c1", model="m1")  # role-only: not a "chunk" for TTFT
    yield ChatChunk(id="c1", model="m1", delta_content="hel")
    yield ChatChunk(id="c1", model="m1", delta_content="lo")
    yield ChatChunk(
        id="c1",
        model="m1",
        finish_reason="stop",
        usage=TokenUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
    )


async def _traced_stream(tracing: Tracing, source=_chunks):
    """The shape the orchestrator uses: outer and inner async generators."""

    async def execute(req_trace):
        with req_trace.attempt("p1") as attempt:
            async for chunk in source():
                attempt.chunk(chunk)
                yield chunk

    with tracing.start_request(_request(stream=True)) as req_trace:
        async for chunk in execute(req_trace):
            yield chunk


# ---- disabled / unavailable -------------------------------------------------


async def test_disabled_is_a_shared_noop(exporter):
    tracing = Tracing(exporter=exporter)
    assert not tracing.enabled
    assert tracing.extract_context({"traceparent": "x"}) is None
    first = tracing.start_request(_request())
    assert first is tracing.start_request(_request())
    with first as req_trace:
        with req_trace.cache_lookup() as lookup:
            lookup.result(False)
        with req_trace.attempt("p") as attempt:
            attempt.chunk(ChatChunk(id="c", model="m"))
            attempt.fail("x")
        req_trace.cache_hit(_response())

        async def fn():
            return _response()

        assert (await req_trace.call("p", fn)).id == "r1"
    await tracing.aclose()
    assert exporter.get_finished_spans() == ()


def test_enabled_without_the_sdk_is_a_noop(monkeypatch, exporter):
    monkeypatch.setattr(tracing_module, "_OTEL_AVAILABLE", False)
    assert not _tracing(exporter).enabled


def test_module_works_when_opentelemetry_cannot_be_imported():
    code = (
        "import sys; sys.modules['opentelemetry'] = None\n"
        "from gateway.observability.tracing import Tracing\n"
        "t = Tracing(enabled=True)\n"
        "assert not t.enabled\n"
        "t.shutdown()\n"
    )
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True, capture_output=True)


# ---- span shape and attributes ----------------------------------------------


async def test_success_attributes_and_cached_tokens(exporter):
    tracing = _tracing(exporter, provider_types={"p1": "anthropic"})
    with (
        tracing.start_request(_request(max_tokens=50, temperature=0.2)) as req_trace,
        req_trace.attempt("p1") as attempt,
    ):
        attempt.response(_response(), cache_read_input_tokens=4, cache_write_input_tokens=2)

    root, (child,) = _split(exporter)
    assert root.name == child.name == "chat m1"
    assert child.parent.span_id == root.context.span_id
    a = child.attributes
    assert a["gen_ai.operation.name"] == "chat"
    assert a["gen_ai.provider.name"] == "anthropic"
    assert a["ferramesh.provider.name"] == "p1"
    assert a["gen_ai.request.max_tokens"] == 50
    assert a["gen_ai.request.temperature"] == 0.2
    assert "gen_ai.request.stream" not in a
    assert a["gen_ai.usage.input_tokens"] == 10
    assert a["gen_ai.usage.output_tokens"] == 3
    assert a["gen_ai.usage.cache_read.input_tokens"] == 4
    assert a["gen_ai.usage.cache_write.input_tokens"] == 2
    assert a["gen_ai.response.finish_reasons"] == ("stop",)
    assert root.attributes["gen_ai.response.model"] == "m1-2026"
    assert root.attributes["ferramesh.provider.name"] == "p1"
    # Usage lives on attempts only, so a trace-wide sum does not double count.
    assert not any(k.startswith("gen_ai.usage") for k in root.attributes)
    assert "gen_ai.response.time_to_first_chunk" not in root.attributes


def test_output_type_from_optional_response_format(exporter):
    with _tracing(exporter).start_request(_request(), response_format={"type": "json_schema"}):
        pass
    assert exporter.get_finished_spans()[0].attributes["gen_ai.output.type"] == "json"


def test_cache_hit(exporter):
    with _tracing(exporter).start_request(_request()) as req_trace:
        with req_trace.cache_lookup() as lookup:
            lookup.result(True, "exact")
        req_trace.cache_hit(_response())

    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert spans["cache.lookup"].attributes["ferramesh.cache.tier"] == "exact"
    root = spans["chat m1"]
    assert spans["cache.lookup"].parent.span_id == root.context.span_id
    assert root.attributes["gen_ai.response.cached"] is True
    assert not any(k.startswith("gen_ai.usage") for k in root.attributes)


async def test_retries_and_fallback_are_separate_spans(exporter):
    tracing = _tracing(exporter)

    async def down():
        raise ProviderUnavailable(f"boom {SECRET}", provider="a")

    async def up():
        return _response()

    async def no_sleep(_):
        return None

    with tracing.start_request(_request()) as req_trace:
        with contextlib.suppress(ProviderUnavailable):
            await retry_async(
                lambda: req_trace.call("a", down), RetryPolicy(max_attempts=2), sleep=no_sleep
            )
        await req_trace.call("b", up)

    root, attempts = _split(exporter)
    assert [s.attributes["ferramesh.attempt.kind"] for s in attempts] == [
        "initial",
        "retry",
        "fallback",
    ]
    assert [s.status.status_code for s in attempts] == [
        StatusCode.ERROR,
        StatusCode.ERROR,
        StatusCode.UNSET,
    ]
    assert attempts[0].attributes["error.type"] == "ProviderUnavailable"
    # The request recovered, so it is not an error.
    assert root.status.status_code is StatusCode.UNSET
    assert "error.type" not in root.attributes
    assert root.attributes["gen_ai.response.finish_reasons"] == ("stop",)
    assert SECRET not in _everything(exporter)


async def test_terminal_error_propagates_and_marks_both_spans(exporter):
    async def bad():
        raise ProviderInvalidRequest("no")

    with pytest.raises(ProviderInvalidRequest), _tracing(exporter).start_request(_request()) as t:
        await t.call("a", bad)

    root, (child,) = _split(exporter)
    for span in (root, child):
        assert span.status.status_code is StatusCode.ERROR
        assert span.attributes["error.type"] == "ProviderInvalidRequest"
        assert span.attributes["gen_ai.response.finish_reasons"] == ("error",)


def test_handled_failure_without_exception(exporter):
    tracing = _tracing(exporter)
    with tracing.start_request(_request(stream=True)) as req_trace:
        with req_trace.attempt("a") as attempt:
            attempt.fail("empty_stream")
        with req_trace.attempt("b") as attempt:
            attempt.chunk(ChatChunk(id="c", model="m1", delta_content="x", finish_reason="stop"))

    root, (first, _) = _split(exporter)
    assert first.attributes["error.type"] == "empty_stream"
    assert "gen_ai.response.time_to_first_chunk" not in first.attributes
    assert root.status.status_code is StatusCode.UNSET


# ---- streaming ----------------------------------------------------------------


async def test_stream_ttft_and_usage(exporter):
    assert len([c async for c in _traced_stream(_tracing(exporter))]) == 4
    root, (child,) = _split(exporter)
    for span in (root, child):
        assert span.attributes["gen_ai.request.stream"] is True
        assert span.attributes["gen_ai.response.time_to_first_chunk"] >= 0
        assert span.attributes["gen_ai.response.finish_reasons"] == ("stop",)
    assert (
        root.attributes["gen_ai.response.time_to_first_chunk"]
        >= child.attributes["gen_ai.response.time_to_first_chunk"]
    )
    assert child.attributes["gen_ai.usage.output_tokens"] == 2


async def test_role_only_chunk_does_not_set_ttft(exporter):
    stream = _traced_stream(_tracing(exporter))
    await anext(stream)
    await stream.aclose()
    root, _ = _split(exporter)
    assert "gen_ai.response.time_to_first_chunk" not in root.attributes


def _assert_interrupted(exporter):
    root, (child,) = _split(exporter)
    for span in (root, child):
        assert span.status.status_code is StatusCode.UNSET
        assert "error.type" not in span.attributes
        assert span.attributes["gen_ai.response.finish_reasons"] == ("interrupted",)
    assert child.end_time <= root.end_time


async def test_early_aclose_ends_spans_without_context_errors(exporter, caplog):
    stream = _traced_stream(_tracing(exporter))
    await anext(stream)
    await anext(stream)
    before = otel_trace.get_current_span()
    # Close from a different task, hence a different contextvars context.
    with caplog.at_level(logging.ERROR):
        await asyncio.create_task(stream.aclose())
    _assert_interrupted(exporter)
    assert otel_trace.get_current_span() is before
    assert "detach" not in caplog.text


async def test_abandoned_stream_is_ended_by_finalisation(exporter, caplog):
    with caplog.at_level(logging.ERROR):
        stream = _traced_stream(_tracing(exporter))
        await anext(stream)
        await anext(stream)
        del stream
        for _ in range(5):
            gc.collect()
            await asyncio.sleep(0)
    _assert_interrupted(exporter)
    assert "detach" not in caplog.text


async def test_task_cancellation_mid_stream(exporter):
    started = asyncio.Event()

    async def stalls():
        yield ChatChunk(id="c", model="m1", delta_content="a")
        started.set()
        await asyncio.Event().wait()

    async def consume():
        async for _ in _traced_stream(_tracing(exporter), stalls):
            pass

    task = asyncio.create_task(consume())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    _assert_interrupted(exporter)


async def test_stream_ending_without_finish_reason_is_an_error(exporter):
    async def truncated():
        yield ChatChunk(id="c", model="m1", delta_content="a")

    async for _ in _traced_stream(_tracing(exporter), truncated):
        pass
    root, (child,) = _split(exporter)
    for span in (root, child):
        assert span.attributes["error.type"] == "incomplete_stream"
        assert span.attributes["gen_ai.response.finish_reasons"] == ("error",)


# ---- content capture ---------------------------------------------------------


async def test_content_is_not_captured_by_default(exporter):
    async for _ in _traced_stream(_tracing(exporter)):
        pass
    with (
        _tracing(exporter).start_request(_request()) as req_trace,
        req_trace.attempt("p") as attempt,
    ):
        attempt.response(_response())
    dump = _everything(exporter)
    assert SECRET not in dump and "the-secret-answer" not in dump
    assert "gen_ai.input.messages" not in dump
    assert "gen_ai.output.messages" not in dump


async def test_content_capture_opt_in_reassembles_stream(exporter):
    async def tool_stream():
        yield ChatChunk(
            id="c",
            model="m1",
            tool_calls=[ToolCallDelta(index=0, id="t1", name="f", arguments='{"a":')],
        )
        yield ChatChunk(
            id="c",
            model="m1",
            tool_calls=[ToolCallDelta(index=0, arguments="1}")],
            finish_reason="tool_calls",
        )

    async for _ in _traced_stream(_tracing(exporter, capture_content=True), tool_stream):
        pass
    root, _ = _split(exporter)
    sent = json.loads(root.attributes["gen_ai.input.messages"])
    assert sent == [{"role": "user", "parts": [{"type": "text", "content": SECRET}]}]
    (got,) = json.loads(root.attributes["gen_ai.output.messages"])
    assert got["finish_reason"] == "tool_call"
    assert got["parts"] == [{"type": "tool_call", "id": "t1", "name": "f", "arguments": '{"a":1}'}]


# ---- propagation, isolation, shutdown ----------------------------------------


def test_inbound_traceparent_becomes_parent(exporter):
    tracing = _tracing(exporter)
    trace_id, span_id = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
    parent = tracing.extract_context({"traceparent": f"00-{trace_id}-{span_id}-01"})
    with tracing.start_request(_request(), parent=parent):
        pass
    (span,) = exporter.get_finished_spans()
    assert format(span.context.trace_id, "032x") == trace_id
    assert format(span.parent.span_id, "016x") == span_id


def test_caller_not_sampled_means_nothing_exported(exporter):
    tracing = _tracing(exporter, capture_content=True)
    parent = tracing.extract_context({"traceparent": f"00-{'1' * 32}-{'2' * 16}-00"})
    with tracing.start_request(_request(), parent=parent) as t, t.attempt("p") as attempt:
        attempt.response(_response())
    assert exporter.get_finished_spans() == ()


def test_malformed_traceparent_starts_a_new_trace(exporter):
    tracing = _tracing(exporter)
    with tracing.start_request(_request(), parent=tracing.extract_context({"traceparent": "junk"})):
        pass
    assert exporter.get_finished_spans()[0].parent is None


def test_providers_are_per_instance_and_not_global(exporter):
    global_before = otel_trace.get_tracer_provider()
    other = InMemorySpanExporter()
    a, b = _tracing(exporter), _tracing(other)
    with a.start_request(_request()):
        pass
    assert len(exporter.get_finished_spans()) == 1
    assert other.get_finished_spans() == ()
    assert otel_trace.get_tracer_provider() is global_before
    a.shutdown()
    b.shutdown()


async def test_aclose_flushes_batched_spans(exporter):
    tracing = Tracing(enabled=True, exporter=exporter)  # batching, 5s default delay
    with tracing.start_request(_request()):
        pass
    await tracing.aclose()
    assert len(exporter.get_finished_spans()) == 1
