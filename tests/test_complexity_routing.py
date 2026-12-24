"""Complexity-aware routing: scoring signals and tier selection."""

from __future__ import annotations

import asyncio

import pytest

from gateway.orchestrator import Orchestrator
from gateway.providers.errors import ProviderUnavailable
from gateway.providers.mock import MockProvider
from gateway.providers.models import ChatMessage, ChatRequest, Tool, ToolCall
from gateway.resilience.circuit_breaker import BreakerPolicy, BreakerRegistry
from gateway.resilience.retry import RetryPolicy
from gateway.routing.complexity import ComplexityStrategy, RoutingDecision

EASY = "What is the capital of France?"
MEDIUM = "Explain the trade-offs between these two options."
HARD = "Debug this deadlock and analyse the root cause."

TIERS = {"small": 1, "mid": 2, "big": 3}


def _request(*texts: str, **kw) -> ChatRequest:
    return ChatRequest(
        model="m", messages=[ChatMessage(role="user", content=t) for t in texts], **kw
    )


def _provider(name: str, cost: float, **kw) -> MockProvider:
    return MockProvider(
        name,
        cost_per_1k_input_tokens=cost,
        cost_per_1k_output_tokens=cost,
        base_latency_ms=0,
        jitter_ms=0,
        inter_token_latency_ms=0,
        **kw,
    )


def _fleet() -> list[MockProvider]:
    return [_provider("big", 1.0), _provider("small", 0.01), _provider("mid", 0.1)]


def _names(decision: RoutingDecision) -> tuple[str, str]:
    return decision.provider.name, decision.outcome


def _signal_names(strategy: ComplexityStrategy, request: ChatRequest, **kw) -> set[str]:
    return {s.name for s in strategy.assess(request, **kw).signals}


# ---- scoring ----------------------------------------------------------------


@pytest.mark.parametrize(("text", "tier"), [(EASY, 1), (MEDIUM, 2), (HARD, 3)])
def test_required_tier_follows_difficulty(text, tier):
    assert ComplexityStrategy(TIERS).assess(_request(text)).required_tier == tier


@pytest.mark.parametrize(
    ("content", "signal"),
    [
        ("x" * 2000, "length"),
        ("```\nfoo()\n```", "code"),
        ("Write a function that adds numbers", "code"),
        ("Prove that the sum is even", "math"),
        ("1. a\n2. b\n3. c", "multi_step"),
        ("It must work without sudo", "constraints"),
    ],
)
def test_each_text_feature_is_reported(content, signal):
    assert signal in _signal_names(ComplexityStrategy(TIERS), _request(content))


def test_conversation_depth():
    assert "depth" in _signal_names(ComplexityStrategy(TIERS), _request(EASY, EASY, EASY))


def test_tools_count_unless_disabled():
    strategy = ComplexityStrategy(TIERS)
    tools = [Tool(name="f")]
    assert "tools" in _signal_names(strategy, _request(EASY, tools=tools))
    assert "tools" not in _signal_names(strategy, _request(EASY, tools=tools, tool_choice="none"))


def test_tool_loop_counts_without_offered_tools():
    request = ChatRequest(
        model="m",
        messages=[
            ChatMessage(role="user", content=EASY),
            ChatMessage(role="assistant", tool_calls=[ToolCall(id="1", name="f")]),
            ChatMessage(role="tool", content="ok", tool_call_id="1"),
        ],
    )
    assert "tools" in _signal_names(ComplexityStrategy(TIERS), request)


def test_structured_output_is_an_optional_input():
    strategy = ComplexityStrategy(TIERS)
    assert "structured_output" in _signal_names(strategy, _request(EASY), structured_output=True)
    assert "structured_output" not in _signal_names(strategy, _request(EASY))


@pytest.mark.parametrize(
    ("fmt", "expected"), [({"type": "json_object"}, True), ({"type": "text"}, False)]
)
def test_structured_output_detected_from_response_format(fmt, expected):
    # The field does not exist on ChatRequest yet; a subclass stands in for it.
    class WithFormat(ChatRequest):
        response_format: dict | None = None

    request = WithFormat(model="m", messages=_request(EASY).messages, response_format=fmt)
    found = "structured_output" in _signal_names(ComplexityStrategy(TIERS), request)
    assert found is expected


def test_system_prompt_wording_does_not_raise_difficulty():
    request = ChatRequest(
        model="m",
        messages=[
            ChatMessage(role="system", content="Never guess. Think step by step and debug."),
            ChatMessage(role="user", content=EASY),
        ],
    )
    assert ComplexityStrategy(TIERS).assess(request).required_tier == 1


def test_short_follow_up_inherits_previous_question():
    assert ComplexityStrategy(TIERS).assess(_request(HARD, "ok, go on")).required_tier == 3


def test_instruction_after_a_huge_paste_is_still_seen():
    request = _request("filler " * 50_000 + HARD)
    assert "reasoning" in _signal_names(ComplexityStrategy(TIERS), request)


# ---- selection --------------------------------------------------------------


@pytest.mark.parametrize(("text", "name"), [(EASY, "small"), (MEDIUM, "mid"), (HARD, "big")])
def test_cheapest_provider_meeting_the_tier(text, name):
    decision = ComplexityStrategy(TIERS).decide(_fleet(), _request(text))
    assert _names(decision) == (name, "exact")


def test_cheapest_within_a_tier():
    strategy = ComplexityStrategy({"a": 1, "b": 1})
    fleet = [_provider("a", 0.2), _provider("b", 0.1)]
    assert strategy.decide(fleet, _request(EASY)).provider.name == "b"


def test_escalates_when_the_tier_is_not_live():
    fleet = [p for p in _fleet() if p.name != "mid"]
    decision = ComplexityStrategy(TIERS).decide(fleet, _request(MEDIUM))
    assert _names(decision) == ("big", "escalated")


def test_degrades_to_the_highest_live_tier_below():
    fleet = [p for p in _fleet() if p.name != "big"]
    decision = ComplexityStrategy(TIERS).decide(fleet, _request(HARD))
    assert _names(decision) == ("mid", "degraded")


def test_unrated_provider_is_treated_as_weakest():
    strategy = ComplexityStrategy({"big": 3})
    fleet = [_provider("mystery", 0.0), _provider("big", 1.0)]
    assert strategy.decide(fleet, _request(HARD)).provider.name == "big"


def test_no_candidates():
    assert ComplexityStrategy(TIERS).select([], _request(EASY)) is None


def test_select_reports_reasons_without_prompt_text():
    seen: list[RoutingDecision] = []
    strategy = ComplexityStrategy(TIERS, on_decision=seen.append)
    assert strategy.select(_fleet(), _request(HARD)).name == "big"
    fields = seen[0].log_fields()
    assert fields["required_tier"] == 3 and fields["reasons"]
    assert "deadlock" not in str(fields)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tiers": {"a": 4}},
        {"tiers": {}, "default_tier": 0},
        {"tiers": {}, "medium_threshold": 5, "strong_threshold": 5},
    ],
)
def test_rejects_bad_configuration(kwargs):
    with pytest.raises(ValueError):
        ComplexityStrategy(**kwargs)


# ---- through the orchestrator -----------------------------------------------


def _orchestrator(fleet, seen, **kw) -> Orchestrator:
    return Orchestrator(
        providers={p.name: p for p in fleet},
        strategy=ComplexityStrategy(TIERS, on_decision=seen.append),
        retry_policy=RetryPolicy(max_attempts=1),
        **kw,
    )


async def test_fallback_escalates_then_degrades():
    fleet = [_provider("small", 0.01), _provider("mid", 0.1, error_rate=1.0), _provider("big", 1.0)]
    seen: list[RoutingDecision] = []
    resp = await _orchestrator(fleet, seen).chat(_request(MEDIUM))
    assert resp.provider_name == "big"
    assert [_names(d) for d in seen] == [("mid", "exact"), ("big", "escalated")]


async def test_open_breaker_degrades():
    breakers = BreakerRegistry(BreakerPolicy(failure_threshold=1, recovery_timeout_sec=60))
    breakers.get("big", "m").on_failure()
    seen: list[RoutingDecision] = []
    resp = await _orchestrator(_fleet(), seen, breakers=breakers).chat(_request(HARD))
    assert resp.provider_name == "mid"
    assert seen[0].outcome == "degraded"


async def test_every_tier_failing_surfaces_the_provider_error():
    fleet = [_provider(n, 0.1, error_rate=1.0) for n in TIERS]
    seen: list[RoutingDecision] = []
    with pytest.raises(ProviderUnavailable):
        await _orchestrator(fleet, seen).chat(_request(MEDIUM))
    assert [d.provider.name for d in seen] == ["mid", "big", "small"]


async def test_concurrent_requests_get_their_own_decisions():
    seen: list[RoutingDecision] = []
    orchestrator = _orchestrator(_fleet(), seen)
    texts = [EASY, MEDIUM, HARD] * 10
    responses = await asyncio.gather(*(orchestrator.chat(_request(t)) for t in texts))
    assert [r.provider_name for r in responses] == ["small", "mid", "big"] * 10
