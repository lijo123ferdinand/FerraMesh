"""Prometheus scrape endpoint.

Renders the per-app registry (see gateway/observability/metrics.py for why
it's per-app and not the global default registry).
"""

from __future__ import annotations

from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

router = APIRouter(tags=["observability"])


@router.get("/metrics")
async def metrics(request: Request) -> Response:
    metrics_obj = getattr(request.app.state, "metrics", None)
    if metrics_obj is None:
        return Response(content="", media_type=CONTENT_TYPE_LATEST)
    # Refresh breaker gauges at scrape time — they're state, not events, so
    # there's no natural "emit" moment; scrape-time sampling is the right model.
    breakers = getattr(request.app.state, "breakers", None)
    if breakers is not None:
        for key, state in breakers.snapshot().items():
            metrics_obj.set_breaker_state(key, str(state))
    data = generate_latest(metrics_obj.registry)
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)
