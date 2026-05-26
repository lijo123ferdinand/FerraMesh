"""Health endpoints.

Two distinct probes, on purpose:

- /health/live  — process is up. Used by k8s livenessProbe. Returns 200 as long
                  as the event loop is responsive. Should NOT check Redis,
                  otherwise a transient Redis blip would cause k8s to restart
                  the pod and make the outage worse.
- /health/ready — process can serve traffic. Used by k8s readinessProbe and the
                  load balancer. Pings Redis because we can't serve cached
                  responses or enforce rate limits without it.
"""

from __future__ import annotations

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def live() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request) -> JSONResponse:
    redis = getattr(request.app.state, "redis", None)
    if redis is None:
        return JSONResponse(
            {"status": "not_ready", "reason": "redis client not initialized"},
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    try:
        pong = await redis.ping()
        if not pong:
            raise RuntimeError("ping returned falsy")
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(
            {"status": "not_ready", "reason": f"redis: {exc!s}"},
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    return JSONResponse({"status": "ready"})
