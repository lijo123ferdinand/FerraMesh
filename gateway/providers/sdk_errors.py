"""One mapping from vendor SDK exceptions to our ProviderError taxonomy.

The openai and anthropic SDKs come from the same generator, so their exception
classes share names and shape. Mapping by HTTP status (not by one class per
status) matters: 404 (model not found) and 422 have their own classes, and a
class-by-class list that forgets one leaks a raw SDK exception out as a 500.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

from gateway.providers.errors import (
    ProviderAuthError,
    ProviderError,
    ProviderInvalidRequest,
    ProviderRateLimited,
    ProviderTimeout,
    ProviderUnavailable,
)


def _transport_modules() -> list[ModuleType]:
    """The HTTP libraries an SDK may be built on.

    Newer anthropic releases moved from httpx to httpx2, whose exceptions are
    unrelated classes. Checking httpx alone would let a connection dropped in
    mid-stream escape untranslated.
    """
    found = []
    for name in ("httpx", "httpx2"):
        try:
            found.append(import_module(name))
        except ImportError:
            continue
    return found


_TRANSPORT_TIMEOUTS = tuple(m.TimeoutException for m in _transport_modules())
_TRANSPORT_ERRORS = tuple(m.HTTPError for m in _transport_modules())


def translate_sdk_error(exc: Exception, sdk: ModuleType, provider: str) -> Exception:
    """Return the ProviderError for `exc`, or `exc` itself if it isn't an upstream failure."""
    if isinstance(exc, ProviderError):
        return exc
    cls: type[ProviderError]
    # Transport errors show up raw when the connection drops while a stream is being
    # read: the SDKs only wrap errors from the initial request.
    if isinstance(exc, (sdk.APITimeoutError, *_TRANSPORT_TIMEOUTS)):
        cls = ProviderTimeout
    elif isinstance(exc, sdk.APIStatusError):
        code = exc.status_code
        if code == 429:
            cls = ProviderRateLimited
        elif code in (401, 403):
            cls = ProviderAuthError
        elif code == 408:
            cls = ProviderTimeout
        elif 400 <= code < 500:
            cls = ProviderInvalidRequest
        else:
            # 5xx, and also 200: an error event inside an open SSE stream (e.g.
            # Anthropic's overloaded_error) carries the stream's own status.
            cls = ProviderUnavailable
    elif isinstance(exc, (sdk.APIError, *_TRANSPORT_ERRORS)):
        cls = ProviderUnavailable
    else:
        return exc
    return cls(str(exc), provider=provider)
