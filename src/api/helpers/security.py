"""CORS allowlist, security headers and per-caller rate limiting."""

import re
import threading
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from time import monotonic

from fastapi import FastAPI, HTTPException, Request
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import Response
from starlette.status import HTTP_429_TOO_MANY_REQUESTS

ALLOWED_METHODS = ("GET", "POST", "OPTIONS")
ALLOWED_HEADERS = ("Content-Type", "X-Correlation-ID")
EXPOSED_HEADERS = ("X-Correlation-ID",)
_ORIGIN_PATTERN = re.compile(r"^https?://[A-Za-z0-9.-]+(:\d{1,5})?$")

SECURITY_HEADERS = {
    "Strict-Transport-Security": "max-age=63072000; includeSubDomains",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    # A JSON API serves no scripts or frames, so the policy allows nothing
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Cache-Control": "no-store",
}


def parse_allowed_origins(raw: str | None) -> tuple[str, ...]:
    """Origins from a comma-separated list; a malformed or wildcard entry stops startup.

    Raises:
        ValueError: If an entry is not a plain scheme://host[:port] origin.
    """
    origins = tuple(origin.strip().rstrip("/") for origin in (raw or "").split(",") if origin.strip())
    for origin in origins:
        if not _ORIGIN_PATTERN.match(origin):
            raise ValueError(f"Invalid CORS origin {origin!r}; wildcards are not allowed")
    return origins


def register_cors(app: FastAPI, origins: tuple[str, ...]) -> None:
    # Identity travels in the IAP header, not in cookies, so credentials stay off
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(origins),
        allow_methods=list(ALLOWED_METHODS),
        allow_headers=list(ALLOWED_HEADERS),
        expose_headers=list(EXPOSED_HEADERS),
        allow_credentials=False,
    )


def register_security_headers(app: FastAPI) -> None:
    @app.middleware("http")
    async def add_security_headers(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        # Do not advertise the server stack
        if "server" in response.headers:
            del response.headers["server"]
        return response


class RateLimiter:
    """Sliding-window limit per caller and route group.

    Kept in process memory: each Cloud Run instance enforces its own window, so
    the effective ceiling is the limit times the instance count (``max-instances``
    in the deploy script bounds it). The LLM routes, the expensive ones, get a
    stricter limit than the rest.
    """

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int | None = None) -> None:
        """Record a hit for ``key``.

        Raises:
            HTTPException: 429 when the caller is over the limit.
        """
        allowed = limit or self.per_minute
        now = monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= allowed:
                raise HTTPException(status_code=HTTP_429_TOO_MANY_REQUESTS, headers={"Retry-After": "60"})
            hits.append(now)
