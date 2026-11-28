"""Correlation IDs, request metrics and error responses for the API.

Every request carries a Correlation ID: the caller's ``X-Correlation-ID`` when it
is a short safe token, a new one otherwise. It is bound to every log line of the
request, echoed in the response header and returned in error bodies.

Error bodies never carry exception text: a provider error can name a bucket, a
model or an internal path. Known conditions get a fixed message and a 4xx/503;
anything else is logged with its traceback and answered with a generic 500.
"""

import re
import uuid
from collections.abc import Awaitable, Callable
from time import perf_counter

from fastapi import FastAPI
from loguru import logger
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.status import (
    HTTP_404_NOT_FOUND,
    HTTP_422_UNPROCESSABLE_ENTITY,
    HTTP_500_INTERNAL_SERVER_ERROR,
    HTTP_503_SERVICE_UNAVAILABLE,
)

from src.utils.resilience import CircuitOpenError

CORRELATION_HEADER = "X-Correlation-ID"
_CORRELATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

KNOWN_ERRORS: dict[type[Exception], tuple[int, str]] = {
    CircuitOpenError: (HTTP_503_SERVICE_UNAVAILABLE, "The language model is temporarily unavailable. Try again later."),
    FileNotFoundError: (HTTP_404_NOT_FOUND, "The scorecard or catalogue has not been generated yet."),
    ValueError: (HTTP_422_UNPROCESSABLE_ENTITY, "The request could not be answered from the available sources."),
}
UNEXPECTED_ERROR_MESSAGE = "The request failed. Quote the correlation id when reporting it."


def resolve_correlation_id(supplied: str | None) -> str:
    """The caller's Correlation ID when it is a safe token, a new UUID otherwise."""
    if supplied and _CORRELATION_ID_PATTERN.match(supplied):
        return supplied
    return uuid.uuid4().hex


def correlation_id_of(request: Request) -> str:
    return getattr(request.state, "correlation_id", None) or uuid.uuid4().hex


def _error_body(message: str, status_code: int, correlation_id: str) -> dict[str, object]:
    return {"status": "error", "message": message, "code": status_code, "correlation_id": correlation_id}


def register_error_handling(app: FastAPI) -> None:
    """Install the Correlation ID + metrics middleware and the error handlers."""

    @app.middleware("http")
    async def bind_correlation_id(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        correlation_id = resolve_correlation_id(request.headers.get(CORRELATION_HEADER))
        request.state.correlation_id = correlation_id
        start = perf_counter()
        with logger.contextualize(correlation_id=correlation_id):
            response = await call_next(request)
            # One metrics line per request: route, status and latency, searchable in Cloud Logging
            logger.info(
                "[METRICS] {} {} status={} duration_ms={:.1f}",
                request.method,
                request.url.path,
                response.status_code,
                (perf_counter() - start) * 1000,
                route=request.url.path,
                status=response.status_code,
            )
        response.headers[CORRELATION_HEADER] = correlation_id
        return response

    async def known_error(request: Request, exc: Exception) -> JSONResponse:
        correlation_id = correlation_id_of(request)
        status_code, message = next(
            (entry for kind, entry in KNOWN_ERRORS.items() if isinstance(exc, kind)),
            (HTTP_500_INTERNAL_SERVER_ERROR, UNEXPECTED_ERROR_MESSAGE),
        )
        with logger.contextualize(correlation_id=correlation_id):
            logger.warning("{} on {}: {}", type(exc).__name__, request.url.path, exc)
        return JSONResponse(
            _error_body(message, status_code, correlation_id),
            status_code=status_code,
            headers={CORRELATION_HEADER: correlation_id},
        )

    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        correlation_id = correlation_id_of(request)
        with logger.contextualize(correlation_id=correlation_id):
            logger.exception("Unhandled error on {}", request.url.path)
        return JSONResponse(
            _error_body(UNEXPECTED_ERROR_MESSAGE, HTTP_500_INTERNAL_SERVER_ERROR, correlation_id),
            status_code=HTTP_500_INTERNAL_SERVER_ERROR,
            headers={CORRELATION_HEADER: correlation_id},
        )

    for kind in KNOWN_ERRORS:
        app.add_exception_handler(kind, known_error)
    app.add_exception_handler(Exception, unexpected_error)
