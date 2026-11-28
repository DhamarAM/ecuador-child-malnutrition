from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import inject
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from loguru import logger
from starlette.middleware.gzip import GZipMiddleware

from src.api.helpers.security import RateLimiter, parse_allowed_origins, register_cors, register_security_headers
from src.conf import Configuration, di_configuration
from src.utils.dependencies import resolve


def _configure(binder: inject.Binder) -> None:
    di_configuration(binder)
    binder.bind_to_constructor(RateLimiter, lambda: RateLimiter(resolve(Configuration).RATE_LIMIT_PER_MINUTE))


# Inject Configured Dependencies (fails at startup on missing or invalid settings)
inject.configure(_configure, once=True)

from src.api.endpoints import app_router  # noqa: E402  (needs the injector configured)
from src.api.helpers.errors import register_error_handling  # noqa: E402
from src.interfaces import VectorStore  # noqa: E402


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    yield
    # Graceful shutdown: Cloud Run sends SIGTERM, uvicorn finishes in-flight
    # requests, then the Cloud SQL connector is released here
    close = getattr(resolve(VectorStore), "close", None)
    if callable(close):
        close()
    logger.info("API stopped")


configuration = resolve(Configuration)
app = FastAPI(
    title="Child Malnutrition Assistant",
    version="1",
    lifespan=lifespan,
    # Interactive docs only locally; in the cloud the schema is not published
    docs_url="/docs" if configuration.ENVIRONMENT == "local" else None,
    redoc_url=None,
    openapi_url="/openapi.json" if configuration.ENVIRONMENT == "local" else None,
)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.include_router(app_router)

register_cors(app, parse_allowed_origins(configuration.CORS_ALLOWED_ORIGINS))
register_security_headers(app)
register_error_handling(app)


@app.get("/healthz")
async def healthz() -> JSONResponse:
    return JSONResponse({"status": "ok"})
