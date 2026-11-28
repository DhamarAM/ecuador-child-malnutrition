# --- Build stage: compile wheels so the runtime image carries no build tools ---
FROM python:3.11.11-slim-bookworm AS build

WORKDIR /build
COPY requirements.txt .
# Development tooling (pytest, ruff, mypy) is not installed in the image
RUN sed '/Development \/ test tooling/,$d' requirements.txt > requirements-runtime.txt \
 && pip wheel --no-cache-dir --wheel-dir /wheels -r requirements-runtime.txt

# --- Runtime stage ---------------------------------------------------------------
FROM python:3.11.11-slim-bookworm

RUN groupadd --system app && useradd --system --gid app --home-dir /usr/src/app app

WORKDIR /usr/src/app
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels

COPY --chown=app:app src ./src

# Put the project root on sys.path so `python -m src.job` resolves the `src` package.
ENV PYTHONPATH=/usr/src/app
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

USER app

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)" || exit 1

# Cloud Run Job entrypoint (study | documents | evaluate). The Service overrides it
# to run the API (deployment/prod_service.sh).
ENTRYPOINT ["python", "-m", "src.job"]
