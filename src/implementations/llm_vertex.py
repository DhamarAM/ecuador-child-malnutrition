"""Gemini on Vertex AI, through the google-genai SDK."""

from google import genai
from google.genai import errors as genai_errors
from google.genai.types import (
    EmbedContentConfig,
    EmbedContentResponse,
    File,
    GenerateContentConfig,
    HttpOptions,
    Part,
)
from loguru import logger
from PIL.Image import Image as PILImage
from pydantic import ValidationError

from src.interfaces import EmbeddingClient, LLMClient, StructuredOutput
from src.utils.logger_config import traced
from src.utils.resilience import call_external

# Generation can take a while on long prompts; embeddings should fail fast.
GENERATION_TIMEOUT_MS = 180_000
EMBEDDING_TIMEOUT_MS = 60_000
# Vertex caps the number of texts per embedding request
EMBED_BATCH_SIZE = 16


def is_transient_vertex_error(exc: BaseException) -> bool:
    """A 429 quota window or a 503/504 blip: worth retrying."""
    if isinstance(exc, genai_errors.ClientError):
        return getattr(exc, "code", None) == 429
    if isinstance(exc, genai_errors.ServerError):
        return getattr(exc, "code", None) in (500, 503, 504)
    return False


def build_genai_client(project_id: str, location: str, timeout_ms: int) -> genai.Client:
    """A Vertex-backed genai client; auth is the runtime service account (ADC)."""
    return genai.Client(
        vertexai=True,
        project=project_id,
        location=location,
        http_options=HttpOptions(timeout=timeout_ms),
    )


def _log_usage(response: object, label: str) -> None:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return
    logger.info(
        "[USAGE] {}: input_tokens={} output_tokens={}",
        label,
        getattr(usage, "prompt_token_count", None),
        getattr(usage, "candidates_token_count", None),
    )


class VertexGeminiClient(LLMClient):
    provider = "vertex"

    def __init__(self, project_id: str, location: str, model: str, client: genai.Client | None = None):
        self.model = model
        self.client = client or build_genai_client(project_id, location, GENERATION_TIMEOUT_MS)

    def _generate(self, config: GenerateContentConfig, prompt: str, label: str) -> str:
        with traced("llm.generate", provider=self.provider, model=self.model, label=label):
            response = call_external(
                "llm:vertex",
                lambda: self.client.models.generate_content(model=self.model, contents=prompt, config=config),
                is_transient_vertex_error,
            )
        _log_usage(response, label)
        text = (response.text or "").strip()
        if not text:
            raise ValueError(f"Gemini returned an empty response for {label}")
        return text

    def generate_text(self, system: str, prompt: str, label: str) -> str:
        return self._generate(GenerateContentConfig(system_instruction=system), prompt, label)

    def generate_structured(
        self, system: str, prompt: str, schema: type[StructuredOutput], label: str
    ) -> StructuredOutput:
        config = GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
        )
        text = self._generate(config, prompt, label)
        try:
            return schema.model_validate_json(text)
        except ValidationError as exc:
            raise ValueError(f"Gemini output for {label} does not match {schema.__name__}") from exc


class VertexEmbeddingClient(EmbeddingClient):
    provider = "vertex"

    def __init__(self, project_id: str, location: str, model: str, dimensions: int, client: genai.Client | None = None):
        self.model = model
        self.dimensions = dimensions
        self.client = client or build_genai_client(project_id, location, EMBEDDING_TIMEOUT_MS)

    def _embed_batch(self, batch: list[str], label: str) -> list[list[float]]:
        # The SDK's list type is invariant, so the batch is declared with its element union
        contents: list[str | PILImage | File | Part] = [*batch]

        def request() -> EmbedContentResponse:
            return self.client.models.embed_content(
                model=self.model,
                contents=contents,
                config=EmbedContentConfig(output_dimensionality=self.dimensions),
            )

        with traced("embeddings.embed", provider=self.provider, label=label, batch=len(batch)):
            response = call_external("embeddings:vertex", request, is_transient_vertex_error)
        vectors = [list(embedding.values or []) for embedding in response.embeddings or []]
        if len(vectors) != len(batch) or any(len(vector) != self.dimensions for vector in vectors):
            raise ValueError(f"Vertex returned {len(vectors)} embeddings for {len(batch)} texts in {label}")
        return vectors

    def embed(self, texts: list[str], label: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            vectors.extend(self._embed_batch(texts[start : start + EMBED_BATCH_SIZE], label))
        return vectors
