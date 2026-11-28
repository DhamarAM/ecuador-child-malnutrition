"""OpenAI chat and embedding models."""

import json

import openai
from loguru import logger
from openai import OpenAI
from openai.types import CreateEmbeddingResponse
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam
from openai.types.shared_params import ResponseFormatJSONSchema
from pydantic import ValidationError

from src.interfaces import EmbeddingClient, LLMClient, StructuredOutput
from src.utils.logger_config import traced
from src.utils.resilience import call_external

REQUEST_TIMEOUT_S = 180.0
EMBED_BATCH_SIZE = 64


def is_transient_openai_error(exc: BaseException) -> bool:
    return isinstance(
        exc, openai.APITimeoutError | openai.APIConnectionError | openai.RateLimitError | openai.InternalServerError
    )


def build_openai_client(api_key: str) -> OpenAI:
    # The SDK's own retries are off: retries go through call_external and its breaker
    return OpenAI(api_key=api_key, timeout=REQUEST_TIMEOUT_S, max_retries=0)


def strict_json_schema(schema: type[StructuredOutput]) -> dict[str, object]:
    """The Pydantic JSON schema with every object closed, as strict structured output requires.

    Strict mode (OpenAI and Claude alike) needs ``additionalProperties: false`` and
    every property listed as required on every object, nested ones included.
    """
    document = schema.model_json_schema()

    def close(node: object) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}))
            for value in node.values():
                close(value)
        elif isinstance(node, list):
            for item in node:
                close(item)

    close(document)
    return document


class OpenAIChatClient(LLMClient):
    provider = "openai"

    def __init__(self, api_key: str, model: str, client: OpenAI | None = None):
        self.model = model
        self.client = client or build_openai_client(api_key)

    def _complete(self, system: str, prompt: str, label: str, response_format: ResponseFormatJSONSchema | None) -> str:
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]

        def request() -> ChatCompletion:
            if response_format is None:
                return self.client.chat.completions.create(model=self.model, messages=messages)
            return self.client.chat.completions.create(
                model=self.model, messages=messages, response_format=response_format
            )

        with traced("llm.generate", provider=self.provider, model=self.model, label=label):
            response = call_external("llm:openai", request, is_transient_openai_error)
        if response.usage is not None:
            logger.info(
                "[USAGE] {}: input_tokens={} output_tokens={}",
                label,
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
            )
        message = response.choices[0].message
        if getattr(message, "refusal", None):
            raise ValueError(f"OpenAI declined the request for {label}")
        text = (message.content or "").strip()
        if not text:
            raise ValueError(f"OpenAI returned an empty response for {label}")
        return text

    def generate_text(self, system: str, prompt: str, label: str) -> str:
        return self._complete(system, prompt, label, response_format=None)

    def generate_structured(
        self, system: str, prompt: str, schema: type[StructuredOutput], label: str
    ) -> StructuredOutput:
        response_format: ResponseFormatJSONSchema = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": strict_json_schema(schema), "strict": True},
        }
        text = self._complete(system, prompt, label, response_format)
        try:
            return schema.model_validate(json.loads(text))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f"OpenAI output for {label} does not match {schema.__name__}") from exc


class OpenAIEmbeddingClient(EmbeddingClient):
    provider = "openai"

    def __init__(self, api_key: str, model: str, dimensions: int, client: OpenAI | None = None):
        self.model = model
        self.dimensions = dimensions
        self.client = client or build_openai_client(api_key)

    def _embed_batch(self, batch: list[str], label: str) -> list[list[float]]:
        def request() -> CreateEmbeddingResponse:
            return self.client.embeddings.create(model=self.model, input=batch, dimensions=self.dimensions)

        with traced("embeddings.embed", provider=self.provider, label=label, batch=len(batch)):
            response = call_external("embeddings:openai", request, is_transient_openai_error)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    def embed(self, texts: list[str], label: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            vectors.extend(self._embed_batch(texts[start : start + EMBED_BATCH_SIZE], label))
        return vectors
