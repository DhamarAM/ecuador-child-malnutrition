"""Claude models through the Anthropic API."""

from typing import Final

import anthropic
from anthropic.types.beta import BetaMessage, BetaMessageParam, BetaOutputConfigParam, BetaTextBlockParam
from loguru import logger
from pydantic import ValidationError

from src.implementations.llm_openai import strict_json_schema
from src.interfaces import LLMClient, StructuredOutput
from src.utils.logger_config import traced
from src.utils.resilience import call_external

REQUEST_TIMEOUT_S = 180.0
MAX_TOKENS = 16000
# Medium effort: extraction and grounded writing do not need deep reasoning. It is
# also the model's default, but it is set so the choice stays explicit.
EFFORT: Final = "medium"
# If the model declines a request, the API re-runs it on a fallback model chosen
# by the refusal category, inside the same call.
FALLBACK_BETA: Final = "server-side-fallback-2026-07-01"


def is_transient_claude_error(exc: BaseException) -> bool:
    return isinstance(
        exc,
        anthropic.APITimeoutError
        | anthropic.APIConnectionError
        | anthropic.RateLimitError
        | anthropic.InternalServerError,
    )


def build_claude_client(api_key: str) -> anthropic.Anthropic:
    # The SDK's own retries are off: retries go through call_external and its breaker
    return anthropic.Anthropic(api_key=api_key, timeout=REQUEST_TIMEOUT_S, max_retries=0)


class ClaudeClient(LLMClient):
    provider = "claude"

    def __init__(self, api_key: str, model: str, client: anthropic.Anthropic | None = None):
        self.model = model
        self.client = client or build_claude_client(api_key)

    def _create(self, system: str, prompt: str, label: str, schema: dict[str, object] | None) -> str:
        output_config: BetaOutputConfigParam = {"effort": EFFORT}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        # The system prompt is identical across calls of one kind, so it is marked for caching
        system_blocks: list[BetaTextBlockParam] = [
            {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
        ]
        messages: list[BetaMessageParam] = [{"role": "user", "content": prompt}]

        def request() -> BetaMessage:
            return self.client.beta.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=system_blocks,
                messages=messages,
                output_config=output_config,
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )

        with traced("llm.generate", provider=self.provider, model=self.model, label=label):
            response = call_external("llm:claude", request, is_transient_claude_error)
        logger.info(
            "[USAGE] {}: input_tokens={} output_tokens={} request_id={}",
            label,
            response.usage.input_tokens,
            response.usage.output_tokens,
            getattr(response, "_request_id", None),
        )
        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None) if response.stop_details else None
            raise ValueError(f"Claude declined the request for {label} (category: {category})")
        if response.stop_reason == "max_tokens":
            raise ValueError(f"Claude output for {label} was cut at {MAX_TOKENS} tokens")
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if not text:
            raise ValueError(f"Claude returned an empty response for {label}")
        return text

    def generate_text(self, system: str, prompt: str, label: str) -> str:
        return self._create(system, prompt, label, schema=None)

    def generate_structured(
        self, system: str, prompt: str, schema: type[StructuredOutput], label: str
    ) -> StructuredOutput:
        text = self._create(system, prompt, label, schema=strict_json_schema(schema))
        try:
            return schema.model_validate_json(text)
        except ValidationError as exc:
            raise ValueError(f"Claude output for {label} does not match {schema.__name__}") from exc
