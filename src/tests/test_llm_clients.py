"""Request shapes and error handling of the three LLM providers (SDKs mocked)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.implementations.llm_claude import FALLBACK_BETA, ClaudeClient
from src.implementations.llm_openai import OpenAIChatClient, OpenAIEmbeddingClient, strict_json_schema
from src.implementations.llm_vertex import VertexEmbeddingClient, VertexGeminiClient
from src.schemas import InterventionCatalogue

CATALOGUE_JSON = (
    '{"interventions": [{"service": "Vacuna BCG (1 dosis)", "target_group": "Menores de 2 años", '
    '"tier": "high", "page": 12}]}'
)


def _claude_response(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


# --- Claude ---------------------------------------------------------------------


def test_claude_structured_request_uses_schema_fallbacks_and_caching() -> None:
    # Arrange
    sdk = MagicMock()
    sdk.beta.messages.create.return_value = _claude_response(CATALOGUE_JSON)
    client = ClaudeClient("key", "claude-opus-5-5", client=sdk)

    # Act
    catalogue = client.generate_structured("system", "prompt", InterventionCatalogue, label="extract")

    # Assert
    kwargs = sdk.beta.messages.create.call_args.kwargs
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["fallbacks"] == "default"
    assert kwargs["betas"] == [FALLBACK_BETA]
    assert kwargs["output_config"]["format"]["type"] == "json_schema"
    assert kwargs["output_config"]["format"]["schema"]["additionalProperties"] is False
    assert kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in kwargs
    assert catalogue.interventions[0].service == "Vacuna BCG (1 dosis)"


def test_claude_refusal_is_an_error_not_an_answer() -> None:
    sdk = MagicMock()
    sdk.beta.messages.create.return_value = _claude_response("", stop_reason="refusal")
    with pytest.raises(ValueError, match="declined"):
        ClaudeClient("key", "claude-opus-5-5", client=sdk).generate_text("s", "p", label="answer")


def test_claude_output_that_breaks_the_schema_is_rejected() -> None:
    sdk = MagicMock()
    sdk.beta.messages.create.return_value = _claude_response('{"unexpected": true}')
    with pytest.raises(ValueError, match="does not match"):
        ClaudeClient("key", "m", client=sdk).generate_structured("s", "p", InterventionCatalogue, label="x")


# --- OpenAI ---------------------------------------------------------------------


def test_openai_structured_request_is_strict() -> None:
    # Arrange
    sdk = MagicMock()
    message = SimpleNamespace(content=CATALOGUE_JSON, refusal=None)
    sdk.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=message)], usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1)
    )

    # Act
    OpenAIChatClient("key", "gpt-4.1", client=sdk).generate_structured("s", "p", InterventionCatalogue, "x")

    # Assert
    response_format = sdk.chat.completions.create.call_args.kwargs["response_format"]
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["name"] == "InterventionCatalogue"


def test_strict_schema_closes_every_object_and_requires_every_field() -> None:
    schema = strict_json_schema(InterventionCatalogue)
    intervention = schema["$defs"]["Intervention"]
    assert intervention["additionalProperties"] is False
    assert set(intervention["required"]) == {"service", "target_group", "tier", "page"}


def test_openai_embeddings_keep_input_order() -> None:
    # Arrange: the API may return items out of order; ``index`` restores it
    sdk = MagicMock()
    sdk.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(index=1, embedding=[0.0, 1.0]), SimpleNamespace(index=0, embedding=[1.0, 0.0])]
    )

    # Act
    vectors = OpenAIEmbeddingClient("key", "text-embedding-3-small", 2, client=sdk).embed(["a", "b"], "test")

    # Assert
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert sdk.embeddings.create.call_args.kwargs["dimensions"] == 2


# --- Vertex AI ------------------------------------------------------------------


def test_gemini_structured_request_sets_json_schema() -> None:
    sdk = MagicMock()
    sdk.models.generate_content.return_value = SimpleNamespace(text=CATALOGUE_JSON, usage_metadata=None)

    VertexGeminiClient("project", "global", "gemini-2.5-pro", client=sdk).generate_structured(
        "system", "prompt", InterventionCatalogue, label="extract"
    )

    config = sdk.models.generate_content.call_args.kwargs["config"]
    assert config.response_mime_type == "application/json"
    assert config.system_instruction == "system"


def test_gemini_empty_response_raises() -> None:
    sdk = MagicMock()
    sdk.models.generate_content.return_value = SimpleNamespace(text="", usage_metadata=None)
    with pytest.raises(ValueError, match="empty"):
        VertexGeminiClient("p", "global", "m", client=sdk).generate_text("s", "p", label="answer")


def test_vertex_embeddings_are_batched() -> None:
    # Arrange
    sdk = MagicMock()
    sdk.models.embed_content.side_effect = lambda model, contents, config: SimpleNamespace(
        embeddings=[SimpleNamespace(values=[float(len(text))]) for text in contents]
    )
    texts = [f"text {index}" for index in range(20)]

    # Act
    vectors = VertexEmbeddingClient("p", "us-central1", "text-multilingual-embedding-002", 1, client=sdk).embed(
        texts, "test"
    )

    # Assert
    assert len(vectors) == 20
    assert sdk.models.embed_content.call_count == 2
