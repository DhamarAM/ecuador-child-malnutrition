"""Shared fixtures: synthetic survey data and in-process fakes of every cloud service.

No test reaches GCP, AWS, OpenAI, Anthropic or a database: storage is a temporary
folder, vectors live in memory and the LLM and embedding clients are fakes that
record what they were asked.
"""

import hashlib
import json
from pathlib import Path

import inject
import numpy as np
import pytest
from pydantic import BaseModel

from src.api.helpers.security import RateLimiter
from src.conf import Configuration
from src.implementations.local_storage import LocalStorageHandler
from src.implementations.vector_stores import InMemoryVectorStore
from src.interfaces import EmbeddingClient, LLMClient, StorageHandler, StructuredOutput, VectorStore
from src.schemas import DocumentChunk
from src.tests.scoring_fixtures import lms_table_path, raw_survey, survey  # noqa: F401  (pytest fixtures)
from src.utils import resilience


class FakeEmbeddings(EmbeddingClient):
    """Deterministic bag-of-words vectors: texts sharing words are close."""

    provider = "fake"
    dimensions = 64

    def embed(self, texts: list[str], label: str) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = np.zeros(self.dimensions)
            for word in text.lower().split():
                vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions] += 1.0
            vectors.append(vector.tolist())
        return vectors


class FakeLLM(LLMClient):
    """Returns queued responses and records every call."""

    provider = "fake"

    def __init__(self) -> None:
        self.text_responses: list[str] = []
        self.structured_responses: list[BaseModel] = []
        self.calls: list[dict[str, str]] = []

    def generate_text(self, system: str, prompt: str, label: str) -> str:
        self.calls.append({"system": system, "prompt": prompt, "label": label})
        return self.text_responses.pop(0)

    def generate_structured(
        self, system: str, prompt: str, schema: type[StructuredOutput], label: str
    ) -> StructuredOutput:
        self.calls.append({"system": system, "prompt": prompt, "label": label})
        response = self.structured_responses.pop(0)
        return schema.model_validate(response.model_dump())


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """No real waiting between retries, and a fresh circuit breaker per test."""
    monkeypatch.setattr(resilience, "RETRY_INITIAL_WAIT_S", 0)
    monkeypatch.setattr(resilience, "RETRY_MAX_WAIT_S", 0)
    resilience._breakers.clear()


@pytest.fixture
def storage(tmp_path: Path) -> LocalStorageHandler:
    return LocalStorageHandler(tmp_path / "storage")


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def fake_embeddings() -> FakeEmbeddings:
    return FakeEmbeddings()


@pytest.fixture
def policy_store(fake_embeddings: FakeEmbeddings) -> InMemoryVectorStore:
    """A vector store with three excerpts of a fictional plan."""
    chunks = [
        DocumentChunk(
            document="documents/plan.pdf",
            chunk_index=0,
            page_start=12,
            text="Paquete priorizado para menores de 2 años en riesgo alto: Vacuna Pentavalente (3 dosis) "
            "y control de crecimiento mensual.",
        ),
        DocumentChunk(
            document="documents/plan.pdf",
            chunk_index=1,
            page_start=13,
            text="Suplementación con hierro y micronutrientes en menores de 23 meses 29 días de edad.",
        ),
        DocumentChunk(
            document="documents/plan.pdf",
            chunk_index=2,
            page_start=14,
            text="Educación nutricional y preparación de alimentos para todas las familias.",
        ),
    ]
    store = InMemoryVectorStore()
    store.upsert(chunks, fake_embeddings.embed([chunk.text for chunk in chunks], label="test"))
    return store


def make_configuration(**overrides: object) -> Configuration:
    values: dict[str, object] = {
        "ENVIRONMENT": "local",
        "STORAGE_BACKEND": "local",
        "LLM_PROVIDER": "claude",
        "ANTHROPIC_API_KEY": "test-key",
        "EMBEDDING_PROVIDER": "openai",
        "OPENAI_API_KEY": "test-key",
        "VECTOR_BACKEND": "memory",
    }
    values.update(overrides)
    return Configuration(**values)


@pytest.fixture
def configure_injector(
    storage: LocalStorageHandler, fake_llm: FakeLLM, fake_embeddings: FakeEmbeddings, policy_store: InMemoryVectorStore
):
    """Bind the fakes for the API and the job; returns a function to bind a configuration."""

    def configure(**overrides: object) -> Configuration:
        configuration = make_configuration(**overrides)

        def bindings(binder: inject.Binder) -> None:
            binder.bind(Configuration, configuration)
            binder.bind(StorageHandler, storage)
            binder.bind(LLMClient, fake_llm)
            binder.bind(EmbeddingClient, fake_embeddings)
            binder.bind(VectorStore, policy_store)
            binder.bind(RateLimiter, RateLimiter(configuration.RATE_LIMIT_PER_MINUTE))

        inject.clear_and_configure(bindings)
        return configuration

    configure()
    yield configure
    inject.clear()


def write_json(storage: StorageHandler, key: str, payload: object) -> None:
    storage.write_bytes(key, json.dumps(payload).encode("utf-8"))
