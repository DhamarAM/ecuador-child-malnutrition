import abc
from typing import TypeVar

from pydantic import BaseModel

from src.schemas import DocumentChunk, RetrievedChunk

StructuredOutput = TypeVar("StructuredOutput", bound=BaseModel)


class StorageHandler(abc.ABC):
    """Object storage for policy documents, survey files and pipeline artifacts.

    Keys are logical paths (``documents/plan.pdf``); each implementation maps them
    to its bucket. GCS, S3 and a local folder share this interface, so the whole
    pipeline runs on either cloud, or offline, by changing ``STORAGE_BACKEND``.
    """

    @abc.abstractmethod
    def read_bytes(self, key: str) -> bytes:
        """Return the content of ``key``.

        Raises:
            FileNotFoundError: If the object does not exist.
        """

    @abc.abstractmethod
    def write_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        """Create or overwrite ``key`` with ``data``."""

    @abc.abstractmethod
    def list_keys(self, prefix: str) -> list[str]:
        """Every key that starts with ``prefix``, sorted."""


class LLMClient(abc.ABC):
    """A text-generation model behind one of the supported providers."""

    provider: str

    @abc.abstractmethod
    def generate_text(self, system: str, prompt: str, label: str) -> str:
        """Free-text answer to ``prompt`` under the ``system`` instructions.

        Args:
            system: Instructions that stay fixed across calls (cacheable).
            prompt: The per-call content.
            label: Short name of the call site, used in usage and span logs.
        """

    @abc.abstractmethod
    def generate_structured(
        self, system: str, prompt: str, schema: type[StructuredOutput], label: str
    ) -> StructuredOutput:
        """Answer constrained to ``schema`` and validated with Pydantic.

        Raises:
            ValueError: If the model output does not validate against ``schema``.
        """


class EmbeddingClient(abc.ABC):
    """A text-embedding model."""

    provider: str
    dimensions: int

    @abc.abstractmethod
    def embed(self, texts: list[str], label: str) -> list[list[float]]:
        """One ``dimensions``-long vector per text, in input order."""


class VectorStore(abc.ABC):
    """Stores chunk embeddings and returns the nearest chunks to a query."""

    @abc.abstractmethod
    def upsert(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        """Insert or replace chunks; returns how many were written."""

    @abc.abstractmethod
    def search(self, embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        """The ``top_k`` chunks closest to ``embedding`` by cosine distance."""
