"""Vector stores: Cloud SQL + pgvector in the cloud, in memory locally and in tests."""

import threading
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np
import numpy.typing as npt
from google.cloud.sql.connector import Connector
from loguru import logger
from pgvector import Vector

from src.interfaces import VectorStore
from src.schemas import DocumentChunk, RetrievedChunk
from src.utils.resilience import call_external

# Every statement is parameterized: chunk text comes from documents and the
# query vector from user input, neither is ever formatted into SQL.
_UPSERT_SQL = """
INSERT INTO chunks (document, chunk_index, page_start, text, embedding)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (document, chunk_index)
DO UPDATE SET page_start = EXCLUDED.page_start, text = EXCLUDED.text, embedding = EXCLUDED.embedding
"""

_SEARCH_COLUMNS = ("document", "chunk_index", "page_start", "text", "distance")
_SEARCH_SQL = """
SELECT document, chunk_index, page_start, text, embedding <=> %s AS distance
FROM chunks
ORDER BY embedding <=> %s
LIMIT %s
"""


class DbCursor(Protocol):
    def execute(self, operation: str, args: Sequence[object] = ...) -> object: ...

    def fetchone(self) -> Sequence[object] | None: ...

    def fetchall(self) -> Sequence[Sequence[object]]: ...

    def close(self) -> None: ...


class DbConnection(Protocol):
    """The DBAPI surface of a pg8000 connection from the Cloud SQL connector."""

    def cursor(self) -> DbCursor: ...

    def commit(self) -> None: ...

    def close(self) -> None: ...

    def register_out_adapter(self, typ: type, out_func: Callable[[object], str]) -> None: ...

    def register_in_adapter(self, oid: object, in_func: Callable[[str], object]) -> None: ...


def _is_transient_db_error(exc: BaseException) -> bool:
    # Network-level failures reaching Cloud SQL; SQL errors are not retried
    return isinstance(exc, ConnectionError | TimeoutError)


def register_vector_dbapi(conn: DbConnection) -> None:
    """Register pgvector's adapters on a Cloud SQL Connector pg8000 connection.

    pgvector's ``register_vector`` needs pg8000's native connection; the
    connector returns a DBAPI one, so the adapters are registered by hand.
    """
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT to_regtype('vector')::oid")
        row = cursor.fetchone()
        if not row or row[0] is None:
            raise RuntimeError("vector type not found; apply sql/001_chunks.sql first")
        vector_oid = row[0]
    finally:
        cursor.close()
    conn.register_out_adapter(Vector, Vector._to_db)
    conn.register_in_adapter(vector_oid, Vector._from_db)


class PgVectorStore(VectorStore):
    """Chunks in Cloud SQL for PostgreSQL with the pgvector extension.

    The IAM-authenticated Cloud SQL Python Connector opens a connection per call,
    so no connection outlives a request; ``close`` releases the connector on
    shutdown.
    """

    def __init__(self, instance: str, db_name: str, user: str, password: str):
        self.instance = instance
        self.db_name = db_name
        self.user = user
        self.password = password
        self.connector = Connector()

    def _connect(self) -> DbConnection:
        conn: DbConnection = self.connector.connect(
            self.instance, "pg8000", user=self.user, password=self.password, db=self.db_name, timeout=30
        )
        register_vector_dbapi(conn)
        return conn

    def upsert(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk needs exactly one embedding")
        conn = call_external("db:cloudsql", self._connect, _is_transient_db_error)
        try:
            cursor = conn.cursor()
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                cursor.execute(
                    _UPSERT_SQL, (chunk.document, chunk.chunk_index, chunk.page_start, chunk.text, Vector(embedding))
                )
            conn.commit()
        finally:
            conn.close()
        return len(chunks)

    def search(self, embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        conn = call_external("db:cloudsql", self._connect, _is_transient_db_error)
        try:
            cursor = conn.cursor()
            query_vector = Vector(embedding)
            cursor.execute(_SEARCH_SQL, (query_vector, query_vector, top_k))
            rows = cursor.fetchall()
        finally:
            conn.close()
        return [RetrievedChunk.model_validate(dict(zip(_SEARCH_COLUMNS, row, strict=True))) for row in rows]

    def close(self) -> None:
        self.connector.close()


class InMemoryVectorStore(VectorStore):
    """Exact cosine search over vectors held in memory (development and tests)."""

    def __init__(self) -> None:
        self._chunks: dict[tuple[str, int], tuple[DocumentChunk, npt.NDArray[np.float64]]] = {}
        self._lock = threading.Lock()

    def upsert(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk needs exactly one embedding")
        with self._lock:
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                vector = np.asarray(embedding, dtype=float)
                norm = np.linalg.norm(vector)
                self._chunks[(chunk.document, chunk.chunk_index)] = (chunk, vector / norm if norm else vector)
        logger.info("Stored {} chunk(s) in memory", len(chunks))
        return len(chunks)

    def search(self, embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        query = np.asarray(embedding, dtype=float)
        norm = np.linalg.norm(query)
        query = query / norm if norm else query
        with self._lock:
            scored = [(1.0 - float(np.dot(vector, query)), chunk) for chunk, vector in self._chunks.values()]
        scored.sort(key=lambda pair: pair[0])
        return [RetrievedChunk(**chunk.model_dump(), distance=distance) for distance, chunk in scored[:top_k]]
