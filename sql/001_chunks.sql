-- Purpose: policy-document chunks and their embeddings for semantic retrieval
-- Source: src/ingestion/ingestion.py (DocumentIngestor)
-- Grain: one row per (document, chunk_index)
-- Notes: 768 dimensions match EMBEDDING_DIMENSIONS for both Vertex and OpenAI
--        embeddings; HNSW with cosine distance serves the `<=>` search in
--        src/implementations/vector_stores.py.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
  id          BIGSERIAL PRIMARY KEY,
  document    TEXT NOT NULL,
  chunk_index INTEGER NOT NULL,
  page_start  INTEGER NOT NULL,
  text        TEXT NOT NULL,
  embedding   vector(768) NOT NULL,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (document, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
  ON chunks USING hnsw (embedding vector_cosine_ops);
