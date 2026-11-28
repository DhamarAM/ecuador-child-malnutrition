"""Ingestion: policy PDFs -> chunks -> embeddings -> vector store, plus the
LLM extraction of the intervention catalogue.

Runs as the Cloud Run job (``python -m src.job documents``). Every document is
public (Ecuador's intersectoral plan and the ENDI methodology), so its text can
be sent to any of the configured LLM providers.
"""

import json
import unicodedata

from loguru import logger

from src.ingestion.chunking import chunk_pages, extract_pages
from src.interfaces import EmbeddingClient, LLMClient, StorageHandler, VectorStore
from src.prompts import load_prompt
from src.schemas import Intervention, InterventionCatalogue

# Pages per extraction call: small enough to keep the output well under the
# model's limit, large enough that a table split across pages stays together.
EXTRACTION_PAGES_PER_CALL = 8
CATALOGUE_KEY = "interventions.json"


class DocumentIngestor:
    """Chunks, embeds and stores every PDF under the documents prefix."""

    def __init__(
        self, storage: StorageHandler, embeddings: EmbeddingClient, vector_store: VectorStore, documents_prefix: str
    ):
        self.storage = storage
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.documents_prefix = documents_prefix

    def document_keys(self) -> list[str]:
        """Storage keys of every PDF to ingest."""
        return [key for key in self.storage.list_keys(self.documents_prefix) if key.lower().endswith(".pdf")]

    def ingest(self, key: str) -> int:
        """Ingest one PDF; returns the number of chunks stored.

        Re-running is safe: chunks are upserted by (document, chunk_index).
        """
        pages = extract_pages(self.storage.read_bytes(key))
        chunks = chunk_pages(key, pages)
        if not chunks:
            logger.warning("{} produced no text; is it a scanned PDF?", key)
            return 0
        logger.info("Split {} ({} pages) into {} chunk(s)", key, len(pages), len(chunks))
        vectors = self.embeddings.embed([chunk.text for chunk in chunks], label=f"embed:{key}")
        return self.vector_store.upsert(chunks, vectors)


def extract_interventions(llm: LLMClient, document: str, pages: list[str]) -> list[Intervention]:
    """Ask the LLM for every service the document prescribes, a window of pages at a time.

    Args:
        llm: The configured LLM client.
        document: Document name, given to the model for context.
        pages: Text of each page.

    Returns:
        The services found, de-duplicated by normalized name (first mention wins).
    """
    system = load_prompt("extraction_system")
    found: list[Intervention] = []
    for start in range(0, len(pages), EXTRACTION_PAGES_PER_CALL):
        window = pages[start : start + EXTRACTION_PAGES_PER_CALL]
        text = "\n\n".join(f"[page {start + offset + 1}]\n{page}" for offset, page in enumerate(window))
        if not text.strip():
            continue
        prompt = load_prompt("extraction_user").format(document=document, text=text)
        catalogue = llm.generate_structured(
            system, prompt, InterventionCatalogue, label=f"extract:{document}:p{start + 1}"
        )
        found.extend(catalogue.interventions)

    unique: dict[str, Intervention] = {}
    for intervention in found:
        unique.setdefault(normalize_service(intervention.service), intervention)
    logger.info("Extracted {} unique service(s) from {}", len(unique), document)
    return list(unique.values())


def normalize_service(name: str) -> str:
    """Accent-free, lowercase, single-spaced service name for comparisons."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return " ".join(ascii_name.lower().replace("(", " ").replace(")", " ").split())


def save_catalogue(storage: StorageHandler, artifacts_prefix: str, interventions: list[Intervention]) -> str:
    """Write the extracted catalogue as JSON; returns its storage key."""
    key = f"{artifacts_prefix}{CATALOGUE_KEY}"
    payload = InterventionCatalogue(interventions=interventions).model_dump(mode="json")
    storage.write_bytes(
        key, json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"), content_type="application/json"
    )
    return key
