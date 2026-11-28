"""PDF text extraction and sentence-aware chunking of policy documents."""

import io
import re

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from src.schemas import DocumentChunk

CHUNK_TARGET_WORDS = 400


def extract_pages(pdf_bytes: bytes) -> list[str]:
    """Text of every page of a PDF, in order.

    Raises:
        ValueError: If the bytes are not a readable PDF.
    """
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        return [(page.extract_text() or "") for page in reader.pages]
    except PdfReadError as exc:
        raise ValueError("The file is not a readable PDF") from exc


def chunk_pages(document: str, pages: list[str], target_words: int = CHUNK_TARGET_WORDS) -> list[DocumentChunk]:
    """Split a document into ~target_words chunks without splitting sentences.

    Sentences accumulate until the next one would pass the word target; a chunk
    remembers the page where it starts, so an answer can cite the page.

    Args:
        document: Document name stored with every chunk (its storage key).
        pages: Text of each page, from ``extract_pages``.
        target_words: Approximate maximum number of words per chunk.

    Returns:
        Chunks in reading order, numbered from 0.
    """
    chunks: list[DocumentChunk] = []
    current: list[str] = []
    current_words = 0
    current_page = 1

    def flush() -> None:
        nonlocal current, current_words
        if current:
            chunks.append(
                DocumentChunk(
                    document=document, chunk_index=len(chunks), page_start=current_page, text=" ".join(current)
                )
            )
        current, current_words = [], 0

    for page_number, page_text in enumerate(pages, start=1):
        # PDF extraction breaks lines mid-sentence; joining them first keeps sentences whole
        normalized = re.sub(r"\s+", " ", page_text).strip()
        for sentence in re.split(r"(?<=[.!?;:])\s+", normalized):
            if not sentence:
                continue
            sentence_words = len(sentence.split())
            if current and current_words + sentence_words > target_words:
                flush()
            if not current:
                current_page = page_number
            current.append(sentence)
            current_words += sentence_words
    flush()
    return chunks
