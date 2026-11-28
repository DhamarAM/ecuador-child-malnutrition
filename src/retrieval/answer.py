"""Retrieval-augmented answers with ``[S#]`` citations.

The question is embedded, the closest chunks of the policy documents are pulled
from the vector store, and the LLM answers using only those chunks, citing each
one inline. Sources go back with the answer so the caller can show which page of
which document supports each claim.
"""

import re

from loguru import logger

from src.interfaces import EmbeddingClient, LLMClient, VectorStore
from src.prompts import load_prompt
from src.schemas import AnswerResult, RetrievedChunk
from src.utils.logger_config import traced

NO_CONTEXT_ANSWER = "No encontré información en los documentos para responder esa pregunta."
CITATION_PATTERN = re.compile(r"\[S(\d+)\]")


def retrieve(embeddings: EmbeddingClient, vector_store: VectorStore, query: str, top_k: int) -> list[RetrievedChunk]:
    """The ``top_k`` chunks closest to ``query``.

    Raises:
        ValueError: If the query is empty.
    """
    if not query.strip():
        raise ValueError("Cannot search with an empty query")
    with traced("retrieval.search", top_k=top_k):
        vector = embeddings.embed([query], label="embed:query")[0]
        return vector_store.search(vector, top_k)


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Numbered ``[S#] (document, page)`` blocks for the prompt."""
    return "\n\n".join(
        f"[S{index}] ({chunk.document}, p. {chunk.page_start})\n{chunk.text}"
        for index, chunk in enumerate(chunks, start=1)
    )


def cited_indexes(text: str) -> set[int]:
    """Every ``[S#]`` number the text cites."""
    return {int(match) for match in CITATION_PATTERN.findall(text)}


def answer_question(
    llm: LLMClient, embeddings: EmbeddingClient, vector_store: VectorStore, question: str, top_k: int
) -> AnswerResult:
    """Answer ``question`` from the policy documents.

    Returns:
        The answer and its sources. With no relevant chunk the fixed
        ``NO_CONTEXT_ANSWER`` is returned and the LLM is not called.

    Raises:
        ValueError: If the answer cites an excerpt that was not provided.
    """
    chunks = retrieve(embeddings, vector_store, question, top_k)
    if not chunks:
        return AnswerResult(answer=NO_CONTEXT_ANSWER, sources=[], provider=llm.provider)

    prompt = load_prompt("answer_user").format(context=format_context(chunks), question=question)
    answer = llm.generate_text(load_prompt("answer_system"), prompt, label="answer")

    invalid = {index for index in cited_indexes(answer) if not 1 <= index <= len(chunks)}
    if invalid:
        # A citation to a source that does not exist means the answer is not grounded
        raise ValueError(f"The answer cites sources that were not provided: {sorted(invalid)}")
    logger.info("Answered from {} chunk(s), {} cited", len(chunks), len(cited_indexes(answer)))
    return AnswerResult(answer=answer, sources=chunks, provider=llm.provider)
