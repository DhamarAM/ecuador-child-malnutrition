from fastapi import APIRouter, Depends, Request

from src.agent.visit_sheet import build_visit_sheet
from src.api.helpers.auth import Identity, Role, require_role
from src.api.helpers.security import RateLimiter
from src.conf import Configuration
from src.ingestion.ingestion import CATALOGUE_KEY
from src.interfaces import EmbeddingClient, LLMClient, StorageHandler, VectorStore
from src.retrieval.answer import answer_question
from src.schemas import AnswerResult, AskRequest, HouseholdAnswers, InterventionCatalogue, VisitSheetResult
from src.scoring.study import load_scorecard
from src.utils.dependencies import resolve

assistant_router = APIRouter()

# Each LLM call costs money and quota, so these routes get a tighter limit than the rest
LLM_ROUTE_LIMIT_PER_MINUTE = 10


def rate_limiter() -> RateLimiter:
    return resolve(RateLimiter)


def _limit_llm_route(identity: Identity, limiter: RateLimiter) -> None:
    limiter.check(f"llm:{identity.subject}", LLM_ROUTE_LIMIT_PER_MINUTE)


@assistant_router.post(
    "/ask", response_model=AnswerResult, summary="Answer a question from the national plan", tags=["Assistant"]
)
def ask(
    payload: AskRequest,
    identity: Identity = Depends(require_role(Role.SOCIAL_WORKER)),
    limiter: RateLimiter = Depends(rate_limiter),
) -> AnswerResult:
    """
    Answers a social worker's question using only excerpts of the policy documents.

    - Auth: IAP-signed JWT, role ``social_worker`` or ``analyst``.
    - Request: ``question`` (3-500 chars), ``top_k`` (1-12 excerpts).
    - Response: ``answer`` with inline ``[S#]`` citations, ``sources`` (document,
      page, text) and the ``provider`` that wrote it.
    - Errors: 401/403 auth, 422 invalid input or ungrounded answer, 429 rate limit,
      503 LLM provider unavailable (circuit open).
    """
    _limit_llm_route(identity, limiter)
    return answer_question(
        resolve(LLMClient),
        resolve(EmbeddingClient),
        resolve(VectorStore),
        payload.question,
        payload.top_k,
    )


@assistant_router.post(
    "/visit-sheet",
    response_model=VisitSheetResult,
    summary="Score a household and write its visit sheet",
    tags=["Assistant"],
)
def visit_sheet(
    payload: HouseholdAnswers,
    identity: Identity = Depends(require_role(Role.SOCIAL_WORKER)),
    limiter: RateLimiter = Depends(rate_limiter),
) -> VisitSheetResult:
    """
    Scores a household with the published scorecard and writes a verified visit sheet.

    - Auth: IAP-signed JWT, role ``social_worker`` or ``analyst``.
    - Request: the household answers (no names or ID numbers are accepted).
    - Response: score, tier and top factors; the sheet; its sources; and ``issues``
      listing any claim the verifier could not match to the data (empty when faithful).
    - Errors: 401/403, 404 scorecard not generated yet, 422, 429, 503.
    """
    _limit_llm_route(identity, limiter)
    configuration = resolve(Configuration)
    storage = resolve(StorageHandler)
    scorecard = load_scorecard(storage, configuration.ARTIFACTS_PREFIX)
    catalogue = _load_catalogue(storage, configuration.ARTIFACTS_PREFIX)
    return build_visit_sheet(
        payload,
        scorecard,
        resolve(LLMClient),
        resolve(EmbeddingClient),
        resolve(VectorStore),
        catalogue.interventions,
    )


@assistant_router.get(
    "/interventions",
    response_model=InterventionCatalogue,
    summary="Services extracted from the national plan",
    tags=["Catalogue"],
)
def interventions(
    request: Request,
    identity: Identity = Depends(require_role(Role.SOCIAL_WORKER)),
    limiter: RateLimiter = Depends(rate_limiter),
) -> InterventionCatalogue:
    """
    Returns the intervention catalogue produced by the documents job.

    - Auth: IAP-signed JWT, role ``social_worker`` or ``analyst``.
    - Errors: 401/403, 404 catalogue not generated yet, 429.
    """
    limiter.check(f"read:{identity.subject}")
    configuration = resolve(Configuration)
    return _load_catalogue(resolve(StorageHandler), configuration.ARTIFACTS_PREFIX)


def _load_catalogue(storage: StorageHandler, artifacts_prefix: str) -> InterventionCatalogue:
    return InterventionCatalogue.model_validate_json(storage.read_bytes(f"{artifacts_prefix}{CATALOGUE_KEY}"))
