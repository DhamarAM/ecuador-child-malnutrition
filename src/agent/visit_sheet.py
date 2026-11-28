"""Visit sheet: the scorecard result explained by an LLM, then checked.

The score and its points come from the scorecard, never from the model. The LLM
only writes the explanation and picks services from retrieved excerpts of the
national plan; ``verify_sheet`` then checks every factor, number and citation
against the data, so a sheet that invents a factor or a source is flagged before
anyone acts on it.
"""

from loguru import logger

from src.ingestion.ingestion import normalize_service
from src.interfaces import EmbeddingClient, LLMClient, VectorStore
from src.prompts import load_prompt
from src.retrieval.answer import format_context, retrieve
from src.schemas import (
    HouseholdAnswers,
    HouseholdScore,
    Intervention,
    RetrievedChunk,
    VerificationIssue,
    VisitSheet,
    VisitSheetResult,
)
from src.scoring.artifact import ScorecardArtifact

SOURCES_PER_SHEET = 6
POINTS_TOLERANCE = 0.05
# Retrieval query per tier: the plan describes each package by who it targets
TIER_QUERIES = {
    "high": (
        "paquete priorizado de atenciones para niñas y niños menores de 2 años "
        "en riesgo alto de desnutrición crónica"
    ),
    "medium": "suplementación con hierro, micronutrientes y vacunas complementarias para menores de 2 años",
    "low": "vacunas y educación nutricional para niñas y niños menores de 5 años",
}


def _format_factors(household: HouseholdScore) -> str:
    return "\n".join(
        f"- {factor.feature} = {factor.level}: {factor.points:.2f} points" for factor in household.top_factors
    )


def verify_sheet(
    sheet: VisitSheet,
    household: HouseholdScore,
    sources: list[RetrievedChunk],
    catalogue: list[Intervention] | None = None,
) -> list[VerificationIssue]:
    """Check the sheet against the score, the excerpts and the service catalogue.

    Args:
        sheet: What the LLM wrote.
        household: The scorecard result the sheet must explain.
        sources: The excerpts given to the LLM, cited as S1..Sn.
        catalogue: Known services; when given, each recommended service must be one.

    Returns:
        One issue per unsupported claim; empty when the sheet is faithful.
    """
    issues: list[VerificationIssue] = []
    known_points = {factor.feature: factor.points for factor in household.top_factors}
    for factor in sheet.risk_factors:
        if factor.feature not in known_points:
            issues.append(
                VerificationIssue(kind="invented_factor", detail=f"{factor.feature} is not among the scored answers")
            )
        elif abs(factor.points - known_points[factor.feature]) > POINTS_TOLERANCE:
            issues.append(
                VerificationIssue(
                    kind="wrong_points",
                    detail=(
                        f"{factor.feature}: sheet says {factor.points}, "
                        f"scorecard says {known_points[factor.feature]}"
                    ),
                )
            )

    valid_tags = {f"S{index}" for index in range(1, len(sources) + 1)}
    known_services = {normalize_service(item.service) for item in catalogue or []}
    for service in sheet.services:
        tag = service.source.strip().strip("[]").upper()
        if tag not in valid_tags:
            issues.append(
                VerificationIssue(
                    kind="invalid_source", detail=f"{service.service!r} cites {service.source}, not provided"
                )
            )
            continue
        cited_text = normalize_service(sources[int(tag[1:]) - 1].text)
        name = normalize_service(service.service)
        # The service must appear in the excerpt it cites (or, failing that, in the catalogue)
        if name not in cited_text and name not in known_services:
            issues.append(
                VerificationIssue(kind="unsupported_service", detail=f"{service.service!r} does not appear in {tag}")
            )
    return issues


def build_visit_sheet(
    answers: HouseholdAnswers,
    scorecard: ScorecardArtifact,
    llm: LLMClient,
    embeddings: EmbeddingClient,
    vector_store: VectorStore,
    catalogue: list[Intervention] | None = None,
) -> VisitSheetResult:
    """Score a household, have the LLM write the sheet, and verify it.

    The answers given to the LLM are only the scored levels and their points;
    no identifier of the family exists in the request or in the prompt.
    """
    household = scorecard.score(answers)
    sources = retrieve(embeddings, vector_store, TIER_QUERIES[household.tier.value], SOURCES_PER_SHEET)
    prompt = load_prompt("visit_sheet_user").format(
        score=household.score,
        tier=household.tier.value,
        factors=_format_factors(household),
        context=format_context(sources),
    )
    sheet = llm.generate_structured(load_prompt("visit_sheet_system"), prompt, VisitSheet, label="visit_sheet")
    issues = verify_sheet(sheet, household, sources, catalogue)
    if issues:
        logger.warning(
            "Visit sheet has {} unsupported claim(s): {}", len(issues), sorted({issue.kind for issue in issues})
        )
    return VisitSheetResult(household=household, sheet=sheet, sources=sources, issues=issues, provider=llm.provider)
