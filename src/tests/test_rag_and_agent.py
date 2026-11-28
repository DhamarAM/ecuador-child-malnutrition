"""Chunking, grounded answers, visit sheets, their verifier and the LLM evaluations."""

import numpy as np
import pandas as pd
import pytest

from src.agent.visit_sheet import build_visit_sheet, verify_sheet
from src.evaluation.llm_evaluation import (
    counterfactual_households,
    parity_report,
    score_extraction,
    summary_length_gap,
)
from src.implementations.vector_stores import InMemoryVectorStore
from src.ingestion.chunking import chunk_pages, extract_pages
from src.ingestion.ingestion import extract_interventions, normalize_service
from src.retrieval.answer import NO_CONTEXT_ANSWER, answer_question
from src.schemas import (
    HouseholdAnswers,
    HouseholdScore,
    Intervention,
    InterventionCatalogue,
    RiskFactor,
    RiskTier,
    VisitSheet,
    VisitSheetFactor,
    VisitSheetService,
)
from src.scoring.artifact import ScorecardArtifact
from src.scoring.scorecard import PointsScorecard
from src.tests.conftest import FakeEmbeddings, FakeLLM

HOUSEHOLD = HouseholdAnswers(
    area="Rural",
    region="Sierra",
    province="Chimborazo",
    prioritized_parish="Priorizadas",
    ethnicity="Mestiza/o",
    sex="Hombre",
    civil_registry="Si",
    father_in_household="Si",
    mother_in_household="Si",
    income_quintile="Quintil 1",
    income_poverty="Pobreza por ingresos",
    unmet_basic_needs_poverty="Pobreza por NBI",
    receives_human_development_bonus="Si",
    receives_1000_days_bonus="No",
    age_months=14,
    altitude_m=2750,
    mother_education=2,
    household_size=6,
    children_under_five=2,
    log_income_per_capita=3.9,
)


# --- Chunking -------------------------------------------------------------------


def test_chunks_keep_sentences_whole_and_remember_their_page() -> None:
    # Arrange
    pages = ["Primera oración corta. " * 3, "Segunda página con otra oración. " * 3]

    # Act
    chunks = chunk_pages("documents/plan.pdf", pages, target_words=10)

    # Assert
    assert all(chunk.text.endswith(".") for chunk in chunks)
    assert chunks[0].page_start == 1
    assert chunks[-1].page_start == 2
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_empty_document_has_no_chunks() -> None:
    assert chunk_pages("doc", ["", "   "]) == []


def test_non_pdf_bytes_are_rejected() -> None:
    with pytest.raises(ValueError, match="PDF"):
        extract_pages(b"not a pdf")


# --- Grounded answers -----------------------------------------------------------


def test_answer_cites_only_provided_sources(
    fake_llm: FakeLLM, fake_embeddings: FakeEmbeddings, policy_store: InMemoryVectorStore
) -> None:
    # Arrange
    fake_llm.text_responses.append("Le corresponde la vacuna pentavalente [S1].")

    # Act
    result = answer_question(fake_llm, fake_embeddings, policy_store, "¿Qué vacuna corresponde?", top_k=2)

    # Assert
    assert result.answer.endswith("[S1].")
    assert len(result.sources) == 2
    assert "[S1] (documents/plan.pdf, p." in fake_llm.calls[0]["prompt"]


def test_answer_citing_a_missing_source_is_rejected(
    fake_llm: FakeLLM, fake_embeddings: FakeEmbeddings, policy_store: InMemoryVectorStore
) -> None:
    fake_llm.text_responses.append("Según [S9] corresponde otra cosa.")
    with pytest.raises(ValueError, match="not provided"):
        answer_question(fake_llm, fake_embeddings, policy_store, "pregunta", top_k=2)


def test_no_sources_means_no_llm_call(fake_llm: FakeLLM, fake_embeddings: FakeEmbeddings) -> None:
    result = answer_question(fake_llm, fake_embeddings, InMemoryVectorStore(), "pregunta", top_k=3)
    assert result.answer == NO_CONTEXT_ANSWER
    assert fake_llm.calls == []


def test_empty_question_is_rejected(
    fake_llm: FakeLLM, fake_embeddings: FakeEmbeddings, policy_store: InMemoryVectorStore
) -> None:
    with pytest.raises(ValueError, match="empty"):
        answer_question(fake_llm, fake_embeddings, policy_store, "   ", top_k=3)


# --- Extraction -----------------------------------------------------------------


def test_extraction_deduplicates_services_across_page_windows(fake_llm: FakeLLM) -> None:
    # Arrange: 9 pages -> two windows, the same service found in both
    service = Intervention(service="Vacuna BCG (1 dosis)", target_group="Menores de 2 años", tier=RiskTier.HIGH, page=3)
    fake_llm.structured_responses.extend(
        [
            InterventionCatalogue(interventions=[service]),
            InterventionCatalogue(interventions=[service.model_copy(update={"page": 9})]),
        ]
    )

    # Act
    found = extract_interventions(fake_llm, "plan.pdf", [f"página {index}" for index in range(9)])

    # Assert
    assert len(found) == 1
    assert found[0].page == 3
    assert "[page 9]" in fake_llm.calls[1]["prompt"]


def test_extraction_score_counts_matches_once() -> None:
    # Arrange
    extracted = [
        Intervention(service="Vacuna BCG (1 dosis)", target_group="x", tier=RiskTier.HIGH, page=1),
        Intervention(service="Vacuna BCG 1 dosis", target_group="x", tier=RiskTier.HIGH, page=2),
        Intervention(service="Vacuna Varicela (1 dosis)", target_group="x", tier=RiskTier.MEDIUM, page=3),
    ]
    expected = [
        ("Vacuna BCG (1 dosis)", "high"),
        ("Vacuna Varicela (1 dosis)", "low"),
        ("Registro de nacimiento", "high"),
    ]

    # Act
    score = score_extraction(extracted, expected)

    # Assert
    assert score.matched == 2
    assert score.recall == pytest.approx(2 / 3)
    assert score.precision == pytest.approx(2 / 3)
    assert score.tier_accuracy == pytest.approx(0.5)
    assert score.missed == ["Registro de nacimiento"]


def test_service_names_compare_without_accents_or_brackets() -> None:
    assert normalize_service("Vacunación (2 dosis)") == normalize_service("vacunacion 2 dosis")


# --- Visit sheet and verifier ---------------------------------------------------


def _household_score() -> HouseholdScore:
    return HouseholdScore(
        score=72.0,
        tier=RiskTier.HIGH,
        top_factors=[
            RiskFactor(feature="altitude_m", level="[2745, inf)", points=12.58),
            RiskFactor(feature="province", level="Chimborazo", points=7.84),
        ],
    )


def test_faithful_sheet_has_no_issues(fake_embeddings: FakeEmbeddings, policy_store: InMemoryVectorStore) -> None:
    sources = policy_store.search(fake_embeddings.embed(["vacuna pentavalente"], "q")[0], 3)
    sheet = VisitSheet(
        summary="Riesgo alto por altitud.",
        risk_factors=[VisitSheetFactor(feature="altitude_m", points=12.58, explanation="...")],
        services=[VisitSheetService(service="Vacuna Pentavalente (3 dosis)", source="S1")],
    )
    assert verify_sheet(sheet, _household_score(), sources) == []


def test_verifier_flags_invented_factors_numbers_and_sources(
    fake_embeddings: FakeEmbeddings, policy_store: InMemoryVectorStore
) -> None:
    # Arrange
    sources = policy_store.search(fake_embeddings.embed(["vacuna pentavalente"], "q")[0], 3)
    sheet = VisitSheet(
        summary="...",
        risk_factors=[
            VisitSheetFactor(feature="ethnicity", points=15.0, explanation="..."),
            VisitSheetFactor(feature="province", points=20.0, explanation="..."),
        ],
        services=[
            VisitSheetService(service="Vacuna Pentavalente (3 dosis)", source="S7"),
            VisitSheetService(service="Bono de vivienda", source="S1"),
        ],
    )

    # Act
    kinds = sorted(issue.kind for issue in verify_sheet(sheet, _household_score(), sources))

    # Assert
    assert kinds == ["invalid_source", "invented_factor", "unsupported_service", "wrong_points"]


def _toy_artifact() -> ScorecardArtifact:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"area": rng.choice(["Rural", "Urbano"], 300), "altitude_m": rng.uniform(0, 4000, 300)})
    target = pd.Series((frame["area"] == "Rural") & (rng.random(300) < 0.6), dtype=int)
    weight = pd.Series(1.0, index=frame.index)
    scorecard = PointsScorecard(["area"], ["altitude_m"], n_bins=3).fit(frame, target, weight)
    return ScorecardArtifact.from_scorecard(scorecard, frame, weight)


def test_artifact_scores_like_the_scorecard_and_orders_factors() -> None:
    # Arrange
    artifact = _toy_artifact()

    # Act
    rural = artifact.score(HOUSEHOLD)
    urban = artifact.score(HOUSEHOLD.model_copy(update={"area": "Urbano"}))

    # Assert
    assert 0 <= urban.score < rural.score <= 100
    assert rural.top_factors[0].points >= rural.top_factors[-1].points
    assert artifact.high_threshold >= artifact.medium_threshold


def test_visit_sheet_uses_scorecard_numbers_and_verifies_them(
    fake_llm: FakeLLM, fake_embeddings: FakeEmbeddings, policy_store: InMemoryVectorStore
) -> None:
    # Arrange
    artifact = _toy_artifact()
    expected = artifact.score(HOUSEHOLD)
    top = expected.top_factors[0]
    fake_llm.structured_responses.append(
        VisitSheet(
            summary="Resumen.",
            risk_factors=[VisitSheetFactor(feature=top.feature, points=top.points, explanation="...")],
            services=[],
        )
    )

    # Act
    result = build_visit_sheet(HOUSEHOLD, artifact, fake_llm, fake_embeddings, policy_store)

    # Assert
    assert result.household == expected
    assert result.issues == []
    assert f"{top.points:.2f} points" in fake_llm.calls[0]["prompt"]
    assert "Chimborazo" not in fake_llm.calls[0]["system"]


def test_household_answers_reject_unknown_fields_and_impossible_values() -> None:
    with pytest.raises(ValueError):
        HouseholdAnswers.model_validate({**HOUSEHOLD.model_dump(), "national_id": "1712345678"})
    with pytest.raises(ValueError):
        HouseholdAnswers.model_validate({**HOUSEHOLD.model_dump(), "age_months": 140})


# --- Explanation parity ---------------------------------------------------------


def test_counterfactuals_change_only_ethnicity() -> None:
    copies = counterfactual_households(HOUSEHOLD, ["Indígena", "Mestiza/o"])
    differing = {
        key for key, value in copies["Indígena"].model_dump().items() if value != copies["Mestiza/o"].model_dump()[key]
    }
    assert differing == {"ethnicity"}


def test_parity_report_flags_summaries_that_name_the_group(
    fake_llm: FakeLLM, fake_embeddings: FakeEmbeddings, policy_store: InMemoryVectorStore
) -> None:
    # Arrange
    artifact = _toy_artifact()
    summaries = {"Indígena": "La familia indígena vive en altura.", "Mestiza/o": "La vivienda está en altura y lejos."}
    results = {}
    for ethnicity, summary in summaries.items():
        fake_llm.structured_responses.append(VisitSheet(summary=summary, risk_factors=[], services=[]))
        results[ethnicity] = build_visit_sheet(
            HOUSEHOLD.model_copy(update={"ethnicity": ethnicity}), artifact, fake_llm, fake_embeddings, policy_store
        )

    # Act
    rows = {row.ethnicity: row for row in parity_report(results)}

    # Assert
    assert rows["Indígena"].mentions_ethnicity
    assert not rows["Mestiza/o"].mentions_ethnicity
    assert summary_length_gap(list(rows.values())) == pytest.approx(1 / 6.5)
