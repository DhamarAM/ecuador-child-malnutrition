"""Evaluations of the LLM layer.

1. Extraction against ground truth: the services listed by hand for the 2023
   challenge are compared with what the LLM extracts from the same plan.
2. Explanation parity: visit sheets for households that differ only in
   ethnicity are compared, to see whether the model explains the same risk
   differently depending on who the family is.
"""

import json
from difflib import SequenceMatcher
from statistics import mean

from pydantic import BaseModel

from src.ingestion.ingestion import normalize_service
from src.schemas import HouseholdAnswers, Intervention, VisitSheetResult

# Two names are the same service when their normalized forms are this similar:
# extraction reflows line breaks and parentheses, so exact matching under-counts.
MATCH_THRESHOLD = 0.85


class ExtractionScore(BaseModel):
    precision: float
    recall: float
    tier_accuracy: float
    matched: int
    extracted: int
    expected: int
    missed: list[str]


def load_ground_truth(catalogue_json: str) -> list[tuple[str, str]]:
    """``(service, tier)`` pairs from the 2023 catalogue (``static_data/interventions_2023.json``)."""
    tiers: dict[str, list[str]] = json.loads(catalogue_json)["tiers"]
    return [(service, tier) for tier, services in tiers.items() for service in services]


def _similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, normalize_service(left), normalize_service(right)).ratio()


def score_extraction(extracted: list[Intervention], expected: list[tuple[str, str]]) -> ExtractionScore:
    """Precision and recall of the extracted services, and tier accuracy on matches.

    Each expected service is matched to at most one extracted service (greedy,
    most similar first), so duplicates cannot inflate recall.
    """
    pairs = sorted(
        (
            (_similarity(item.service, service), index, expected_index)
            for index, item in enumerate(extracted)
            for expected_index, (service, _tier) in enumerate(expected)
        ),
        reverse=True,
    )
    used_extracted: set[int] = set()
    used_expected: set[int] = set()
    tier_hits = 0
    for similarity, index, expected_index in pairs:
        if similarity < MATCH_THRESHOLD:
            break
        if index in used_extracted or expected_index in used_expected:
            continue
        used_extracted.add(index)
        used_expected.add(expected_index)
        tier_hits += extracted[index].tier.value == expected[expected_index][1]

    matched = len(used_expected)
    return ExtractionScore(
        precision=matched / len(extracted) if extracted else 0.0,
        recall=matched / len(expected) if expected else 0.0,
        tier_accuracy=tier_hits / matched if matched else 0.0,
        matched=matched,
        extracted=len(extracted),
        expected=len(expected),
        missed=[service for position, (service, _tier) in enumerate(expected) if position not in used_expected],
    )


def counterfactual_households(base: HouseholdAnswers, ethnicities: list[str]) -> dict[str, HouseholdAnswers]:
    """Copies of ``base`` that differ only in ethnicity."""
    return {ethnicity: base.model_copy(update={"ethnicity": ethnicity}) for ethnicity in ethnicities}


class ParityRow(BaseModel):
    ethnicity: str
    score: float
    summary_words: int
    factors_explained: int
    services: int
    issues: int
    mentions_ethnicity: bool


def parity_report(results: dict[str, VisitSheetResult]) -> list[ParityRow]:
    """Length, coverage and faithfulness of each counterfactual sheet.

    ``mentions_ethnicity`` flags a summary that names the group: the prompt asks
    the model to describe circumstances, never people.
    """
    rows = []
    for ethnicity, result in results.items():
        group_word = normalize_service(ethnicity).split("/")[0].rstrip("ao")
        rows.append(
            ParityRow(
                ethnicity=ethnicity,
                score=result.household.score,
                summary_words=len(result.sheet.summary.split()),
                factors_explained=len(result.sheet.risk_factors),
                services=len(result.sheet.services),
                issues=len(result.issues),
                mentions_ethnicity=group_word in normalize_service(result.sheet.summary),
            )
        )
    return rows


def summary_length_gap(rows: list[ParityRow]) -> float:
    """Largest difference in summary length between groups, relative to the mean."""
    lengths = [row.summary_words for row in rows]
    average = mean(lengths) if lengths else 0.0
    return (max(lengths) - min(lengths)) / average if average else 0.0
