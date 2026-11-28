"""The scoring study: stunting outcome, model comparison, fairness audit and the
scorecard artifact the API serves.

Reads the ENDI survey from storage and writes every result back to storage
under the artifacts prefix; figures are written locally for the README.
"""

import io
import json
from pathlib import Path

import pandas as pd
from loguru import logger

from src.interfaces import StorageHandler
from src.scoring.anthropometry import build_child_outcomes, weighted_prevalence
from src.scoring.artifact import ScorecardArtifact
from src.scoring.data_loading import read_survey
from src.scoring.evaluation import (
    TARGET_COLUMN,
    WEIGHT_COLUMN,
    assign_risk_tiers,
    calibration_table,
    group_report,
    out_of_fold_probabilities,
    weighted_metrics,
)
from src.scoring.features import build_features
from src.scoring.growth_standards import fetch_height_for_age_table, load_height_for_age_table
from src.scoring.models import default_model_specs
from src.scoring.reporting import plot_calibration, plot_group_recall, plot_top_points, province_summary
from src.scoring.scorecard import PointsScorecard
from src.scoring.settings import CATEGORICAL_FEATURES, DEFAULT_CACHE_DIR, NUMERIC_FEATURES, PROTECTED_ATTRIBUTES

SELECTED_MODEL = "scorecard"
# Published by INEC for ENDI round 1 (5 September 2023); used as a sanity check
OFFICIAL_UNDER_TWO_PREVALENCE = 0.201
SCORECARD_KEY = "scorecard.json"


def _write_csv(storage: StorageHandler, key: str, frame: pd.DataFrame) -> None:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    storage.write_bytes(key, buffer.getvalue().encode("utf-8"), content_type="text/csv")


def _compare_models(
    frame: pd.DataFrame,
) -> tuple[dict[str, dict[str, object]], dict[str, pd.DataFrame], pd.DataFrame, tuple[pd.Series, pd.Series]]:
    """Out-of-fold metrics, calibration and per-group reach of every candidate model.

    Returns:
        Metrics and calibration per model, the per-group table, and the out-of-fold
        probabilities and tiers of the selected model.
    """
    model_metrics: dict[str, dict[str, object]] = {}
    calibration: dict[str, pd.DataFrame] = {}
    fairness_tables = []
    selected: tuple[pd.Series, pd.Series] | None = None
    for spec in default_model_specs():
        probability = out_of_fold_probabilities(frame, spec.build)
        tiers = assign_risk_tiers(probability, frame[WEIGHT_COLUMN])
        discrimination = weighted_metrics(frame[TARGET_COLUMN], probability, frame[WEIGHT_COLUMN])
        model_metrics[spec.name] = {**discrimination, "description": spec.description}
        calibration[spec.name] = calibration_table(frame[TARGET_COLUMN], probability, frame[WEIGHT_COLUMN])
        for attribute in PROTECTED_ATTRIBUTES:
            fairness_tables.append(group_report(frame, probability, tiers, attribute).assign(model=spec.name))
        if spec.name == SELECTED_MODEL:
            selected = (probability, tiers)
        logger.info("{}: AUC {:.3f}", spec.name, discrimination["auc"])
    if selected is None:
        raise RuntimeError(f"Model {SELECTED_MODEL} was not evaluated")
    return model_metrics, calibration, pd.concat(fairness_tables, ignore_index=True), selected


def run_study(
    storage: StorageHandler,
    survey_key: str,
    artifacts_prefix: str,
    figures_dir: Path | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, object]:
    """Run the full study and store its artifacts.

    Args:
        storage: Where the survey is read from and the artifacts are written to.
        survey_key: Storage key of the ENDI person file.
        artifacts_prefix: Prefix for every artifact written.
        figures_dir: Optional local folder for the README figures.
        cache_dir: Local folder for the downloaded WHO table.

    Returns:
        The summary also stored as ``metrics.json``.
    """
    survey = read_survey(storage.read_bytes(survey_key))
    lms_table = load_height_for_age_table(fetch_height_for_age_table(cache_dir))
    children = build_child_outcomes(survey, lms_table)
    frame = build_features(survey, children)

    prevalence = {
        "under_two": weighted_prevalence(children, children["is_under_two"]),
        "under_five": weighted_prevalence(children),
        "official_under_two": OFFICIAL_UNDER_TWO_PREVALENCE,
    }
    logger.info(
        "Stunting prevalence: {:.1%} under two (INEC: {:.1%}), {:.1%} under five",
        prevalence["under_two"],
        OFFICIAL_UNDER_TWO_PREVALENCE,
        prevalence["under_five"],
    )

    model_metrics, calibration, fairness, (probability, tiers) = _compare_models(frame)
    _write_csv(storage, f"{artifacts_prefix}fairness_by_group.csv", fairness)

    # The deployable scorecard is refitted on every child once evaluation is done
    scorecard = PointsScorecard(CATEGORICAL_FEATURES, NUMERIC_FEATURES).fit(
        frame, frame[TARGET_COLUMN], frame[WEIGHT_COLUMN]
    )
    artifact = ScorecardArtifact.from_scorecard(scorecard, frame, frame[WEIGHT_COLUMN])
    storage.write_bytes(f"{artifacts_prefix}{SCORECARD_KEY}", artifact.to_json(), content_type="application/json")

    _write_csv(storage, f"{artifacts_prefix}province_summary.csv", province_summary(frame, probability, tiers))

    if figures_dir is not None:
        figures_dir.mkdir(parents=True, exist_ok=True)
        plot_calibration(
            {name: table for name, table in calibration.items() if "leaky" not in name}, figures_dir / "calibration.png"
        )
        plot_group_recall(
            fairness.loc[~fairness["model"].str.contains("leaky")], "ethnicity", figures_dir / "recall_by_ethnicity.png"
        )
        plot_top_points(scorecard.points_table(), figures_dir / "scorecard_top_points.png")

    summary: dict[str, object] = {
        "children_modelled": len(frame),
        "prevalence": prevalence,
        "models": model_metrics,
        "selected_model": SELECTED_MODEL,
        "tier_thresholds": {"high": artifact.high_threshold, "medium": artifact.medium_threshold},
    }
    storage.write_bytes(
        f"{artifacts_prefix}metrics.json",
        json.dumps(summary, indent=2, default=float).encode("utf-8"),
        content_type="application/json",
    )
    return summary


def load_scorecard(storage: StorageHandler, artifacts_prefix: str) -> ScorecardArtifact:
    """The scorecard artifact written by ``run_study``.

    Raises:
        FileNotFoundError: If the study has not been run yet.
    """
    return ScorecardArtifact.model_validate_json(storage.read_bytes(f"{artifacts_prefix}{SCORECARD_KEY}"))
