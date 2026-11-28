"""End-to-end study on a synthetic survey stored like the real one."""

import io
import json
from pathlib import Path

import pytest

from src.implementations.local_storage import LocalStorageHandler
from src.scoring.data_loading import read_survey
from src.scoring.study import load_scorecard, run_study
from src.tests.scoring_fixtures import build_raw_survey
from src.tests.test_rag_and_agent import HOUSEHOLD

SURVEY_KEY = "survey/endi.dta"


@pytest.fixture
def stored_survey(storage: LocalStorageHandler) -> LocalStorageHandler:
    raw_survey = build_raw_survey(n_households=150)
    for column in raw_survey.select_dtypes(include="object").columns:
        if column not in {"id_upm", "id_hogar", "persona"}:
            raw_survey[column] = raw_survey[column].astype("category")
    buffer = io.BytesIO()
    raw_survey.to_stata(buffer, write_index=False, version=118)
    storage.write_bytes(SURVEY_KEY, buffer.getvalue())
    return storage


def test_study_writes_every_artifact_and_a_usable_scorecard(
    stored_survey: LocalStorageHandler, lms_table_path: Path, tmp_path: Path
) -> None:
    # Act
    summary = run_study(
        stored_survey, SURVEY_KEY, "artifacts/", figures_dir=tmp_path / "figures", cache_dir=lms_table_path.parent
    )

    # Assert
    assert set(summary["models"]) == {
        "scorecard_2023_leaky",
        "scorecard",
        "scorecard_no_ethnicity",
        "gradient_boosting",
    }
    assert set(stored_survey.list_keys("artifacts/")) == {
        "artifacts/fairness_by_group.csv",
        "artifacts/metrics.json",
        "artifacts/province_summary.csv",
        "artifacts/scorecard.json",
    }
    assert json.loads(stored_survey.read_bytes("artifacts/metrics.json"))["children_modelled"] > 0
    assert (tmp_path / "figures" / "calibration.png").is_file()
    assert 0 <= load_scorecard(stored_survey, "artifacts/").score(HOUSEHOLD).score <= 100


def test_scorecard_before_the_study_is_missing(storage: LocalStorageHandler) -> None:
    with pytest.raises(FileNotFoundError):
        load_scorecard(storage, "artifacts/")


def test_survey_with_the_wrong_schema_is_rejected() -> None:
    raw_survey = build_raw_survey(n_households=5).drop(columns=["fexp"])
    buffer = io.BytesIO()
    raw_survey.astype({column: "string" for column in raw_survey.select_dtypes("object").columns}).to_stata(
        buffer, write_index=False, version=118
    )
    with pytest.raises(ValueError, match="schema"):
        read_survey(buffer.getvalue())
