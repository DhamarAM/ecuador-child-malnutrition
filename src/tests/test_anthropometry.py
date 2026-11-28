from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.scoring.anthropometry import (
    build_child_outcomes,
    consolidate_repeated_measurements,
    weighted_prevalence,
)
from src.scoring.growth_standards import load_height_for_age_table


def test_two_readings_are_averaged_and_missing_rows_stay_missing() -> None:
    # Arrange
    first = pd.Series([80.0, np.nan, 70.0])
    second = pd.Series([81.0, np.nan, np.nan])
    third = pd.Series([np.nan, np.nan, np.nan])

    # Act
    consolidated = consolidate_repeated_measurements(first, second, third)

    # Assert
    assert consolidated.iloc[0] == pytest.approx(80.5)
    assert np.isnan(consolidated.iloc[1])
    assert consolidated.iloc[2] == pytest.approx(70.0)


def test_third_reading_arbitrates_between_the_closest_pair() -> None:
    consolidated = consolidate_repeated_measurements(pd.Series([80.0]), pd.Series([84.0]), pd.Series([80.4]))
    assert consolidated.iloc[0] == pytest.approx(80.2)


def test_outcomes_cover_only_measured_children_under_five(survey: pd.DataFrame, lms_table_path: Path) -> None:
    # Arrange
    lms = load_height_for_age_table(lms_table_path)

    # Act
    children = build_child_outcomes(survey, lms)

    # Assert
    assert (children["age_days"] < 1826).all()
    assert set(children["is_stunted"].dropna().unique()) <= {0.0, 1.0}
    assert children["is_stunted"].notna().all()
    assert children["height_for_age_z"].between(-6, 6).all()


def test_implausible_z_scores_are_excluded_from_the_outcome(survey: pd.DataFrame, lms_table_path: Path) -> None:
    # Arrange
    lms = load_height_for_age_table(lms_table_path)
    child_row = survey.index[survey["was_measured"] == "Si"][0]
    survey.loc[child_row, ["length_cm_1", "length_cm_2", "height_cm_1", "height_cm_2"]] = 5.0

    # Act
    children = build_child_outcomes(survey, lms)

    # Assert
    assert not children.loc[child_row, "is_plausible"]
    assert np.isnan(children.loc[child_row, "is_stunted"])


def test_no_measured_children_raises(survey: pd.DataFrame, lms_table_path: Path) -> None:
    survey["was_measured"] = "No"
    with pytest.raises(ValueError, match="No measured children"):
        build_child_outcomes(survey, load_height_for_age_table(lms_table_path))


def test_weighted_prevalence_uses_survey_weights() -> None:
    # Arrange
    children = pd.DataFrame(
        {
            "is_stunted": [1.0, 0.0, np.nan],
            "is_plausible": [True, True, False],
            "survey_weight": [3.0, 1.0, 5.0],
        }
    )

    # Act / Assert
    assert weighted_prevalence(children) == pytest.approx(0.75)
    assert np.isnan(weighted_prevalence(children, pd.Series([False, False, False])))
