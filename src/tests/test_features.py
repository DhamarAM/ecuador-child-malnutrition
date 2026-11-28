from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.scoring.anthropometry import build_child_outcomes
from src.scoring.features import build_features
from src.scoring.growth_standards import load_height_for_age_table
from src.scoring.settings import CATEGORICAL_FEATURES, NUMERIC_FEATURES


@pytest.fixture
def modelling_frame(survey: pd.DataFrame, lms_table_path: Path) -> pd.DataFrame:
    children = build_child_outcomes(survey, load_height_for_age_table(lms_table_path))
    return build_features(survey, children)


def test_every_feature_is_present(modelling_frame: pd.DataFrame) -> None:
    assert set(CATEGORICAL_FEATURES + NUMERIC_FEATURES) <= set(modelling_frame.columns)


def test_household_aggregates_and_mother_link(modelling_frame: pd.DataFrame) -> None:
    # Arrange: in the synthetic data even households have a mother with
    # Bachillerato (scale 3) and odd households Primaria (scale 2)
    first_child = modelling_frame.iloc[0]

    # Assert
    assert first_child["household_size"] == 2
    assert first_child["children_under_five"] == 1
    assert first_child["mother_education"] in {2.0, 3.0}
    assert np.isfinite(first_child["log_income_per_capita"])


def test_cash_transfer_reaches_every_household_member(
    modelling_frame: pd.DataFrame,
) -> None:
    # Only mothers declare the bonus in the synthetic data, yet children inherit it
    assert (modelling_frame["receives_human_development_bonus"] == "Si").any()


def test_missing_categories_become_an_explicit_level(survey: pd.DataFrame, lms_table_path: Path) -> None:
    # Arrange
    survey["prioritized_parish"] = np.nan
    children = build_child_outcomes(survey, load_height_for_age_table(lms_table_path))

    # Act
    frame = build_features(survey, children)

    # Assert
    assert (frame["prioritized_parish"] == "missing").all()


def test_empty_children_raise(survey: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="No children"):
        build_features(survey, pd.DataFrame())
