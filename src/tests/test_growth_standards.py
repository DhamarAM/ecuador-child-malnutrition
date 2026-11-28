from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.scoring.growth_standards import (
    fetch_height_for_age_table,
    height_for_age_z,
    load_height_for_age_table,
)
from src.tests.scoring_fixtures import SYNTHETIC_LMS_S, synthetic_median_cm


def _measurements(**columns: list[object]) -> pd.DataFrame:
    return pd.DataFrame(columns)


def test_z_score_is_zero_at_the_median_and_two_at_two_sd(lms_table_path: Path) -> None:
    # Arrange
    lms = load_height_for_age_table(lms_table_path)
    median = float(synthetic_median_cm(100))
    frame = _measurements(
        sex=["Hombre", "Mujer"],
        age_days=[100.0, 100.0],
        stature_cm=[median, median * (1 + 2 * SYNTHETIC_LMS_S)],
        measured_lying=[True, True],
    )

    # Act
    z_scores = height_for_age_z(frame, lms)

    # Assert
    np.testing.assert_allclose(z_scores.to_numpy(), [0.0, 2.0], atol=1e-9)


def test_standing_measurement_under_two_gets_the_who_correction(
    lms_table_path: Path,
) -> None:
    # Arrange
    lms = load_height_for_age_table(lms_table_path)
    median = float(synthetic_median_cm(400))
    frame = _measurements(
        sex=["Hombre"],
        age_days=[400.0],
        stature_cm=[median - 0.7],
        measured_lying=[False],
    )

    # Act
    z_score = height_for_age_z(frame, lms).iloc[0]

    # Assert
    assert z_score == pytest.approx(0.0, abs=1e-9)


def test_missing_inputs_and_out_of_range_ages_give_nan(lms_table_path: Path) -> None:
    # Arrange
    lms = load_height_for_age_table(lms_table_path)
    frame = _measurements(
        sex=["Hombre", None, "Mujer"],
        age_days=[100.0, 100.0, 5000.0],
        stature_cm=[np.nan, 60.0, 90.0],
        measured_lying=[True, True, False],
    )

    # Act
    z_scores = height_for_age_z(frame, lms)

    # Assert
    assert z_scores.isna().all()


def test_missing_measurement_column_raises(lms_table_path: Path) -> None:
    lms = load_height_for_age_table(lms_table_path)
    with pytest.raises(ValueError, match="measured_lying"):
        height_for_age_z(_measurements(sex=["Hombre"], age_days=[1.0], stature_cm=[50.0]), lms)


def test_incomplete_table_is_rejected(tmp_path: Path) -> None:
    # Arrange
    table_path = tmp_path / "short.txt"
    pd.DataFrame({"sex": [1], "age": [0], "l": [1], "m": [50], "s": [0.04]}).to_csv(table_path, sep="\t", index=False)

    # Act / Assert
    with pytest.raises(ValueError, match="rows"):
        load_height_for_age_table(table_path)


def test_cached_table_is_reused_without_network(lms_table_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    def fail_if_called(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("network must not be used when the table is cached")

    monkeypatch.setattr("urllib.request.urlopen", fail_if_called)

    # Act
    table_path = fetch_height_for_age_table(lms_table_path.parent)

    # Assert
    assert table_path == lms_table_path
