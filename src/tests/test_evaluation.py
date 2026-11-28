import numpy as np
import pandas as pd
import pytest

from src.scoring.evaluation import (
    assign_risk_tiers,
    calibration_table,
    group_report,
    out_of_fold_probabilities,
    weighted_metrics,
)
from src.scoring.scorecard import PointsScorecard


def test_perfect_ranking_has_auc_one_and_gini_one() -> None:
    metrics = weighted_metrics(pd.Series([0, 0, 1, 1]), pd.Series([0.1, 0.2, 0.8, 0.9]), pd.Series([1.0] * 4))
    assert metrics["auc"] == pytest.approx(1.0)
    assert metrics["gini"] == pytest.approx(1.0)


def test_metrics_need_both_classes() -> None:
    with pytest.raises(ValueError, match="both"):
        weighted_metrics(pd.Series([1, 1]), pd.Series([0.2, 0.3]), pd.Series([1.0, 1.0]))


def test_tiers_follow_weighted_shares() -> None:
    # Arrange: ten children, equal weights, descending risk
    probability = pd.Series(np.linspace(0.9, 0.0, 10))
    weight = pd.Series(1.0, index=probability.index)

    # Act
    tiers = assign_risk_tiers(probability, weight, high_share=0.2, medium_share=0.3)

    # Assert
    assert tiers.value_counts().to_dict() == {"low": 5, "medium": 3, "high": 2}
    assert tiers.iloc[0] == "high"
    assert tiers.iloc[-1] == "low"


@pytest.mark.parametrize(("high", "medium"), [(0.0, 0.3), (0.6, 0.5), (1.2, 0.1)])
def test_invalid_tier_shares_raise(high: float, medium: float) -> None:
    with pytest.raises(ValueError):
        assign_risk_tiers(pd.Series([0.1, 0.2]), pd.Series([1.0, 1.0]), high, medium)


def test_calibration_table_has_one_row_per_decile() -> None:
    rng = np.random.default_rng(0)
    probability = pd.Series(rng.random(200))
    target = pd.Series((rng.random(200) < probability).astype(int))
    table = calibration_table(target, probability, pd.Series(1.0, index=target.index))
    assert len(table) == 10
    assert table["children"].sum() == 200


def test_group_report_measures_recall_per_group() -> None:
    # Arrange
    frame = pd.DataFrame(
        {
            "group_column": ["a", "a", "b", "b"],
            "is_stunted": [1.0, 0.0, 1.0, 0.0],
            "survey_weight": [1.0, 1.0, 1.0, 1.0],
        }
    )
    tiers = pd.Series(["high", "low", "low", "low"])
    probability = pd.Series([0.9, 0.1, 0.4, 0.3])

    # Act
    report = group_report(frame, probability, tiers, "group_column").set_index("group")

    # Assert
    assert report.loc["a", "high_tier_recall"] == pytest.approx(1.0)
    assert report.loc["b", "high_tier_recall"] == pytest.approx(0.0)


def test_out_of_fold_predicts_every_row() -> None:
    # Arrange
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "area": rng.choice(["Rural", "Urbano"], 300),
            "is_stunted": rng.integers(0, 2, 300).astype(float),
            "survey_weight": 1.0,
            "psu_id": [f"upm{index // 6}" for index in range(300)],
        }
    )

    # Act
    probability = out_of_fold_probabilities(frame, lambda: PointsScorecard(["area"], []), n_folds=5)

    # Assert
    assert probability.notna().all()
    assert probability.between(0, 1).all()
