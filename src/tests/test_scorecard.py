import numpy as np
import pandas as pd
import pytest

from src.scoring.scorecard import PointsScorecard


def _training_data(n_rows: int = 400, seed: int = 3) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "area": rng.choice(["Rural", "Urbano"], n_rows),
            "income": rng.lognormal(5, 1, n_rows),
        }
    )
    frame.loc[frame.index[:10], "income"] = np.nan
    logit = -1.0 + 1.5 * (frame["area"] == "Rural") - 0.4 * np.log(frame["income"].fillna(150))
    target = pd.Series(rng.random(n_rows) < 1 / (1 + np.exp(-logit)), dtype=int)
    return frame, target


@pytest.fixture
def fitted_scorecard() -> tuple[PointsScorecard, pd.DataFrame]:
    frame, target = _training_data()
    scorecard = PointsScorecard(["area"], ["income"], n_bins=4).fit(frame, target, pd.Series(1.0, index=frame.index))
    return scorecard, frame


def test_scores_lie_between_zero_and_one_hundred(
    fitted_scorecard: tuple[PointsScorecard, pd.DataFrame],
) -> None:
    scorecard, frame = fitted_scorecard
    scores = scorecard.score(frame)
    assert scores.min() >= 0
    assert scores.max() <= 100


def test_highest_risk_answers_add_up_to_one_hundred(
    fitted_scorecard: tuple[PointsScorecard, pd.DataFrame],
) -> None:
    scorecard, _ = fitted_scorecard
    points = scorecard.points_table()
    assert points.groupby("feature")["points"].max().sum() == pytest.approx(100)
    assert points.groupby("feature")["points"].min().sum() == pytest.approx(0)


def test_probability_increases_with_the_score(
    fitted_scorecard: tuple[PointsScorecard, pd.DataFrame],
) -> None:
    # Arrange
    scorecard, frame = fitted_scorecard

    # Act
    order = np.argsort(scorecard.score(frame))
    probabilities = scorecard.predict_proba(frame)[order]

    # Assert
    assert np.all(np.diff(probabilities) >= -1e-12)


def test_rural_answer_carries_more_points(
    fitted_scorecard: tuple[PointsScorecard, pd.DataFrame],
) -> None:
    points = fitted_scorecard[0].points_table().set_index(["feature", "level"])["points"]
    assert points[("area", "Rural")] > points[("area", "Urbano")]


def test_missing_and_unseen_values_are_scored(
    fitted_scorecard: tuple[PointsScorecard, pd.DataFrame],
) -> None:
    scorecard, _ = fitted_scorecard
    new_rows = pd.DataFrame({"area": ["Periurbano"], "income": [np.nan]})
    assert np.isfinite(scorecard.score(new_rows)).all()
    assert np.isfinite(scorecard.predict_proba(new_rows)).all()


def test_unfitted_scorecard_raises() -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        PointsScorecard(["area"], []).points_table()


@pytest.mark.parametrize(
    ("frame", "target", "message"),
    [
        (pd.DataFrame(columns=["area"]), pd.Series(dtype=int), "empty"),
        (
            pd.DataFrame({"area": ["Rural", "Urbano"]}),
            pd.Series([1, 1]),
            "both classes",
        ),
    ],
)
def test_invalid_training_data_raises(frame: pd.DataFrame, target: pd.Series, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PointsScorecard(["area"], []).fit(frame, target, pd.Series(1.0, index=frame.index))


def test_missing_feature_column_raises(
    fitted_scorecard: tuple[PointsScorecard, pd.DataFrame],
) -> None:
    with pytest.raises(ValueError, match="income"):
        fitted_scorecard[0].score(pd.DataFrame({"area": ["Rural"]}))
