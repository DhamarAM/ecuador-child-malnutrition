"""The trained scorecard as a small JSON artifact the API can score with.

The API never loads the survey or scikit-learn: it reads the points table, the
bin edges of the numeric answers and the tier thresholds, and adds points. The
same artifact is what a social worker could print as a paper scorecard.
"""

import json

import numpy as np
import pandas as pd
from pydantic import BaseModel

from src.schemas import HouseholdAnswers, HouseholdScore, RiskFactor, RiskTier
from src.scoring.evaluation import assign_risk_tiers
from src.scoring.scorecard import MISSING_LEVEL, PointsScorecard

TOP_FACTORS = 5


class ScorecardArtifact(BaseModel):
    """Points per answer, numeric bin edges and the score cut-offs of each tier."""

    categorical_features: list[str]
    numeric_features: list[str]
    bin_edges: dict[str, list[float]]
    points: dict[str, dict[str, float]]
    high_threshold: float
    medium_threshold: float

    @classmethod
    def from_scorecard(cls, scorecard: PointsScorecard, frame: pd.DataFrame, weight: pd.Series) -> "ScorecardArtifact":
        """Freeze a fitted scorecard, with tier cut-offs set on the training population.

        Args:
            scorecard: A fitted ``PointsScorecard``.
            frame: The training rows, used to place the tier cut-offs.
            weight: Survey weights of ``frame``, so cut-offs follow population shares.
        """
        table = scorecard.points_table()
        points = {
            feature: dict(zip(group["level"].astype(str), group["points"].astype(float), strict=True))
            for feature, group in table.groupby("feature")
        }
        scores = pd.Series(scorecard.score(frame), index=frame.index)
        tiers = assign_risk_tiers(scores, weight)
        return cls(
            categorical_features=list(scorecard.categorical_features),
            numeric_features=list(scorecard.numeric_features),
            bin_edges={column: edges.tolist() for column, edges in scorecard.bin_edges.items()},
            points=points,
            high_threshold=float(scores[tiers == "high"].min()),
            medium_threshold=float(scores[tiers == "medium"].min()),
        )

    def levels_of(self, answers: HouseholdAnswers) -> dict[str, str]:
        """The scorecard level of each answer (category, numeric bin or "missing")."""
        values = answers.model_dump()
        levels = {feature: str(values[feature]) for feature in self.categorical_features}
        for feature in self.numeric_features:
            value = values[feature]
            if value is None:
                levels[feature] = MISSING_LEVEL
                continue
            edges = np.asarray(self.bin_edges[feature], dtype=float)
            labels = PointsScorecard.bin_labels(edges)
            levels[feature] = labels[int(np.searchsorted(edges, float(value), side="right"))]
        return levels

    def score(self, answers: HouseholdAnswers) -> HouseholdScore:
        """Score, tier and the answers that add the most points for one household."""
        factors = []
        for feature, level in self.levels_of(answers).items():
            feature_points = self.points[feature]
            # An answer the training data never saw gets the lowest points (no evidence of risk)
            points = feature_points.get(level, min(feature_points.values()))
            factors.append(RiskFactor(feature=feature, level=level, points=round(points, 2)))
        total = float(np.clip(sum(factor.points for factor in factors), 0.0, 100.0))
        if total >= self.high_threshold:
            tier = RiskTier.HIGH
        elif total >= self.medium_threshold:
            tier = RiskTier.MEDIUM
        else:
            tier = RiskTier.LOW
        top = sorted(factors, key=lambda factor: factor.points, reverse=True)[:TOP_FACTORS]
        return HouseholdScore(score=round(total, 1), tier=tier, top_factors=top)

    def to_json(self) -> bytes:
        return json.dumps(self.model_dump(), indent=2).encode("utf-8")
