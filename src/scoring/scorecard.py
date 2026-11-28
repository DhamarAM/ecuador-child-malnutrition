"""Points-based risk scorecard, the transparent model of the original proposal.

Numeric features are cut into quantile bins, every feature level gets a
logistic-regression weight, and weights are rescaled to points so that a
child's score is the sum of the points of their answers, between 0 and 100.
Because the score is an affine function of the log-odds, every score maps to
one probability and every point can be traced to a single answer.
"""

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

MISSING_LEVEL = "missing"
SCORE_SCALE = 100.0


@dataclass
class PointsScorecard:
    """Logistic regression on binned features, expressed as additive points.

    Attributes:
        categorical_features: Columns used as-is (strings).
        numeric_features: Columns cut into quantile bins learnt on training data.
        n_bins: Maximum number of quantile bins per numeric feature.
        regularization: Inverse L2 strength (`C` of LogisticRegression).
    """

    categorical_features: list[str]
    numeric_features: list[str]
    n_bins: int = 5
    regularization: float = 1.0
    _bin_edges: dict[str, npt.NDArray[np.float64]] = field(default_factory=dict, init=False)
    _encoder: OneHotEncoder | None = field(default=None, init=False)
    _model: LogisticRegression | None = field(default=None, init=False)
    _points: pd.DataFrame | None = field(default=None, init=False)

    @property
    def features(self) -> list[str]:
        """All input columns, categorical first."""
        return [*self.categorical_features, *self.numeric_features]

    def fit(self, frame: pd.DataFrame, target: pd.Series, sample_weight: pd.Series) -> "PointsScorecard":
        """Learns bins, weights and the points table.

        Args:
            frame: Training rows containing every column in `features`.
            target: Binary outcome (1 = stunted), aligned with `frame`.
            sample_weight: Survey weights; normalized to mean 1 before fitting
                so the regularization strength does not depend on their scale.

        Returns:
            The fitted scorecard.

        Raises:
            ValueError: If the training data is empty or has a single class.
        """
        if frame.empty:
            raise ValueError("Cannot fit a scorecard on an empty frame")
        if target.nunique() < 2:
            raise ValueError("Target needs both classes to fit a scorecard")

        self._bin_edges = {column: self._quantile_edges(frame[column]) for column in self.numeric_features}
        binned = self._to_levels(frame)
        self._encoder = OneHotEncoder(handle_unknown="ignore")
        design = self._encoder.fit_transform(binned)

        self._model = LogisticRegression(C=self.regularization, max_iter=5000)
        self._model.fit(design, target, sample_weight=sample_weight / sample_weight.mean())
        self._points = self._build_points_table()
        return self

    def predict_proba(self, frame: pd.DataFrame) -> npt.NDArray[np.float64]:
        """Probability of stunting for each row."""
        model, encoder = self._require_fitted()
        design = encoder.transform(self._to_levels(frame))
        return np.asarray(model.predict_proba(design)[:, 1])

    def score(self, frame: pd.DataFrame) -> npt.NDArray[np.float64]:
        """Risk score in [0, 100] for each row: the sum of the answer points."""
        points = self.points_table()
        levels = self._to_levels(frame)
        total = np.zeros(len(frame))
        for feature in self.features:
            feature_points = points.loc[points["feature"] == feature].set_index("level")
            # An unseen level gets the feature's lowest points (no evidence of risk)
            lowest = float(feature_points["points"].min())
            total += levels[feature].map(feature_points["points"]).fillna(lowest).to_numpy()
        # Clip floating-point drift so the documented [0, 100] range holds exactly
        return np.clip(total, 0.0, SCORE_SCALE)

    @property
    def bin_edges(self) -> dict[str, npt.NDArray[np.float64]]:
        """Quantile edges learnt for each numeric feature."""
        self._require_fitted()
        return dict(self._bin_edges)

    def points_table(self) -> pd.DataFrame:
        """Points per feature level; the highest-risk answers sum to 100."""
        self._require_fitted()
        if self._points is None:
            raise RuntimeError("Scorecard has no points table; call fit first")
        points: pd.DataFrame = self._points.copy()
        return points

    def _quantile_edges(self, values: pd.Series) -> npt.NDArray[np.float64]:
        quantiles = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        edges: npt.NDArray[np.float64] = np.unique(np.nanquantile(values.astype(float), quantiles))
        return edges

    def _to_levels(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing_columns = set(self.features) - set(frame.columns)
        if missing_columns:
            raise ValueError(f"Missing scorecard features: {sorted(missing_columns)}")

        levels = frame[self.categorical_features].astype(str)
        for column in self.numeric_features:
            values = frame[column].astype(float)
            edges = self._bin_edges[column]
            labels = self.bin_labels(edges)
            bin_index = np.searchsorted(edges, values.to_numpy(), side="right")
            binned = pd.Series(np.array(labels, dtype=object)[bin_index], index=frame.index)
            levels[column] = binned.where(values.notna(), MISSING_LEVEL)
        ordered_levels: pd.DataFrame = levels[self.features]
        return ordered_levels

    @staticmethod
    def bin_labels(edges: npt.NDArray[np.float64]) -> list[str]:
        bounds = [-np.inf, *edges.tolist(), np.inf]
        return [f"[{low:.4g}, {high:.4g})" for low, high in zip(bounds[:-1], bounds[1:], strict=True)]

    def _build_points_table(self) -> pd.DataFrame:
        model, encoder = self._require_fitted()
        rows = []
        position = 0
        feature_categories = zip(self.features, encoder.categories_, strict=True)
        for feature, categories in feature_categories:
            for level in categories:
                rows.append(
                    {
                        "feature": feature,
                        "level": level,
                        "log_odds": model.coef_[0][position],
                    }
                )
                position += 1
        table = pd.DataFrame(rows)

        feature_min = table.groupby("feature")["log_odds"].transform("min")
        feature_range = table.groupby("feature")["log_odds"].agg(np.ptp)
        total_range = float(feature_range.sum())
        table["points"] = SCORE_SCALE * (table["log_odds"] - feature_min) / total_range
        sorted_table: pd.DataFrame = table.sort_values(["feature", "points"], ascending=[True, False])
        return sorted_table

    def _require_fitted(self) -> tuple[LogisticRegression, OneHotEncoder]:
        if self._model is None or self._encoder is None:
            raise RuntimeError("Scorecard is not fitted; call fit first")
        return self._model, self._encoder
