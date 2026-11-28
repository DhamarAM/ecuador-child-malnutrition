"""Candidate models compared in the study, behind one small interface."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder

from src.scoring.scorecard import PointsScorecard
from src.scoring.settings import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_SEED


class RiskModel(Protocol):
    """Anything that learns from weighted rows and returns probabilities."""

    def fit(self, frame: pd.DataFrame, target: pd.Series, sample_weight: pd.Series) -> "RiskModel": ...

    def predict_proba(self, frame: pd.DataFrame) -> npt.NDArray[np.float64]: ...


@dataclass
class GradientBoostingRisk:
    """Gradient-boosted trees: the accuracy reference the scorecard is held to."""

    categorical_features: list[str]
    numeric_features: list[str]
    _encoder: OrdinalEncoder | None = field(default=None, init=False)
    _model: HistGradientBoostingClassifier | None = field(default=None, init=False)

    def fit(self, frame: pd.DataFrame, target: pd.Series, sample_weight: pd.Series) -> "GradientBoostingRisk":
        """Fits the boosted trees with categorical features encoded natively."""
        self._encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
        design = self._design(frame, fit=True)
        is_categorical = [True] * len(self.categorical_features) + [False] * len(self.numeric_features)
        self._model = HistGradientBoostingClassifier(
            categorical_features=is_categorical,
            learning_rate=0.05,
            max_iter=300,
            early_stopping=True,
            random_state=RANDOM_SEED,
        )
        self._model.fit(design, target, sample_weight=sample_weight / sample_weight.mean())
        return self

    def predict_proba(self, frame: pd.DataFrame) -> npt.NDArray[np.float64]:
        """Probability of stunting for each row."""
        if self._model is None:
            raise RuntimeError("Model is not fitted; call fit first")
        return np.asarray(self._model.predict_proba(self._design(frame))[:, 1])

    def _design(self, frame: pd.DataFrame, fit: bool = False) -> npt.NDArray[np.float64]:
        if self._encoder is None:
            raise RuntimeError("Model is not fitted; call fit first")
        categorical = frame[self.categorical_features].astype(str)
        encoded = self._encoder.fit_transform(categorical) if fit else self._encoder.transform(categorical)
        numeric = frame[self.numeric_features].to_numpy(dtype=float)
        return np.hstack([encoded, numeric])


@dataclass(frozen=True)
class ModelSpec:
    """A named model configuration evaluated by cross-validation."""

    name: str
    description: str
    build: Callable[[], RiskModel]


def _without(features: list[str], excluded: str) -> list[str]:
    return [feature for feature in features if feature != excluded]


def default_model_specs() -> list[ModelSpec]:
    """The four configurations compared in the README.

    Returns:
        Specs for the 2023-style scorecard (with anthropometry, which leaks the
        outcome), the corrected scorecard, the scorecard without ethnicity, and
        gradient boosting on the corrected features.
    """
    leaky_numeric = [*NUMERIC_FEATURES, "stature_cm", "weight_kg"]
    return [
        ModelSpec(
            name="scorecard_2023_leaky",
            description="2023 design: scorecard that also uses height and weight",
            build=lambda: PointsScorecard(CATEGORICAL_FEATURES, leaky_numeric),
        ),
        ModelSpec(
            name="scorecard",
            description="Scorecard on pre-measurement household information",
            build=lambda: PointsScorecard(CATEGORICAL_FEATURES, NUMERIC_FEATURES),
        ),
        ModelSpec(
            name="scorecard_no_ethnicity",
            description="Same scorecard without self-identified ethnicity",
            build=lambda: PointsScorecard(_without(CATEGORICAL_FEATURES, "ethnicity"), NUMERIC_FEATURES),
        ),
        ModelSpec(
            name="gradient_boosting",
            description="Gradient-boosted trees on the same information",
            build=lambda: GradientBoostingRisk(CATEGORICAL_FEATURES, NUMERIC_FEATURES),
        ),
    ]
