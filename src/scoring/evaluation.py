"""Cross-validation, survey-weighted metrics, risk tiers and group fairness."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from src.scoring.models import RiskModel
from src.scoring.settings import (
    CROSS_VALIDATION_FOLDS,
    HIGH_RISK_SHARE,
    MEDIUM_RISK_SHARE,
)

TARGET_COLUMN = "is_stunted"
WEIGHT_COLUMN = "survey_weight"
GROUP_COLUMN = "psu_id"
RISK_TIERS = ("high", "medium", "low")


def out_of_fold_probabilities(
    frame: pd.DataFrame,
    build_model: Callable[[], RiskModel],
    n_folds: int = CROSS_VALIDATION_FOLDS,
) -> pd.Series:
    """Predicts every child with a model that never saw their survey cluster.

    Folds are grouped by primary sampling unit: neighbours share water,
    services and diet, so letting a cluster sit in both training and test
    folds would overstate how well the model works in a new community.

    Args:
        frame: Modelling frame with features, target, weights and `psu_id`.
        build_model: Factory returning a fresh, unfitted model.
        n_folds: Number of grouped folds.

    Returns:
        Out-of-fold probability of stunting, aligned with `frame.index`.
    """
    predictions = np.full(len(frame), np.nan)
    splitter = GroupKFold(n_splits=n_folds)
    for fold_number, (train_rows, test_rows) in enumerate(splitter.split(frame, groups=frame[GROUP_COLUMN]), start=1):
        train = frame.iloc[train_rows]
        test = frame.iloc[test_rows]
        model = build_model().fit(train, train[TARGET_COLUMN], train[WEIGHT_COLUMN])
        predictions[test_rows] = model.predict_proba(test)
        logger.debug("Fold {}/{} scored {} children", fold_number, n_folds, len(test))
    return pd.Series(predictions, index=frame.index, name="probability")


def weighted_metrics(target: pd.Series, probability: pd.Series, weight: pd.Series) -> dict[str, float]:
    """Discrimination and calibration metrics weighted by survey design.

    Args:
        target: Observed outcome (0/1).
        probability: Predicted probability.
        weight: Survey expansion factors.

    Returns:
        AUC, Gini (2 * AUC - 1), Brier score, and calibration-in-the-large
        (mean predicted minus observed prevalence; 0 is perfect).

    Raises:
        ValueError: If the target has a single class.
    """
    if target.nunique() < 2:
        raise ValueError("Metrics need both outcome classes")
    auc = float(roc_auc_score(target, probability, sample_weight=weight))
    return {
        "auc": auc,
        "gini": 2 * auc - 1,
        "brier": float(brier_score_loss(target, probability, sample_weight=weight)),
        "calibration_in_the_large": float(np.average(probability, weights=weight) - np.average(target, weights=weight)),
    }


def calibration_table(target: pd.Series, probability: pd.Series, weight: pd.Series, n_bins: int = 10) -> pd.DataFrame:
    """Observed vs predicted prevalence by decile of predicted risk."""
    deciles = pd.qcut(probability.rank(method="first"), n_bins, labels=False) + 1
    weighted = pd.DataFrame(
        {
            "decile": deciles,
            "weight": weight,
            "weighted_probability": probability * weight,
            "weighted_target": target * weight,
        }
    )
    sums = weighted.groupby("decile").sum()
    return pd.DataFrame(
        {
            "decile": sums.index,
            "children": weighted.groupby("decile").size().to_numpy(),
            "predicted": (sums["weighted_probability"] / sums["weight"]).to_numpy(),
            "observed": (sums["weighted_target"] / sums["weight"]).to_numpy(),
        }
    )


def assign_risk_tiers(
    probability: pd.Series,
    weight: pd.Series,
    high_share: float = HIGH_RISK_SHARE,
    medium_share: float = MEDIUM_RISK_SHARE,
) -> pd.Series:
    """Ranks children into tiers sized by programme capacity.

    Thresholds are set on survey-weighted shares so that `high_share` of the
    represented child population (not of the sample) lands in the high tier.

    Args:
        probability: Predicted risk.
        weight: Survey expansion factors.
        high_share: Population share the programme can visit first.
        medium_share: Next population share, for lighter follow-up.

    Returns:
        "high", "medium" or "low" per child.

    Raises:
        ValueError: If the shares are not in (0, 1) or add up to 1 or more.
    """
    if not (0 < high_share < 1 and 0 < medium_share < 1):
        raise ValueError("Tier shares must be between 0 and 1")
    if high_share + medium_share >= 1:
        raise ValueError("High and medium shares must leave room for a low tier")

    order = probability.sort_values(ascending=False).index
    cumulative_share = weight.loc[order].cumsum() / weight.sum()
    tiers = pd.Series("low", index=order)
    tiers[cumulative_share <= high_share + medium_share] = "medium"
    tiers[cumulative_share <= high_share] = "high"
    return tiers.reindex(probability.index)


def group_report(frame: pd.DataFrame, probability: pd.Series, tiers: pd.Series, attribute: str) -> pd.DataFrame:
    """Accuracy and allocation outcomes for each group of one attribute.

    Args:
        frame: Modelling frame with target and weights.
        probability: Out-of-fold probabilities.
        tiers: Output of `assign_risk_tiers`.
        attribute: Column defining the groups (e.g. "ethnicity").

    Returns:
        Per group: children, observed and predicted prevalence, AUC, share of
        children placed in the high tier, and recall (share of the group's
        stunted children that the high tier reaches).
    """
    rows = []
    for group_value, group in frame.groupby(attribute):
        target = group[TARGET_COLUMN]
        weight = group[WEIGHT_COLUMN]
        group_probability = probability.loc[group.index]
        in_high_tier = (tiers.loc[group.index] == "high").astype(float)
        stunted = target == 1
        rows.append(
            {
                "attribute": attribute,
                "group": group_value,
                "children": len(group),
                "observed_prevalence": np.average(target, weights=weight),
                "predicted_prevalence": np.average(group_probability, weights=weight),
                "auc": (
                    roc_auc_score(target, group_probability, sample_weight=weight) if target.nunique() == 2 else np.nan
                ),
                "high_tier_share": np.average(in_high_tier, weights=weight),
                "high_tier_recall": (
                    np.average(in_high_tier[stunted], weights=weight[stunted]) if stunted.any() else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)
