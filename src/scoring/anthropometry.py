"""Turns raw ENDI measurements into the stunting outcome.

Chronic child malnutrition (stunting) is a height-for-age z-score below -2
against the WHO standards, the definition INEC uses for its official figures.
"""

import numpy as np
import pandas as pd
from loguru import logger

from src.scoring.growth_standards import height_for_age_z
from src.scoring.settings import (
    PLAUSIBLE_HAZ_LIMIT,
    STUNTING_Z_THRESHOLD,
    UNDER_FIVE_AGE_DAYS,
    UNDER_TWO_AGE_DAYS,
)


def consolidate_repeated_measurements(first: pd.Series, second: pd.Series, third: pd.Series) -> pd.Series:
    """Combines up to three repeated readings of the same measurement.

    ENDI field staff take two readings and a third only when the first two
    disagree; the third reading exists to arbitrate, so the result is the mean
    of the two closest readings, or the mean of whatever is available.

    Args:
        first: First reading.
        second: Second reading.
        third: Third reading, mostly null.

    Returns:
        Consolidated value per row; NaN when no reading exists.
    """
    readings_frame = pd.concat([first, second, third], axis=1).astype(float)
    # DataFrame.mean skips NaN and yields NaN when a row has no readings at all
    consolidated = readings_frame.mean(axis=1).to_numpy()
    readings = readings_frame.to_numpy()

    has_three = ~np.isnan(readings).any(axis=1)
    if has_three.any():
        triples = readings[has_three]
        pair_indices = [(0, 1), (0, 2), (1, 2)]
        gaps = np.column_stack([np.abs(triples[:, i] - triples[:, j]) for i, j in pair_indices])
        closest_pair = gaps.argmin(axis=1)
        pair_means = np.column_stack([(triples[:, i] + triples[:, j]) / 2 for i, j in pair_indices])
        consolidated[has_three] = pair_means[np.arange(len(triples)), closest_pair]

    return pd.Series(consolidated, index=first.index)


def build_child_outcomes(survey: pd.DataFrame, lms_table: pd.DataFrame) -> pd.DataFrame:
    """Selects measured children under five and computes stunting.

    Args:
        survey: Output of `data_loading.load_survey`.
        lms_table: Output of `growth_standards.load_height_for_age_table`.

    Returns:
        One row per measured child under five with `stature_cm`,
        `measured_lying`, `height_for_age_z`, `is_plausible`, `is_stunted`
        (float, NaN when implausible) and `is_under_two`.

    Raises:
        ValueError: If no measured children are found.
    """
    is_child = survey["age_days"] < UNDER_FIVE_AGE_DAYS
    was_measured = survey["was_measured"].astype(str) == "Si"
    children: pd.DataFrame = survey.loc[is_child & was_measured].copy()
    if children.empty:
        raise ValueError("No measured children under five in the survey")

    length_cm = consolidate_repeated_measurements(
        children["length_cm_1"], children["length_cm_2"], children["length_cm_3"]
    )
    height_cm = consolidate_repeated_measurements(
        children["height_cm_1"], children["height_cm_2"], children["height_cm_3"]
    )
    # Weight is not part of the outcome; it is kept only to reproduce the 2023
    # model, which used it as a predictor
    children["weight_kg"] = consolidate_repeated_measurements(
        children["weight_kg_1"], children["weight_kg_2"], children["weight_kg_3"]
    )
    children["measured_lying"] = length_cm.notna()
    children["stature_cm"] = length_cm.fillna(height_cm)
    children["height_for_age_z"] = height_for_age_z(children, lms_table)

    haz = children["height_for_age_z"]
    children["is_plausible"] = haz.abs() <= PLAUSIBLE_HAZ_LIMIT
    children["is_stunted"] = np.where(children["is_plausible"], (haz < STUNTING_Z_THRESHOLD).astype(float), np.nan)
    children["is_under_two"] = children["age_days"] <= UNDER_TWO_AGE_DAYS

    excluded = int((~children["is_plausible"]).sum())
    logger.info(
        "Built outcomes for {} children; {} excluded as missing or implausible",
        len(children),
        excluded,
    )
    return children


def weighted_prevalence(children: pd.DataFrame, mask: pd.Series | None = None) -> float:
    """Survey-weighted stunting prevalence among plausible measurements.

    Args:
        children: Output of `build_child_outcomes`.
        mask: Optional boolean filter, e.g. `children["is_under_two"]`.

    Returns:
        Prevalence in [0, 1], or NaN if the filtered group is empty.
    """
    selected = children["is_plausible"]
    if mask is not None:
        selected = selected & mask
    group = children.loc[selected]
    if group.empty:
        return float("nan")
    return float(np.average(group["is_stunted"], weights=group["survey_weight"]))
