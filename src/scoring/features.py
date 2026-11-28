"""Builds child-level risk factors from the household roster.

Every feature is something a social worker can learn in a home visit before
any child is weighed or measured.
"""

import numpy as np
import pandas as pd
from loguru import logger

from src.scoring.settings import (
    CATEGORICAL_FEATURES,
    EDUCATION_LEVEL_ORDER,
    INCOME_COLUMNS,
    NUMERIC_FEATURES,
    UNDER_FIVE_AGE_DAYS,
)

DAYS_PER_MONTH = 30.4375
MISSING_CATEGORY = "missing"
HOUSEHOLD_FLAG_COLUMNS = [
    "receives_human_development_bonus",
    "receives_1000_days_bonus",
]


def _household_aggregates(survey: pd.DataFrame) -> pd.DataFrame:
    """Household size, young children, income per capita and cash transfers."""
    income_columns = list(INCOME_COLUMNS.values())
    persons = survey[["household_id", "age_days", *income_columns]].copy()
    persons["total_income"] = persons[income_columns].fillna(0).sum(axis=1)
    persons["is_under_five"] = persons["age_days"] < UNDER_FIVE_AGE_DAYS

    households = persons.groupby("household_id", observed=True).agg(
        household_size=("household_id", "size"),
        children_under_five=("is_under_five", "sum"),
        household_income=("total_income", "sum"),
    )
    households["log_income_per_capita"] = np.log1p(households["household_income"] / households["household_size"])

    # A transfer reaches the whole household, whoever in it declared receiving it
    for flag_column in HOUSEHOLD_FLAG_COLUMNS:
        receives = survey[flag_column].astype(str) == "Si"
        households[flag_column] = receives.groupby(survey["household_id"]).any().map({True: "Si", False: "No"})

    aggregates: pd.DataFrame = households.drop(columns="household_income")
    return aggregates


def _mother_education(survey: pd.DataFrame, children: pd.DataFrame) -> pd.Series:
    """Ordinal education of each child's mother when she lives in the household."""
    education_scores = survey["education_level"].astype(str).map(EDUCATION_LEVEL_ORDER)
    mothers = pd.Series(
        education_scores.to_numpy(),
        index=pd.MultiIndex.from_arrays([survey["household_id"], survey["person_number"]]),
    )
    mothers = mothers[~mothers.index.duplicated()]
    child_keys = pd.MultiIndex.from_arrays([children["household_id"], children["mother_person_number"]])
    return pd.Series(mothers.reindex(child_keys).to_numpy(), index=children.index, dtype=float)


def build_features(survey: pd.DataFrame, children: pd.DataFrame) -> pd.DataFrame:
    """Adds the model features to the child-level outcome frame.

    Args:
        survey: Every surveyed person (output of `data_loading.load_survey`).
        children: Measured children (output of `anthropometry.build_child_outcomes`).

    Returns:
        `children` restricted to plausible measurements, with every column in
        `CATEGORICAL_FEATURES` (strings, "missing" for nulls) and
        `NUMERIC_FEATURES` (floats, NaN allowed).

    Raises:
        ValueError: If `children` is empty or lacks the outcome columns.
    """
    if children.empty:
        raise ValueError("No children to build features for")
    if not {"is_stunted", "is_plausible"} <= set(children.columns):
        raise ValueError("children must come from build_child_outcomes")

    modelling_frame: pd.DataFrame = children.loc[children["is_plausible"]].copy()
    modelling_frame = modelling_frame.drop(columns=HOUSEHOLD_FLAG_COLUMNS).join(
        _household_aggregates(survey), on="household_id"
    )
    modelling_frame["age_months"] = modelling_frame["age_days"] / DAYS_PER_MONTH
    modelling_frame["mother_education"] = _mother_education(survey, modelling_frame)

    for column in CATEGORICAL_FEATURES:
        is_missing = modelling_frame[column].isna()
        modelling_frame[column] = modelling_frame[column].astype(str).mask(is_missing, MISSING_CATEGORY)
    for column in NUMERIC_FEATURES:
        modelling_frame[column] = pd.to_numeric(modelling_frame[column], errors="coerce")

    logger.info(
        "Built {} features for {} children",
        len(CATEGORICAL_FEATURES) + len(NUMERIC_FEATURES),
        len(modelling_frame),
    )
    return modelling_frame
