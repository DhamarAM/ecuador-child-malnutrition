"""Loads the ENDI person-level file and maps it to an English schema."""

import io
from pathlib import Path

import pandas as pd
from loguru import logger

from src.scoring.settings import INCOME_COLUMNS, SURVEY_COLUMNS


def load_survey(survey_path: Path) -> pd.DataFrame:
    """Reads the ENDI person file from a local path (see ``read_survey``).

    Raises:
        FileNotFoundError: If `survey_path` does not exist.
    """
    if not survey_path.is_file():
        raise FileNotFoundError(
            f"Survey file not found at {survey_path}. Download the ENDI microdata " "from INEC (see data/README.md)."
        )
    return read_survey(survey_path.read_bytes())


def read_survey(survey_bytes: bytes) -> pd.DataFrame:
    """Reads the ENDI person file (Stata format) with English column names.

    Only the columns used by the pipeline are read, which keeps memory low and
    avoids carrying unrelated personal information through the analysis. Takes
    bytes so the file can come from GCS, S3 or a local folder alike.

    Args:
        survey_bytes: Content of `BDD_ENDI_R1_f1_personas.dta` as published by INEC.

    Returns:
        One row per surveyed person, columns renamed per `SURVEY_COLUMNS` and
        `INCOME_COLUMNS`; categorical answers kept as pandas categoricals.

    Raises:
        ValueError: If expected columns are missing or the file is empty.
    """
    raw_columns = list(SURVEY_COLUMNS) + list(INCOME_COLUMNS)
    try:
        survey = pd.read_stata(io.BytesIO(survey_bytes), columns=raw_columns)
    except ValueError as error:
        raise ValueError(f"The survey file does not have the expected ENDI round 1 schema: {error}") from error

    validate_survey(survey, raw_columns)
    survey = survey.rename(columns={**SURVEY_COLUMNS, **INCOME_COLUMNS})
    survey["person_number"] = pd.to_numeric(survey["person_number"], errors="coerce")
    logger.info(
        "Loaded {} persons from {} households",
        len(survey),
        survey["household_id"].nunique(),
    )
    return survey


def validate_survey(survey: pd.DataFrame, required_columns: list[str]) -> None:
    """Checks that the survey has rows, the expected columns and valid keys.

    Args:
        survey: Raw survey frame, before renaming.
        required_columns: Raw ENDI column names the pipeline depends on.

    Raises:
        ValueError: If the frame is empty, columns are missing, or household
            identifiers or survey weights contain nulls.
    """
    if survey.empty:
        raise ValueError("Survey file has no rows; check the downloaded file")

    missing_columns = set(required_columns) - set(survey.columns)
    if missing_columns:
        raise ValueError(f"Missing ENDI columns: {sorted(missing_columns)}")

    for key_column in ("id_hogar", "fexp"):
        null_count = int(survey[key_column].isna().sum())
        if null_count:
            raise ValueError(f"{null_count} rows have no value in {key_column}")
