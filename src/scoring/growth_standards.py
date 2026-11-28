"""WHO Child Growth Standards: height-for-age z-scores with the LMS method.

The WHO (2006) standards describe, for every sex and day of age, the
distribution of length/height with three parameters: L (Box-Cox power),
M (median) and S (coefficient of variation). A measurement y becomes a
z-score as ((y / M) ** L - 1) / (L * S).
"""

import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from src.scoring.settings import (
    HTTP_TIMEOUT_SECONDS,
    LENGTH_TO_HEIGHT_AGE_DAYS,
    MAX_AGE_DAYS,
    STANDING_VS_LYING_OFFSET_CM,
    WHO_HEIGHT_FOR_AGE_URL,
)
from src.utils.resilience import CircuitOpenError, call_external

LMS_COLUMNS = {"sex", "age", "l", "m", "s"}
# WHO tables code sex as 1 = male, 2 = female
WHO_SEX_CODES = {"Hombre": 1, "Mujer": 2}


def fetch_height_for_age_table(cache_dir: Path) -> Path:
    """Downloads the WHO length/height-for-age LMS table once and caches it.

    Args:
        cache_dir: Directory where the table is stored between runs.

    Returns:
        Path to the cached tab-separated table.

    Raises:
        ConnectionError: If the download keeps failing.
    """
    table_path = cache_dir / "who_length_height_for_age.txt"
    if table_path.is_file():
        return table_path

    def download() -> bytes:
        with urllib.request.urlopen(WHO_HEIGHT_FOR_AGE_URL, timeout=HTTP_TIMEOUT_SECONDS) as response:
            content: bytes = response.read()
            return content

    try:
        content = call_external(
            "http:who-anthro",
            download,
            lambda exc: isinstance(exc, urllib.error.URLError | TimeoutError),
        )
    except (urllib.error.URLError, TimeoutError, CircuitOpenError) as error:
        raise ConnectionError(
            f"Could not download the WHO table from {WHO_HEIGHT_FOR_AGE_URL}; " f"place it manually at {table_path}"
        ) from error

    cache_dir.mkdir(parents=True, exist_ok=True)
    table_path.write_bytes(content)
    logger.info("Downloaded WHO height-for-age table to {}", table_path)
    return table_path


def load_height_for_age_table(table_path: Path) -> pd.DataFrame:
    """Reads and validates the WHO LMS table.

    Args:
        table_path: Tab-separated file with columns sex, age, l, m, s.

    Returns:
        LMS parameters indexed by (sex, age_days).

    Raises:
        ValueError: If columns are missing or the age range is incomplete.
    """
    lms_table = pd.read_csv(table_path, sep="\t")
    missing_columns = LMS_COLUMNS - set(lms_table.columns)
    if missing_columns:
        raise ValueError(f"WHO table is missing columns {sorted(missing_columns)}")

    expected_rows = 2 * (MAX_AGE_DAYS + 1)
    if len(lms_table) != expected_rows:
        raise ValueError(
            f"WHO table has {len(lms_table)} rows, expected {expected_rows} " f"(two sexes, days 0 to {MAX_AGE_DAYS})"
        )

    indexed_table: pd.DataFrame = (
        lms_table.rename(columns={"age": "age_days"}).set_index(["sex", "age_days"])[["l", "m", "s"]].sort_index()
    )
    return indexed_table


def height_for_age_z(measurements: pd.DataFrame, lms_table: pd.DataFrame) -> pd.Series:
    """Computes WHO height-for-age z-scores (HAZ).

    Children under 731 days are referenced against the length (lying) curve
    and older children against the height (standing) curve. When a child was
    measured in the other position, WHO's 0.7 cm correction is applied first.

    Args:
        measurements: Columns `sex` ("Hombre"/"Mujer"), `age_days` (float),
            `stature_cm` (float) and `measured_lying` (bool).
        lms_table: Output of `load_height_for_age_table`.

    Returns:
        HAZ aligned with `measurements.index`; NaN where age, sex or stature is
        missing or the age is outside the WHO table range.

    Raises:
        ValueError: If a required column is missing.
    """
    required_columns = {"sex", "age_days", "stature_cm", "measured_lying"}
    missing_columns = required_columns - set(measurements.columns)
    if missing_columns:
        raise ValueError(f"Missing measurement columns: {sorted(missing_columns)}")

    age_days = np.round(measurements["age_days"])
    is_length_age = age_days < LENGTH_TO_HEIGHT_AGE_DAYS
    measured_lying = measurements["measured_lying"].astype(bool)

    stature_cm = measurements["stature_cm"].astype(float).copy()
    stature_cm[is_length_age & ~measured_lying] += STANDING_VS_LYING_OFFSET_CM
    stature_cm[~is_length_age & measured_lying] -= STANDING_VS_LYING_OFFSET_CM

    lookup_keys = pd.MultiIndex.from_arrays(
        [measurements["sex"].map(WHO_SEX_CODES), age_days],
        names=["sex", "age_days"],
    )
    lms_values = lms_table.reindex(lookup_keys)

    box_cox_power = lms_values["l"].to_numpy()
    median_cm = lms_values["m"].to_numpy()
    variation = lms_values["s"].to_numpy()
    z_scores = ((stature_cm.to_numpy() / median_cm) ** box_cox_power - 1) / (box_cox_power * variation)
    return pd.Series(z_scores, index=measurements.index, name="height_for_age_z")
