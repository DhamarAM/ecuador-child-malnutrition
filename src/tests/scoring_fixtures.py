"""Synthetic ENDI-shaped data; no real survey records are used in tests."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.scoring.settings import INCOME_COLUMNS, MAX_AGE_DAYS, SURVEY_COLUMNS

SYNTHETIC_LMS_S = 0.04


def synthetic_median_cm(age_days: np.ndarray | float) -> np.ndarray:
    """Median stature of the synthetic growth reference."""
    return 50.0 + 0.03 * np.asarray(age_days, dtype=float)


@pytest.fixture
def lms_table_path(tmp_path: Path) -> Path:
    """A WHO-shaped LMS table with L = 1 and a linear median."""
    ages = np.arange(MAX_AGE_DAYS + 1)
    rows = [
        pd.DataFrame(
            {
                "sex": sex,
                "age": ages,
                "l": 1.0,
                "m": synthetic_median_cm(ages),
                "s": SYNTHETIC_LMS_S,
                "loh": np.where(ages < 731, "L", "H"),
            }
        )
        for sex in (1, 2)
    ]
    table_path = tmp_path / "who_length_height_for_age.txt"
    pd.concat(rows).to_csv(table_path, sep="\t", index=False)
    return table_path


def _person(household: int, number: int, **values: object) -> dict[str, object]:
    base: dict[str, object] = dict.fromkeys([*SURVEY_COLUMNS, *INCOME_COLUMNS], np.nan)
    base.update(
        {
            "id_upm": f"upm{household // 3:03d}",
            "id_hogar": f"hh{household:04d}",
            "persona": f"{number:02d}",
            "fexp": 1.0,
            "area": "Rural" if household % 2 else "Urbano",
            "region": "Sierra" if household % 3 else "Costa",
            "prov": "Chimborazo" if household % 2 else "Guayas",
            "parr_pri": "Priorizadas" if household % 4 == 0 else "No priorizadas",
            "etnia": "Indígena" if household % 5 == 0 else "Mestiza/o",
            "altitud": 2800 if household % 2 else 10,
            "f1_s1_5": "Si",
            "f1_s1_11": "Si",
            "f1_s1_12": "Si",
            "quintil": f"Quintil {household % 5 + 1}",
            "pobreza": "Pobreza por ingresos" if household % 2 else "No pobreza por ingresos",
            "nbi_1": "Pobreza por NBI" if household % 2 else "No pobreza por NBI",
            "f1_s2_21": "No",
            "f1_s2_25": "No",
        }
    )
    base.update(values)
    return base


def build_raw_survey(n_households: int = 90, seed: int = 7) -> pd.DataFrame:
    """Households with a mother and one child under five, in raw ENDI columns.

    Rural households have shorter children so the models find a real signal.
    """
    rng = np.random.default_rng(seed)
    persons = []
    for household in range(n_households):
        persons.append(
            _person(
                household,
                1,
                edaddias=9000.0,
                f1_s1_2="Mujer",
                f1_s1_15_1="Primaria" if household % 2 else "Bachillerato",
                f1_s2_12=float(rng.integers(100, 900)),
                f1_s2_21="Si" if household % 2 else "No",
            )
        )
        age_days = float(rng.integers(30, 1800))
        z_score = rng.normal(-1.6 if household % 2 else -0.6, 1.0)
        stature = synthetic_median_cm(age_days) * (1 + SYNTHETIC_LMS_S * z_score)
        lying = age_days < 731
        persons.append(
            _person(
                household,
                2,
                edaddias=age_days,
                f1_s1_2="Hombre" if household % 3 else "Mujer",
                f1_s1_12_1=1.0,
                f1_s1_15_1="Ninguno",
                f1_s5_1="Si",
                f1_s5_4_1=10.0,
                f1_s5_4_2=10.2,
                f1_s5_5_1=stature if lying else np.nan,
                f1_s5_5_2=stature if lying else np.nan,
                f1_s5_6_1=np.nan if lying else stature,
                f1_s5_6_2=np.nan if lying else stature,
            )
        )
    return pd.DataFrame(persons)


@pytest.fixture
def raw_survey() -> pd.DataFrame:
    """Synthetic survey with raw ENDI column names."""
    return build_raw_survey()


@pytest.fixture
def survey(raw_survey: pd.DataFrame) -> pd.DataFrame:
    """Synthetic survey with the English schema produced by load_survey."""
    renamed = raw_survey.rename(columns={**SURVEY_COLUMNS, **INCOME_COLUMNS})
    renamed["person_number"] = pd.to_numeric(renamed["person_number"])
    return renamed
