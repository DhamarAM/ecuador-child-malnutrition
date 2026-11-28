"""Project-wide constants: paths, survey schema and modelling choices."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SURVEY_PATH = PROJECT_ROOT / "data" / "raw" / "BDD_ENDI_R1_f1_personas.dta"
DEFAULT_SHAPEFILE_PATH = PROJECT_ROOT / "data" / "raw" / "shapefiles" / "ec_province.shp"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "external"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

# WHO Child Growth Standards (2006), length/height-for-age LMS parameters by day of
# age. Pinned to a commit of WHO's own `anthro` package so results are reproducible.
WHO_HEIGHT_FOR_AGE_URL = (
    "https://raw.githubusercontent.com/WorldHealthOrganization/anthro/"
    "8b30b3581e93bc4efaab0ef3deaf40c1d993ea88/"
    "data-raw/growthstandards/lenanthro.txt"
)
HTTP_TIMEOUT_SECONDS = 30
HTTP_MAX_ATTEMPTS = 3

# WHO tables cover days 0 to 1826 (60 months); children are measured lying down (length)
# before 731 days and standing (height) afterwards.
MAX_AGE_DAYS = 1826
LENGTH_TO_HEIGHT_AGE_DAYS = 731
STANDING_VS_LYING_OFFSET_CM = 0.7
STUNTING_Z_THRESHOLD = -2.0
# WHO flags height-for-age z-scores outside [-6, 6] as biologically implausible
PLAUSIBLE_HAZ_LIMIT = 6.0
UNDER_TWO_AGE_DAYS = 730
UNDER_FIVE_AGE_DAYS = 1826  # 60 months of 30.4375 days

# Raw ENDI column -> English name used throughout the code
SURVEY_COLUMNS: dict[str, str] = {
    "id_upm": "psu_id",
    "id_hogar": "household_id",
    "persona": "person_number",
    "fexp": "survey_weight",
    "area": "area",
    "region": "region",
    "prov": "province",
    "parr_pri": "prioritized_parish",
    "etnia": "ethnicity",
    "altitud": "altitude_m",
    "edaddias": "age_days",
    "f1_s1_2": "sex",
    "f1_s1_5": "civil_registry",
    "f1_s1_11": "father_in_household",
    "f1_s1_12": "mother_in_household",
    "f1_s1_12_1": "mother_person_number",
    "f1_s1_15_1": "education_level",
    "quintil": "income_quintile",
    "pobreza": "income_poverty",
    "nbi_1": "unmet_basic_needs_poverty",
    "f1_s2_21": "receives_human_development_bonus",
    "f1_s2_25": "receives_1000_days_bonus",
    "f1_s5_1": "was_measured",
    "f1_s5_4_1": "weight_kg_1",
    "f1_s5_4_2": "weight_kg_2",
    "f1_s5_4_3": "weight_kg_3",
    "f1_s5_5_1": "length_cm_1",
    "f1_s5_5_2": "length_cm_2",
    "f1_s5_5_3": "length_cm_3",
    "f1_s5_6_1": "height_cm_1",
    "f1_s5_6_2": "height_cm_2",
    "f1_s5_6_3": "height_cm_3",
}

# Every income source reported per person; summed per household
INCOME_COLUMNS: dict[str, str] = {
    "f1_s2_9": "income_self_employment",
    "f1_s2_12": "income_salary",
    "f1_s2_15": "income_secondary_job",
    "f1_s2_17_2": "income_interest_rent",
    "f1_s2_18_2": "income_pension",
    "f1_s2_19_2": "income_donations",
    "f1_s2_20_2": "income_remittances",
    "f1_s2_22": "income_human_development_bonus",
    "f1_s2_24": "income_disability_bonus",
    "f1_s2_26": "income_1000_days_bonus",
}

# Ordinal scale for the highest education level reached (ENDI category labels)
EDUCATION_LEVEL_ORDER: dict[str, int] = {
    "Ninguno": 0,
    "Centro de desarrollo infantil/Creciendo con nuestros hijos/Guardería": 0,
    "Educación Inicial/Preescolar/SAFPI": 0,
    "Alfabetización (EBJA)": 1,
    "Primaria": 2,
    "Educación General Básica (EGB)": 2,
    "Secundaria": 3,
    "Bachillerato": 3,
    "Ciclo Postbachillerato (no superior)": 4,
    "Educación Técnica o Tecnológica Superior " "(institutos superiores técnicos y tecnológicos)": 4,
    "Educación Superior (universidades, escuelas politécnicas)": 5,
    "Maestría/Especialización": 6,
    "PHD/Doctorado": 6,
}

# Features available to a social worker *before* a child is weighed or measured.
# Anthropometry is deliberately excluded: using it to predict a target derived
# from anthropometry was the main flaw of the 2023 version.
CATEGORICAL_FEATURES: list[str] = [
    "area",
    "region",
    "province",
    "prioritized_parish",
    "ethnicity",
    "sex",
    "civil_registry",
    "father_in_household",
    "mother_in_household",
    "income_quintile",
    "income_poverty",
    "unmet_basic_needs_poverty",
    "receives_human_development_bonus",
    "receives_1000_days_bonus",
]
NUMERIC_FEATURES: list[str] = [
    "age_months",
    "altitude_m",
    "mother_education",
    "household_size",
    "children_under_five",
    "log_income_per_capita",
]
PROTECTED_ATTRIBUTES: list[str] = ["ethnicity", "area", "region", "sex"]

# Policy capacity: share of children the programme can prioritise
HIGH_RISK_SHARE = 0.20
MEDIUM_RISK_SHARE = 0.30
CROSS_VALIDATION_FOLDS = 5
RANDOM_SEED = 2023
