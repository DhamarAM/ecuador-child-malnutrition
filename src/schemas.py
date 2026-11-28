"""Data shapes shared by ingestion, retrieval, the agent and the API.

Request models forbid unknown fields and bound every string and number: they are
the validation boundary for anything a caller sends. None of them carries a
name, ID number or address; a household is described only by the answers the
scorecard needs.
"""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Base for request and LLM-output models: unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")


# --- Policy documents -------------------------------------------------------


class DocumentChunk(BaseModel):
    """A ~400-word piece of a policy document, ready to embed."""

    document: str
    chunk_index: int
    page_start: int
    text: str


class RetrievedChunk(DocumentChunk):
    """A chunk returned by a semantic search, with its cosine distance."""

    distance: float


class AnswerResult(BaseModel):
    """A grounded answer plus the chunks it cites as ``[S1]``, ``[S2]``..."""

    answer: str
    sources: list[RetrievedChunk]
    provider: str


# --- Intervention catalogue (structured extraction) -------------------------


class RiskTier(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Intervention(StrictModel):
    """One service of the national plan, as extracted by the LLM."""

    service: str = Field(description="Name of the service, copied from the document in Spanish")
    target_group: str = Field(description="Who receives it, e.g. children under 2, pregnant women")
    tier: RiskTier = Field(description="Risk tier whose package includes the service")
    page: int = Field(description="Page of the document where the service is listed")


class InterventionCatalogue(StrictModel):
    """Every service the extraction found in one document."""

    interventions: list[Intervention]


# --- Household scoring and visit sheet --------------------------------------


class HouseholdAnswers(StrictModel):
    """What a social worker records in a home visit, before measuring the child.

    Category values follow the ENDI survey labels; numeric ranges are bounded to
    reject impossible inputs at the boundary.
    """

    area: str = Field(max_length=20)
    region: str = Field(max_length=20)
    province: str = Field(max_length=40)
    prioritized_parish: str = Field(max_length=20)
    ethnicity: str = Field(max_length=30)
    sex: str = Field(max_length=10)
    civil_registry: str = Field(max_length=10)
    father_in_household: str = Field(max_length=10)
    mother_in_household: str = Field(max_length=10)
    income_quintile: str = Field(max_length=15)
    income_poverty: str = Field(max_length=30)
    unmet_basic_needs_poverty: str = Field(max_length=30)
    receives_human_development_bonus: str = Field(max_length=10)
    receives_1000_days_bonus: str = Field(max_length=10)
    age_months: float = Field(ge=0, le=60)
    altitude_m: float = Field(ge=0, le=5000)
    mother_education: float | None = Field(default=None, ge=0, le=6)
    household_size: int = Field(ge=1, le=30)
    children_under_five: int = Field(ge=0, le=15)
    log_income_per_capita: float = Field(ge=0, le=15)


class RiskFactor(BaseModel):
    """One answer and the points it adds to the score."""

    feature: str
    level: str
    points: float


class HouseholdScore(BaseModel):
    """Scorecard result for one household."""

    score: float
    tier: RiskTier
    top_factors: list[RiskFactor]


class VisitSheetFactor(StrictModel):
    """A risk factor as the LLM explains it."""

    feature: str
    points: float
    explanation: str


class VisitSheetService(StrictModel):
    """A recommended service with the source excerpt that supports it."""

    service: str
    source: str = Field(description="Citation tag of the supporting excerpt, e.g. S2")


class VisitSheet(StrictModel):
    """The sheet the LLM writes for the social worker, in Spanish."""

    summary: str
    risk_factors: list[VisitSheetFactor]
    services: list[VisitSheetService]


class VerificationIssue(BaseModel):
    """A claim in the visit sheet that the data or the sources do not support."""

    kind: str
    detail: str


class VisitSheetResult(BaseModel):
    """Score, generated sheet and the faithfulness check of the sheet."""

    household: HouseholdScore
    sheet: VisitSheet
    sources: list[RetrievedChunk]
    issues: list[VerificationIssue]
    provider: str

    @property
    def is_faithful(self) -> bool:
        return not self.issues


# --- API requests -----------------------------------------------------------


class AskRequest(StrictModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=6, ge=1, le=12)
