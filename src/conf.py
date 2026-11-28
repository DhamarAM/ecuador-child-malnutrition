import inject
from decouple import config
from pydantic import BaseModel, field_validator

from src.interfaces import EmbeddingClient, LLMClient, StorageHandler, VectorStore
from src.utils.logger_config import configure_logger
from src.utils.secret_manager import set_env_vars_from_gcp_secret_manager

STORAGE_BACKENDS = ("gcs", "s3", "local")
LLM_PROVIDERS = ("vertex", "openai", "claude")
EMBEDDING_PROVIDERS = ("vertex", "openai")
VECTOR_BACKENDS = ("pgvector", "memory")


class Configuration(BaseModel):
    # Meta configuration (drives secret loading)
    ENVIRONMENT: str
    GCP_PROJECT_ID: str | None = None
    GCP_SECRET_NAME: str | None = None
    GCP_SECRET_VERSION: str | None = None
    GCP_REGION: str = "us-central1"

    # Storage: one bucket organised by prefix. ``documents/`` holds the public
    # policy PDFs, ``survey/`` the ENDI microdata and ``artifacts/`` what the job
    # produces (scorecard, intervention catalogue). GCS on Google Cloud, S3 on AWS,
    # a local folder for development.
    STORAGE_BACKEND: str = "local"
    STORAGE_BUCKET: str = ""
    LOCAL_STORAGE_ROOT: str = "data/storage"
    AWS_REGION: str = "us-east-1"
    # Optional: without them boto3 uses the instance or task role (preferred on AWS)
    AWS_ACCESS_KEY: str | None = None
    AWS_SECRET_KEY: str | None = None
    DOCUMENTS_PREFIX: str = "documents/"
    SURVEY_KEY: str = "survey/BDD_ENDI_R1_f1_personas.dta"
    ARTIFACTS_PREFIX: str = "artifacts/"

    # LLM and embeddings: one provider is active at a time, chosen per deployment
    LLM_PROVIDER: str = "vertex"
    GEMINI_MODEL: str = "gemini-2.5-pro"
    # Global endpoint for generation: higher token-per-minute quota than a region
    GEMINI_LOCATION: str = "global"
    OPENAI_MODEL: str = "gpt-4.1"
    OPENAI_API_KEY: str | None = None
    CLAUDE_MODEL: str = "claude-opus-5-5"
    ANTHROPIC_API_KEY: str | None = None
    EMBEDDING_PROVIDER: str = "vertex"
    EMBEDDING_MODEL: str = "text-multilingual-embedding-002"
    EMBEDDING_DIMENSIONS: int = 768

    # Vector store: Cloud SQL + pgvector in the cloud, memory for development
    VECTOR_BACKEND: str = "memory"
    CLOUD_SQL_INSTANCE: str | None = None
    DB_NAME: str | None = None
    DB_USER: str | None = None
    DB_PASS: str | None = None

    # API access: identities come from the IAP-signed JWT; roles from this
    # allowlist (JSON object email -> role), kept in Secret Manager.
    IAP_AUDIENCE: str | None = None
    ACCESS_ROLES: str = "{}"
    CORS_ALLOWED_ORIGINS: str = ""
    RATE_LIMIT_PER_MINUTE: int = 30

    @field_validator("STORAGE_BACKEND")
    @classmethod
    def _check_storage(cls, value: str) -> str:
        return _one_of("STORAGE_BACKEND", value, STORAGE_BACKENDS)

    @field_validator("LLM_PROVIDER")
    @classmethod
    def _check_llm(cls, value: str) -> str:
        return _one_of("LLM_PROVIDER", value, LLM_PROVIDERS)

    @field_validator("EMBEDDING_PROVIDER")
    @classmethod
    def _check_embeddings(cls, value: str) -> str:
        return _one_of("EMBEDDING_PROVIDER", value, EMBEDDING_PROVIDERS)

    @field_validator("VECTOR_BACKEND")
    @classmethod
    def _check_vectors(cls, value: str) -> str:
        return _one_of("VECTOR_BACKEND", value, VECTOR_BACKENDS)

    def require(self, *names: str) -> None:
        """Fail at startup, not at the first request, when a needed value is missing.

        Raises:
            ValueError: Naming every missing setting (names only, never values).
        """
        missing = [name for name in names if not getattr(self, name)]
        if missing:
            raise ValueError(f"Missing configuration: {', '.join(missing)}")


def _one_of(name: str, value: str, allowed: tuple[str, ...]) -> str:
    normalized = value.strip().lower()
    if normalized not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    return normalized


def manage_configuration_secrets(
    environment: str, project_id: str | None, secret_name: str | None, secret_version: str | None
) -> None:
    if environment == "local":
        print("Local Configuration. Loading from .env file")
    elif environment in ["staging", "production"]:
        if not project_id or not secret_name:
            raise ValueError("GCP_PROJECT_ID and GCP_SECRET_NAME are required outside local")
        print(f"{environment} Configuration. Loading from secret manager")
        set_env_vars_from_gcp_secret_manager(project_id, secret_name, secret_version)
    else:
        raise ValueError(f"Invalid ENVIRONMENT: {environment}")


def load_configuration() -> Configuration:
    # Meta configuration first, then the secret, so every value below is available
    # whether it comes from .env or from Secret Manager
    environment = config("ENVIRONMENT", default="local")
    project_id = config("GCP_PROJECT_ID", default=None)
    secret_name = config("GCP_SECRET_NAME", default=None)
    secret_version = config("GCP_SECRET_VERSION", default=None)

    if environment != "local":
        configure_logger()

    manage_configuration_secrets(environment, project_id, secret_name, secret_version)

    values = {name: config(name, default=None) for name in Configuration.model_fields}
    values["ENVIRONMENT"] = environment
    configuration = Configuration(**{key: value for key, value in values.items() if value is not None})
    _validate_dependencies(configuration)
    return configuration


def _validate_dependencies(configuration: Configuration) -> None:
    """Check that every setting the selected backends need is present."""
    if configuration.STORAGE_BACKEND in ("gcs", "s3"):
        configuration.require("STORAGE_BUCKET")
    if configuration.LLM_PROVIDER == "vertex" or configuration.EMBEDDING_PROVIDER == "vertex":
        configuration.require("GCP_PROJECT_ID")
    if configuration.LLM_PROVIDER == "openai" or configuration.EMBEDDING_PROVIDER == "openai":
        configuration.require("OPENAI_API_KEY")
    if configuration.LLM_PROVIDER == "claude":
        configuration.require("ANTHROPIC_API_KEY")
    if configuration.VECTOR_BACKEND == "pgvector":
        configuration.require("CLOUD_SQL_INSTANCE", "DB_NAME", "DB_USER", "DB_PASS")
    if configuration.ENVIRONMENT != "local":
        configuration.require("IAP_AUDIENCE")


def build_storage(configuration: Configuration) -> StorageHandler:
    if configuration.STORAGE_BACKEND == "gcs":
        from src.implementations.cloud_storage import GCSStorageHandler

        return GCSStorageHandler(configuration.STORAGE_BUCKET, configuration.GCP_PROJECT_ID)
    if configuration.STORAGE_BACKEND == "s3":
        from src.implementations.cloud_storage import S3StorageHandler

        return S3StorageHandler(
            configuration.STORAGE_BUCKET,
            configuration.AWS_REGION,
            configuration.AWS_ACCESS_KEY,
            configuration.AWS_SECRET_KEY,
        )
    from src.implementations.local_storage import LocalStorageHandler

    return LocalStorageHandler(configuration.LOCAL_STORAGE_ROOT)


def build_llm(configuration: Configuration) -> LLMClient:
    if configuration.LLM_PROVIDER == "openai":
        from src.implementations.llm_openai import OpenAIChatClient

        return OpenAIChatClient(configuration.OPENAI_API_KEY or "", configuration.OPENAI_MODEL)
    if configuration.LLM_PROVIDER == "claude":
        from src.implementations.llm_claude import ClaudeClient

        return ClaudeClient(configuration.ANTHROPIC_API_KEY or "", configuration.CLAUDE_MODEL)
    from src.implementations.llm_vertex import VertexGeminiClient

    return VertexGeminiClient(
        configuration.GCP_PROJECT_ID or "", configuration.GEMINI_LOCATION, configuration.GEMINI_MODEL
    )


def build_embeddings(configuration: Configuration) -> EmbeddingClient:
    if configuration.EMBEDDING_PROVIDER == "openai":
        from src.implementations.llm_openai import OpenAIEmbeddingClient

        return OpenAIEmbeddingClient(
            configuration.OPENAI_API_KEY or "", configuration.EMBEDDING_MODEL, configuration.EMBEDDING_DIMENSIONS
        )
    from src.implementations.llm_vertex import VertexEmbeddingClient

    return VertexEmbeddingClient(
        configuration.GCP_PROJECT_ID or "",
        configuration.GCP_REGION,
        configuration.EMBEDDING_MODEL,
        configuration.EMBEDDING_DIMENSIONS,
    )


def build_vector_store(configuration: Configuration) -> VectorStore:
    if configuration.VECTOR_BACKEND == "pgvector":
        from src.implementations.vector_stores import PgVectorStore

        return PgVectorStore(
            configuration.CLOUD_SQL_INSTANCE or "",
            configuration.DB_NAME or "",
            configuration.DB_USER or "",
            configuration.DB_PASS or "",
        )
    from src.implementations.vector_stores import InMemoryVectorStore

    return InMemoryVectorStore()


def di_configuration(binder: inject.Binder) -> None:
    """Bind the implementations selected by the configuration.

    Resolved lazily (``bind_to_constructor``) so importing the app never opens a
    cloud client; each one is built on first use and then reused.
    """
    configuration = load_configuration()
    binder.bind(Configuration, configuration)
    binder.bind_to_constructor(StorageHandler, lambda: build_storage(configuration))
    binder.bind_to_constructor(LLMClient, lambda: build_llm(configuration))
    binder.bind_to_constructor(EmbeddingClient, lambda: build_embeddings(configuration))
    binder.bind_to_constructor(VectorStore, lambda: build_vector_store(configuration))
