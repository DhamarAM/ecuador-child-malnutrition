"""Configuration loading, dependency builders, JSON logging and the job entrypoint."""

import json
from unittest.mock import MagicMock, patch

import pytest

from src import conf
from src.implementations.cloud_storage import S3StorageHandler
from src.implementations.llm_claude import ClaudeClient
from src.implementations.llm_openai import OpenAIChatClient, OpenAIEmbeddingClient
from src.implementations.local_storage import LocalStorageHandler
from src.implementations.vector_stores import InMemoryVectorStore
from src.tests.conftest import make_configuration
from src.utils.logger_config import configure_logger, traced


def test_load_configuration_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    for name, value in {
        "ENVIRONMENT": "local",
        "LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "k",
        "EMBEDDING_PROVIDER": "openai",
        "RATE_LIMIT_PER_MINUTE": "7",
    }.items():
        monkeypatch.setenv(name, value)

    # Act
    configuration = conf.load_configuration()

    # Assert
    assert configuration.LLM_PROVIDER == "openai"
    assert configuration.RATE_LIMIT_PER_MINUTE == 7


def test_production_without_iap_audience_does_not_start(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "ENVIRONMENT": "production",
        "GCP_PROJECT_ID": "p",
        "GCP_SECRET_NAME": "s",
        "LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "k",
        "EMBEDDING_PROVIDER": "openai",
    }.items():
        monkeypatch.setenv(name, value)
    with (
        patch("src.conf.set_env_vars_from_gcp_secret_manager") as load_secret,
        pytest.raises(ValueError, match="IAP_AUDIENCE"),
    ):
        conf.load_configuration()
    load_secret.assert_called_once_with("p", "s", None)


def test_invalid_environment_is_rejected() -> None:
    with pytest.raises(ValueError, match="ENVIRONMENT"):
        conf.manage_configuration_secrets("dev", None, None, None)


def test_builders_follow_the_configuration(tmp_path) -> None:  # noqa: ANN001
    # Arrange
    local = make_configuration(LOCAL_STORAGE_ROOT=str(tmp_path))
    aws = make_configuration(STORAGE_BACKEND="s3", STORAGE_BUCKET="bucket", LLM_PROVIDER="openai")

    # Act / Assert
    assert isinstance(conf.build_storage(local), LocalStorageHandler)
    assert isinstance(conf.build_storage(aws), S3StorageHandler)
    assert isinstance(conf.build_llm(local), ClaudeClient)
    assert isinstance(conf.build_llm(aws), OpenAIChatClient)
    assert isinstance(conf.build_embeddings(local), OpenAIEmbeddingClient)
    assert isinstance(conf.build_vector_store(local), InMemoryVectorStore)


def test_vertex_and_gcs_builders(tmp_path) -> None:  # noqa: ANN001
    gcp = make_configuration(
        STORAGE_BACKEND="gcs",
        STORAGE_BUCKET="bucket",
        GCP_PROJECT_ID="p",
        LLM_PROVIDER="vertex",
        EMBEDDING_PROVIDER="vertex",
    )
    with (
        patch("src.implementations.cloud_storage.GCSClient") as gcs_client,
        patch("src.implementations.llm_vertex.genai.Client") as genai_client,
    ):
        conf.build_storage(gcp)
        conf.build_llm(gcp)
        conf.build_embeddings(gcp)
    gcs_client.assert_called_once_with(project="p")
    assert genai_client.call_args_list[0].kwargs["location"] == "global"
    assert genai_client.call_args_list[1].kwargs["location"] == "us-central1"


def test_production_logs_are_json_with_correlation_id(capsys: pytest.CaptureFixture[str]) -> None:
    # Arrange
    from loguru import logger

    configure_logger()

    # Act
    with logger.contextualize(correlation_id="run-1"), traced("unit.test", provider="fake"):
        pass
    logger.remove()

    # Assert
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    span = next(line for line in lines if line["message"].startswith("[SPAN] end unit.test"))
    assert span["correlation_id"] == "run-1"
    assert span["severity"] == "INFO"
    assert span["provider"] == "fake"


def test_job_returns_an_error_code_when_there_is_nothing_to_ingest(configure_injector) -> None:  # noqa: ANN001
    from src import job

    with patch("src.job.inject.configure"):
        assert job.main(["documents"]) == 1


def test_secret_payload_is_loaded_into_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.utils import secret_manager

    client = MagicMock()
    client.access_secret_version.return_value.payload.data = b'{"DB_PASS": "from-secret"}'
    monkeypatch.delenv("DB_PASS", raising=False)
    with patch.object(secret_manager.secretmanager, "SecretManagerServiceClient", return_value=client):
        secret_manager.set_env_vars_from_gcp_secret_manager("p", "s")
    import os

    assert os.environ["DB_PASS"] == "from-secret"
    assert client.access_secret_version.call_args.kwargs["request"]["name"] == "projects/p/secrets/s/versions/latest"
    monkeypatch.delenv("DB_PASS")
