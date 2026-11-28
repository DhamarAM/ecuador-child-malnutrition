"""Storage backends, resilience and configuration."""

from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

from src.conf import Configuration
from src.implementations.cloud_storage import S3StorageHandler
from src.implementations.local_storage import LocalStorageHandler
from src.tests.conftest import make_configuration
from src.utils.resilience import CircuitBreaker, CircuitOpenError, call_external


def _client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "test"}}, "GetObject")


# --- Local storage ------------------------------------------------------------


def test_local_storage_round_trip_and_listing(storage: LocalStorageHandler) -> None:
    # Arrange
    storage.write_bytes("documents/plan.pdf", b"pdf")
    storage.write_bytes("artifacts/scorecard.json", b"{}")

    # Act / Assert
    assert storage.read_bytes("documents/plan.pdf") == b"pdf"
    assert storage.list_keys("documents/") == ["documents/plan.pdf"]


def test_local_storage_rejects_keys_outside_its_root(storage: LocalStorageHandler) -> None:
    with pytest.raises(ValueError, match="escapes"):
        storage.write_bytes("../outside.txt", b"x")


def test_local_storage_missing_key_raises(storage: LocalStorageHandler) -> None:
    with pytest.raises(FileNotFoundError):
        storage.read_bytes("artifacts/absent.json")


# --- S3 storage ---------------------------------------------------------------


def test_s3_storage_reads_and_paginates() -> None:
    # Arrange
    client = MagicMock()
    client.get_object.return_value = {"Body": MagicMock(read=MagicMock(return_value=b"data"))}
    client.list_objects_v2.side_effect = [
        {"Contents": [{"Key": "documents/b.pdf"}], "IsTruncated": True, "NextContinuationToken": "t1"},
        {"Contents": [{"Key": "documents/a.pdf"}, {"Key": "documents/"}], "IsTruncated": False},
    ]
    handler = S3StorageHandler("bucket", "us-east-1", client=client)

    # Act
    data = handler.read_bytes("documents/a.pdf")
    keys = handler.list_keys("documents/")

    # Assert
    assert data == b"data"
    assert keys == ["documents/a.pdf", "documents/b.pdf"]
    assert client.list_objects_v2.call_args_list[1].kwargs["ContinuationToken"] == "t1"


def test_s3_missing_key_is_file_not_found() -> None:
    client = MagicMock()
    client.get_object.side_effect = _client_error("NoSuchKey")
    with pytest.raises(FileNotFoundError):
        S3StorageHandler("bucket", "us-east-1", client=client).read_bytes("absent")


def test_s3_throttling_is_retried() -> None:
    # Arrange
    client = MagicMock()
    client.get_object.side_effect = [_client_error("SlowDown"), {"Body": MagicMock(read=MagicMock(return_value=b"ok"))}]

    # Act / Assert
    assert S3StorageHandler("bucket", "us-east-1", client=client).read_bytes("key") == b"ok"
    assert client.get_object.call_count == 2


# --- Resilience -----------------------------------------------------------------


def test_transient_errors_are_retried_until_success() -> None:
    attempts = {"count": 0}

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TimeoutError("slow")
        return "done"

    assert call_external("test:flaky", flaky, lambda exc: isinstance(exc, TimeoutError)) == "done"
    assert attempts["count"] == 3


def test_permanent_errors_are_not_retried() -> None:
    attempts = {"count": 0}

    def broken() -> None:
        attempts["count"] += 1
        raise PermissionError("denied")

    with pytest.raises(PermissionError):
        call_external("test:broken", broken, lambda exc: isinstance(exc, TimeoutError))
    assert attempts["count"] == 1


def test_circuit_opens_after_repeated_failures_and_fails_fast() -> None:
    # Arrange
    breaker = CircuitBreaker("test", failure_threshold=2, reset_timeout_s=60)
    calls = {"count": 0}

    def failing() -> None:
        calls["count"] += 1
        raise ConnectionError("down")

    # Act
    for _ in range(2):
        with pytest.raises(ConnectionError):
            breaker.call(failing)

    # Assert: the provider is not called while the circuit is open
    with pytest.raises(CircuitOpenError):
        breaker.call(failing)
    assert calls["count"] == 2


def test_circuit_closes_after_a_successful_trial() -> None:
    breaker = CircuitBreaker("test", failure_threshold=1, reset_timeout_s=0)
    with pytest.raises(ConnectionError):
        breaker.call(lambda: (_ for _ in ()).throw(ConnectionError("down")))
    assert breaker.call(lambda: "recovered") == "recovered"
    assert not breaker.is_open


# --- Configuration --------------------------------------------------------------


def test_unknown_backend_is_rejected_at_startup() -> None:
    with pytest.raises(ValueError, match="STORAGE_BACKEND"):
        make_configuration(STORAGE_BACKEND="azure")


def test_require_names_every_missing_setting_without_values() -> None:
    configuration = Configuration(ENVIRONMENT="local")
    with pytest.raises(ValueError, match="DB_NAME, DB_PASS"):
        configuration.require("DB_NAME", "DB_PASS")
