"""API: auth and roles, validation, rate limits, headers, errors and the job entrypoint."""

import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from google.auth.exceptions import GoogleAuthError

from src.api.helpers.auth import IAP_ISSUER, IAP_JWT_HEADER, parse_access_roles
from src.api.helpers.security import SECURITY_HEADERS, parse_allowed_origins
from src.implementations.local_storage import LocalStorageHandler
from src.ingestion.ingestion import CATALOGUE_KEY
from src.schemas import Intervention, InterventionCatalogue, RiskTier
from src.tests.conftest import FakeLLM
from src.tests.test_rag_and_agent import HOUSEHOLD, _toy_artifact

ROLES = json.dumps({"worker@example.org": "social_worker", "analyst@example.org": "analyst"})


@pytest.fixture
def client(configure_injector) -> TestClient:  # noqa: ANN001  (fixture factory)
    from src.app import app

    return TestClient(app)


def _claims(email: str) -> dict[str, str]:
    return {"iss": IAP_ISSUER, "email": email}


# --- Local mode -----------------------------------------------------------------


def test_health_check_carries_security_headers_and_correlation_id(client: TestClient) -> None:
    response = client.get("/healthz", headers={"X-Correlation-ID": "abc-123"})
    assert response.status_code == 200
    assert response.headers["X-Correlation-ID"] == "abc-123"
    for header, value in SECURITY_HEADERS.items():
        assert response.headers[header] == value
    assert "server" not in response.headers


def test_unsafe_correlation_id_is_replaced(client: TestClient) -> None:
    response = client.get("/healthz", headers={"X-Correlation-ID": "<script>"})
    assert response.headers["X-Correlation-ID"] != "<script>"


def test_ask_returns_a_grounded_answer(client: TestClient, fake_llm: FakeLLM) -> None:
    fake_llm.text_responses.append("Corresponde la vacuna pentavalente [S1].")
    response = client.post("/api/ask", json={"question": "¿Qué vacunas corresponden?", "top_k": 2})
    assert response.status_code == 200
    assert response.json()["sources"][0]["document"] == "documents/plan.pdf"


def test_ask_rejects_unknown_fields_and_long_questions(client: TestClient) -> None:
    assert client.post("/api/ask", json={"question": "hola", "extra": 1}).status_code == 422
    assert client.post("/api/ask", json={"question": "x" * 501}).status_code == 422


def test_ungrounded_answer_returns_fixed_message(client: TestClient, fake_llm: FakeLLM) -> None:
    # Arrange: the answer cites a source that was not provided
    fake_llm.text_responses.append("Dice [S9].")

    # Act
    response = client.post("/api/ask", json={"question": "¿Qué vacunas corresponden?", "top_k": 2})

    # Assert: no exception text leaks, the correlation id is returned
    body = response.json()
    assert response.status_code == 422
    assert "S9" not in body["message"]
    assert body["correlation_id"] == response.headers["X-Correlation-ID"]


def test_llm_routes_are_rate_limited(client: TestClient, fake_llm: FakeLLM) -> None:
    fake_llm.text_responses.extend(["Respuesta [S1]."] * 11)
    statuses = [client.post("/api/ask", json={"question": "¿Qué vacunas?", "top_k": 1}).status_code for _ in range(11)]
    assert statuses[:10] == [200] * 10
    assert statuses[10] == 429


def test_visit_sheet_before_the_study_is_a_404(client: TestClient) -> None:
    response = client.post("/api/visit-sheet", json=HOUSEHOLD.model_dump())
    assert response.status_code == 404


def test_interventions_are_served_from_storage(client: TestClient, storage: LocalStorageHandler) -> None:
    catalogue = InterventionCatalogue(
        interventions=[
            Intervention(service="Vacuna BCG (1 dosis)", target_group="Menores de 2 años", tier=RiskTier.HIGH, page=4)
        ]
    )
    storage.write_bytes(f"artifacts/{CATALOGUE_KEY}", catalogue.model_dump_json().encode())
    response = client.get("/api/interventions")
    assert response.status_code == 200
    assert response.json()["interventions"][0]["page"] == 4


def test_visit_sheet_end_to_end(client: TestClient, storage: LocalStorageHandler, fake_llm: FakeLLM) -> None:
    # Arrange
    from src.schemas import VisitSheet

    storage.write_bytes("artifacts/scorecard.json", _toy_artifact().to_json())
    storage.write_bytes(
        f"artifacts/{CATALOGUE_KEY}", InterventionCatalogue(interventions=[]).model_dump_json().encode()
    )
    fake_llm.structured_responses.append(VisitSheet(summary="Resumen.", risk_factors=[], services=[]))

    # Act
    response = client.post("/api/visit-sheet", json=HOUSEHOLD.model_dump())

    # Assert
    assert response.status_code == 200
    assert response.json()["household"]["tier"] in {"high", "medium", "low"}
    assert response.json()["issues"] == []


# --- Production mode: IAP JWT and roles -----------------------------------------


def test_missing_iap_token_is_401(client: TestClient, configure_injector) -> None:  # noqa: ANN001
    configure_injector(
        ENVIRONMENT="production", IAP_AUDIENCE="/projects/1/global/backendServices/2", ACCESS_ROLES=ROLES
    )
    assert client.post("/api/ask", json={"question": "¿Qué vacunas?"}).status_code == 401


def test_forged_token_is_401(client: TestClient, configure_injector) -> None:  # noqa: ANN001
    configure_injector(ENVIRONMENT="production", IAP_AUDIENCE="aud", ACCESS_ROLES=ROLES)
    with patch("src.api.helpers.auth.id_token.verify_token", side_effect=GoogleAuthError("bad signature")):
        response = client.post("/api/ask", json={"question": "¿Qué vacunas?"}, headers={IAP_JWT_HEADER: "forged"})
    assert response.status_code == 401


def test_valid_token_outside_the_allowlist_is_403(client: TestClient, configure_injector) -> None:  # noqa: ANN001
    configure_injector(ENVIRONMENT="production", IAP_AUDIENCE="aud", ACCESS_ROLES=ROLES)
    with patch("src.api.helpers.auth.id_token.verify_token", return_value=_claims("stranger@example.org")):
        response = client.post("/api/ask", json={"question": "¿Qué vacunas?"}, headers={IAP_JWT_HEADER: "t"})
    assert response.status_code == 403


def test_allowlisted_social_worker_is_served(
    client: TestClient,
    configure_injector,  # noqa: ANN001
    fake_llm: FakeLLM,
) -> None:
    configure_injector(ENVIRONMENT="production", IAP_AUDIENCE="aud", ACCESS_ROLES=ROLES)
    fake_llm.text_responses.append("Respuesta [S1].")
    with patch("src.api.helpers.auth.id_token.verify_token", return_value=_claims("Worker@Example.org")) as verify:
        response = client.post("/api/ask", json={"question": "¿Qué vacunas?"}, headers={IAP_JWT_HEADER: "t"})
    assert response.status_code == 200
    assert verify.call_args.kwargs["audience"] == "aud"


def test_token_from_another_issuer_is_401(client: TestClient, configure_injector) -> None:  # noqa: ANN001
    configure_injector(ENVIRONMENT="production", IAP_AUDIENCE="aud", ACCESS_ROLES=ROLES)
    with patch(
        "src.api.helpers.auth.id_token.verify_token",
        return_value={"iss": "https://accounts.google.com", "email": "worker@example.org"},
    ):
        response = client.post("/api/ask", json={"question": "¿Qué vacunas?"}, headers={IAP_JWT_HEADER: "t"})
    assert response.status_code == 401


# --- Startup validation ---------------------------------------------------------


def test_access_roles_must_name_known_roles() -> None:
    with pytest.raises(ValueError):
        parse_access_roles('{"someone@example.org": "admin"}')


def test_cors_wildcard_is_rejected() -> None:
    with pytest.raises(ValueError, match="wildcards"):
        parse_allowed_origins("*")
    assert parse_allowed_origins("https://app.example.org/, http://localhost:5173") == (
        "https://app.example.org",
        "http://localhost:5173",
    )


# --- Job ------------------------------------------------------------------------


def test_documents_job_without_pdfs_fails_cleanly(configure_injector) -> None:  # noqa: ANN001
    from src.job import run_documents

    with pytest.raises(FileNotFoundError, match="No PDF"):
        run_documents(configure_injector())
