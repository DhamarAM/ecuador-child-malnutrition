import json
import os

from google.cloud import secretmanager


def get_secret(project_id: str, secret_name: str, version_id: str | None) -> dict[str, str]:
    """Read a JSON secret from GCP Secret Manager.

    Args:
        project_id: GCP project that owns the secret.
        secret_name: Name of a secret whose payload is a flat JSON object.
        version_id: Secret version; ``None`` reads ``latest``.

    Returns:
        The decoded JSON payload.
    """
    if version_id is None:
        version_id = "latest"
    name = f"projects/{project_id}/secrets/{secret_name}/versions/{version_id}"
    client = secretmanager.SecretManagerServiceClient()
    response = client.access_secret_version(request={"name": name}, timeout=30)
    payload: dict[str, str] = json.loads(response.payload.data)
    return payload


def set_env_vars_from_gcp_secret_manager(project_id: str, secret_name: str, version_id: str | None = None) -> None:
    """Load every key of the JSON secret into the process environment.

    Only the three bootstrap variables are set on the Cloud Run job and service;
    everything else (database password, API keys) arrives here at startup, so no
    secret ever lives in the image, the deploy scripts or the repository.
    """
    payload = get_secret(project_id, secret_name, version_id)
    for key, value in payload.items():
        os.environ[key] = value
