"""Object storage on Google Cloud Storage and Amazon S3.

Both implementations keep the same logical keys and add only the bucket, so a
deployment moves between clouds by changing ``STORAGE_BACKEND`` and the bucket
name, never the code.
"""

from typing import Any, Protocol

from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError
from botocore.exceptions import ConnectionError as BotoConnectionError
from google.api_core import exceptions as gcp_exceptions
from google.cloud.storage import Client as GCSClient

from src.interfaces import StorageHandler
from src.utils.resilience import call_external

STORAGE_TIMEOUT_S = 60
S3_TRANSIENT_CODES = {"SlowDown", "RequestTimeout", "InternalError", "ServiceUnavailable", "503", "500"}


def _is_gcs_transient(exc: BaseException) -> bool:
    return isinstance(
        exc,
        gcp_exceptions.TooManyRequests
        | gcp_exceptions.ServiceUnavailable
        | gcp_exceptions.InternalServerError
        | gcp_exceptions.GatewayTimeout,
    )


def _is_s3_transient(exc: BaseException) -> bool:
    if isinstance(exc, BotoConnectionError):
        return True
    if isinstance(exc, ClientError):
        return exc.response.get("Error", {}).get("Code") in S3_TRANSIENT_CODES
    return False


class S3Client(Protocol):
    """The slice of the boto3 S3 client used here (boto3 responses are untyped dicts)."""

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]: ...  # noqa: N803

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str) -> dict[str, Any]: ...  # noqa: N803

    def list_objects_v2(self, **kwargs: str) -> dict[str, Any]: ...


class GCSStorageHandler(StorageHandler):
    """Storage on a GCS bucket; credentials come from the Cloud Run service account."""

    def __init__(self, bucket_name: str, project_id: str | None = None):
        self.bucket = GCSClient(project=project_id).bucket(bucket_name)

    def read_bytes(self, key: str) -> bytes:
        def download() -> bytes:
            try:
                data: bytes = self.bucket.blob(key).download_as_bytes(timeout=STORAGE_TIMEOUT_S)
            except gcp_exceptions.NotFound as exc:
                raise FileNotFoundError(f"gs://{self.bucket.name}/{key} does not exist") from exc
            return data

        return call_external("storage:gcs", download, _is_gcs_transient)

    def write_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        call_external(
            "storage:gcs",
            lambda: self.bucket.blob(key).upload_from_string(
                data, content_type=content_type, timeout=STORAGE_TIMEOUT_S
            ),
            _is_gcs_transient,
        )

    def list_keys(self, prefix: str) -> list[str]:
        blobs = call_external(
            "storage:gcs",
            lambda: list(self.bucket.client.list_blobs(self.bucket, prefix=prefix, timeout=STORAGE_TIMEOUT_S)),
            _is_gcs_transient,
        )
        return sorted(blob.name for blob in blobs if not blob.name.endswith("/"))


class S3StorageHandler(StorageHandler):
    """Storage on an S3 bucket.

    Without explicit keys boto3 uses its default chain (instance or task role,
    then environment), which is the least-privilege option on AWS; the keys are
    accepted only for running outside AWS.
    """

    def __init__(
        self,
        bucket_name: str,
        region: str,
        access_key: str | None = None,
        secret_key: str | None = None,
        client: S3Client | None = None,
    ):
        import boto3

        self.bucket_name = bucket_name
        self.s3: S3Client = client or boto3.client(
            "s3",
            region_name=region,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            # boto3's own retries are off: retries go through call_external and its breaker
            config=BotoConfig(connect_timeout=10, read_timeout=STORAGE_TIMEOUT_S, retries={"max_attempts": 1}),
        )

    def read_bytes(self, key: str) -> bytes:
        def download() -> bytes:
            try:
                response = self.s3.get_object(Bucket=self.bucket_name, Key=key)
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code") in {"NoSuchKey", "404"}:
                    raise FileNotFoundError(f"s3://{self.bucket_name}/{key} does not exist") from exc
                raise
            body: bytes = response["Body"].read()
            return body

        return call_external("storage:s3", download, _is_s3_transient)

    def write_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        call_external(
            "storage:s3",
            lambda: self.s3.put_object(Bucket=self.bucket_name, Key=key, Body=data, ContentType=content_type),
            _is_s3_transient,
        )

    def list_keys(self, prefix: str) -> list[str]:
        def list_all() -> list[str]:
            keys: list[str] = []
            token: str | None = None
            while True:
                kwargs = {"Bucket": self.bucket_name, "Prefix": prefix}
                if token:
                    kwargs["ContinuationToken"] = token
                page = self.s3.list_objects_v2(**kwargs)
                keys.extend(item["Key"] for item in page.get("Contents", []))
                if not page.get("IsTruncated"):
                    return keys
                token = page.get("NextContinuationToken")

        try:
            keys = call_external("storage:s3", list_all, _is_s3_transient)
        except BotoCoreError as exc:
            raise ConnectionError(f"Could not list s3://{self.bucket_name}/{prefix}") from exc
        return sorted(key for key in keys if not key.endswith("/"))
