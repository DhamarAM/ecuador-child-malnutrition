"""Storage on a local folder with the same key layout as the buckets.

Used for development and tests (``STORAGE_BACKEND=local``): the pipeline runs
end to end without cloud credentials, and switching to GCS or S3 changes nothing
but the configuration.
"""

from pathlib import Path

from src.interfaces import StorageHandler


class LocalStorageHandler(StorageHandler):
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        # A key such as "../../etc/passwd" must never leave the storage root
        if self.root not in path.parents and path != self.root:
            raise ValueError(f"Key escapes the storage root: {key!r}")
        return path

    def read_bytes(self, key: str) -> bytes:
        path = self._path(key)
        if not path.is_file():
            raise FileNotFoundError(f"{key} does not exist under {self.root}")
        return path.read_bytes()

    def write_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def list_keys(self, prefix: str) -> list[str]:
        return sorted(
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*")
            if path.is_file() and path.relative_to(self.root).as_posix().startswith(prefix)
        )
