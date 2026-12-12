"""GCS utilities for loading and uploading corpus files and FAISS indexes."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from google.cloud import storage as gcs_module


def gcs_client(project: str | None = None) -> "gcs_module.Client":
    """Return an authenticated GCS client.

    Picks up ADC from GOOGLE_APPLICATION_CREDENTIALS or the file
    /content/adc.json (Colab convention).
    """
    from google.cloud import storage  # lazy import

    if os.path.exists("/content/adc.json"):
        os.environ.setdefault("GOOGLE_APPLICATION_CREDENTIALS", "/content/adc.json")
    return storage.Client(project=project)


def read_gcs_bytes(client: "gcs_module.Client", bucket: str, blob_path: str) -> bytes:
    return client.bucket(bucket).blob(blob_path).download_as_bytes()


def upload_gcs_bytes(
    client: "gcs_module.Client",
    bucket: str,
    blob_path: str,
    data: bytes,
    content_type: str = "application/octet-stream",
) -> None:
    client.bucket(bucket).blob(blob_path).upload_from_string(
        data, content_type=content_type
    )


def read_gcs_text(client: "gcs_module.Client", bucket: str, blob_path: str) -> str:
    return read_gcs_bytes(client, bucket, blob_path).decode("utf-8")


_CONTENT_TYPES = {
    ".json": "application/json",
    ".jsonl": "application/json",
    ".csv": "text/csv",
    ".md": "text/markdown",
    ".txt": "text/plain",
    ".yaml": "text/yaml",
}


def upload_dir(
    client: "gcs_module.Client",
    bucket: str,
    local_dir: "Path | str",
    blob_prefix: str,
    *,
    pattern: str = "*",
    recursive: bool = True,
) -> int:
    """Mirror a local directory to gs://<bucket>/<blob_prefix>/, preserving
    relative paths. Returns the number of files uploaded.

    Used to put every artefact of a run somewhere colleagues can review it,
    rather than leaving results on one laptop.
    """
    from pathlib import Path

    local_dir = Path(local_dir)
    if not local_dir.exists():
        return 0
    globber = local_dir.rglob if recursive else local_dir.glob
    n = 0
    for fp in sorted(globber(pattern)):
        if not fp.is_file():
            continue
        rel = fp.relative_to(local_dir).as_posix()
        ctype = _CONTENT_TYPES.get(fp.suffix.lower(), "application/octet-stream")
        upload_gcs_bytes(client, bucket, f"{blob_prefix.rstrip('/')}/{rel}", fp.read_bytes(), ctype)
        n += 1
    return n
