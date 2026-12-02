"""Resumable, checksum-verified download of the LANL source files.

Resumes with HTTP Range requests and skips a file whose SHA-256 already matches the recorded value.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import re
import shutil
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_TRANSIENT_ERRORS = (
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
)
_CONTENT_RANGE_START_RE = re.compile(r"bytes (\d+)-")

# Statuses that mean "not now", retried like a dropped connection.
_RETRYABLE_STATUS_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})

# Headroom left on the destination volume after the download; Parquet is written next.
DISK_SAFETY_MARGIN_BYTES = 2 * 1024**3  # 2 GiB

# What a fence token may not contain (markup, whitespace, quotes), since its legal shape is opaque.
_TOKEN_FORBIDDEN_RE = re.compile(r"[\s<>\"']")
_TOKEN_MIN_LENGTH = 8
_TOKEN_MAX_LENGTH = 512


class ChecksumMismatchError(RuntimeError):
    """Raised when a downloaded file's SHA-256 does not match the recorded value."""


class InsufficientDiskSpaceError(RuntimeError):
    """Raised before writing when the destination volume cannot hold the file (`Content-Length`)."""


class InvalidFenceTokenError(RuntimeError):
    """Raised when LANL's data-use gate returns a non-token (HTML page, empty body)."""


class ConcurrentDownloadError(RuntimeError):
    """Raised when another process already holds the lock for this destination."""


class CorruptPartialDownloadError(RuntimeError):
    """Raised when the partial file on disk is inconsistent with what the server reports."""


def free_space_bytes(path: Path) -> int:
    """Free bytes on the volume that will hold `path`, even if `path` does not exist yet."""
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def require_free_space(
    path: Path, needed_bytes: int, *, margin_bytes: int = DISK_SAFETY_MARGIN_BYTES, what: str = ""
) -> None:
    """Raise `InsufficientDiskSpaceError` unless `needed_bytes + margin_bytes` are free."""
    available = free_space_bytes(path)
    required = needed_bytes + margin_bytes
    if available < required:
        label = f"{what}: " if what else ""
        raise InsufficientDiskSpaceError(
            f"{label}{path} needs {required / 1e9:.1f} GB free "
            f"({needed_bytes / 1e9:.1f} GB of data + {margin_bytes / 1e9:.1f} GB headroom) "
            f"but the volume has {available / 1e9:.1f} GB. Free up space, or point the "
            "destination at another drive with --out-dir."
        )


@contextlib.contextmanager
def _exclusive_lock(dest: Path) -> Iterator[None]:
    """Cross-process lock file: fail fast if another process is already downloading to `dest`."""
    lock_path = dest.with_name(dest.name + ".lock")
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError as exc:
        raise ConcurrentDownloadError(
            f"{lock_path} already exists — another download of {dest.name} is likely in "
            "progress. If you're sure that's not the case (e.g. a previous run crashed "
            "without cleaning up), delete the lock file and retry."
        ) from exc

    try:
        yield
    finally:
        lock_path.unlink(missing_ok=True)


LANL_FENCE_BASE = "https://csr.lanl.gov"


def fetch_lanl_fence_token(
    email: str, usage: str, *, session: requests.Session | None = None, timeout_s: float = 20.0
) -> str:
    """Submit LANL's cyber1 data-use form (email, usage) and return the token of the file URLs."""
    session = session or requests.Session()
    response = session.get(
        f"{LANL_FENCE_BASE}/data-fence/token",
        params={"email": email, "usage": usage},
        timeout=timeout_s,
    )
    response.raise_for_status()
    token = response.text.strip()

    # A changed gate or a captcha page also returns 200: reject it here, not as a later 404.
    if not _looks_like_fence_token(token):
        preview = " ".join(token[:200].split())
        raise InvalidFenceTokenError(
            f"{LANL_FENCE_BASE}/data-fence/token did not return a usable token for "
            f"{email!r}. Got {len(token)} characters starting with: {preview!r}. "
            "The data-use gate at https://csr.lanl.gov/data/cyber1/ has most likely "
            "changed — open it in a browser, accept the form, and check the URL the "
            "download links point at."
        )
    return token


def _looks_like_fence_token(token: str) -> bool:
    """Whether `token` could be the opaque path segment of a file URL (`/` and `=` allowed)."""
    if not _TOKEN_MIN_LENGTH <= len(token) <= _TOKEN_MAX_LENGTH:
        return False
    return _TOKEN_FORBIDDEN_RE.search(token) is None


def lanl_file_url(token: str, filename: str) -> str:
    return f"{LANL_FENCE_BASE}/data-fence/{token}/cyber1/{filename}"


@dataclass
class DownloadResult:
    path: Path
    sha256: str
    bytes_downloaded: int
    resumed: bool
    skipped: bool  # True if the file was already present and valid


def sha256_of(path: Path, chunk_size: int = _CHUNK_SIZE) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_attempt(
    url: str, dest: Path, session: requests.Session, timeout_s: float
) -> tuple[bool, int]:
    """One resume-aware GET returning (resumed, bytes); raises `_TRANSIENT_ERRORS` for retrying."""
    resume_from = dest.stat().st_size if dest.exists() else 0
    headers = {"Range": f"bytes={resume_from}-"} if resume_from else {}

    with session.get(url, headers=headers, stream=True, timeout=timeout_s) as response:
        if response.status_code == 416:
            raise CorruptPartialDownloadError(
                f"{dest.name}: server rejected resuming from byte {resume_from} (416 Range Not "
                "Satisfiable) — the partial file is almost certainly larger than the real "
                "resource (e.g. from a previous concurrent/corrupted download). Delete "
                f"{dest} and restart."
            )
        if response.status_code in _RETRYABLE_STATUS_CODES:
            # Raised as transient so the caller retries and resumes, as for a dropped socket.
            raise requests.exceptions.ConnectionError(
                f"{dest.name}: HTTP {response.status_code} from {url} (retryable)"
            )
        response.raise_for_status()  # a 404/error page is not valid file content

        resumed = response.status_code == 206
        if resumed:
            # Some proxies send 206 from byte 0: resume only if Content-Range confirms the offset.
            content_range = response.headers.get("Content-Range", "")
            match = _CONTENT_RANGE_START_RE.match(content_range)
            if not match or int(match.group(1)) != resume_from:
                logger.warning(
                    "%s: server returned 206 but Content-Range %r doesn't confirm resuming "
                    "from byte %d — restarting this file from scratch.",
                    dest.name,
                    content_range,
                    resume_from,
                )
                resumed = False
        if resume_from and not resumed:
            # Server ignored the Range request: restart from scratch.
            resume_from = 0

        mode = "ab" if resumed else "wb"
        remaining = int(response.headers.get("content-length", 0))
        total = remaining + resume_from
        bytes_downloaded = 0

        # Checked here: the response headers are the first place the size is known.
        already_on_disk = resume_from if resumed else 0
        require_free_space(dest, max(0, total - already_on_disk), what=f"downloading {dest.name}")

        with (
            dest.open(mode) as f,
            tqdm(
                total=total or None,
                initial=resume_from,
                unit="B",
                unit_scale=True,
                desc=dest.name,
            ) as bar,
        ):
            for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                if not chunk:
                    continue
                f.write(chunk)
                bytes_downloaded += len(chunk)
                bar.update(len(chunk))

    return resumed, bytes_downloaded


def download_with_resume(
    url: str,
    dest: Path,
    expected_sha256: str | None,
    *,
    session: requests.Session | None = None,
    timeout_s: float = 30.0,
    max_retries: int = 8,
    retry_backoff_s: float = 5.0,
) -> DownloadResult:
    """Download `url` to `dest`, resuming a partial file and verifying `expected_sha256` at the end.

    Skips a `dest` whose checksum already matches; retries `_TRANSIENT_ERRORS` up to `max_retries`.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    session = session or requests.Session()

    if dest.exists() and expected_sha256 is not None:
        existing_hash = sha256_of(dest)
        if existing_hash == expected_sha256:
            logger.info("%s already present and valid, skipping download", dest.name)
            return DownloadResult(dest, existing_hash, 0, resumed=False, skipped=True)

    resumed = False
    total_bytes_downloaded = 0
    with _exclusive_lock(dest):
        for attempt in range(1, max_retries + 1):
            try:
                resumed, bytes_this_attempt = _download_attempt(url, dest, session, timeout_s)
                total_bytes_downloaded += bytes_this_attempt
                break
            except _TRANSIENT_ERRORS as exc:
                if attempt == max_retries:
                    raise
                logger.warning(
                    "%s: transient error on attempt %d/%d (%s), resuming from %d bytes in %.0fs",
                    dest.name,
                    attempt,
                    max_retries,
                    exc,
                    dest.stat().st_size if dest.exists() else 0,
                    retry_backoff_s,
                )
                time.sleep(retry_backoff_s)

    final_hash = sha256_of(dest)
    if expected_sha256 is not None and final_hash != expected_sha256:
        raise ChecksumMismatchError(
            f"{dest.name}: expected sha256={expected_sha256}, got {final_hash}. Pipeline aborted."
        )

    return DownloadResult(dest, final_hash, total_bytes_downloaded, resumed=resumed, skipped=False)
