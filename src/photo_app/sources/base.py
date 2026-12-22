"""Photo source protocol, local folder source, and operational sync safety guards."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator, MutableMapping
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import IO, Protocol, runtime_checkable

from photo_app.models import PhotoFingerprint
from photo_app.scanner import SUPPORTED_EXTENSIONS, scan_photos

DEFAULT_MIN_SHRINKAGE_RATIO = 0.5
DEFAULT_MAX_ERROR_FRACTION = 0.20
DEFAULT_ENV_FILE = Path.home() / ".config" / "photo-app" / "env"


class SourceError(RuntimeError):
    """Base error raised by photo source adapters."""


class SyncError(SourceError):
    """Operational error raised during remote discovery, download, or sync validation."""


class ShrinkageGuardError(SyncError):
    """Raised when discovered photo count drops sharply below the prior catalog size."""


class ErrorRateGuardError(SyncError):
    """Raised when per-photo failure rate exceeds the configured safety threshold."""


class SyncLockError(SyncError):
    """Raised when an exclusive sync lock cannot be acquired."""


@dataclass(frozen=True, slots=True)
class SourcePhoto:
    """Photo item discovered from either a local tree or remote WebDAV collection."""

    rel_path: str
    fingerprint: PhotoFingerprint
    url: str | None = None
    local_path: Path | None = None
    raw_mtime: str | None = None
    favorite: bool = False

    def __post_init__(self) -> None:
        if not self.rel_path:
            raise ValueError("rel_path must be non-empty")
        if self.rel_path.startswith("/") or "\\" in self.rel_path:
            raise ValueError(f"rel_path must be a POSIX relative path: {self.rel_path!r}")
        if ".." in PurePosixPath(self.rel_path).parts:
            raise ValueError(f"rel_path must not traverse parent directories: {self.rel_path!r}")


@dataclass(frozen=True, slots=True)
class SkippedCollection:
    """Record of an unreadable child collection soft-skipped during remote discovery."""

    collection: str
    status: int


@dataclass(frozen=True, slots=True)
class SourceListing:
    """Result of listing a photo source in deterministic ``rel_path`` order."""

    photos: tuple[SourcePhoto, ...]
    skipped_heic: int = 0
    skipped_collections: tuple[SkippedCollection, ...] = ()
    collections_visited: int = 0


@runtime_checkable
class PhotoSource(Protocol):
    """Read-only photo source protocol shared by local folders and remote adapters."""

    def list_photos(self) -> SourceListing:
        """Discover available photos in deterministic ``rel_path`` order."""
        ...

    def fetch_bytes(self, photo: SourcePhoto) -> bytes:
        """Read raw image bytes for ``photo`` without mutating the source."""
        ...


class LocalFolderSource:
    """Read-only ``PhotoSource`` adapter backed by a local filesystem directory."""

    def __init__(
        self,
        root: Path,
        *,
        recursive: bool = True,
        include_heic: bool = True,
        extensions: AbstractSet[str] = SUPPORTED_EXTENSIONS,
    ) -> None:
        self._root = root
        self._recursive = recursive
        self._include_heic = include_heic
        self._extensions = frozenset(ext.lower() for ext in extensions)

    @property
    def root(self) -> Path:
        """Root directory scanned by this source."""
        return self._root

    def list_photos(self) -> SourceListing:
        """Scan the local directory and return ``SourcePhoto`` items in sorted order."""
        scan_exts = self._extensions | {".heic"}
        discovered = scan_photos(
            self._root,
            extensions=scan_exts,
            recursive=self._recursive,
            include_fingerprints=True,
        )
        photos: list[SourcePhoto] = []
        skipped_heic = 0
        for photo in discovered:
            suffix = PurePosixPath(photo.rel_path).suffix.lower()
            if suffix == ".heic" and not self._include_heic:
                skipped_heic += 1
                continue
            if suffix not in self._extensions and not (suffix == ".heic" and self._include_heic):
                continue
            fp = photo.fingerprint or PhotoFingerprint()
            photos.append(
                SourcePhoto(
                    rel_path=photo.rel_path,
                    fingerprint=fp,
                    local_path=photo.path,
                )
            )
        return SourceListing(photos=tuple(photos), skipped_heic=skipped_heic)

    def fetch_bytes(self, photo: SourcePhoto) -> bytes:
        """Read raw file bytes from the local filesystem."""
        target = photo.local_path if photo.local_path is not None else self._root / photo.rel_path
        return target.read_bytes()


def utc_timestamp(now: datetime | None = None) -> str:
    """Format ``now`` (defaulting to current UTC) as ``YYYY-MM-DDTHH:MM:SSZ``."""
    dt = datetime.now(UTC) if now is None else now.astimezone(UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def format_utc_log(
    message: str,
    *,
    level: str = "WARNING",
    now: datetime | None = None,
) -> str:
    """Prefix an operational log/warning line with a UTC ISO-8601 timestamp."""
    return f"{utc_timestamp(now)} [{level.upper()}] {message}"


def check_shrinkage_guard(
    prev_count: int,
    current_count: int,
    *,
    min_ratio: float = DEFAULT_MIN_SHRINKAGE_RATIO,
) -> None:
    """Abort before destructive pruning if discovered photo count dropped >50%."""
    if prev_count < 0 or current_count < 0:
        raise ValueError("Counts must be non-negative")
    if not (0.0 < min_ratio <= 1.0):
        raise ValueError("min_ratio must be in (0.0, 1.0]")
    if prev_count > 0 and current_count < prev_count * min_ratio:
        drop_pct = int(round((1.0 - min_ratio) * 100))
        raise ShrinkageGuardError(
            f"discovered count dropped from {prev_count} to {current_count} "
            f"(>{drop_pct}%); aborting before prune"
        )


def check_error_rate_guard(
    error_count: int,
    total_count: int,
    *,
    max_error_fraction: float = DEFAULT_MAX_ERROR_FRACTION,
    unit: str = "photos",
) -> None:
    """Abort if failure rate exceeds ``max_error_fraction`` (>20%)."""
    if error_count < 0 or total_count < 0:
        raise ValueError("Counts must be non-negative")
    if not (0.0 <= max_error_fraction <= 1.0):
        raise ValueError("max_error_fraction must be in [0.0, 1.0]")
    if total_count > 0 and error_count > max_error_fraction * total_count:
        pct = int(round(max_error_fraction * 100))
        raise ErrorRateGuardError(
            f"{error_count} of {total_count} {unit} failed (>{pct}%); aborting"
        )


def load_env_file(
    path: Path | None = None,
    *,
    environ: MutableMapping[str, str] | None = None,
) -> Path | None:
    """Load ``KEY=VALUE`` pairs from an env file without overriding existing env vars.

    Designed for bare cron or minimal container environments. Silently returns ``None``
    if the file does not exist or cannot be read.
    """
    target_env: MutableMapping[str, str] = os.environ if environ is None else environ
    env_path = path or Path(target_env.get("PHOTO_APP_ENV_FILE") or DEFAULT_ENV_FILE)
    try:
        text = env_path.read_text(encoding="utf-8")
    except OSError:
        return None

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        if not key or key in target_env:
            continue
        cleaned_val = value.strip()
        if len(cleaned_val) >= 2 and cleaned_val[0] == cleaned_val[-1] and cleaned_val[0] in "'\"":
            cleaned_val = cleaned_val[1:-1]
        target_env[key] = cleaned_val
    return env_path


class SyncLock:
    """Cross-platform non-blocking exclusive file lock preventing overlapping sync runs."""

    def __init__(self, path: Path, handle: IO[bytes]) -> None:
        self._path = path
        self._handle = handle
        self._released = False

    @property
    def path(self) -> Path:
        """Filesystem path to the underlying lock file."""
        return self._path

    def release(self) -> None:
        """Release the OS file lock and close the underlying handle."""
        if self._released:
            return
        self._released = True
        try:
            if sys.platform == "win32":
                import msvcrt

                self._handle.seek(0)
                msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            self._handle.close()


@contextmanager
def acquire_sync_lock(
    lock_dir: Path,
    *,
    lock_name: str = ".sync.lock",
) -> Iterator[SyncLock | None]:
    """Try to acquire an exclusive non-blocking sync lock inside ``lock_dir``.

    Yields a :class:`SyncLock` when acquired, or ``None`` if another run already holds
    the lock. Uses ``fcntl.flock`` on Unix/Linux/Raspberry Pi and ``msvcrt.locking`` on Windows.
    """
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / lock_name
    handle = lock_path.open("a+b")
    acquired = False
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                acquired = True
            except OSError:
                acquired = False
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except OSError:
                acquired = False
    except Exception:
        handle.close()
        raise

    if not acquired:
        handle.close()
        yield None
        return

    lock = SyncLock(lock_path, handle)
    try:
        yield lock
    finally:
        lock.release()
