"""Read-only Nextcloud WebDAV photo source adapter with bounded retries and safety rails."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path, PurePosixPath
from types import TracebackType
from urllib.parse import unquote, urljoin, urlparse

import httpx

from photo_app.models import PhotoFingerprint
from photo_app.sources.base import (
    SkippedCollection,
    SourceListing,
    SourcePhoto,
    SyncError,
    check_error_rate_guard,
    format_utc_log,
)

DAV_NS = "{DAV:}"
OC_NS = "{http://owncloud.org/ns}"
PROPFIND_BODY = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<d:propfind xmlns:d="DAV:" xmlns:oc="http://owncloud.org/ns">'
    "<d:prop>"
    "<d:resourcetype/>"
    "<d:getetag/>"
    "<d:getlastmodified/>"
    "<d:getcontentlength/>"
    "<oc:favorite/>"
    "</d:prop>"
    "</d:propfind>"
)

WEBDAV_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
DEFAULT_EXCLUDE_FOLDERS: frozenset[str] = frozenset({"no-frame"})
HEIC_EXTENSION = ".heic"
SOFT_COLLECTION_ERROR_STATUSES: frozenset[int] = frozenset({403, 404, 423})
DEFAULT_DOWNLOAD_CHUNK_SIZE = 65536
DEFAULT_PROPFIND_MAX_ATTEMPTS = 3
DEFAULT_PROPFIND_BACKOFF_SECONDS: tuple[float, ...] = (5.0, 20.0)


@dataclass(frozen=True, slots=True)
class NextcloudConfig:
    """Configuration for read-only Nextcloud WebDAV photo discovery and streaming downloads."""

    base_url: str
    username: str
    app_password: str
    include_heic: bool = False
    extensions: frozenset[str] = WEBDAV_IMAGE_EXTENSIONS
    exclude_folders: frozenset[str] = DEFAULT_EXCLUDE_FOLDERS
    connect_timeout: float = 10.0
    read_timeout: float = 60.0
    propfind_max_attempts: int = DEFAULT_PROPFIND_MAX_ATTEMPTS
    propfind_backoff_seconds: tuple[float, ...] = DEFAULT_PROPFIND_BACKOFF_SECONDS
    download_chunk_size: int = DEFAULT_DOWNLOAD_CHUNK_SIZE

    def __post_init__(self) -> None:
        normalized_url = self.base_url.strip()
        if not normalized_url:
            raise ValueError("base_url must be non-empty")
        if not self.username.strip():
            raise ValueError("username must be non-empty")
        if not self.app_password.strip():
            raise ValueError("app_password must be non-empty")
        if self.propfind_max_attempts <= 0:
            raise ValueError("propfind_max_attempts must be positive")
        if self.connect_timeout <= 0.0 or self.read_timeout <= 0.0:
            raise ValueError("timeouts must be positive")
        if self.download_chunk_size <= 0:
            raise ValueError("download_chunk_size must be positive")
        object.__setattr__(self, "base_url", normalized_url.rstrip("/") + "/")
        object.__setattr__(self, "extensions", frozenset(ext.lower() for ext in self.extensions))
        object.__setattr__(
            self,
            "exclude_folders",
            frozenset(name.strip().lower() for name in self.exclude_folders if name.strip()),
        )

    @classmethod
    def from_env(
        cls,
        *,
        environ: Mapping[str, str] | None = None,
        include_heic: bool = False,
    ) -> NextcloudConfig:
        """Build a ``NextcloudConfig`` from ``NEXTCLOUD_PHOTO_*`` environment variables."""
        source_env: Mapping[str, str] = os.environ if environ is None else environ
        required = (
            "NEXTCLOUD_PHOTO_URL",
            "NEXTCLOUD_PHOTO_USER",
            "NEXTCLOUD_PHOTO_APP_PASSWORD",
        )
        missing = [name for name in required if not source_env.get(name, "").strip()]
        if missing:
            raise ValueError(f"missing required environment variable(s): {', '.join(missing)}")
        raw_excludes = source_env.get("NEXTCLOUD_PHOTO_EXCLUDE_FOLDERS")
        exclude_folders = (
            DEFAULT_EXCLUDE_FOLDERS
            if raw_excludes is None
            else frozenset(part.strip().lower() for part in raw_excludes.split(",") if part.strip())
        )
        return cls(
            base_url=source_env["NEXTCLOUD_PHOTO_URL"].strip(),
            username=source_env["NEXTCLOUD_PHOTO_USER"].strip(),
            app_password=source_env["NEXTCLOUD_PHOTO_APP_PASSWORD"].strip(),
            include_heic=include_heic,
            exclude_folders=exclude_folders,
        )


def _prop_text(prop: ET.Element, tag: str) -> str:
    elem = prop.find(f"{DAV_NS}{tag}")
    if elem is None or elem.text is None:
        return ""
    return elem.text.strip()


def _is_favorite(prop: ET.Element) -> bool:
    elem = prop.find(f"{OC_NS}favorite")
    if elem is None or elem.text is None:
        return False
    return elem.text.strip().lower() in {"1", "true"}


def _select_ok_prop(response: ET.Element) -> ET.Element | None:
    """Return the first ``<d:prop>`` inside a 200 OK ``<d:propstat>`` block."""
    for propstat in response.findall(f"{DAV_NS}propstat"):
        status_el = propstat.find(f"{DAV_NS}status")
        if status_el is None or status_el.text is None or " 200 " in status_el.text:
            prop = propstat.find(f"{DAV_NS}prop")
            if prop is not None:
                return prop
    return None


def _rel_path_under(resolved_path: str, base_path: str) -> str | None:
    """Return the path relative to ``base_path``, tolerating a reverse-proxy URL prefix.

    Nextcloud behind a reverse proxy can return hrefs such as
    ``/nextcloud/remote.php/dav/files/user/Photos/x.jpg`` when the configured base is
    ``/remote.php/dav/files/user/Photos/``.
    """
    base = base_path.rstrip("/") + "/"
    if resolved_path.startswith(base):
        return resolved_path[len(base) :]
    marker = base.lstrip("/")
    idx = resolved_path.find("/" + marker)
    if idx >= 0:
        return resolved_path[idx + 1 + len(marker) :]
    return None


def _parse_http_mtime(raw_mtime: str) -> float | None:
    if not raw_mtime:
        return None
    try:
        dt = parsedate_to_datetime(raw_mtime)
    except (TypeError, ValueError):
        return None
    return dt.timestamp()


def parse_propfind(
    xml_bytes: bytes,
    collection_url: str,
    base_path: str,
    *,
    include_heic: bool = False,
    extensions: AbstractSet[str] = WEBDAV_IMAGE_EXTENSIONS,
    exclude_folders: AbstractSet[str] = DEFAULT_EXCLUDE_FOLDERS,
) -> tuple[list[str], list[SourcePhoto], int]:
    """Parse a ``Depth: 1`` WebDAV PROPFIND XML body into ``(subdirs, photos, skipped_heic)``."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise SyncError(f"invalid WebDAV XML from {collection_url}: {exc}") from exc

    normalized_exts = frozenset(ext.lower() for ext in extensions)
    excluded_dirs = frozenset(name.strip().lower() for name in exclude_folders if name.strip())
    subdirs: list[str] = []
    photos: list[SourcePhoto] = []
    skipped_heic = 0

    for response in root.findall(f"{DAV_NS}response"):
        href_el = response.find(f"{DAV_NS}href")
        if href_el is None or not href_el.text:
            continue
        resolved_url = urljoin(collection_url, href_el.text.strip())
        resolved_path = unquote(urlparse(resolved_url).path)
        rel_path = _rel_path_under(resolved_path, base_path)
        if rel_path is None or not rel_path:
            continue
        rel_path = rel_path.lstrip("/")

        prop = _select_ok_prop(response)
        if prop is None:
            continue

        resourcetype = prop.find(f"{DAV_NS}resourcetype")
        is_dir = resourcetype is not None and resourcetype.find(f"{DAV_NS}collection") is not None
        if is_dir:
            dir_parts = PurePosixPath(rel_path.rstrip("/")).parts
            if any(part.startswith(".") or part.lower() in excluded_dirs for part in dir_parts):
                continue
            subdirs.append(resolved_url.rstrip("/") + "/")
            continue

        parent_parts = PurePosixPath(rel_path).parts[:-1]
        if any(part.startswith(".") or part.lower() in excluded_dirs for part in parent_parts):
            continue

        suffix = PurePosixPath(rel_path).suffix.lower()
        if suffix == HEIC_EXTENSION:
            if not include_heic:
                skipped_heic += 1
                continue
        elif suffix not in normalized_exts:
            continue

        etag = _prop_text(prop, "getetag") or None
        raw_mtime = _prop_text(prop, "getlastmodified") or None
        mtime_val = _parse_http_mtime(raw_mtime or "")
        size_text = _prop_text(prop, "getcontentlength")
        size = int(size_text) if size_text.isdigit() else None

        photos.append(
            SourcePhoto(
                rel_path=rel_path,
                fingerprint=PhotoFingerprint(size=size, mtime=mtime_val, etag=etag),
                url=resolved_url,
                raw_mtime=raw_mtime,
                favorite=_is_favorite(prop),
            )
        )

    return subdirs, photos, skipped_heic


def _default_log(line: str) -> None:
    sys.stderr.write(line + "\n")


class NextcloudWebDAVSource:
    """Strictly read-only Nextcloud WebDAV photo source backed by ``httpx``."""

    def __init__(
        self,
        config: NextcloudConfig,
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = _default_log,
    ) -> None:
        self._config = config
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.Client(
                auth=(config.username, config.app_password),
                timeout=httpx.Timeout(
                    connect=config.connect_timeout,
                    read=config.read_timeout,
                    write=config.connect_timeout,
                    pool=config.connect_timeout,
                ),
                follow_redirects=True,
            )
        )
        self._sleep = sleep
        self._log = log

    @staticmethod
    def fingerprint_from_meta(
        *,
        etag: str | None,
        size: int | None,
        mtime: float | None,
    ) -> PhotoFingerprint:
        """Convenience constructor building a ``PhotoFingerprint`` from WebDAV properties."""
        return PhotoFingerprint(size=size, mtime=mtime, etag=etag)

    def close(self) -> None:
        """Close the underlying ``httpx.Client`` if owned by this source."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> NextcloudWebDAVSource:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def _propfind_with_retry(
        self,
        collection_url: str,
        *,
        allow_soft_statuses: bool = False,
    ) -> httpx.Response:
        headers = {
            "Depth": "1",
            "Content-Type": "application/xml; charset=utf-8",
        }
        max_attempts = self._config.propfind_max_attempts
        backoffs = self._config.propfind_backoff_seconds

        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                resp = self._client.request(
                    "PROPFIND",
                    collection_url,
                    headers=headers,
                    content=PROPFIND_BODY.encode("utf-8"),
                )
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt >= max_attempts:
                    raise SyncError(
                        f"PROPFIND {collection_url} failed after {max_attempts} attempts: {exc}"
                    ) from exc
                delay = backoffs[min(attempt - 1, len(backoffs) - 1)] if backoffs else 0.0
                self._log(
                    format_utc_log(
                        f"PROPFIND {collection_url} transient error on attempt "
                        f"{attempt}/{max_attempts} ({exc}); retrying in {delay:.1f}s",
                        level="WARNING",
                    )
                )
                self._sleep(delay)
                continue

            if allow_soft_statuses and resp.status_code in SOFT_COLLECTION_ERROR_STATUSES:
                return resp

            # HTTP status errors (401, root 403/404, 5xx, etc.) fail immediately without retrying.
            if resp.status_code not in (200, 207):
                raise SyncError(f"PROPFIND {collection_url} returned HTTP {resp.status_code}")
            return resp

        raise SyncError(
            f"PROPFIND {collection_url} failed after {max_attempts} attempts: {last_exc}"
        )

    def list_photos(self) -> SourceListing:
        """Walk Nextcloud collections via BFS ``Depth: 1`` PROPFIND requests."""
        base_url = self._config.base_url
        base_path = unquote(urlparse(base_url).path).rstrip("/") + "/"
        queue: deque[tuple[str, bool]] = deque([(base_url, True)])
        visited: set[str] = set()
        discovered: list[SourcePhoto] = []
        skipped_heic_total = 0
        skipped_collections: list[SkippedCollection] = []
        collections_visited = 0

        while queue:
            col_url, is_root = queue.popleft()
            norm_path = unquote(urlparse(col_url).path).rstrip("/") + "/"
            if norm_path in visited:
                continue
            visited.add(norm_path)
            collections_visited += 1

            resp = self._propfind_with_retry(col_url, allow_soft_statuses=not is_root)
            if not is_root and resp.status_code in SOFT_COLLECTION_ERROR_STATUSES:
                rel_col = (_rel_path_under(norm_path, base_path) or col_url).strip("/")
                self._log(
                    format_utc_log(
                        f"PROPFIND {rel_col!r} returned HTTP {resp.status_code}; skipping subtree",
                        level="WARNING",
                    )
                )
                skipped_collections.append(
                    SkippedCollection(collection=rel_col, status=resp.status_code)
                )
                continue

            subdirs, photos, skipped_heic = parse_propfind(
                resp.content,
                col_url,
                base_path,
                include_heic=self._config.include_heic,
                extensions=self._config.extensions,
                exclude_folders=self._config.exclude_folders,
            )
            discovered.extend(photos)
            skipped_heic_total += skipped_heic

            for sub in subdirs:
                sub_norm = unquote(urlparse(sub).path).rstrip("/") + "/"
                if sub_norm not in visited:
                    queue.append((sub, False))

        check_error_rate_guard(
            len(skipped_collections),
            collections_visited,
            unit="collections",
        )

        discovered.sort(key=lambda photo: photo.rel_path)
        return SourceListing(
            photos=tuple(discovered),
            skipped_heic=skipped_heic_total,
            skipped_collections=tuple(skipped_collections),
            collections_visited=collections_visited,
        )

    def fetch_bytes(self, photo: SourcePhoto) -> bytes:
        """Stream-download ``photo`` from Nextcloud via HTTP GET into memory."""
        if not photo.url:
            raise ValueError(f"SourcePhoto {photo.rel_path!r} is missing a remote URL")
        buf = io.BytesIO()
        try:
            with self._client.stream("GET", photo.url) as resp:
                if resp.status_code != 200:
                    raise SyncError(f"GET {photo.url} returned HTTP {resp.status_code}")
                for chunk in resp.iter_bytes(chunk_size=self._config.download_chunk_size):
                    if chunk:
                        buf.write(chunk)
        except httpx.HTTPError as exc:
            raise SyncError(f"GET {photo.url} failed: {exc}") from exc
        return buf.getvalue()

    def download_to_file(self, photo: SourcePhoto, dest_path: Path) -> int:
        """Stream-download ``photo`` atomically to ``dest_path`` and return byte count."""
        if not photo.url:
            raise ValueError(f"SourcePhoto {photo.rel_path!r} is missing a remote URL")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        total_bytes = 0
        try:
            with tempfile.NamedTemporaryFile(
                dir=dest_path.parent,
                prefix=f".{dest_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                try:
                    with self._client.stream("GET", photo.url) as resp:
                        if resp.status_code != 200:
                            raise SyncError(f"GET {photo.url} returned HTTP {resp.status_code}")
                        for chunk in resp.iter_bytes(chunk_size=self._config.download_chunk_size):
                            if chunk:
                                tmp_file.write(chunk)
                                total_bytes += len(chunk)
                except httpx.HTTPError as exc:
                    raise SyncError(f"GET {photo.url} failed: {exc}") from exc
            os.replace(tmp_path, dest_path)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return total_bytes
