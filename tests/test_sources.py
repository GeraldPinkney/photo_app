"""Unit tests for photo sources, Nextcloud WebDAV adapter, and sync safety guards."""

from __future__ import annotations

import ast
import re
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from PIL import Image

from photo_app.sources import (
    ErrorRateGuardError,
    LocalFolderSource,
    NextcloudConfig,
    NextcloudWebDAVSource,
    PhotoSource,
    ShrinkageGuardError,
    SkippedCollection,
    SourcePhoto,
    SyncError,
    acquire_sync_lock,
    check_error_rate_guard,
    check_shrinkage_guard,
    format_utc_log,
    load_env_file,
    utc_timestamp,
)

_ROOT_PROPFIND_XML = b"""<?xml version="1.0" encoding="utf-8"?>
<d:multistatus xmlns:d="DAV:" xmlns:oc="http://owncloud.org/ns" xmlns:nc="http://nextcloud.org/ns">
  <d:response>
    <d:href>/remote.php/dav/files/kiosk/Photos/</d:href>
    <d:propstat>
      <d:prop>
        <d:resourcetype><d:collection/></d:resourcetype>
        <d:getetag>"root-etag"</d:getetag>
      </d:prop>
      <d:status>HTTP/1.1 200 OK</d:status>
    </d:propstat>
  </d:response>
  <d:response>
    <d:href>/remote.php/dav/files/kiosk/Photos/Vacation%202026/</d:href>
    <d:propstat>
      <d:prop>
        <d:resourcetype><d:collection/></d:resourcetype>
        <d:getetag>"vac-etag"</d:getetag>
      </d:prop>
      <d:status>HTTP/1.1 200 OK</d:status>
    </d:propstat>
  </d:response>
  <d:response>
    <d:href>/remote.php/dav/files/kiosk/Photos/garden.jpg</d:href>
    <d:propstat>
      <d:prop>
        <d:getcontentlanguage/>
      </d:prop>
      <d:status>HTTP/1.1 404 Not Found</d:status>
    </d:propstat>
    <d:propstat>
      <d:prop>
        <d:resourcetype/>
        <d:getetag>"garden-1"</d:getetag>
        <d:getlastmodified>Mon, 01 Jun 2026 10:00:00 GMT</d:getlastmodified>
        <d:getcontentlength>1024</d:getcontentlength>
      </d:prop>
      <d:status>HTTP/1.1 200 OK</d:status>
    </d:propstat>
  </d:response>
  <d:response>
    <d:href>/remote.php/dav/files/kiosk/Photos/IMG_0001.HEIC</d:href>
    <d:propstat>
      <d:prop>
        <d:resourcetype/>
        <d:getetag>"heic-1"</d:getetag>
        <d:getlastmodified>Mon, 01 Jun 2026 10:05:00 GMT</d:getlastmodified>
        <d:getcontentlength>2048</d:getcontentlength>
      </d:prop>
      <d:status>HTTP/1.1 200 OK</d:status>
    </d:propstat>
  </d:response>
  <d:response>
    <d:href>/remote.php/dav/files/kiosk/Photos/notes.txt</d:href>
    <d:propstat>
      <d:prop>
        <d:resourcetype/>
        <d:getetag>"txt-1"</d:getetag>
        <d:getlastmodified>Mon, 01 Jun 2026 10:06:00 GMT</d:getlastmodified>
        <d:getcontentlength>42</d:getcontentlength>
      </d:prop>
      <d:status>HTTP/1.1 200 OK</d:status>
    </d:propstat>
  </d:response>
</d:multistatus>
"""

_SUBDIR_PROPFIND_XML = b"""<?xml version="1.0" encoding="utf-8"?>
<d:multistatus xmlns:d="DAV:">
  <d:response>
    <d:href>/remote.php/dav/files/kiosk/Photos/Vacation%202026/</d:href>
    <d:propstat>
      <d:prop>
        <d:resourcetype><d:collection/></d:resourcetype>
      </d:prop>
      <d:status>HTTP/1.1 200 OK</d:status>
    </d:propstat>
  </d:response>
  <d:response>
    <d:href>/remote.php/dav/files/kiosk/Photos/Vacation%202026/caf%C3%A9.png</d:href>
    <d:propstat>
      <d:prop>
        <d:resourcetype/>
        <d:getetag>"cafe-1"</d:getetag>
        <d:getlastmodified>Tue, 02 Jun 2026 12:30:00 GMT</d:getlastmodified>
        <d:getcontentlength>4096</d:getcontentlength>
      </d:prop>
      <d:status>HTTP/1.1 200 OK</d:status>
    </d:propstat>
  </d:response>
</d:multistatus>
"""


def _make_config(
    *,
    base_url: str = "https://cloud.example.com/remote.php/dav/files/kiosk/Photos/",
    include_heic: bool = False,
) -> NextcloudConfig:
    return NextcloudConfig(
        base_url=base_url,
        username="kiosk",
        app_password="secret-app-password",
        include_heic=include_heic,
    )


def test_nextcloud_propfind_nested_collections_url_decoding_and_heic_toggle() -> None:
    seen_methods: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_methods.append(request.method)
        assert request.method == "PROPFIND"
        assert request.headers.get("Depth") == "1"
        if request.url.raw_path.endswith(b"/Photos/"):
            return httpx.Response(207, content=_ROOT_PROPFIND_XML)
        if request.url.raw_path.endswith(b"/Photos/Vacation%202026/"):
            return httpx.Response(207, content=_SUBDIR_PROPFIND_XML)
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)

    # 1. Default include_heic=False skips .heic and records skipped_heic=1
    with httpx.Client(transport=transport) as client:
        source = NextcloudWebDAVSource(_make_config(include_heic=False), client=client)
        assert isinstance(source, PhotoSource)
        listing = source.list_photos()

    assert seen_methods == ["PROPFIND", "PROPFIND"]
    assert listing.skipped_heic == 1
    assert [p.rel_path for p in listing.photos] == [
        "Vacation 2026/café.png",
        "garden.jpg",
    ]
    garden = listing.photos[1]
    assert garden.fingerprint.etag == '"garden-1"'
    assert garden.fingerprint.size == 1024
    assert garden.fingerprint.mtime == pytest.approx(
        datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC).timestamp()
    )
    assert garden.url == "https://cloud.example.com/remote.php/dav/files/kiosk/Photos/garden.jpg"

    # 2. include_heic=True includes IMG_0001.HEIC and sets skipped_heic=0
    with httpx.Client(transport=transport) as client:
        source_heic = NextcloudWebDAVSource(_make_config(include_heic=True), client=client)
        listing_heic = source_heic.list_photos()

    assert listing_heic.skipped_heic == 0
    assert [p.rel_path for p in listing_heic.photos] == [
        "IMG_0001.HEIC",
        "Vacation 2026/café.png",
        "garden.jpg",
    ]


def test_nextcloud_handles_reverse_proxy_href_prefix_and_invalid_xml() -> None:
    proxied_xml = b"""<?xml version="1.0" encoding="utf-8"?>
    <d:multistatus xmlns:d="DAV:">
      <d:response>
        <d:href>/nextcloud/remote.php/dav/files/kiosk/Photos/</d:href>
        <d:propstat>
          <d:prop><d:resourcetype><d:collection/></d:resourcetype></d:prop>
          <d:status>HTTP/1.1 200 OK</d:status>
        </d:propstat>
      </d:response>
      <d:response>
        <d:href>/nextcloud/remote.php/dav/files/kiosk/Photos/2026/sunset.jpg</d:href>
        <d:propstat>
          <d:prop>
            <d:resourcetype/>
            <d:getetag>"sun-1"</d:getetag>
            <d:getcontentlength>512</d:getcontentlength>
          </d:prop>
          <d:status>HTTP/1.1 200 OK</d:status>
        </d:propstat>
      </d:response>
    </d:multistatus>
    """

    def _proxy_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(207, content=proxied_xml)

    with httpx.Client(transport=httpx.MockTransport(_proxy_handler)) as client:
        source = NextcloudWebDAVSource(_make_config(), client=client)
        listing = source.list_photos()

    assert [p.rel_path for p in listing.photos] == ["2026/sunset.jpg"]
    assert listing.photos[0].fingerprint.etag == '"sun-1"'

    # Invalid XML raises SyncError immediately without retrying
    attempts = 0

    def _bad_xml_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(207, content=b"<d:multistatus><broken")

    sleeps: list[float] = []
    with httpx.Client(transport=httpx.MockTransport(_bad_xml_handler)) as client:
        bad_source = NextcloudWebDAVSource(_make_config(), client=client, sleep=sleeps.append)
        with pytest.raises(SyncError, match="invalid WebDAV XML"):
            bad_source.list_photos()
    assert attempts == 1
    assert sleeps == []


def test_propfind_retries_transient_timeout_with_backoff_and_utc_logs() -> None:
    attempts = 0
    sleeps: list[float] = []
    logs: list[str] = []

    def _flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("simulated timeout", request=request)
        if request.url.path.endswith("/Photos/"):
            return httpx.Response(207, content=_ROOT_PROPFIND_XML)
        return httpx.Response(207, content=_SUBDIR_PROPFIND_XML)

    with httpx.Client(transport=httpx.MockTransport(_flaky_handler)) as client:
        source = NextcloudWebDAVSource(
            _make_config(),
            client=client,
            sleep=sleeps.append,
            log=logs.append,
        )
        listing = source.list_photos()

    assert len(listing.photos) == 2
    assert attempts == 3  # attempt 1 timeout + attempt 2 root OK + subdir OK
    assert sleeps == [5.0]
    assert len(logs) == 1
    assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z \[WARNING\]", logs[0])
    assert "retrying" in logs[0].lower()


def test_propfind_fails_cleanly_after_three_consecutive_timeouts() -> None:
    attempts = 0
    sleeps: list[float] = []
    logs: list[str] = []

    def _always_timeout(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectTimeout("host unreachable", request=request)

    with httpx.Client(transport=httpx.MockTransport(_always_timeout)) as client:
        source = NextcloudWebDAVSource(
            _make_config(),
            client=client,
            sleep=sleeps.append,
            log=logs.append,
        )
        with pytest.raises(SyncError, match="3 attempts"):
            source.list_photos()

    assert attempts == 3
    assert sleeps == [5.0, 20.0]
    assert len(logs) == 2


@pytest.mark.parametrize("status_code", [401, 404, 500, 507])
def test_propfind_http_errors_fail_immediately_without_retry(status_code: int) -> None:
    attempts = 0
    sleeps: list[float] = []

    def _http_error(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status_code)

    with httpx.Client(transport=httpx.MockTransport(_http_error)) as client:
        source = NextcloudWebDAVSource(
            _make_config(),
            client=client,
            sleep=sleeps.append,
        )
        with pytest.raises(SyncError, match=f"HTTP {status_code}"):
            source.list_photos()

    assert attempts == 1
    assert sleeps == []


def test_nextcloud_streaming_download_and_error_handling(tmp_path: Path) -> None:
    payload = b"\xff\xd8" + (b"x" * 100_000) + b"\xff\xd9"

    def _download_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        if request.url.path.endswith("garden.jpg"):
            return httpx.Response(200, content=payload)
        return httpx.Response(404)

    photo_ok = SourcePhoto(
        rel_path="garden.jpg",
        fingerprint=NextcloudWebDAVSource.fingerprint_from_meta(
            etag='"g1"', size=len(payload), mtime=None
        ),
        url="https://cloud.example.com/remote.php/dav/files/kiosk/Photos/garden.jpg",
    )
    photo_missing = SourcePhoto(
        rel_path="missing.jpg",
        fingerprint=NextcloudWebDAVSource.fingerprint_from_meta(etag=None, size=None, mtime=None),
        url="https://cloud.example.com/remote.php/dav/files/kiosk/Photos/missing.jpg",
    )

    with httpx.Client(transport=httpx.MockTransport(_download_handler)) as client:
        source = NextcloudWebDAVSource(_make_config(), client=client)
        assert source.fetch_bytes(photo_ok) == payload

        dest = tmp_path / "dl.jpg"
        written = source.download_to_file(photo_ok, dest)
        assert written == len(payload)
        assert dest.read_bytes() == payload

        with pytest.raises(SyncError, match="HTTP 404"):
            source.fetch_bytes(photo_missing)


def test_shrinkage_and_error_rate_safety_guards() -> None:
    # Shrinkage guard: >50% drop aborts; ==50% and prev==0 allowed
    check_shrinkage_guard(0, 0)
    check_shrinkage_guard(10, 5)
    check_shrinkage_guard(10, 10)
    with pytest.raises(ShrinkageGuardError, match=">50%"):
        check_shrinkage_guard(10, 4)

    # Error-rate guard: >20% aborts; ==20% and total==0 allowed
    check_error_rate_guard(0, 0)
    check_error_rate_guard(2, 10)
    with pytest.raises(ErrorRateGuardError, match=">20%"):
        check_error_rate_guard(3, 10)


def test_sync_lock_blocks_overlapping_run_and_releases_cleanly(tmp_path: Path) -> None:
    with acquire_sync_lock(tmp_path) as first_lock:
        assert first_lock is not None
        # Second non-blocking acquisition while first holds the lock must not succeed
        with acquire_sync_lock(tmp_path) as second_lock:
            assert second_lock is None

    # After release, acquisition succeeds again
    with acquire_sync_lock(tmp_path) as third_lock:
        assert third_lock is not None


def test_load_env_file_and_config_from_env(tmp_path: Path) -> None:
    env_file = tmp_path / "env"
    env_file.write_text(
        "# Comment line\n"
        "NEXTCLOUD_PHOTO_URL='https://nc.example.com/remote.php/dav/files/u/Photos'\n"
        'export NEXTCLOUD_PHOTO_USER="alice"\n'
        "NEXTCLOUD_PHOTO_APP_PASSWORD=app-pass-123\n"
        "EXISTING_VAR=from_file\n",
        encoding="utf-8",
    )

    env: dict[str, str] = {"EXISTING_VAR": "from_env"}
    load_env_file(env_file, environ=env)
    assert env["EXISTING_VAR"] == "from_env"
    assert env["NEXTCLOUD_PHOTO_USER"] == "alice"
    assert env["NEXTCLOUD_PHOTO_APP_PASSWORD"] == "app-pass-123"

    cfg = NextcloudConfig.from_env(environ=env)
    assert cfg.base_url == "https://nc.example.com/remote.php/dav/files/u/Photos/"
    assert cfg.username == "alice"
    assert cfg.app_password == "app-pass-123"

    # Missing file is silently ignored
    load_env_file(tmp_path / "does-not-exist", environ=env)

    # Missing required vars raises ValueError
    with pytest.raises(ValueError, match="NEXTCLOUD_PHOTO_URL"):
        NextcloudConfig.from_env(environ={})


def test_local_folder_source_and_utc_log_formatting(tmp_path: Path) -> None:
    img_path = tmp_path / "2026" / "pic.jpg"
    img_path.parent.mkdir(parents=True)
    img = Image.new("RGB", (32, 24), (10, 20, 30))
    try:
        img.save(img_path, format="JPEG")
    finally:
        img.close()

    source = LocalFolderSource(tmp_path)
    assert isinstance(source, PhotoSource)
    listing = source.list_photos()
    assert len(listing.photos) == 1
    assert listing.photos[0].rel_path == "2026/pic.jpg"
    assert source.fetch_bytes(listing.photos[0]) == img_path.read_bytes()

    ts = utc_timestamp(datetime(2026, 6, 1, 9, 5, 3, tzinfo=UTC))
    assert ts == "2026-06-01T09:05:03Z"
    assert (
        format_utc_log(
            "PROPFIND failed", level="ERROR", now=datetime(2026, 6, 1, 9, 5, 3, tzinfo=UTC)
        )
        == "2026-06-01T09:05:03Z [ERROR] PROPFIND failed"
    )


def _propfind_xml(
    collection_path: str,
    *,
    subdirs: tuple[str, ...] = (),
    files: tuple[str, ...] = (),
) -> bytes:
    base = collection_path.rstrip("/") + "/"
    responses = [
        f"""  <d:response>
    <d:href>{base}</d:href>
    <d:propstat>
      <d:prop><d:resourcetype><d:collection/></d:resourcetype></d:prop>
      <d:status>HTTP/1.1 200 OK</d:status>
    </d:propstat>
  </d:response>"""
    ]
    for sub in subdirs:
        sub_href = f"{base}{sub.strip('/')}/"
        responses.append(
            f"""  <d:response>
    <d:href>{sub_href}</d:href>
    <d:propstat>
      <d:prop><d:resourcetype><d:collection/></d:resourcetype></d:prop>
      <d:status>HTTP/1.1 200 OK</d:status>
    </d:propstat>
  </d:response>"""
        )
    for fname in files:
        file_href = f"{base}{fname.lstrip('/')}"
        responses.append(
            f"""  <d:response>
    <d:href>{file_href}</d:href>
    <d:propstat>
      <d:prop>
        <d:resourcetype/>
        <d:getetag>"{fname}-etag"</d:getetag>
        <d:getcontentlength>1024</d:getcontentlength>
      </d:prop>
      <d:status>HTTP/1.1 200 OK</d:status>
    </d:propstat>
  </d:response>"""
        )
    body = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<d:multistatus xmlns:d="DAV:">\n' + "\n".join(responses) + "\n</d:multistatus>\n"
    )
    return body.encode("utf-8")


def _build_url_map_transport(
    routes: dict[str, tuple[int, bytes]],
    requested_paths: list[str],
) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        if request.url.path in routes:
            status, payload = routes[request.url.path]
            return httpx.Response(status, content=payload)
        return httpx.Response(404, content=b"Not Found")

    return httpx.MockTransport(_handler)


def test_nextcloud_skips_dot_directories_without_requesting_them() -> None:
    root = "/remote.php/dav/files/kiosk/Photos/"
    requested: list[str] = []
    routes = {
        root: (
            207,
            _propfind_xml(
                root,
                subdirs=(".idea", ".git", "Album"),
                files=("root.jpg",),
            ),
        ),
        f"{root}Album/": (
            207,
            _propfind_xml(
                f"{root}Album/",
                subdirs=(".hidden_nested",),
                files=("ok.jpg",),
            ),
        ),
        # If the crawler ever requested .idea/ or .git/ it would hit 403!
        f"{root}.idea/": (403, b"<html>403 Forbidden</html>"),
        f"{root}.git/": (403, b"<html>403 Forbidden</html>"),
        f"{root}Album/.hidden_nested/": (403, b"<html>403 Forbidden</html>"),
    }

    with httpx.Client(transport=_build_url_map_transport(routes, requested)) as client:
        source = NextcloudWebDAVSource(_make_config(), client=client)
        listing = source.list_photos()

    assert [p.rel_path for p in listing.photos] == ["Album/ok.jpg", "root.jpg"]
    assert listing.skipped_collections == ()
    assert not any("/." in path for path in requested)


@pytest.mark.parametrize("soft_status", [403, 404, 423])
def test_nextcloud_soft_skips_unreadable_child_subtree_and_keeps_siblings(
    soft_status: int,
) -> None:
    root = "/remote.php/dav/files/kiosk/Photos/"
    requested: list[str] = []
    logs: list[str] = []
    # 5 collections total (root + 4 children): 1 unreadable = 20% (within <= 20% guard)
    routes = {
        root: (
            207,
            _propfind_xml(
                root,
                subdirs=("Locked", "Ok1", "Ok2", "Ok3"),
                files=("root.jpg",),
            ),
        ),
        f"{root}Locked/": (soft_status, b"<html>denied</html>"),
        f"{root}Ok1/": (207, _propfind_xml(f"{root}Ok1/", files=("a.jpg",))),
        f"{root}Ok2/": (207, _propfind_xml(f"{root}Ok2/", files=("b.jpg",))),
        f"{root}Ok3/": (207, _propfind_xml(f"{root}Ok3/", files=("c.jpg",))),
    }

    with httpx.Client(transport=_build_url_map_transport(routes, requested)) as client:
        source = NextcloudWebDAVSource(_make_config(), client=client, log=logs.append)
        listing = source.list_photos()

    assert [p.rel_path for p in listing.photos] == [
        "Ok1/a.jpg",
        "Ok2/b.jpg",
        "Ok3/c.jpg",
        "root.jpg",
    ]
    assert listing.collections_visited == 5
    assert listing.skipped_collections == (
        SkippedCollection(collection="Locked", status=soft_status),
    )
    assert len(logs) == 1
    assert str(soft_status) in logs[0]
    assert "Locked" in logs[0]


@pytest.mark.parametrize("root_status", [401, 403, 500])
def test_nextcloud_root_collection_errors_remain_fatal(root_status: int) -> None:
    root = "/remote.php/dav/files/kiosk/Photos/"
    requested: list[str] = []
    routes = {root: (root_status, b"denied")}

    with httpx.Client(transport=_build_url_map_transport(routes, requested)) as client:
        source = NextcloudWebDAVSource(_make_config(), client=client)
        with pytest.raises(SyncError, match=f"HTTP {root_status}"):
            source.list_photos()
    assert len(requested) == 1


@pytest.mark.parametrize("fatal_child_status", [401, 500, 503])
def test_nextcloud_child_auth_and_5xx_errors_remain_fatal(fatal_child_status: int) -> None:
    root = "/remote.php/dav/files/kiosk/Photos/"
    requested: list[str] = []
    routes = {
        root: (207, _propfind_xml(root, subdirs=("Broken", "Ok1", "Ok2", "Ok3"))),
        f"{root}Broken/": (fatal_child_status, b"server error"),
        f"{root}Ok1/": (207, _propfind_xml(f"{root}Ok1/", files=("a.jpg",))),
        f"{root}Ok2/": (207, _propfind_xml(f"{root}Ok2/", files=("b.jpg",))),
        f"{root}Ok3/": (207, _propfind_xml(f"{root}Ok3/", files=("c.jpg",))),
    }

    with httpx.Client(transport=_build_url_map_transport(routes, requested)) as client:
        source = NextcloudWebDAVSource(_make_config(), client=client)
        with pytest.raises(SyncError, match=f"HTTP {fatal_child_status}"):
            source.list_photos()


def test_nextcloud_aborts_via_error_rate_guard_when_over_20_percent_collections_unreadable() -> (
    None
):
    root = "/remote.php/dav/files/kiosk/Photos/"
    requested: list[str] = []
    # 5 collections total (root + 4 children): 2 unreadable = 40% (> 20% guard!)
    routes = {
        root: (207, _propfind_xml(root, subdirs=("Bad1", "Bad2", "Ok1", "Ok2"))),
        f"{root}Bad1/": (403, b"forbidden"),
        f"{root}Bad2/": (403, b"forbidden"),
        f"{root}Ok1/": (207, _propfind_xml(f"{root}Ok1/", files=("a.jpg",))),
        f"{root}Ok2/": (207, _propfind_xml(f"{root}Ok2/", files=("b.jpg",))),
    }

    with httpx.Client(transport=_build_url_map_transport(routes, requested)) as client:
        source = NextcloudWebDAVSource(_make_config(), client=client, log=lambda _: None)
        with pytest.raises(ErrorRateGuardError, match=">20%"):
            source.list_photos()


def test_nextcloud_parses_oc_favorite_and_tolerates_missing_property() -> None:
    seen_bodies: list[bytes] = []
    xml_body = b"""<?xml version="1.0" encoding="utf-8"?>
<d:multistatus xmlns:d="DAV:" xmlns:oc="http://owncloud.org/ns">
  <d:response>
    <d:href>/remote.php/dav/files/kiosk/Photos/</d:href>
    <d:propstat>
      <d:prop>
        <d:resourcetype><d:collection/></d:resourcetype>
      </d:prop>
      <d:status>HTTP/1.1 200 OK</d:status>
    </d:propstat>
  </d:response>
  <d:response>
    <d:href>/remote.php/dav/files/kiosk/Photos/starred_int.jpg</d:href>
    <d:propstat>
      <d:prop>
        <d:resourcetype/>
        <d:getetag>"s1"</d:getetag>
        <d:getcontentlength>100</d:getcontentlength>
        <oc:favorite>1</oc:favorite>
      </d:prop>
      <d:status>HTTP/1.1 200 OK</d:status>
    </d:propstat>
  </d:response>
  <d:response>
    <d:href>/remote.php/dav/files/kiosk/Photos/starred_bool.jpg</d:href>
    <d:propstat>
      <d:prop>
        <d:resourcetype/>
        <d:getetag>"s2"</d:getetag>
        <d:getcontentlength>100</d:getcontentlength>
        <oc:favorite>true</oc:favorite>
      </d:prop>
      <d:status>HTTP/1.1 200 OK</d:status>
    </d:propstat>
  </d:response>
  <d:response>
    <d:href>/remote.php/dav/files/kiosk/Photos/unstarred.jpg</d:href>
    <d:propstat>
      <d:prop>
        <d:resourcetype/>
        <d:getetag>"u1"</d:getetag>
        <d:getcontentlength>100</d:getcontentlength>
        <oc:favorite>0</oc:favorite>
      </d:prop>
      <d:status>HTTP/1.1 200 OK</d:status>
    </d:propstat>
  </d:response>
  <d:response>
    <d:href>/remote.php/dav/files/kiosk/Photos/plain_dav.jpg</d:href>
    <d:propstat>
      <d:prop>
        <oc:favorite/>
      </d:prop>
      <d:status>HTTP/1.1 404 Not Found</d:status>
    </d:propstat>
    <d:propstat>
      <d:prop>
        <d:resourcetype/>
        <d:getetag>"p1"</d:getetag>
        <d:getcontentlength>100</d:getcontentlength>
      </d:prop>
      <d:status>HTTP/1.1 200 OK</d:status>
    </d:propstat>
  </d:response>
</d:multistatus>
"""

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(request.content)
        return httpx.Response(207, content=xml_body)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        source = NextcloudWebDAVSource(_make_config(), client=client)
        listing = source.list_photos()

    assert len(seen_bodies) == 1
    assert b"http://owncloud.org/ns" in seen_bodies[0]
    assert b"favorite" in seen_bodies[0]

    by_rel = {p.rel_path: p for p in listing.photos}
    assert by_rel["starred_int.jpg"].favorite is True
    assert by_rel["starred_bool.jpg"].favorite is True
    assert by_rel["unstarred.jpg"].favorite is False
    assert by_rel["plain_dav.jpg"].favorite is False


def test_nextcloud_skips_excluded_folders_and_supports_env_override() -> None:
    root = "/remote.php/dav/files/kiosk/Photos/"
    requested: list[str] = []
    routes = {
        root: (
            207,
            _propfind_xml(
                root,
                subdirs=("Keep", "no-frame", "No-Frame", ".no-frame", "Private"),
                files=("root.jpg",),
            ),
        ),
        f"{root}Keep/": (
            207,
            _propfind_xml(f"{root}Keep/", subdirs=("no-frame",), files=("good.jpg",)),
        ),
        f"{root}Keep/no-frame/": (
            207,
            _propfind_xml(f"{root}Keep/no-frame/", files=("nested.jpg",)),
        ),
        f"{root}no-frame/": (207, _propfind_xml(f"{root}no-frame/", files=("hidden1.jpg",))),
        f"{root}No-Frame/": (207, _propfind_xml(f"{root}No-Frame/", files=("hidden2.jpg",))),
        f"{root}.no-frame/": (207, _propfind_xml(f"{root}.no-frame/", files=("hidden3.jpg",))),
        f"{root}Private/": (207, _propfind_xml(f"{root}Private/", files=("priv.jpg",))),
    }

    # 1. Default exclude_folders skips no-frame (case-insensitive, nested) and dotdirs
    with httpx.Client(transport=_build_url_map_transport(routes, requested)) as client:
        source = NextcloudWebDAVSource(_make_config(), client=client)
        listing = source.list_photos()

    assert [p.rel_path for p in listing.photos] == ["Keep/good.jpg", "Private/priv.jpg", "root.jpg"]
    assert all("no-frame" not in path.lower() for path in requested)

    # 2. NEXTCLOUD_PHOTO_EXCLUDE_FOLDERS configures custom exclude folder names via from_env()
    requested_custom: list[str] = []
    cfg_custom = NextcloudConfig.from_env(
        environ={
            "NEXTCLOUD_PHOTO_URL": "https://cloud.example.com/remote.php/dav/files/kiosk/Photos/",
            "NEXTCLOUD_PHOTO_USER": "kiosk",
            "NEXTCLOUD_PHOTO_APP_PASSWORD": "secret",
            "NEXTCLOUD_PHOTO_EXCLUDE_FOLDERS": "private, no-frame",
        }
    )
    assert cfg_custom.exclude_folders == frozenset({"private", "no-frame"})
    with httpx.Client(transport=_build_url_map_transport(routes, requested_custom)) as client:
        listing_custom = NextcloudWebDAVSource(cfg_custom, client=client).list_photos()
    assert [p.rel_path for p in listing_custom.photos] == ["Keep/good.jpg", "root.jpg"]
    assert all("private" not in path.lower() for path in requested_custom)

    # 3. Explicitly blank NEXTCLOUD_PHOTO_EXCLUDE_FOLDERS disables non-dot folder exclusions
    cfg_none = NextcloudConfig.from_env(
        environ={
            "NEXTCLOUD_PHOTO_URL": "https://cloud.example.com/remote.php/dav/files/kiosk/Photos/",
            "NEXTCLOUD_PHOTO_USER": "kiosk",
            "NEXTCLOUD_PHOTO_APP_PASSWORD": "secret",
            "NEXTCLOUD_PHOTO_EXCLUDE_FOLDERS": "",
        }
    )
    assert cfg_none.exclude_folders == frozenset()


def test_sources_modules_have_no_cli_or_ml_imports() -> None:
    sources_dir = Path(__file__).resolve().parents[1] / "src" / "photo_app" / "sources"
    forbidden = ("photo_app.cli", "onnxruntime", "torch", "transformers")
    for py_file in sorted(sources_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(
                        alias.name == f or alias.name.startswith(f"{f}.") for f in forbidden
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(
                    node.module == f or node.module.startswith(f"{f}.") for f in forbidden
                )
