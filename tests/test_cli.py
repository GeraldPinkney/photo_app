from __future__ import annotations

import ast
import io
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFilter

from photo_app.cli import format_summary_table, parse_csv_labels, run_cli
from photo_app.models import ClassificationResult, Photo


class _FakeClassifier:
    """In-memory fake Stage 2 classifier for offline CLI tests."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []

    @property
    def model_version(self) -> str:
        return "fake-cli-v1"

    def classify(
        self,
        photo: Photo,
        *,
        categories: Sequence[str] = (),
        tags: Sequence[str] = (),
        exclusions: Sequence[str] = (),
    ) -> ClassificationResult:
        cats = tuple(categories)
        tag_t = tuple(tags)
        excs = tuple(exclusions)
        self.calls.append((photo.rel_path, cats, tag_t, excs))

        if "receipt" in photo.rel_path.lower() and "receipt" in excs:
            return ClassificationResult(
                categories=(),
                tags=(),
                scores={},
                exclusions=("receipt",),
                exclusion_scores={"receipt": 0.92},
                model_version=self.model_version,
            )

        top = cats[0] if cats else "uncategorized"
        return ClassificationResult(
            categories=(top,),
            tags=(tag_t[0],) if tag_t else (),
            scores={top: 0.88},
            exclusions=(),
            exclusion_scores={},
            model_version=self.model_version,
        )


def _write_jpeg(
    path: Path,
    size: tuple[int, int] = (1920, 1200),
    *,
    dt_original: str | None = None,
    blur_radius: float = 0.0,
    flip: bool = False,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=(70, 110, 150))
    draw = ImageDraw.Draw(img)
    width, height = size
    for x in range(0, width, 24):
        shade = int(40 + 180 * x / max(1, width - 1))
        if flip:
            shade = 255 - shade
        draw.rectangle((x, 0, min(width - 1, x + 11), height - 1), fill=(shade, shade, 210))
    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    if dt_original is not None:
        exif = Image.Exif()
        exif.get_ifd(0x8769)[36867] = dt_original
        img.save(path, format="JPEG", exif=exif)
    else:
        img.save(path, format="JPEG")
    return path


def _find_photo_app_script() -> Path:
    scripts_dir = Path(sys.executable).parent
    for name in ("photo-app", "photo-app.exe"):
        candidate = scripts_dir / name
        if candidate.is_file():
            return candidate
    found = shutil.which("photo-app")
    if found:
        return Path(found)
    pytest.fail("photo-app console script not installed in active environment")


def test_parse_csv_labels_handles_commas_whitespace_and_duplicates() -> None:
    assert parse_csv_labels(None) == ()
    assert parse_csv_labels(["family, travel , pets", "travel,  "]) == (
        "family",
        "travel",
        "pets",
    )


def test_cli_stage1_valid_directory_renders_summary_table(tmp_path: Path) -> None:
    _write_jpeg(
        tmp_path / "burst_a.jpg",
        (1920, 1200),
        dt_original="2025:07:10 12:00:00",
        blur_radius=0.0,
    )
    _write_jpeg(
        tmp_path / "burst_b.jpg",
        (1920, 1200),
        dt_original="2025:07:10 12:00:10",
        blur_radius=4.0,
    )
    _write_jpeg(tmp_path / "tiny.jpg", (400, 300))

    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = run_cli([str(tmp_path)], stdout=stdout, stderr=stderr)

    output = stdout.getvalue()
    assert exit_code == 0
    assert stderr.getvalue() == ""
    assert "Photo" in output
    assert "Captured" in output
    assert "burst_a.jpg" in output
    assert "burst_b.jpg" in output
    assert "tiny.jpg" in output
    assert "2025-07-10 12:00" in output
    assert "reject:too_small" in output
    assert "Summary: 3 photos | 2 admitted | 1 rejected (too_small=1)" in output
    assert "Classification" not in output  # Stage 2 not configured


def test_cli_with_injected_classifier_and_flags(tmp_path: Path) -> None:
    _write_jpeg(tmp_path / "beach.jpg", (1920, 1200))
    _write_jpeg(tmp_path / "receipt.jpg", (1920, 1200), flip=True)
    _write_jpeg(tmp_path / "tiny.jpg", (400, 300))
    fake = _FakeClassifier()

    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = run_cli(
        [
            str(tmp_path),
            "--labels",
            "travel,family",
            "--tags",
            "outdoor,sunny",
            "--exclusions",
            "receipt,document",
            "--skip-rejected",
        ],
        classifier=fake,
        stdout=stdout,
        stderr=stderr,
    )

    output = stdout.getvalue()
    assert exit_code == 0
    assert stderr.getvalue() == ""
    assert "Classification" in output
    assert "travel (0.88)" in output
    assert "EXCLUDED: receipt (0.92)" in output
    assert "2 classified, 1 excluded" in output
    assert [call[0] for call in fake.calls] == ["beach.jpg", "receipt.jpg"]
    assert fake.calls[0][1] == ("travel", "family")
    assert fake.calls[0][2] == ("outdoor", "sunny")
    assert fake.calls[0][3] == ("receipt", "document")


def test_cli_no_recursive_skips_nested_photos(tmp_path: Path) -> None:
    _write_jpeg(tmp_path / "top.jpg", (1920, 1200))
    _write_jpeg(tmp_path / "nested" / "deep.jpg", (1920, 1200))

    stdout = io.StringIO()
    exit_code = run_cli([str(tmp_path), "--no-recursive"], stdout=stdout, stderr=io.StringIO())

    output = stdout.getvalue()
    assert exit_code == 0
    assert "top.jpg" in output
    assert "nested/deep.jpg" not in output
    assert "Summary: 1 photos" in output


def test_cli_empty_directory_exits_zero_with_friendly_message(tmp_path: Path) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = run_cli([str(tmp_path)], stdout=stdout, stderr=stderr)

    assert exit_code == 0
    assert stderr.getvalue() == ""
    assert "No supported photos found" in stdout.getvalue()


def test_cli_invalid_paths_return_nonzero_and_write_stderr(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    out_missing = io.StringIO()
    err_missing = io.StringIO()
    code_missing = run_cli([str(missing)], stdout=out_missing, stderr=err_missing)

    assert code_missing != 0
    assert out_missing.getvalue() == ""
    assert "not found" in err_missing.getvalue().lower()

    file_path = _write_jpeg(tmp_path / "single.jpg", (1920, 1200))
    out_file = io.StringIO()
    err_file = io.StringIO()
    code_file = run_cli([str(file_path)], stdout=out_file, stderr=err_file)

    assert code_file != 0
    assert out_file.getvalue() == ""
    assert "not a directory" in err_file.getvalue().lower()


def test_format_summary_table_empty_returns_empty_string() -> None:
    assert format_summary_table([]) == ""


def test_subprocess_module_and_console_script_entrypoints(tmp_path: Path) -> None:
    _write_jpeg(tmp_path / "ok.jpg", (1920, 1200), dt_original="2025:06:15 08:30:00")

    mod_proc = subprocess.run(
        [sys.executable, "-m", "photo_app", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert mod_proc.returncode == 0
    assert "ok.jpg" in mod_proc.stdout
    assert mod_proc.stderr == ""

    script_path = _find_photo_app_script()
    cli_proc = subprocess.run(
        [str(script_path), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_proc.returncode == 0
    assert "ok.jpg" in cli_proc.stdout
    assert cli_proc.stderr == ""

    bad_proc = subprocess.run(
        [str(script_path), str(tmp_path / "missing_dir")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0
    assert bad_proc.stderr.strip() != ""


def test_core_modules_never_import_cli() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src" / "photo_app"
    for py_file in sorted(src_root.rglob("*.py")):
        if py_file.name in ("cli.py", "__main__.py"):
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "cli" and not alias.name.startswith("photo_app.cli"), (
                        f"{py_file} must not import {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "cli" or module.startswith("photo_app.cli"):
                    pytest.fail(f"{py_file} must not import from {module}")
                for alias in node.names:
                    if alias.name == "cli":
                        pytest.fail(f"{py_file} must not import cli")


def test_cli_models_list_and_verify_subcommands(tmp_path: Path) -> None:
    out = io.StringIO()
    err = io.StringIO()
    rc = run_cli(["models", "list"], stdout=out, stderr=err)
    assert rc == 0
    assert err.getvalue() == ""
    assert "clip-vit-b32-int8" in out.getvalue()
    assert "mobileclip2-s0-vision" in out.getvalue()

    # Verify against empty models dir reports missing and returns non-zero
    out_v = io.StringIO()
    err_v = io.StringIO()
    rc_v = run_cli(
        ["models", "verify", "clip-vit-b32-int8", "--models-dir", str(tmp_path)],
        stdout=out_v,
        stderr=err_v,
    )
    assert rc_v == 1
    assert "MISSING" in out_v.getvalue()


def test_cli_calibrate_subcommand_outputs_report(tmp_path: Path) -> None:
    photos_dir = tmp_path / "photos"
    _write_jpeg(photos_dir / "beach.jpg", (64, 64))
    _write_jpeg(photos_dir / "receipt.jpg", (64, 64))
    golden_csv = tmp_path / "golden.csv"
    golden_csv.write_text(
        "rel_path,expected_exclude,expected_category\nbeach.jpg,false,travel\nreceipt.jpg,true,\n",
        encoding="utf-8",
    )

    out = io.StringIO()
    err = io.StringIO()
    rc = run_cli(
        [
            "calibrate",
            str(golden_csv),
            "--photos-dir",
            str(photos_dir),
            "--labels",
            "travel,family",
            "--exclusions",
            "receipt",
        ],
        classifier=_FakeClassifier(),
        stdout=out,
        stderr=err,
    )
    assert rc == 0
    assert err.getvalue() == ""
    rendered = out.getvalue()
    assert "Calibration Report (fake-cli-v1)" in rendered
    assert "Precision: 100.0%" in rendered
    assert "Recall: 100.0%" in rendered
    assert "Category Accuracy: 1/1 (100.0%)" in rendered


def test_cli_onnx_model_flag_requires_embeddings_file(tmp_path: Path) -> None:
    _write_jpeg(tmp_path / "a.jpg", (64, 64))
    out = io.StringIO()
    err = io.StringIO()
    rc = run_cli(
        [str(tmp_path), "--onnx-model", str(tmp_path / "vision.onnx")],
        stdout=out,
        stderr=err,
    )
    assert rc == 2
    assert "--embeddings" in err.getvalue()


def test_cli_publish_local_dry_run_and_real_publish(tmp_path: Path) -> None:
    lib_dir = tmp_path / "library"
    _write_jpeg(lib_dir / "2026" / "Cornwall" / "beach.jpg", (1920, 1200))
    db_path = tmp_path / "state" / "catalog.db"
    out_dir = tmp_path / "out"

    # Dry run does not write manifest.json
    out_dry = io.StringIO()
    err_dry = io.StringIO()
    rc_dry = run_cli(
        [
            "publish",
            "--source-dir",
            str(lib_dir),
            "--catalog-db",
            str(db_path),
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ],
        stdout=out_dry,
        stderr=err_dry,
    )
    assert rc_dry == 0
    assert err_dry.getvalue() == ""
    assert "DRY-RUN" in out_dry.getvalue()
    assert not (out_dir / "manifest.json").exists()

    # Real local publish with --min-slides 1 writes manifest.json and rendered slide
    out_real = io.StringIO()
    err_real = io.StringIO()
    rc_real = run_cli(
        [
            "publish",
            "--source-dir",
            str(lib_dir),
            "--catalog-db",
            str(db_path),
            "--output-dir",
            str(out_dir),
            "--min-slides",
            "1",
        ],
        stdout=out_real,
        stderr=err_real,
    )
    assert rc_real == 0
    assert err_real.getvalue() == ""
    assert (out_dir / "manifest.json").is_file()
    assert "Published 1 slide(s)" in out_real.getvalue()


def test_cli_publish_refuses_empty_and_shrunken_deck_and_supports_escape_hatch(
    tmp_path: Path,
) -> None:
    lib_dir = tmp_path / "library"
    _write_jpeg(lib_dir / "2026" / "Cornwall" / "beach.jpg", (1920, 1200))
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    db_path = tmp_path / "state" / "catalog.db"
    out_dir = tmp_path / "out"

    # Seed a 1-slide published deck
    assert (
        run_cli(
            [
                "publish",
                "--source-dir",
                str(lib_dir),
                "--catalog-db",
                str(db_path),
                "--output-dir",
                str(out_dir),
                "--min-slides",
                "1",
            ],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 0
    )
    orig_manifest = (out_dir / "manifest.json").read_text(encoding="utf-8")
    existing_jpgs = [p.name for p in out_dir.glob("*.jpg")]
    assert len(existing_jpgs) == 1

    # 1. Default --min-slides (50) refuses a 1-slide deck with non-zero exit
    out_floor = io.StringIO()
    err_floor = io.StringIO()
    rc_floor = run_cli(
        [
            "publish",
            "--source-dir",
            str(lib_dir),
            "--catalog-db",
            str(db_path),
            "--output-dir",
            str(out_dir),
        ],
        stdout=out_floor,
        stderr=err_floor,
    )
    assert rc_floor != 0
    assert "50" in err_floor.getvalue()
    assert "1" in err_floor.getvalue()
    assert (out_dir / "manifest.json").read_text(encoding="utf-8") == orig_manifest

    # 2. Empty source on a fresh catalog refuses and preserves existing manifest + slide
    cold_db = tmp_path / "cold" / "catalog.db"
    out_empty = io.StringIO()
    err_empty = io.StringIO()
    rc_empty = run_cli(
        [
            "publish",
            "--source-dir",
            str(empty_dir),
            "--catalog-db",
            str(cold_db),
            "--output-dir",
            str(out_dir),
        ],
        stdout=out_empty,
        stderr=err_empty,
    )
    assert rc_empty != 0
    assert (out_dir / "manifest.json").read_text(encoding="utf-8") == orig_manifest
    assert (out_dir / existing_jpgs[0]).is_file()

    # 3. --dry-run reports would-be refusal without mutating files
    out_dry = io.StringIO()
    err_dry = io.StringIO()
    rc_dry = run_cli(
        [
            "publish",
            "--source-dir",
            str(empty_dir),
            "--catalog-db",
            str(cold_db),
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ],
        stdout=out_dry,
        stderr=err_dry,
    )
    assert rc_dry == 0
    assert "REFUSE" in out_dry.getvalue().upper()
    assert (out_dir / "manifest.json").read_text(encoding="utf-8") == orig_manifest

    # 4. --allow-empty-deck explicitly restores teardown behavior
    out_teardown = io.StringIO()
    err_teardown = io.StringIO()
    rc_teardown = run_cli(
        [
            "publish",
            "--source-dir",
            str(empty_dir),
            "--catalog-db",
            str(cold_db),
            "--output-dir",
            str(out_dir),
            "--allow-empty-deck",
        ],
        stdout=out_teardown,
        stderr=err_teardown,
    )
    assert rc_teardown == 0
    assert err_teardown.getvalue() == ""
    assert not (out_dir / existing_jpgs[0]).exists()


def test_cli_publish_reports_skipped_collections_in_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import httpx

    from photo_app import cli as cli_mod
    from photo_app.sources.nextcloud import NextcloudConfig, NextcloudWebDAVSource

    # Prepare one synthetic JPEG large and sharp enough to pass Stage 1 quality checks
    img_buf = io.BytesIO()
    img = Image.new("RGB", (1920, 1200), (40, 120, 200))
    draw = ImageDraw.Draw(img)
    for x in range(0, 1920, 32):
        draw.line([(x, 0), (x, 1200)], fill=(230, 200, 80), width=4)
    img.save(img_buf, format="JPEG", quality=90)
    jpeg_bytes = img_buf.getvalue()

    dav_root = "/remote.php/dav/files/alice/Photos/"

    def _xml(
        href_self: str,
        cols: Sequence[str] = (),
        files: Sequence[str] = (),
    ) -> str:
        parts = [
            f"<d:response><d:href>{href_self}</d:href>"
            "<d:propstat><d:prop><d:resourcetype><d:collection/></d:resourcetype></d:prop>"
            "<d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>"
        ]
        for col in cols:
            parts.append(
                f"<d:response><d:href>{href_self}{col}/</d:href>"
                "<d:propstat><d:prop><d:resourcetype><d:collection/></d:resourcetype></d:prop>"
                "<d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>"
            )
        for fname in files:
            parts.append(
                f"<d:response><d:href>{href_self}{fname}</d:href>"
                "<d:propstat><d:prop>"
                "<d:getetag>&quot;etag-1&quot;</d:getetag>"
                f"<d:getcontentlength>{len(jpeg_bytes)}</d:getcontentlength>"
                "<d:getlastmodified>Thu, 15 May 2026 10:00:00 GMT</d:getlastmodified>"
                "<d:resourcetype/></d:prop>"
                "<d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>"
            )
        return (
            f'<?xml version="1.0"?><d:multistatus xmlns:d="DAV:">{"".join(parts)}</d:multistatus>'
        )

    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        requested_paths.append(path)
        if request.method == "PROPFIND":
            if path == dav_root:
                return httpx.Response(
                    207,
                    text=_xml(dav_root, cols=[".idea", "Locked", "Ok1", "Ok2", "Ok3"]),
                )
            if path == f"{dav_root}Locked/":
                return httpx.Response(403, text="<html>403 Forbidden</html>")
            if path == f"{dav_root}Ok1/":
                return httpx.Response(207, text=_xml(path, files=["beach.jpg"]))
            if path in (f"{dav_root}Ok2/", f"{dav_root}Ok3/"):
                return httpx.Response(207, text=_xml(path))
        if request.method == "GET" and path == f"{dav_root}Ok1/beach.jpg":
            return httpx.Response(200, content=jpeg_bytes)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    real_cls = NextcloudWebDAVSource

    def _patched_source(cfg: NextcloudConfig) -> NextcloudWebDAVSource:
        return real_cls(cfg, client=httpx.Client(transport=transport))

    monkeypatch.setattr(cli_mod, "NextcloudWebDAVSource", _patched_source)
    monkeypatch.setenv("NEXTCLOUD_PHOTO_URL", f"https://nc.example.test{dav_root}")
    monkeypatch.setenv("NEXTCLOUD_PHOTO_USER", "alice")
    monkeypatch.setenv("NEXTCLOUD_PHOTO_APP_PASSWORD", "secret")

    db_path = tmp_path / "state" / "catalog.db"
    out_dir = tmp_path / "out"

    # Dry-run shows skipped_collections=1 and exits 0
    out_dry = io.StringIO()
    err_dry = io.StringIO()
    rc_dry = run_cli(
        [
            "publish",
            "--nextcloud",
            "--catalog-db",
            str(db_path),
            "--output-dir",
            str(out_dir),
            "--min-slides",
            "1",
            "--dry-run",
        ],
        stdout=out_dry,
        stderr=err_dry,
    )
    assert rc_dry == 0
    assert err_dry.getvalue() == ""
    assert "skipped_collections=1" in out_dry.getvalue()
    assert not any(".idea" in p for p in requested_paths)

    # Real publish exits 0, shows skipped_collections=1, and writes manifest.json errors
    out_real = io.StringIO()
    err_real = io.StringIO()
    rc_real = run_cli(
        [
            "publish",
            "--nextcloud",
            "--catalog-db",
            str(db_path),
            "--output-dir",
            str(out_dir),
            "--min-slides",
            "1",
        ],
        stdout=out_real,
        stderr=err_real,
    )
    assert rc_real == 0
    assert err_real.getvalue() == ""
    assert "skipped_collections=1" in out_real.getvalue()

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["count"] == 1
    assert manifest["errors"] == [
        {
            "collection": "Locked",
            "status": 403,
            "error": "PROPFIND returned HTTP 403",
        }
    ]


@pytest.mark.parametrize(
    ("filter_args", "expected_flags"),
    [
        (["--exclusions", "document"], ["--exclusions"]),
        (["--labels", "family,travel"], ["--labels"]),
        (["--tags", "outdoor,sunny"], ["--tags"]),
        (
            ["--labels", "family", "--exclusions", "receipt,document"],
            ["--labels", "--exclusions"],
        ),
    ],
)
def test_cli_publish_fails_fast_when_semantic_filters_lack_classifier(
    tmp_path: Path,
    filter_args: list[str],
    expected_flags: list[str],
) -> None:
    lib_dir = tmp_path / "library"
    _write_jpeg(lib_dir / "2026" / "Cornwall" / "beach.jpg", (1920, 1200))
    db_path = tmp_path / "state" / "catalog.db"
    out_dir = tmp_path / "out"

    out = io.StringIO()
    err = io.StringIO()
    rc = run_cli(
        [
            "publish",
            "--source-dir",
            str(lib_dir),
            "--catalog-db",
            str(db_path),
            "--output-dir",
            str(out_dir),
            "--min-slides",
            "1",
            *filter_args,
        ],
        stdout=out,
        stderr=err,
    )
    assert rc == 2
    assert out.getvalue() == ""
    err_text = err.getvalue()
    assert "--onnx-model" in err_text
    assert "--embeddings" in err_text
    assert "--allow-unclassified-filters" in err_text
    for flag in expected_flags:
        assert flag in err_text
    assert not (out_dir / "manifest.json").exists()


def test_cli_publish_allow_unclassified_filters_runs_and_reports_off(tmp_path: Path) -> None:
    import json

    lib_dir = tmp_path / "library"
    _write_jpeg(lib_dir / "2026" / "Cornwall" / "beach.jpg", (1920, 1200))
    db_path = tmp_path / "state" / "catalog.db"
    out_dir = tmp_path / "out"

    # Dry-run with opt-out flag succeeds and reports semantic_filters=off
    out_dry = io.StringIO()
    err_dry = io.StringIO()
    rc_dry = run_cli(
        [
            "publish",
            "--source-dir",
            str(lib_dir),
            "--catalog-db",
            str(db_path),
            "--output-dir",
            str(out_dir),
            "--min-slides",
            "1",
            "--exclusions",
            "document",
            "--allow-unclassified-filters",
            "--dry-run",
        ],
        stdout=out_dry,
        stderr=err_dry,
    )
    assert rc_dry == 0
    assert err_dry.getvalue() == ""
    assert "semantic_filters=off" in out_dry.getvalue()

    # Real publish with opt-out succeeds, prints semantic_filters=off, and records it in manifest
    out_real = io.StringIO()
    err_real = io.StringIO()
    rc_real = run_cli(
        [
            "publish",
            "--source-dir",
            str(lib_dir),
            "--catalog-db",
            str(db_path),
            "--output-dir",
            str(out_dir),
            "--min-slides",
            "1",
            "--exclusions",
            "document",
            "--allow-unclassified-filters",
        ],
        stdout=out_real,
        stderr=err_real,
    )
    assert rc_real == 0
    assert err_real.getvalue() == ""
    assert "semantic_filters=off" in out_real.getvalue()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["selection"]["semantic_filters"] == "off"


def test_cli_publish_with_injected_classifier_reports_on_and_applies_exclusions(
    tmp_path: Path,
) -> None:
    import json

    lib_dir = tmp_path / "library"
    _write_jpeg(lib_dir / "2026" / "Cornwall" / "beach.jpg", (1920, 1200))
    _write_jpeg(lib_dir / "2026" / "Cornwall" / "receipt.jpg", (1920, 1200), flip=True)
    db_path = tmp_path / "state" / "catalog.db"
    out_dir = tmp_path / "out"
    fake = _FakeClassifier()

    out = io.StringIO()
    err = io.StringIO()
    rc = run_cli(
        [
            "publish",
            "--source-dir",
            str(lib_dir),
            "--catalog-db",
            str(db_path),
            "--output-dir",
            str(out_dir),
            "--min-slides",
            "1",
            "--labels",
            "travel,family",
            "--exclusions",
            "receipt",
        ],
        classifier=fake,
        stdout=out,
        stderr=err,
    )
    assert rc == 0
    assert err.getvalue() == ""
    assert "semantic_filters=on" in out.getvalue()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["selection"]["semantic_filters"] == "on"
    assert manifest["count"] == 1
    published_sources = [src for item in manifest["items"] for src in item["sources"]]
    assert published_sources == ["2026/Cornwall/beach.jpg"]


def test_cli_analyze_fails_fast_when_semantic_filters_lack_classifier_and_allows_opt_out(
    tmp_path: Path,
) -> None:
    _write_jpeg(tmp_path / "beach.jpg", (1920, 1200))

    out_fail = io.StringIO()
    err_fail = io.StringIO()
    rc_fail = run_cli(
        [str(tmp_path), "--exclusions", "document"],
        stdout=out_fail,
        stderr=err_fail,
    )
    assert rc_fail == 2
    assert "--onnx-model" in err_fail.getvalue()
    assert "--embeddings" in err_fail.getvalue()

    out_ok = io.StringIO()
    err_ok = io.StringIO()
    rc_ok = run_cli(
        [str(tmp_path), "--exclusions", "document", "--allow-unclassified-filters"],
        stdout=out_ok,
        stderr=err_ok,
    )
    assert rc_ok == 0
    assert err_ok.getvalue() == ""
    assert "beach.jpg" in out_ok.getvalue()


def test_cli_calibrate_dedup_photos_dir_and_catalog_db_and_errors(tmp_path: Path) -> None:
    import json
    from datetime import datetime

    from photo_app.analyzers.dedup import dhash
    from photo_app.catalog import PhotoCatalog
    from photo_app.models import ExifMetadata, Photo, PhotoAnalysis, PhotoFingerprint, QualityReport

    def _make_exif_jpg(
        path: Path, dt_str: str, base_color: tuple[int, int, int], step: int
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (1600, 1200), base_color)
        draw = ImageDraw.Draw(img)
        for x in range(0, 1600, step):
            draw.line([(x, 0), (x, 1200)], fill=(220, 200, 180), width=8)
        exif = Image.Exif()
        exif.get_ifd(0x8769)[36867] = dt_str
        try:
            img.save(path, format="JPEG", quality=90, exif=exif)
        finally:
            img.close()

    photos_dir = tmp_path / "lib"
    _make_exif_jpg(photos_dir / "2026" / "a1.jpg", "2026:11:28 19:00:00", (50, 100, 150), 40)
    _make_exif_jpg(photos_dir / "2026" / "a2.jpg", "2026:11:28 19:02:00", (50, 100, 150), 40)
    _make_exif_jpg(photos_dir / "2026" / "b1.jpg", "2026:12:01 10:00:00", (200, 50, 50), 17)

    sheets_dir = tmp_path / "sheets"
    json_out = tmp_path / "report.json"
    out = io.StringIO()
    err = io.StringIO()
    rc = run_cli(
        [
            "calibrate-dedup",
            "--photos-dir",
            str(photos_dir),
            "--hamming",
            "8,12",
            "--gaps",
            "90,180",
            "--today",
            "2026-12-04",
            "--baseline",
            "8:90",
            "--compare",
            "12:180",
            "--show-marginal",
            "--contact-sheets",
            str(sheets_dir),
            "--json-out",
            str(json_out),
        ],
        stdout=out,
        stderr=err,
    )
    assert rc == 0
    assert err.getvalue() == ""
    text = out.getvalue()
    assert "max_hamming" in text or "Hamming" in text
    assert "2026/a1.jpg" in text
    assert "2026/a2.jpg" in text
    assert len(list(sheets_dir.glob("*.jpg"))) == 1
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(payload["sweep"]) == 4
    assert len(payload["marginal_clusters"]) == 1

    # Catalog-DB mode works headless without scanning photos_dir
    db_path = tmp_path / "state" / "catalog.db"
    with PhotoCatalog(db_path) as catalog:
        for rel, dt_obj, h_val in [
            ("2026/a1.jpg", datetime(2026, 11, 28, 19, 0, 0), 0x0000000000000000),
            ("2026/a2.jpg", datetime(2026, 11, 28, 19, 2, 0), 0x0000000000000001),
        ]:
            src = photos_dir / rel
            photo = Photo(
                path=src,
                rel_path=rel,
                fingerprint=PhotoFingerprint(size=src.stat().st_size, mtime=1700000000.0),
            )
            cached = catalog.ensure_cached(photo)
            with Image.open(cached) as opened:
                _ = dhash(opened)
            analysis = PhotoAnalysis(
                photo=Photo(path=cached, rel_path=rel, fingerprint=photo.fingerprint),
                exif=ExifMetadata(captured_at=dt_obj, width=1600, height=1200),
                quality=QualityReport(width=1600, height=1200, luma=120.0, sharpness=300.0),
                dhash=h_val,
            )
            catalog.checkpoint_analysis(analysis, local_cache_name=cached.name)

    out_db = io.StringIO()
    err_db = io.StringIO()
    rc_db = run_cli(
        [
            "calibrate-dedup",
            "--catalog-db",
            str(db_path),
            "--hamming",
            "8",
            "--gaps",
            "90,180",
            "--today",
            "2026-12-04",
        ],
        stdout=out_db,
        stderr=err_db,
    )
    assert rc_db == 0
    assert err_db.getvalue() == ""
    assert "90" in out_db.getvalue()
    assert "180" in out_db.getvalue()

    # Invalid setting format exits 2 with clear error message
    out_bad = io.StringIO()
    err_bad = io.StringIO()
    rc_bad = run_cli(
        [
            "calibrate-dedup",
            "--photos-dir",
            str(photos_dir),
            "--baseline",
            "not-a-setting",
        ],
        stdout=out_bad,
        stderr=err_bad,
    )
    assert rc_bad == 2
    assert "baseline" in err_bad.getvalue().lower()


def test_cli_override_exclude_favorite_list_clear_and_publish_roundtrip(tmp_path: Path) -> None:
    import json

    from photo_app.catalog import PhotoCatalog

    lib_dir = tmp_path / "library"
    _write_jpeg(lib_dir / "2026" / "beach.jpg", (1920, 1200), dt_original="2026:06:01 10:00:00")
    _write_jpeg(
        lib_dir / "2026" / "plant.jpg", (1920, 1200), dt_original="2026:06:02 10:00:00", flip=True
    )
    _write_jpeg(lib_dir / "2026" / "receipt.jpg", (1920, 1200), dt_original="2026:06:03 10:00:00")
    db_path = tmp_path / "state" / "catalog.db"
    out_dir = tmp_path / "out"

    # 1. Missing catalog DB fails fast with exit 2
    err_missing = io.StringIO()
    rc_missing = run_cli(
        ["override", "list", "--catalog-db", str(db_path)],
        stdout=io.StringIO(),
        stderr=err_missing,
    )
    assert rc_missing == 2
    assert "not found" in err_missing.getvalue().lower()

    # 2. Initial publish with classifier=None includes all 3 photos
    rc_pub1 = run_cli(
        [
            "publish",
            "--source-dir",
            str(lib_dir),
            "--catalog-db",
            str(db_path),
            "--output-dir",
            str(out_dir),
            "--min-slides",
            "1",
        ],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert rc_pub1 == 0
    manifest1 = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    sources1 = [src for item in manifest1["items"] for src in item["sources"]]
    assert sorted(sources1) == ["2026/beach.jpg", "2026/plant.jpg", "2026/receipt.jpg"]

    # Empty override list succeeds cleanly
    out_empty = io.StringIO()
    rc_empty = run_cli(
        ["override", "list", "--catalog-db", str(db_path)],
        stdout=out_empty,
        stderr=io.StringIO(),
    )
    assert rc_empty == 0
    assert "no user overrides" in out_empty.getvalue().lower()

    # 3. `photo-app override exclude` persists exclude and hides photo even with classifier=None
    out_ex = io.StringIO()
    err_ex = io.StringIO()
    rc_ex = run_cli(
        [
            "override",
            "exclude",
            "2026/plant.jpg",
            "--note",
            "window plant",
            "--catalog-db",
            str(db_path),
        ],
        stdout=out_ex,
        stderr=err_ex,
    )
    assert rc_ex == 0
    assert err_ex.getvalue() == ""
    assert "exclude" in out_ex.getvalue()
    assert "2026/plant.jpg" in out_ex.getvalue()

    rc_pub2 = run_cli(
        [
            "publish",
            "--source-dir",
            str(lib_dir),
            "--catalog-db",
            str(db_path),
            "--output-dir",
            str(out_dir),
            "--min-slides",
            "1",
        ],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert rc_pub2 == 0
    manifest2 = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    sources2 = [src for item in manifest2["items"] for src in item["sources"]]
    assert "2026/plant.jpg" not in sources2
    assert "2026/beach.jpg" in sources2

    # 4. `photo-app override favorite` persists favorite and overrides semantic exclusion
    out_fav = io.StringIO()
    rc_fav = run_cli(
        [
            "override",
            "favorite",
            "2026/receipt.jpg",
            "--note",
            "keepsake ticket",
            "--catalog-db",
            str(db_path),
        ],
        stdout=out_fav,
        stderr=io.StringIO(),
    )
    assert rc_fav == 0
    assert "favorite" in out_fav.getvalue()

    fake = _FakeClassifier()
    rc_pub3 = run_cli(
        [
            "publish",
            "--source-dir",
            str(lib_dir),
            "--catalog-db",
            str(db_path),
            "--output-dir",
            str(out_dir),
            "--min-slides",
            "1",
            "--labels",
            "travel",
            "--exclusions",
            "receipt",
        ],
        classifier=fake,
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert rc_pub3 == 0
    manifest3 = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    sources3 = [src for item in manifest3["items"] for src in item["sources"]]
    assert "2026/receipt.jpg" in sources3
    assert "2026/plant.jpg" not in sources3

    # 5. `photo-app override list` prints a readable table with both active overrides
    out_list = io.StringIO()
    rc_list = run_cli(
        ["override", "list", "--catalog-db", str(db_path)],
        stdout=out_list,
        stderr=io.StringIO(),
    )
    assert rc_list == 0
    list_text = out_list.getvalue()
    assert "2026/plant.jpg" in list_text
    assert "exclude" in list_text
    assert "window plant" in list_text
    assert "2026/receipt.jpg" in list_text
    assert "favorite" in list_text
    assert "keepsake ticket" in list_text

    # 6. `photo-app override clear` removes the override cleanly
    out_clr = io.StringIO()
    rc_clr = run_cli(
        ["override", "clear", "2026/plant.jpg", "--catalog-db", str(db_path)],
        stdout=out_clr,
        stderr=io.StringIO(),
    )
    assert rc_clr == 0
    with PhotoCatalog(db_path) as cat:
        entry = cat.get("2026/plant.jpg")
        assert entry is not None
        assert entry.user_override is None
        assert entry.override_note is None

    out_list2 = io.StringIO()
    assert (
        run_cli(
            ["override", "list", "--catalog-db", str(db_path)],
            stdout=out_list2,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert "2026/plant.jpg" not in out_list2.getvalue()
    assert "2026/receipt.jpg" in out_list2.getvalue()

    # 7. Unknown rel_path returns exit 2 with clear stderr message
    err_unk = io.StringIO()
    rc_unk = run_cli(
        ["override", "exclude", "2026/does_not_exist.jpg", "--catalog-db", str(db_path)],
        stdout=io.StringIO(),
        stderr=err_unk,
    )
    assert rc_unk == 2
    assert "does_not_exist.jpg" in err_unk.getvalue()


def test_cli_publish_and_calibrate_wire_min_interest_score_and_models_build_embeddings(
    tmp_path: Path,
) -> None:
    import json

    class _InterestFakeClassifier:
        @property
        def model_version(self) -> str:
            return "fake-interest-v1"

        def classify(
            self,
            photo: Photo,
            *,
            categories: Sequence[str] = (),
            tags: Sequence[str] = (),
            exclusions: Sequence[str] = (),
        ) -> ClassificationResult:
            name = photo.rel_path.lower()
            if "receipt" in name and "receipt" in exclusions:
                return ClassificationResult(
                    exclusions=("receipt",),
                    exclusion_scores={"receipt": 0.9},
                    interest_score=0.10,
                    model_version=self.model_version,
                )
            if "plant" in name:
                return ClassificationResult(
                    categories=(),
                    interest_score=0.20,
                    model_version=self.model_version,
                )
            top = categories[0] if categories else "landscape_nature"
            return ClassificationResult(
                categories=(top,),
                scores={top: 0.85},
                interest_score=0.88,
                model_version=self.model_version,
            )

    lib_dir = tmp_path / "library"
    _write_jpeg(lib_dir / "2026" / "beach.jpg", (1920, 1200), dt_original="2026:06:01 10:00:00")
    _write_jpeg(
        lib_dir / "2026" / "window_plant.jpg",
        (1920, 1200),
        dt_original="2026:06:02 10:00:00",
        flip=True,
    )
    _write_jpeg(lib_dir / "2026" / "receipt.jpg", (1920, 1200), dt_original="2026:06:03 10:00:00")

    db_path = tmp_path / "state" / "catalog.db"
    out_dir = tmp_path / "out"
    clf = _InterestFakeClassifier()

    # 1. publish --min-interest-score filters mundane plant and receipt while keeping beach
    out_pub = io.StringIO()
    err_pub = io.StringIO()
    rc_pub = run_cli(
        [
            "publish",
            "--source-dir",
            str(lib_dir),
            "--catalog-db",
            str(db_path),
            "--output-dir",
            str(out_dir),
            "--min-slides",
            "1",
            "--labels",
            "landscape_nature",
            "--exclusions",
            "receipt",
            "--min-interest-score",
            "0.45",
        ],
        classifier=clf,
        stdout=out_pub,
        stderr=err_pub,
    )
    assert rc_pub == 0
    assert err_pub.getvalue() == ""
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    sources = [src for item in manifest["items"] for src in item["sources"]]
    assert sources == ["2026/beach.jpg"]
    assert manifest["selection"]["rejected"]["low_interest"] == 1

    # 2. calibrate --min-interest-score prints wall-worthiness stats
    golden = tmp_path / "golden.csv"
    golden.write_text(
        "rel_path,expected_exclude,expected_category,expected_low_interest\n"
        "2026/beach.jpg,false,landscape_nature,false\n"
        "2026/window_plant.jpg,false,,true\n"
        "2026/receipt.jpg,true,,false\n",
        encoding="utf-8",
    )
    out_cal = io.StringIO()
    err_cal = io.StringIO()
    rc_cal = run_cli(
        [
            "calibrate",
            str(golden),
            "--photos-dir",
            str(lib_dir),
            "--labels",
            "landscape_nature",
            "--exclusions",
            "receipt",
            "--min-interest-score",
            "0.45",
        ],
        classifier=clf,
        stdout=out_cal,
        stderr=err_cal,
    )
    assert rc_cal == 0
    assert err_cal.getvalue() == ""
    assert "Wall-Worthiness" in out_cal.getvalue()
    assert "0.45" in out_cal.getvalue()

    # 3. `photo-app models build-embeddings` subcommand exists and parses cleanly
    from photo_app.cli import build_models_parser

    parsed = build_models_parser().parse_args(
        ["build-embeddings", "--output", str(tmp_path / "bank.json")]
    )
    assert parsed.action == "build-embeddings"
    assert parsed.output == tmp_path / "bank.json"
