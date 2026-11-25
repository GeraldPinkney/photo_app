from pathlib import Path

import pytest

from photo_app.scanner import SUPPORTED_EXTENSIONS, scan_photos


def _touch(path: Path, data: bytes = b"synthetic") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_scan_empty_directory_returns_empty_list(tmp_path: Path) -> None:
    assert scan_photos(tmp_path) == []


def test_scan_recursive_posix_rel_paths_and_deterministic_order(tmp_path: Path) -> None:
    _touch(tmp_path / "b.jpg")
    _touch(tmp_path / "a.png")
    _touch(tmp_path / "nested" / "deep" / "c.webp")
    _touch(tmp_path / "nested" / "d.heic")
    _touch(tmp_path / "nested" / "e.jpeg")

    photos = scan_photos(tmp_path)

    assert [p.rel_path for p in photos] == [
        "a.png",
        "b.jpg",
        "nested/d.heic",
        "nested/deep/c.webp",
        "nested/e.jpeg",
    ]
    assert all("\\" not in p.rel_path for p in photos)
    assert all(p.path.is_file() for p in photos)


def test_scan_case_insensitive_extensions(tmp_path: Path) -> None:
    names = ["one.JPG", "two.JPEG", "three.Png", "four.WEBP", "five.HEIC"]
    for name in names:
        _touch(tmp_path / name)

    photos = scan_photos(tmp_path)

    assert {p.rel_path for p in photos} == set(names)
    expected_extensions = frozenset({".jpg", ".jpeg", ".png", ".webp", ".heic"})
    assert expected_extensions == SUPPORTED_EXTENSIONS


def test_scan_ignores_non_image_and_hidden_entries(tmp_path: Path) -> None:
    _touch(tmp_path / "keep.jpg")
    _touch(tmp_path / "notes.txt")
    _touch(tmp_path / "video.mov")
    _touch(tmp_path / "sidecar.aae")
    _touch(tmp_path / "metadata.xmp")
    _touch(tmp_path / "README")
    _touch(tmp_path / ".DS_Store")
    _touch(tmp_path / ".hidden.jpg")
    _touch(tmp_path / ".thumbnails" / "thumb.jpg")
    _touch(tmp_path / "nested" / ".cache" / "skip.png")

    photos = scan_photos(tmp_path)

    assert [p.rel_path for p in photos] == ["keep.jpg"]


def test_scan_non_recursive_skips_subdirectories(tmp_path: Path) -> None:
    _touch(tmp_path / "top.jpg")
    _touch(tmp_path / "sub" / "nested.jpg")

    photos = scan_photos(tmp_path, recursive=False)

    assert [p.rel_path for p in photos] == ["top.jpg"]


def test_scan_populates_and_omits_fingerprints(tmp_path: Path) -> None:
    payload = b"0123456789"
    _touch(tmp_path / "sample.jpg", data=payload)

    with_fp = scan_photos(tmp_path)
    assert len(with_fp) == 1
    assert with_fp[0].fingerprint is not None
    assert with_fp[0].fingerprint.size == len(payload)
    assert with_fp[0].fingerprint.mtime is not None
    assert with_fp[0].fingerprint.etag is None

    without_fp = scan_photos(tmp_path, include_fingerprints=False)
    assert len(without_fp) == 1
    assert without_fp[0].fingerprint is None


def test_scan_custom_extensions_normalized(tmp_path: Path) -> None:
    _touch(tmp_path / "a.jpg")
    _touch(tmp_path / "b.png")

    photos = scan_photos(tmp_path, extensions={".JPG"})

    assert [p.rel_path for p in photos] == ["a.jpg"]


def test_scan_skips_symlinks(tmp_path: Path) -> None:
    real_img = _touch(tmp_path / "real.jpg")
    link_path = tmp_path / "linked.jpg"
    try:
        link_path.symlink_to(real_img)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this platform")

    photos = scan_photos(tmp_path)

    assert [p.rel_path for p in photos] == ["real.jpg"]


def test_scan_missing_directory_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        scan_photos(missing)


def test_scan_file_path_raises_not_a_directory(tmp_path: Path) -> None:
    file_path = _touch(tmp_path / "single.jpg")
    with pytest.raises(NotADirectoryError, match="not a directory"):
        scan_photos(file_path)
