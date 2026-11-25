"""Deterministic pathlib-based photo library scanner."""

from __future__ import annotations

from collections.abc import Iterator
from collections.abc import Set as AbstractSet
from pathlib import Path

from photo_app.models import Photo, PhotoFingerprint

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".heic"})


def _iter_image_paths(
    directory: Path,
    *,
    normalized_extensions: frozenset[str],
    recursive: bool,
) -> Iterator[Path]:
    """Yield non-hidden, non-symlink image files under directory."""
    pending = [directory]
    while pending:
        current = pending.pop()
        for entry in current.iterdir():
            if entry.name.startswith(".") or entry.is_symlink():
                continue
            if entry.is_dir():
                if recursive:
                    pending.append(entry)
                continue
            if entry.is_file() and entry.suffix.lower() in normalized_extensions:
                yield entry


def scan_photos(
    root: Path,
    *,
    extensions: AbstractSet[str] = SUPPORTED_EXTENSIONS,
    recursive: bool = True,
    include_fingerprints: bool = True,
) -> list[Photo]:
    """Discover supported photo files under ``root`` in deterministic ``rel_path`` order."""
    if not root.exists():
        raise FileNotFoundError(f"Photo directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Photo path is not a directory: {root}")

    normalized_extensions = frozenset(ext.lower() for ext in extensions)
    discovered: list[Photo] = []

    for file_path in _iter_image_paths(
        root,
        normalized_extensions=normalized_extensions,
        recursive=recursive,
    ):
        rel_path = file_path.relative_to(root).as_posix()
        fingerprint: PhotoFingerprint | None = None
        if include_fingerprints:
            stat = file_path.stat()
            fingerprint = PhotoFingerprint(size=stat.st_size, mtime=stat.st_mtime)
        discovered.append(Photo(path=file_path, rel_path=rel_path, fingerprint=fingerprint))

    discovered.sort(key=lambda photo: photo.rel_path)
    return discovered
