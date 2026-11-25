"""Module entrypoint allowing ``python -m photo_app``."""

from __future__ import annotations

from photo_app.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
