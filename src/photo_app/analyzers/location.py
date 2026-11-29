"""Offline coarse location resolution from EXIF GPS coordinates."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Mapping
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class LocationResolver(Protocol):
    """Protocol resolving WGS84 ``(latitude, longitude)`` into a coarse display place name."""

    def resolve(self, latitude: float, longitude: float) -> str | None:
        """Return a concise coarse place label (e.g. ``'St Ives, United Kingdom'``) or ``None``."""
        ...


class NullLocationResolver:
    """No-op fallback resolver used when offline geocoding dependencies are absent."""

    def resolve(self, latitude: float, longitude: float) -> str | None:
        """Always return ``None``."""
        return None


def _format_place(record: Mapping[str, Any]) -> str | None:
    city = str(record.get("city") or "").strip()
    country = str(record.get("country") or "").strip()
    if city and country and city.lower() != country.lower():
        return f"{city}, {country}"
    return city or country or None


class OfflineCityLocationResolver:
    """Offline coarse city/country resolver backed by optional ``reverse_geocode``.

    Lazy-imports ``reverse_geocode`` on first lookup (unless a custom ``lookup_fn`` is injected
    for tests) and caches results rounded to ~1 km (2 decimal degrees) in memory for fast
    repeated lookups within a batch run.
    """

    def __init__(
        self,
        *,
        lookup_fn: Callable[[tuple[float, float]], Mapping[str, Any] | None] | None = None,
    ) -> None:
        self._lookup_fn = lookup_fn
        self._cache: dict[tuple[float, float], str | None] = {}
        self._unavailable = False

    def _ensure_lookup(self) -> Callable[[tuple[float, float]], Mapping[str, Any] | None] | None:
        if self._lookup_fn is not None:
            return self._lookup_fn
        if self._unavailable:
            return None
        try:
            mod = importlib.import_module("reverse_geocode")
        except ImportError:
            self._unavailable = True
            return None
        get_fn = getattr(mod, "get", None)
        if not callable(get_fn):
            self._unavailable = True
            return None
        self._lookup_fn = get_fn
        return self._lookup_fn

    def resolve(self, latitude: float, longitude: float) -> str | None:
        """Resolve ``(latitude, longitude)`` to ``'City, Country'`` or ``None``."""
        if not (math.isfinite(latitude) and math.isfinite(longitude)):
            return None
        if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
            return None

        cache_key = (round(latitude, 2), round(longitude, 2))
        if cache_key in self._cache:
            return self._cache[cache_key]

        lookup = self._ensure_lookup()
        if lookup is None:
            return None

        try:
            record = lookup((latitude, longitude))
        except Exception:
            self._cache[cache_key] = None
            return None

        label = _format_place(record) if isinstance(record, Mapping) else None
        self._cache[cache_key] = label
        return label


def default_location_resolver() -> LocationResolver:
    """Return an ``OfflineCityLocationResolver`` when ``reverse_geocode`` is available."""
    try:
        importlib.import_module("reverse_geocode")
    except ImportError:
        return NullLocationResolver()
    return OfflineCityLocationResolver()
