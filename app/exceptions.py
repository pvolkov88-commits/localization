"""Domain errors mapped to HTTP status codes in the API layer."""

from __future__ import annotations

from typing import Any


class LocalizationError(Exception):
    """Base class for localization pipeline errors."""


class BadRequestError(LocalizationError):
    """Invalid input that should become HTTP 400."""


class LocalizationNotConverged(LocalizationError):
    """Matching failed / confidence too low → HTTP 422."""

    def __init__(self, message: str, *, viz_ctx: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        # Optional intermediates so the API can still render a prior-only map view.
        self.viz_ctx = viz_ctx or {}


class MapFetchError(LocalizationError):
    """Map tiles unavailable or invalid → typically HTTP 500."""
