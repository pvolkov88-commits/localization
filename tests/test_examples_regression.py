"""Regression on examples/: rerun the pipeline on every case from the tile cache.

Runs offline once `python scripts/generate_examples.py` (or one pass of
`localize_example.py --all`) has filled `.cache/tiles`; otherwise skipped.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from app.exceptions import LocalizationNotConverged, MapFetchError
from app.map_fetcher import MapFetcher
from app.models import LocalizationRequest
from app.pipeline import LocalizationPipeline

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
CACHE = ROOT / ".cache" / "tiles"
# Unreachable URL: a cache miss fails fast instead of hitting the network.
OFFLINE_URL = "http://127.0.0.1:9/{z}/{y}/{x}"
MAX_ERROR_M = 10.0

CASES = sorted(p.name for p in EXAMPLES.glob("case_*") if (p / "meta.json").exists())


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * 6_371_000.0 * math.asin(math.sqrt(a))


@pytest.mark.parametrize("case", CASES)
def test_example_case(case: str) -> None:
    if not CACHE.exists():
        pytest.skip("tile cache is empty; run scripts/generate_examples.py first")
    case_dir = EXAMPLES / case
    meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
    expected = json.loads((case_dir / "expected.json").read_text(encoding="utf-8"))
    pipeline = LocalizationPipeline(
        map_fetcher=MapFetcher(
            cache_dir=CACHE, tile_url=OFFLINE_URL, max_tiles_per_side=18, max_retries=1
        )
    )
    image = (case_dir / "query.jpg").read_bytes()
    request = LocalizationRequest(**meta)

    try:
        if not expected["expect_success"]:
            with pytest.raises(LocalizationNotConverged):
                pipeline.run(image, request)
            return
        response = pipeline.run(image, request).response
    except MapFetchError:
        pytest.skip(f"{case}: tiles not cached")

    err_m = _haversine_m(
        expected["lat_deg"], expected["lon_deg"], response.lat_deg, response.lon_deg
    )
    assert err_m < MAX_ERROR_M, f"{case}: error {err_m:.1f} m"
    assert response.confidence >= 0.25
