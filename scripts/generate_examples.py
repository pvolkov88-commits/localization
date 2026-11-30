"""Generate simulated UAV localization examples from Esri imagery.

Workflow per case (matches the assignment's allowed simulation):
1. Choose true lat/lon and a shifted prior.
2. Fetch the search map around the PRIOR (same raster the service will see).
3. Crop / rotate / perturb a query patch at the TRUE location on that map.
4. Run the pipeline and save artifacts under examples/.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.exceptions import MapFetchError  # noqa: E402
from app.georeferencer import METERS_PER_DEG_LAT, Georeferencer  # noqa: E402
from app.localizer import Localizer  # noqa: E402
from app.map_fetcher import MapFetcher  # noqa: E402
from app.models import LocalizationRequest  # noqa: E402
from app.pipeline import LocalizationPipeline  # noqa: E402
from app.visualize import make_map_view, make_visualization  # noqa: E402


@dataclass
class CaseSpec:
    name: str
    true_lat: float
    true_lon: float
    altitude_m: float
    prior_error_m: float
    prior_error_bearing_deg: float
    yaw_deg: float
    query_size: int
    hfov_deg: float
    search_radius_m: float
    brightness: float = 1.0
    contrast: float = 1.0
    noise_sigma: float = 4.0
    blur_ksize: int = 0
    color_shift: tuple[int, int, int] = (0, 0, 0)
    # Render the query from an archived Esri Wayback release (another capture
    # date) while the service matches against current World Imagery.
    query_wayback_release: int | None = None
    query_date: str | None = None
    expect_success: bool = True


CASES = [
    CaseSpec(
        name="case_01_100m",
        true_lat=55.751244,
        true_lon=37.618423,
        altitude_m=100,
        prior_error_m=500,
        prior_error_bearing_deg=35,
        yaw_deg=15,
        query_size=512,
        hfov_deg=60,
        search_radius_m=900,
        noise_sigma=3,
    ),
    CaseSpec(
        name="case_02_300m",
        true_lat=55.703,
        true_lon=37.530,
        altitude_m=300,
        prior_error_m=2000,
        prior_error_bearing_deg=120,
        yaw_deg=-25,
        query_size=640,
        hfov_deg=65,
        search_radius_m=2800,
        noise_sigma=5,
        brightness=0.95,
    ),
    CaseSpec(
        name="case_03_600m",
        true_lat=59.931,
        true_lon=30.360,
        altitude_m=600,
        prior_error_m=5000,
        prior_error_bearing_deg=210,
        yaw_deg=40,
        query_size=640,
        hfov_deg=70,
        search_radius_m=6000,
        noise_sigma=6,
        contrast=0.9,
    ),
    CaseSpec(
        name="case_04_800m",
        true_lat=55.822,
        true_lon=37.640,
        altitude_m=800,
        prior_error_m=1500,
        prior_error_bearing_deg=80,
        yaw_deg=5,
        query_size=640,
        hfov_deg=60,
        search_radius_m=2500,
        noise_sigma=4,
        query_wayback_release=22692,
        query_date="2014-10-01",
        expect_success=True,
    ),
    # Failure modes: query from another capture date on hard terrain.
    CaseSpec(
        name="case_05_300m_forest_2014",
        true_lat=55.840,
        true_lon=37.700,
        altitude_m=300,
        prior_error_m=1000,
        prior_error_bearing_deg=60,
        yaw_deg=10,
        query_size=640,
        hfov_deg=60,
        search_radius_m=1800,
        noise_sigma=3,
        query_wayback_release=22692,
        query_date="2014-10-01",
        expect_success=False,
    ),
    CaseSpec(
        name="case_06_300m_city_2014",
        true_lat=59.931,
        true_lon=30.360,
        altitude_m=300,
        prior_error_m=1000,
        prior_error_bearing_deg=60,
        yaw_deg=10,
        query_size=640,
        hfov_deg=60,
        search_radius_m=1800,
        noise_sigma=3,
        query_wayback_release=10,
        query_date="2014-02-20",
        expect_success=False,
    ),
    # CERN Building 892, Prévessin-Moëns (Google Maps place marker).
    CaseSpec(
        name="case_07_cern_b892",
        true_lat=46.2605219,
        true_lon=6.0596398,
        altitude_m=200,
        prior_error_m=800,
        prior_error_bearing_deg=45,
        yaw_deg=25,
        query_size=640,
        hfov_deg=60,
        search_radius_m=1500,
        noise_sigma=4,
    ),
]


def shift_latlon(
    lat: float, lon: float, distance_m: float, bearing_deg: float
) -> tuple[float, float]:
    bearing = math.radians(bearing_deg)
    dlat = (distance_m * math.cos(bearing)) / METERS_PER_DEG_LAT
    dlon = (distance_m * math.sin(bearing)) / (
        METERS_PER_DEG_LAT * max(math.cos(math.radians(lat)), 1e-6)
    )
    return lat + dlat, lon + dlon


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def render_query(
    fetcher: MapFetcher,
    true_lat: float,
    true_lon: float,
    query_zoom: int,
    case: CaseSpec,
) -> tuple[np.ndarray, int]:
    """Render a nadir frame centered on (true_lat, true_lon) with the footprint
    implied by altitude + HFOV.

    Source tiles come from a higher zoom than the search map, so the query is
    resampled from different pixels than the ones the localizer matches against.
    """
    ground_w = 2 * case.altitude_m * math.tan(math.radians(case.hfov_deg) / 2)
    # Fetch enough around the center to rotate the square footprint without borders.
    half_m = 0.75 * ground_w
    cos_lat = max(math.cos(math.radians(true_lat)), 1e-6)
    d_lat = half_m / METERS_PER_DEG_LAT
    d_lon = half_m / (METERS_PER_DEG_LAT * cos_lat)
    src = fetcher.fetch_bbox(
        north=true_lat + d_lat,
        west=true_lon - d_lon,
        south=true_lat - d_lat,
        east=true_lon + d_lon,
        zoom=query_zoom,
    )
    cx, cy = src.latlon_to_pixel(true_lat, true_lon)
    side_px = int(round(ground_w / src.meters_per_pixel))
    if side_px < 32:
        raise RuntimeError(f"Footprint too small at zoom {src.zoom}: {side_px}px")

    # Rotate around the true center and place it at the patch center in one warp.
    M = cv2.getRotationMatrix2D((cx, cy), case.yaw_deg, 1.0)
    M[0, 2] += side_px / 2.0 - cx
    M[1, 2] += side_px / 2.0 - cy
    patch = cv2.warpAffine(
        src.image, M, (side_px, side_px), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    query = cv2.resize(
        patch, (case.query_size, case.query_size), interpolation=cv2.INTER_AREA
    )

    query_f = query.astype(np.float32)
    query_f = query_f * case.contrast + (case.brightness - 1.0) * 128.0
    query_f = query_f + np.array(case.color_shift, dtype=np.float32)
    if case.noise_sigma > 0:
        query_f = query_f + np.random.default_rng(0).normal(
            0, case.noise_sigma, query_f.shape
        )
    query = np.clip(query_f, 0, 255).astype(np.uint8)
    if case.blur_ksize and case.blur_ksize >= 3:
        k = case.blur_ksize | 1
        query = cv2.GaussianBlur(query, (k, k), 0)
    return query, src.zoom


def generate_case(case: CaseSpec, out_root: Path, fetcher: MapFetcher) -> dict:
    out_dir = out_root / case.name
    out_dir.mkdir(parents=True, exist_ok=True)

    prior_lat, prior_lon = shift_latlon(
        case.true_lat, case.true_lon, case.prior_error_m, case.prior_error_bearing_deg
    )
    meta = {
        "lat_deg": prior_lat,
        "lon_deg": prior_lon,
        "altitude_m": case.altitude_m,
        "yaw_deg": case.yaw_deg,
        "pitch_deg": 0.0,
        "roll_deg": 0.0,
        "hfov_deg": case.hfov_deg,
        "search_radius_m": case.search_radius_m,
    }
    req = LocalizationRequest(**meta)

    # Fetch the same search map the service would use for this prior.
    plan = Georeferencer().plan(req, (case.query_size, case.query_size))
    search_map = fetcher.fetch(plan)

    query_fetcher = fetcher
    if case.query_wayback_release is not None:
        query_fetcher = MapFetcher.wayback(
            case.query_wayback_release,
            cache_dir=fetcher.cache_dir,
            max_tiles_per_side=fetcher.max_tiles_per_side,
        )
    # Sensor resolution finer than the search map: one zoom above the planned one.
    # Old Wayback releases may lack the highest levels; fall back to coarser ones.
    query_zoom_wanted = min(19, plan.map_zoom + 1)
    for query_zoom_try in range(query_zoom_wanted, query_zoom_wanted - 4, -1):
        try:
            query, query_zoom = render_query(
                query_fetcher, case.true_lat, case.true_lon, query_zoom_try, case
            )
            break
        except MapFetchError:
            if query_zoom_try == query_zoom_wanted - 3:
                raise
    gt_lat, gt_lon = case.true_lat, case.true_lon
    query_path = out_dir / "query.jpg"
    cv2.imwrite(str(query_path), query, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    expected = {
        "lat_deg": gt_lat,
        "lon_deg": gt_lon,
        "prior_error_m": round(haversine_m(prior_lat, prior_lon, gt_lat, gt_lon), 1),
        "query_source_zoom": query_zoom,
        "query_source": query_fetcher.source_name,
        "query_capture_date": case.query_date or "current World Imagery",
        "query_gsd_m": round(plan.gsd_m, 4),
        "expect_success": case.expect_success,
    }
    (out_dir / "expected.json").write_text(
        json.dumps(expected, indent=2), encoding="utf-8"
    )

    # Same thresholds as the HTTP service.
    pipeline = LocalizationPipeline(map_fetcher=fetcher, localizer=Localizer())
    ok = True
    error = None
    response = None
    try:
        run = pipeline.run(query_path.read_bytes(), req)
        response = run.response
        result = response.model_dump()
        err_m = haversine_m(gt_lat, gt_lon, response.lat_deg, response.lon_deg)
        result["error_vs_expected_m"] = round(err_m, 2)
        (out_dir / "result.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        print(
            f"[OK] {case.name}: err={err_m:.1f} m, conf={response.confidence:.3f}, "
            f"t={response.processing_time_ms:.0f} ms"
        )
        try:
            _write_viz(
                out_dir,
                query,
                run.map_raster,
                prior_lat,
                prior_lon,
                response.lat_deg,
                response.lon_deg,
                case,
            )
        except Exception as viz_exc:  # noqa: BLE001
            print(f"[WARN] {case.name}: visualization failed: {viz_exc}")

        if case.expect_success and err_m > max(100.0, case.prior_error_m * 0.35):
            ok = False
            error = f"error too large: {err_m:.1f} m"
            print(f"[WEAK] {case.name}: {error}")
    except Exception as exc:  # noqa: BLE001
        ok = False
        error = str(exc)
        (out_dir / "result.json").write_text(
            json.dumps(
                {"error": error, "expect_success": case.expect_success}, indent=2
            ),
            encoding="utf-8",
        )
        try:
            _write_viz(out_dir, query, search_map, prior_lat, prior_lon, None, None, case)
        except Exception as viz_exc:  # noqa: BLE001
            print(f"[WARN] {case.name}: visualization failed: {viz_exc}")
        if case.expect_success:
            print(f"[FAIL] {case.name}: {error}")
        else:
            print(f"[EXPECTED FAIL] {case.name}: {error}")
            ok = True

    return {"name": case.name, "ok": ok, "error": error, "response": response}


def _write_viz(
    out_dir: Path,
    query: np.ndarray,
    map_raster,
    prior_lat: float,
    prior_lon: float,
    result_lat: float | None,
    result_lon: float | None,
    case: CaseSpec,
) -> None:
    """Save side-by-side report image and map-only view for the demo UI."""
    fp = {
        "yaw_deg": case.yaw_deg,
        "altitude_m": case.altitude_m,
        "hfov_deg": case.hfov_deg,
        "aspect_h_over_w": query.shape[0] / max(query.shape[1], 1),
    }
    vis = make_visualization(
        query, map_raster, prior_lat, prior_lon, result_lat, result_lon, **fp
    )
    cv2.imwrite(str(out_dir / "visualization.png"), vis)
    map_only = make_map_view(
        map_raster, prior_lat, prior_lon, result_lat, result_lon, **fp
    )
    cv2.imwrite(str(out_dir / "map_view.png"), map_only)


def main() -> int:
    out_root = ROOT / "examples"
    out_root.mkdir(exist_ok=True)
    fetcher = MapFetcher(
        use_stub=False,
        cache_dir=ROOT / ".cache" / "tiles",
        max_tiles_per_side=18,
    )
    results = [generate_case(case, out_root, fetcher) for case in CASES]
    success = sum(1 for r in results if r["ok"])
    print(f"\nDone: {success}/{len(results)} cases acceptable")
    return 0 if success >= 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
