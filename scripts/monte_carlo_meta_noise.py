"""Monte Carlo: robustness of /localize to INS / attitude meta noise.

Uses existing examples/ queries (nadir Esri closure). For each trial the map is
fetched once; only Georeferencer + Localizer see noisy meta.

Metrics (HEP-style):
  efficiency  — fraction of trials with error < threshold AND HTTP-equivalent success
  fake_rate   — fraction of high-confidence successes with error >= threshold
                (dangerous for navigation: confident but wrong)

Usage (from repo root, warm tile cache recommended):
  python scripts/monte_carlo_meta_noise.py
  python scripts/monte_carlo_meta_noise.py --n 50 --cases case_01_100m case_02_300m
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.exceptions import LocalizationNotConverged  # noqa: E402
from app.georeferencer import METERS_PER_DEG_LAT, Georeferencer  # noqa: E402
from app.localizer import Localizer  # noqa: E402
from app.map_fetcher import MapFetcher  # noqa: E402
from app.models import LocalizationRequest  # noqa: E402


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


@dataclass
class NoiseModel:
    """1σ of zero-mean Gaussian noise applied to meta fields."""

    altitude_m: float = 5.0
    yaw_deg: float = 3.0
    pitch_deg: float = 2.0
    roll_deg: float = 2.0
    prior_m: float = 0.0  # extra prior position noise (0 = keep example prior)


@dataclass
class TrialResult:
    ok: bool
    err_m: float | None
    confidence: float | None
    reason: str | None


def run_trial(
    query_bgr: np.ndarray,
    map_raster,
    base_meta: dict,
    gt_lat: float,
    gt_lon: float,
    noise: NoiseModel,
    rng: np.random.Generator,
    localizer: Localizer,
) -> TrialResult:
    meta = dict(base_meta)
    meta["altitude_m"] = float(
        np.clip(meta["altitude_m"] + rng.normal(0, noise.altitude_m), 100.0, 800.0)
    )
    meta["yaw_deg"] = float(meta["yaw_deg"] + rng.normal(0, noise.yaw_deg))
    meta["pitch_deg"] = float(meta.get("pitch_deg", 0.0) + rng.normal(0, noise.pitch_deg))
    meta["roll_deg"] = float(meta.get("roll_deg", 0.0) + rng.normal(0, noise.roll_deg))

    if noise.prior_m > 0:
        bearing = rng.uniform(0, 360)
        d = abs(rng.normal(0, noise.prior_m))
        cos_lat = max(math.cos(math.radians(meta["lat_deg"])), 1e-6)
        meta["lat_deg"] = meta["lat_deg"] + d * math.cos(math.radians(bearing)) / METERS_PER_DEG_LAT
        meta["lon_deg"] = meta["lon_deg"] + d * math.sin(math.radians(bearing)) / (
            METERS_PER_DEG_LAT * cos_lat
        )

    req = LocalizationRequest(**meta)
    h, w = query_bgr.shape[:2]
    # Map is fixed (fetched once for the example prior). Noisy pitch only shifts
    # the planned search center by ~h·tan(δθ); for δθ~2° that is tens of meters
    # and stays inside the raster. Noisy altitude/yaw/pitch drive Localizer.
    plan = Georeferencer().plan(req, (w, h))
    try:
        result = localizer.localize(query_bgr, map_raster, plan)
    except LocalizationNotConverged as exc:
        return TrialResult(ok=False, err_m=None, confidence=None, reason=str(exc))

    err = haversine_m(gt_lat, gt_lon, result.lat_deg, result.lon_deg)
    return TrialResult(
        ok=True, err_m=err, confidence=result.confidence, reason=None
    )


def summarize(
    name: str,
    trials: list[TrialResult],
    err_threshold_m: float,
    conf_fake: float,
) -> dict:
    n = len(trials)
    successes = [t for t in trials if t.ok]
    errors = [t.err_m for t in successes if t.err_m is not None]
    good = [t for t in successes if t.err_m is not None and t.err_m < err_threshold_m]
    fakes = [
        t
        for t in successes
        if t.err_m is not None
        and t.err_m >= err_threshold_m
        and (t.confidence or 0) >= conf_fake
    ]
    rejects = n - len(successes)

    def pct(xs: list[float], p: float) -> float | None:
        if not xs:
            return None
        return float(np.percentile(xs, p))

    summary = {
        "case": name,
        "n": n,
        "n_success": len(successes),
        "n_reject_422": rejects,
        "efficiency": len(good) / n,
        "fake_rate": len(fakes) / n,
        "reject_rate": rejects / n,
        "err_median_m": pct(errors, 50),
        "err_p90_m": pct(errors, 90),
        "err_threshold_m": err_threshold_m,
        "conf_fake_threshold": conf_fake,
    }
    print(
        f"{name}: efficiency={summary['efficiency']:.2%}  "
        f"fake_rate={summary['fake_rate']:.2%}  "
        f"reject={summary['reject_rate']:.2%}  "
        f"err_med={summary['err_median_m']} m  "
        f"err_p90={summary['err_p90_m']} m"
    )
    return summary


def pitch_roundtrip_check(
    case_dir: Path, fetcher: MapFetcher, pitch_deg: float = 10.0
) -> dict:
    """Nadir query → synthetic pitch warp → localize with correct pitch meta.

    Validates H = K R⁻¹ K⁻¹ + footprint shift without AirSim.
    Query is first rotated to north-up so pitch is applied in the camera frame
    (yaw=0). Pitch defaults to 10°: at ~100 m / 60° HFOV, 15° eats too much of
    the frame after the homography and fine matching collapses.
    """
    meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
    expected = json.loads((case_dir / "expected.json").read_text(encoding="utf-8"))
    query = cv2.imread(str(case_dir / "query.jpg"))
    assert query is not None

    h, w = query.shape[:2]
    north_up, _ = Localizer._rotate_image(query, -float(meta.get("yaw_deg", 0.0)))

    meta0 = {**meta, "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}
    plan0 = Georeferencer().plan(LocalizationRequest(**meta0), (w, h))
    fx = (w / 2.0) / math.tan(math.radians(plan0.hfov_deg) / 2.0)
    fy = (h / 2.0) / math.tan(math.radians(plan0.vfov_deg) / 2.0)
    K = np.array([[fx, 0, w / 2], [0, fy, h / 2], [0, 0, 1]], dtype=np.float64)
    p = math.radians(pitch_deg)
    Rx = np.array(
        [[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]],
        dtype=np.float64,
    )
    H_pitch = K @ Rx @ np.linalg.inv(K)
    pitched = cv2.warpPerspective(
        north_up, H_pitch, (w, h), borderMode=cv2.BORDER_REPLICATE
    )

    meta_pitch = {**meta, "yaw_deg": 0.0, "pitch_deg": pitch_deg, "roll_deg": 0.0}
    req = LocalizationRequest(**meta_pitch)
    plan = Georeferencer().plan(req, (w, h))
    map_raster = fetcher.fetch(plan)
    result = Localizer().localize(pitched, map_raster, plan)
    err = haversine_m(
        expected["lat_deg"], expected["lon_deg"], result.lat_deg, result.lon_deg
    )
    offset = math.hypot(plan.footprint_offset_north_m, plan.footprint_offset_east_m)
    out = {
        "case": case_dir.name,
        "pitch_deg": pitch_deg,
        "footprint_offset_m": round(offset, 1),
        "error_m": round(err, 2),
        "confidence": round(result.confidence, 3),
        "nadir_warp_applied": result.diagnostics.get("nadir_warp_applied"),
        "n_inliers": result.diagnostics.get("n_inliers"),
    }
    print(
        f"[pitch-roundtrip] {case_dir.name}: pitch={pitch_deg}°, "
        f"offset={offset:.0f} m, err={err:.2f} m, conf={result.confidence:.3f}"
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=40, help="trials per case")
    parser.add_argument(
        "--cases",
        nargs="*",
        default=["case_01_100m", "case_02_300m", "case_03_600m", "case_04_800m"],
    )
    parser.add_argument("--err-threshold-m", type=float, default=25.0)
    parser.add_argument("--conf-fake", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-pitch-roundtrip", action="store_true")
    args = parser.parse_args()

    fetcher = MapFetcher(cache_dir=ROOT / ".cache" / "tiles", max_tiles_per_side=18)
    localizer = Localizer()
    noise = NoiseModel()
    rng = np.random.default_rng(args.seed)

    summaries = []
    pitch_rows = []

    for name in args.cases:
        case_dir = ROOT / "examples" / name
        meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
        expected = json.loads((case_dir / "expected.json").read_text(encoding="utf-8"))
        query = cv2.imread(str(case_dir / "query.jpg"))
        if query is None:
            print(f"[skip] {name}: no query.jpg")
            continue

        req = LocalizationRequest(**meta)
        h, w = query.shape[:2]
        plan = Georeferencer().plan(req, (w, h))
        print(f"\n=== {name}: fetching map zoom≈{plan.map_zoom} ===")
        map_raster = fetcher.fetch(plan)

        trials = [
            run_trial(
                query,
                map_raster,
                meta,
                expected["lat_deg"],
                expected["lon_deg"],
                noise,
                rng,
                localizer,
            )
            for _ in range(args.n)
        ]
        summaries.append(
            summarize(name, trials, args.err_threshold_m, args.conf_fake)
        )

        if not args.skip_pitch_roundtrip:
            try:
                pitch_rows.append(pitch_roundtrip_check(case_dir, fetcher))
            except Exception as exc:  # noqa: BLE001
                print(f"[pitch-roundtrip] {name}: FAILED {exc}")
                pitch_rows.append({"case": name, "error": str(exc)})

    out_dir = ROOT / "examples" / "monte_carlo"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "noise_model_1sigma": noise.__dict__,
        "err_threshold_m": args.err_threshold_m,
        "conf_fake_threshold": args.conf_fake,
        "n_per_case": args.n,
        "summaries": summaries,
        "pitch_roundtrip": pitch_rows,
    }
    out_path = out_dir / "meta_noise_summary.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
