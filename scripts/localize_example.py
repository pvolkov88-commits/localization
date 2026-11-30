"""Send an example from examples/ to a running /localize service and compare with ground truth.

Usage (server must be running, e.g. `uvicorn app.main:app --port 8000`):
  python scripts/localize_example.py case_01_100m
  python scripts/localize_example.py --all
  python scripts/localize_example.py case_03_600m --url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def run_case(client: httpx.Client, url: str, case: str) -> bool:
    case_dir = EXAMPLES / case
    meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
    expected_path = case_dir / "expected.json"
    expected = (
        json.loads(expected_path.read_text(encoding="utf-8"))
        if expected_path.exists()
        else None
    )

    with (case_dir / "query.jpg").open("rb") as f:
        resp = client.post(
            f"{url}/localize",
            files={"image": ("query.jpg", f, "image/jpeg")},
            data={k: str(v) for k, v in meta.items()},
        )

    expect_success = expected.get("expect_success", True) if expected else True
    if resp.status_code != 200:
        expected_reject = resp.status_code == 422 and not expect_success
        tag = " (expected failure mode)" if expected_reject else ""
        print(f"[{resp.status_code}] {case}: {resp.json().get('detail')}{tag}")
        return expected_reject

    body = resp.json()
    line = (
        f"[200] {case}: lat={body['lat_deg']:.6f} lon={body['lon_deg']:.6f} "
        f"conf={body['confidence']:.3f} t={body['processing_time_ms']:.0f} ms"
    )
    if expected:
        prior_err = haversine_m(
            meta["lat_deg"], meta["lon_deg"], expected["lat_deg"], expected["lon_deg"]
        )
        err = haversine_m(
            body["lat_deg"], body["lon_deg"], expected["lat_deg"], expected["lon_deg"]
        )
        line += f" | prior error {prior_err:.0f} m -> {err:.1f} m"
    print(line)
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("case", nargs="?", default="case_01_100m")
    parser.add_argument("--all", action="store_true", help="run every examples/case_*")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    # First request on a cold tile cache downloads up to ~300 tiles.
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    # Windows consoles default to cp1252 and cannot print "→".
    sys.stdout.reconfigure(encoding="utf-8")

    cases = (
        sorted(p.name for p in EXAMPLES.glob("case_*") if (p / "meta.json").exists())
        if args.all
        else [args.case]
    )
    with httpx.Client(timeout=args.timeout) as client:
        try:
            client.get(f"{args.url}/health").raise_for_status()
        except httpx.HTTPError as exc:
            print(f"Service not reachable at {args.url}: {exc}")
            return 2
        ok = [run_case(client, args.url, c) for c in cases]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
