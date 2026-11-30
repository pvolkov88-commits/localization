"""Smoke / unit tests (offline; no tile network required)."""

from __future__ import annotations

import io
import json
import math

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.exceptions import LocalizationNotConverged
from app.georeferencer import METERS_PER_DEG_LAT, Georeferencer, SearchPlan
from app.localizer import Localizer
from app.main import app, pipeline
from app.map_fetcher import MapFetcher, MapRaster
from app.models import LocalizationRequest
from app.pipeline import LocalizationPipeline


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture()
def tiny_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


def _pattern_image(h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    # Add structured edges so SIFT/ORB have something to latch onto.
    for i in range(0, h, 40):
        base[i : i + 3, :] = (255, 200, 50)
    for j in range(0, w, 55):
        base[:, j : j + 3] = (50, 200, 255)
    cv2.circle(base, (w // 3, h // 3), 40, (0, 0, 255), -1)
    cv2.rectangle(base, (w // 2, h // 2), (w // 2 + 80, h // 2 + 60), (0, 255, 0), -1)
    return base


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_localize_from_meta_json(client: TestClient, tiny_jpeg: bytes) -> None:
    """Swagger-style flow: image + meta.json file, no per-field Form values."""
    old_fetcher = pipeline.map_fetcher
    old_localizer = pipeline.localizer
    pipeline.map_fetcher = MapFetcher(use_stub=True)
    pipeline.localizer = Localizer(echo_prior=True)
    meta = {
        "lat_deg": 55.75,
        "lon_deg": 37.62,
        "altitude_m": 300,
        "yaw_deg": 0,
        "pitch_deg": 0,
        "roll_deg": 0,
        "hfov_deg": 60,
        "search_radius_m": 500,
    }
    try:
        r = client.post(
            "/localize",
            files={
                "image": ("query.jpg", tiny_jpeg, "image/jpeg"),
                "meta": ("meta.json", json.dumps(meta).encode(), "application/json"),
            },
        )
        assert r.status_code == 200
        assert r.json()["lat_deg"] == pytest.approx(55.75)
    finally:
        pipeline.map_fetcher = old_fetcher
        pipeline.localizer = old_localizer


def test_localize_missing_camera_400(client: TestClient, tiny_jpeg: bytes) -> None:
    r = client.post(
        "/localize",
        files={"image": ("query.jpg", tiny_jpeg, "image/jpeg")},
        data={
            "lat_deg": 55.75,
            "lon_deg": 37.62,
            "altitude_m": 300,
            "yaw_deg": 0,
            "pitch_deg": 0,
            "roll_deg": 0,
        },
    )
    assert r.status_code == 400


@pytest.mark.parametrize("field,value", [("lat_deg", 89.0), ("lon_deg", 200.0)])
def test_localize_out_of_range_coords_400(
    client: TestClient, tiny_jpeg: bytes, field: str, value: float
) -> None:
    data = {
        "lat_deg": 55.75,
        "lon_deg": 37.62,
        "altitude_m": 300,
        "yaw_deg": 0,
        "pitch_deg": 0,
        "roll_deg": 0,
        "hfov_deg": 60,
    }
    data[field] = value
    r = client.post(
        "/localize",
        files={"image": ("query.jpg", tiny_jpeg, "image/jpeg")},
        data=data,
    )
    assert r.status_code == 400


def test_localize_blank_image_422(client: TestClient, tiny_jpeg: bytes) -> None:
    old_fetcher = pipeline.map_fetcher
    old_localizer = pipeline.localizer
    pipeline.map_fetcher = MapFetcher(use_stub=True)
    pipeline.localizer = Localizer(min_confidence=0.25)
    try:
        r = client.post(
            "/localize",
            files={"image": ("query.jpg", tiny_jpeg, "image/jpeg")},
            data={
                "lat_deg": 55.75,
                "lon_deg": 37.62,
                "altitude_m": 300,
                "yaw_deg": 0,
                "pitch_deg": 0,
                "roll_deg": 0,
                "focal_mm": 8.0,
                "sensor_w_mm": 6.17,
                "sensor_h_mm": 4.55,
                "search_radius_m": 500,
            },
        )
        # Uniform black query vs stub pattern should fail to converge.
        assert r.status_code == 422
    finally:
        pipeline.map_fetcher = old_fetcher
        pipeline.localizer = old_localizer


def test_georeferencer_gsd_and_zoom() -> None:
    meta = LocalizationRequest(
        lat_deg=55.75,
        lon_deg=37.62,
        altitude_m=100,
        yaw_deg=0,
        pitch_deg=0,
        roll_deg=0,
        hfov_deg=60,
        search_radius_m=500,
    )
    plan = Georeferencer().plan(meta, (1920, 1080))
    assert plan.gsd_m > 0
    assert 12 <= plan.map_zoom <= 20
    assert plan.footprint_offset_north_m == 0.0


def test_georeferencer_pitch_shifts_footprint() -> None:
    """Pitch 15° at 300 m → ~80 m forward along yaw; yaw=0 → north."""
    meta = LocalizationRequest(
        lat_deg=55.75,
        lon_deg=37.62,
        altitude_m=300,
        yaw_deg=0,
        pitch_deg=15,
        roll_deg=0,
        hfov_deg=60,
        search_radius_m=500,
    )
    plan = Georeferencer().plan(meta, (640, 640))
    expected = 300.0 * math.tan(math.radians(15))
    assert plan.footprint_offset_north_m == pytest.approx(expected, rel=1e-6)
    assert plan.footprint_offset_east_m == pytest.approx(0.0, abs=1e-6)
    assert plan.center_lat_deg > plan.aircraft_lat_deg
    # Frame center ≠ aircraft: ~80 m at this altitude.
    assert abs(plan.center_lat_deg - plan.aircraft_lat_deg) * METERS_PER_DEG_LAT > 70


def test_nadir_warp_identity_at_zero_attitude() -> None:
    img = _pattern_image(128, 128, seed=1)
    out, mask, applied = Localizer._warp_to_nadir(img, 60, 45, 0.0, 0.0)
    assert applied is False
    assert out is img
    assert mask.shape == (128, 128)


def test_localizer_recovers_synthetic_shift() -> None:
    """Offline: crop a patch from a synthetic map and recover its position."""
    lat0, lon0 = 55.75, 37.62
    radius_m = 400.0
    cos_lat = math.cos(math.radians(lat0))
    d_lat = radius_m / METERS_PER_DEG_LAT
    d_lon = radius_m / (METERS_PER_DEG_LAT * cos_lat)

    map_img = _pattern_image(900, 900, seed=42)
    raster = MapRaster(
        image=map_img,
        north=lat0 + d_lat,
        west=lon0 - d_lon,
        south=lat0 - d_lat,
        east=lon0 + d_lon,
        source="synthetic",
        zoom=17,
    )

    # True location slightly off center; prior further away.
    half = 120
    # Place the true patch well inside the map.
    x0, y0 = 300, 280
    query = map_img[y0 : y0 + 2 * half, x0 : x0 + 2 * half].copy()
    assert query.shape[0] == 2 * half and query.shape[1] == 2 * half
    true_lat, true_lon = raster.pixel_to_latlon(x0 + half, y0 + half)
    # Mild photometric noise.
    query = np.clip(query.astype(np.float32) + np.random.normal(0, 4, query.shape), 0, 255)
    query = query.astype(np.uint8)

    prior_lat = true_lat + 0.0015
    prior_lon = true_lon - 0.0012
    plan = SearchPlan(
        center_lat_deg=prior_lat,
        center_lon_deg=prior_lon,
        search_radius_m=radius_m,
        # Query is a 1:1 crop of the map, so its GSD equals the map's.
        gsd_m=raster.meters_per_pixel,
        map_zoom=17,
        yaw_deg=0,
        pitch_deg=0,
        roll_deg=0,
        altitude_m=200.0,
        image_width_px=query.shape[1],
        image_height_px=query.shape[0],
        hfov_deg=60,
        vfov_deg=45,
        aircraft_lat_deg=prior_lat,
        aircraft_lon_deg=prior_lon,
        footprint_offset_north_m=0.0,
        footprint_offset_east_m=0.0,
    )

    result = Localizer(min_confidence=0.15, min_inliers=8).localize(query, raster, plan)
    err_m = math.hypot(
        (result.lat_deg - true_lat) * METERS_PER_DEG_LAT,
        (result.lon_deg - true_lon) * METERS_PER_DEG_LAT * cos_lat,
    )
    assert err_m < 40.0
    assert result.confidence >= 0.15


def _synthetic_raster(map_img: np.ndarray, lat0: float = 55.75, lon0: float = 37.62) -> MapRaster:
    radius_m = 400.0
    d_lat = radius_m / METERS_PER_DEG_LAT
    d_lon = radius_m / (METERS_PER_DEG_LAT * math.cos(math.radians(lat0)))
    return MapRaster(
        image=map_img,
        north=lat0 + d_lat,
        west=lon0 - d_lon,
        south=lat0 - d_lat,
        east=lon0 + d_lon,
        source="synthetic",
        zoom=17,
    )


def _plan_for(raster: MapRaster, query: np.ndarray) -> SearchPlan:
    lat, lon = raster.pixel_to_latlon(raster.width / 2, raster.height / 2)
    return SearchPlan(
        center_lat_deg=lat,
        center_lon_deg=lon,
        search_radius_m=400.0,
        gsd_m=raster.meters_per_pixel,
        map_zoom=17,
        yaw_deg=0,
        pitch_deg=0,
        roll_deg=0,
        altitude_m=200.0,
        image_width_px=query.shape[1],
        image_height_px=query.shape[0],
        hfov_deg=60,
        vfov_deg=45,
        aircraft_lat_deg=lat,
        aircraft_lon_deg=lon,
        footprint_offset_north_m=0.0,
        footprint_offset_east_m=0.0,
    )


def test_localizer_rejects_repeated_terrain() -> None:
    """The same patch twice on the map → two equally good fits → 422."""
    rng = np.random.default_rng(7)
    map_img = rng.integers(40, 80, size=(900, 900, 3), dtype=np.uint8)
    patch = _pattern_image(240, 240, seed=3)
    map_img[100:340, 100:340] = patch
    map_img[500:740, 560:800] = patch
    raster = _synthetic_raster(map_img)

    with pytest.raises(LocalizationNotConverged, match="[Aa]mbiguous"):
        Localizer(min_confidence=0.15, min_inliers=8).localize(
            patch.copy(), raster, _plan_for(raster, patch)
        )


def test_pipeline_offline_stub_echo() -> None:
    pipe = LocalizationPipeline(
        map_fetcher=MapFetcher(use_stub=True),
        localizer=Localizer(echo_prior=True),
    )
    img = _pattern_image(128, 128)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    meta = LocalizationRequest(
        lat_deg=55.75,
        lon_deg=37.62,
        altitude_m=200,
        yaw_deg=0,
        pitch_deg=0,
        roll_deg=0,
        hfov_deg=60,
        search_radius_m=500,
    )
    resp = pipe.run(buf.tobytes(), meta).response
    assert resp.lat_deg == pytest.approx(55.75)
    assert "gsd_m" in resp.diagnostics
