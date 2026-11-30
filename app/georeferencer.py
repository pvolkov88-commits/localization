"""Georeferencer: flight meta + image size → search plan on the map.

Computes GSD, Web-Mercator zoom, and the ground footprint center.
With non-zero pitch/roll the optical axis no longer points at nadir: the
search center is shifted by the flat-Earth ray–plane intersection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.models import LocalizationRequest

# Spherical approximation: 1° of arc on a sphere of R = 6378.137 km (equatorial
# degree of longitude). True WGS84 degree of latitude is 110 574–111 694 m, so
# this is up to ~0.7% off; lon additionally scales with cos(lat).
METERS_PER_DEG_LAT = 111_320.0


@dataclass(frozen=True)
class SearchPlan:
    """Geometric plan for map fetch + matching."""

    center_lat_deg: float
    center_lon_deg: float
    search_radius_m: float
    gsd_m: float
    map_zoom: int
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    altitude_m: float
    image_width_px: int
    image_height_px: int
    hfov_deg: float
    vfov_deg: float
    # INS aircraft position (before pitch/roll footprint shift).
    aircraft_lat_deg: float
    aircraft_lon_deg: float
    footprint_offset_north_m: float
    footprint_offset_east_m: float


class Georeferencer:
    """Compute GSD, FOV, suggested tile zoom and search center."""

    def plan(self, meta: LocalizationRequest, image_size: tuple[int, int]) -> SearchPlan:
        width_px, height_px = image_size
        if width_px <= 0 or height_px <= 0:
            raise ValueError("image_size must be positive")

        hfov_deg, vfov_deg = self._fov_deg(meta, width_px, height_px)
        gsd_m = self._gsd_m(meta.altitude_m, hfov_deg, width_px)
        zoom = self._suggest_zoom(meta.lat_deg, gsd_m)

        # Convention: pitch > 0 → look forward along yaw; roll > 0 → look right.
        # Flat Earth: ground offset of the optical-axis intersection = h·tan(angle).
        d_north_m, d_east_m = self.footprint_offset_m(
            meta.altitude_m, meta.yaw_deg, meta.pitch_deg, meta.roll_deg
        )
        center_lat, center_lon = self.offset_latlon(
            meta.lat_deg, meta.lon_deg, d_north_m, d_east_m
        )

        return SearchPlan(
            center_lat_deg=center_lat,
            center_lon_deg=center_lon,
            search_radius_m=meta.search_radius_m,
            gsd_m=gsd_m,
            map_zoom=zoom,
            yaw_deg=meta.yaw_deg,
            pitch_deg=meta.pitch_deg,
            roll_deg=meta.roll_deg,
            altitude_m=meta.altitude_m,
            image_width_px=width_px,
            image_height_px=height_px,
            hfov_deg=hfov_deg,
            vfov_deg=vfov_deg,
            aircraft_lat_deg=meta.lat_deg,
            aircraft_lon_deg=meta.lon_deg,
            footprint_offset_north_m=d_north_m,
            footprint_offset_east_m=d_east_m,
        )

    @staticmethod
    def footprint_offset_m(
        altitude_m: float, yaw_deg: float, pitch_deg: float, roll_deg: float
    ) -> tuple[float, float]:
        """Return (north_m, east_m) shift of frame-center vs aircraft nadir."""
        yaw = math.radians(yaw_deg)
        forward_m = altitude_m * math.tan(math.radians(pitch_deg))
        right_m = altitude_m * math.tan(math.radians(roll_deg))
        # yaw=0 → north; yaw=90° → east. Right = yaw + 90°.
        d_north = forward_m * math.cos(yaw) + right_m * (-math.sin(yaw))
        d_east = forward_m * math.sin(yaw) + right_m * math.cos(yaw)
        return d_north, d_east

    @staticmethod
    def offset_latlon(
        lat_deg: float, lon_deg: float, north_m: float, east_m: float
    ) -> tuple[float, float]:
        cos_lat = max(math.cos(math.radians(lat_deg)), 1e-6)
        return (
            lat_deg + north_m / METERS_PER_DEG_LAT,
            lon_deg + east_m / (METERS_PER_DEG_LAT * cos_lat),
        )

    def _fov_deg(
        self, meta: LocalizationRequest, width_px: int, height_px: int
    ) -> tuple[float, float]:
        if meta.hfov_deg is not None:
            hfov = meta.hfov_deg
            # Assume square pixels: vfov from aspect ratio.
            vfov = math.degrees(
                2.0
                * math.atan(
                    math.tan(math.radians(hfov) / 2.0) * (height_px / width_px)
                )
            )
            return hfov, vfov

        assert meta.focal_mm and meta.sensor_w_mm and meta.sensor_h_mm
        hfov = math.degrees(
            2.0 * math.atan(meta.sensor_w_mm / (2.0 * meta.focal_mm))
        )
        vfov = math.degrees(
            2.0 * math.atan(meta.sensor_h_mm / (2.0 * meta.focal_mm))
        )
        return hfov, vfov

    @staticmethod
    def _gsd_m(altitude_m: float, hfov_deg: float, width_px: int) -> float:
        ground_width_m = 2.0 * altitude_m * math.tan(math.radians(hfov_deg) / 2.0)
        return ground_width_m / width_px

    @staticmethod
    def _suggest_zoom(lat_deg: float, gsd_m: float) -> int:
        """Pick integer zoom where Web-Mercator m/px is closest to query GSD.

        meters_per_pixel = cos(lat) * 156543.03392 / 2**zoom
        """
        cos_lat = max(math.cos(math.radians(lat_deg)), 1e-6)
        # Solve for zoom; clamp to typical imagery range.
        raw = math.log2(cos_lat * 156543.03392 / max(gsd_m, 1e-6))
        return int(min(20, max(12, round(raw))))

    @staticmethod
    def bbox_deg(plan: SearchPlan) -> tuple[float, float, float, float]:
        """Return (min_lat, min_lon, max_lat, max_lon) for the search circle."""
        d_lat = plan.search_radius_m / METERS_PER_DEG_LAT
        cos_lat = max(math.cos(math.radians(plan.center_lat_deg)), 1e-6)
        d_lon = plan.search_radius_m / (METERS_PER_DEG_LAT * cos_lat)
        return (
            plan.center_lat_deg - d_lat,
            plan.center_lon_deg - d_lon,
            plan.center_lat_deg + d_lat,
            plan.center_lon_deg + d_lon,
        )

    @staticmethod
    def camera_matrix(width_px: int, height_px: int, hfov_deg: float, vfov_deg: float) -> list[list[float]]:
        """Pinhole K from FOV (principal point = image centre)."""
        fx = (width_px / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        fy = (height_px / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
        cx, cy = width_px / 2.0, height_px / 2.0
        return [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]
