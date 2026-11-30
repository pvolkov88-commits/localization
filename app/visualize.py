"""Build visualizations: map overlay and query | map side-by-side."""

from __future__ import annotations

import math

import cv2
import numpy as np

from app.map_fetcher import MapRaster


def make_map_view(
    map_raster: MapRaster,
    prior_lat: float,
    prior_lon: float,
    result_lat: float | None,
    result_lon: float | None,
    *,
    yaw_deg: float = 0.0,
    altitude_m: float | None = None,
    hfov_deg: float | None = None,
    aspect_h_over_w: float = 1.0,
    max_side: int = 720,
    zoom_pad_m: float | None = None,
) -> np.ndarray:
    """Zoomed map crop around prior/result with yaw-oriented footprints."""
    draw_footprint = (
        altitude_m is not None and hfov_deg is not None and altitude_m > 0 and hfov_deg > 0
    )
    ground_w = ground_h = 0.0
    if draw_footprint:
        ground_w = 2.0 * altitude_m * math.tan(math.radians(hfov_deg) / 2.0)
        ground_h = ground_w * aspect_h_over_w

    mpp_src = float(map_raster.meters_per_pixel)
    px, py = map_raster.latlon_to_pixel(prior_lat, prior_lon)
    points_xy: list[tuple[float, float]] = [(px, py)]
    if result_lat is not None and result_lon is not None:
        rx, ry = map_raster.latlon_to_pixel(result_lat, result_lon)
        points_xy.append((rx, ry))

    # Extra extent so both footprints fit inside the crop.
    extent_m = max(ground_w, ground_h, 1.0) * 0.75
    if zoom_pad_m is None:
        # Pad by ~1.2× footprint or a fraction of prior→result distance.
        span_m = 0.0
        if len(points_xy) == 2:
            span_m = math.hypot(
                (points_xy[1][0] - points_xy[0][0]) * mpp_src,
                (points_xy[1][1] - points_xy[0][1]) * mpp_src,
            )
        zoom_pad_m = max(extent_m * 1.4, span_m * 0.35, 80.0)
    pad_px = (extent_m + zoom_pad_m) / max(mpp_src, 1e-9)

    xs = [p[0] for p in points_xy]
    ys = [p[1] for p in points_xy]
    x0 = int(math.floor(min(xs) - pad_px))
    y0 = int(math.floor(min(ys) - pad_px))
    x1 = int(math.ceil(max(xs) + pad_px))
    y1 = int(math.ceil(max(ys) + pad_px))

    # Keep crop reasonably square and within the raster.
    h_img, w_img = map_raster.height, map_raster.width
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(w_img, x1)
    y1 = min(h_img, y1)
    # Avoid a tiny/empty crop.
    if x1 - x0 < 32 or y1 - y0 < 32:
        x0, y0, x1, y1 = 0, 0, w_img, h_img

    crop = map_raster.image[y0:y1, x0:x1].copy()
    scale = min(1.0, max_side / max(crop.shape[0], crop.shape[1], 1))
    # Prefer upscaling a tight crop so footprints are readable (cap 3×).
    up = min(3.0, max_side / max(crop.shape[0], crop.shape[1], 1))
    if up > 1.05:
        scale = up
        overlay = cv2.resize(
            crop,
            (int(crop.shape[1] * scale), int(crop.shape[0] * scale)),
            interpolation=cv2.INTER_LINEAR,
        )
    elif scale < 1.0:
        overlay = cv2.resize(
            crop,
            (int(crop.shape[1] * scale), int(crop.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        overlay = crop
        scale = 1.0

    mpp = mpp_src / scale  # meters per display pixel

    def to_disp(x: float, y: float) -> tuple[int, int]:
        return _clamp_point((x - x0) * scale, (y - y0) * scale, overlay.shape[1], overlay.shape[0])

    p_prior = to_disp(px, py)
    if draw_footprint:
        _draw_footprint(
            overlay, p_prior, ground_w, ground_h, yaw_deg, mpp, (0, 165, 255), dashed=True
        )
    _draw_cross(overlay, p_prior, (0, 165, 255), "prior")

    if result_lat is not None and result_lon is not None:
        p_result = to_disp(rx, ry)
        cv2.arrowedLine(overlay, p_prior, p_result, (0, 255, 0), 2, tipLength=0.12)
        if draw_footprint:
            _draw_footprint(
                overlay, p_result, ground_w, ground_h, yaw_deg, mpp, (0, 255, 0), dashed=False
            )
        cv2.circle(overlay, p_result, 7, (0, 255, 0), 2)
        cv2.putText(
            overlay,
            "result",
            (p_result[0] + 8, max(16, p_result[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        overlay,
        "map view",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return overlay


def make_visualization(
    query_bgr: np.ndarray,
    map_raster: MapRaster,
    prior_lat: float,
    prior_lon: float,
    result_lat: float | None,
    result_lon: float | None,
    panel_h: int = 480,
    **footprint_kwargs,
) -> np.ndarray:
    """Side-by-side: query | map with markers (for README / reports)."""
    q = _resize_to_height(query_bgr, panel_h)
    if "aspect_h_over_w" not in footprint_kwargs and query_bgr.size:
        h, w = query_bgr.shape[:2]
        footprint_kwargs["aspect_h_over_w"] = h / max(w, 1)
    overlay = make_map_view(
        map_raster,
        prior_lat,
        prior_lon,
        result_lat,
        result_lon,
        max_side=panel_h * 2,
        **footprint_kwargs,
    )
    overlay = _resize_to_height(overlay, panel_h)

    h = panel_h
    q_panel = _pad_to(q, h, max(q.shape[1], 1))
    m_panel = _pad_to(overlay, h, max(overlay.shape[1], 1))
    gap = np.full((h, 8, 3), 30, dtype=np.uint8)
    canvas = np.hstack([q_panel, gap, m_panel])

    cv2.putText(
        canvas, "query", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA
    )
    return canvas


def _footprint_corners_px(
    center: tuple[int, int],
    ground_w_m: float,
    ground_h_m: float,
    yaw_deg: float,
    meters_per_px: float,
) -> np.ndarray:
    """Rectangle corners in image pixels; yaw=0 → top of frame points north."""
    # Body frame: +x right, +y down in the nadir image.
    hw, hh = ground_w_m / 2.0, ground_h_m / 2.0
    body = np.array(
        [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float64
    )  # TL, TR, BR, BL
    yaw = math.radians(yaw_deg)
    # forward = -y_down; README: yaw 0 = north, 90 = east
    c, s = math.cos(yaw), math.sin(yaw)
    east = body[:, 0] * c - body[:, 1] * s
    north = -body[:, 0] * s - body[:, 1] * c
    cx, cy = center
    us = cx + east / meters_per_px
    vs = cy - north / meters_per_px
    return np.stack([us, vs], axis=1).astype(np.int32)


def _draw_footprint(
    img: np.ndarray,
    center: tuple[int, int],
    ground_w_m: float,
    ground_h_m: float,
    yaw_deg: float,
    meters_per_px: float,
    color: tuple[int, int, int],
    *,
    dashed: bool,
) -> None:
    pts = _footprint_corners_px(center, ground_w_m, ground_h_m, yaw_deg, meters_per_px)
    if dashed:
        _draw_dashed_poly(img, pts, color, thickness=2)
    else:
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)
    mid_top = ((pts[0] + pts[1]) / 2).astype(int)
    cv2.arrowedLine(img, center, (int(mid_top[0]), int(mid_top[1])), color, 1, tipLength=0.25)


def _draw_dashed_poly(
    img: np.ndarray, pts: np.ndarray, color: tuple[int, int, int], thickness: int = 2
) -> None:
    n = len(pts)
    for i in range(n):
        p0 = tuple(int(v) for v in pts[i])
        p1 = tuple(int(v) for v in pts[(i + 1) % n])
        _draw_dashed_line(img, p0, p1, color, thickness)


def _draw_dashed_line(
    img: np.ndarray,
    p0: tuple[int, int],
    p1: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
    dash: int = 10,
    gap: int = 7,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1:
        return
    dx, dy = (x1 - x0) / dist, (y1 - y0) / dist
    t = 0.0
    draw = True
    while t < dist:
        seg = dash if draw else gap
        t2 = min(dist, t + seg)
        if draw:
            a = (int(x0 + dx * t), int(y0 + dy * t))
            b = (int(x0 + dx * t2), int(y0 + dy * t2))
            cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        t = t2
        draw = not draw


def _draw_cross(img: np.ndarray, pt: tuple[int, int], color: tuple[int, int, int], label: str) -> None:
    x, y = pt
    cv2.line(img, (x - 12, y), (x + 12, y), color, 2)
    cv2.line(img, (x, y - 12), (x, y + 12), color, 2)
    cv2.putText(
        img,
        label,
        (x + 8, max(16, y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        1,
        cv2.LINE_AA,
    )


def _clamp_point(x: float, y: float, w: int, h: int) -> tuple[int, int]:
    xi = int(float(np.round(x)))
    yi = int(float(np.round(y)))
    xi = max(0, min(w - 1, xi))
    yi = max(0, min(h - 1, yi))
    return (xi, yi)


def _resize_to_height(image: np.ndarray, height: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = height / max(h, 1)
    return cv2.resize(image, (max(1, int(w * scale)), height), interpolation=cv2.INTER_AREA)


def _pad_to(image: np.ndarray, h: int, w: int) -> np.ndarray:
    out = np.zeros((h, w, 3), dtype=np.uint8)
    hh, ww = image.shape[:2]
    out[: min(hh, h), : min(ww, w)] = image[: min(hh, h), : min(ww, w)]
    return out
