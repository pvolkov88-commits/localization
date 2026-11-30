"""Localizer: coarse template match + fine feature matching (SIFT/ORB + RANSAC)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import cv2
import numpy as np

from app.exceptions import LocalizationNotConverged
from app.georeferencer import SearchPlan
from app.map_fetcher import MapRaster

logger = logging.getLogger(__name__)


@dataclass
class LocalizationResult:
    lat_deg: float
    lon_deg: float
    confidence: float
    diagnostics: dict


@dataclass
class _FineMatch:
    M: np.ndarray
    n_inliers: int
    inlier_ratio: float
    residual_px: float
    n_matches: int
    backend: str
    # Best competing hypothesis fitted on the outliers of the first one.
    second_inliers: int = 0
    second_offset_px: float = 0.0

    @property
    def ambiguity_ratio(self) -> float:
        return self.second_inliers / max(self.n_inliers, 1)


class Localizer:
    def __init__(
        self,
        echo_prior: bool = False,
        min_confidence: float = 0.25,
        min_inliers: int = 10,
        max_map_side: int = 2560,
        coarse_max_side: int = 1024,
        coarse_roi_threshold: float = 0.25,
        min_query_side: int = 48,
        scale_bounds: tuple[float, float] = (0.6, 1.7),
        max_ambiguity: float = 0.6,
    ) -> None:
        self.echo_prior = echo_prior
        self.min_confidence = min_confidence
        self.min_inliers = min_inliers
        self.max_map_side = max_map_side
        self.coarse_max_side = coarse_max_side
        self.coarse_roi_threshold = coarse_roi_threshold
        self.min_query_side = min_query_side
        # Allowed ratio measured/expected scale; outside → wrong match or bad altitude.
        self.scale_bounds = scale_bounds
        # Reject when a second, spatially distinct hypothesis has this fraction
        # of the best one's inliers (repetitive terrain).
        self.max_ambiguity = max_ambiguity

    def localize(
        self,
        query_bgr: np.ndarray,
        map_raster: MapRaster,
        plan: SearchPlan,
    ) -> LocalizationResult:
        if query_bgr is None or query_bgr.size == 0:
            raise LocalizationNotConverged("Empty query image")

        if self.echo_prior:
            return LocalizationResult(
                lat_deg=plan.center_lat_deg,
                lon_deg=plan.center_lon_deg,
                confidence=0.0,
                diagnostics={
                    "note": "echo_prior stub — no matching performed",
                    "map_source": map_raster.source,
                    "map_zoom": map_raster.zoom,
                    "gsd_m": plan.gsd_m,
                    "n_inliers": 0,
                },
            )

        map_bgr = map_raster.image
        if map_bgr.size == 0:
            raise LocalizationNotConverged("Empty map raster")

        # 1) Pitch/roll → nadir warp (flat ground, H = K R⁻¹ K⁻¹).
        query_nadir, nadir_mask, nadir_applied = self._warp_to_nadir(
            query_bgr, plan.hfov_deg, plan.vfov_deg, plan.pitch_deg, plan.roll_deg
        )
        # 2) Yaw → north-up (same canvas; residual yaw is absorbed by RANSAC).
        query_rot, rot_m = self._rotate_image(query_nadir, -plan.yaw_deg)
        yaw_mask = self._rotated_valid_mask(query_nadir.shape[:2], rot_m)
        valid_mask = cv2.bitwise_and(nadir_mask, yaw_mask)

        map_work, map_scale = self._downscale(map_bgr, self.max_map_side)
        map_gsd_work_m = map_raster.meters_per_pixel / map_scale

        # Bring the query to the map's ground resolution: after this, a correct
        # match has affine scale ≈ 1 and template matching is scale-consistent.
        query_scale = plan.gsd_m / map_gsd_work_m
        query_work = self._resize(query_rot, query_scale, cv2.INTER_AREA)
        mask_work = self._resize(valid_mask, query_scale, cv2.INTER_NEAREST)
        if min(query_work.shape[:2]) < self.min_query_side:
            raise LocalizationNotConverged(
                f"Query footprint too small at map resolution "
                f"({query_work.shape[1]}x{query_work.shape[0]} px)"
            )

        # --- Coarse: template matching on downscaled images ---
        coarse = self._coarse_locate(query_work, map_work, -plan.yaw_deg)
        if coarse is None:
            raise LocalizationNotConverged("Coarse template matching failed")
        ccx, ccy, coarse_score, coarse_second = coarse
        coarse_peak_ratio = coarse_second / coarse_score if coarse_score > 1e-6 else 1.0

        if coarse_score >= self.coarse_roi_threshold:
            half = int(0.9 * max(query_work.shape[:2]))
            x0 = max(0, int(ccx) - half)
            y0 = max(0, int(ccy) - half)
            x1 = min(map_work.shape[1], int(ccx) + half)
            y1 = min(map_work.shape[0], int(ccy) + half)
            roi = map_work[y0:y1, x0:x1]
            search_area = "coarse_roi"
        else:
            x0, y0 = 0, 0
            roi = map_work
            search_area = "full_map"
        if roi.size == 0:
            raise LocalizationNotConverged("Empty map ROI after coarse stage")

        # --- Fine: SIFT/ORB + RANSAC similarity ---
        fine = self._fine_match(query_work, mask_work, roi)
        if fine is None:
            # Coarse-only is easy to fake on repetitive texture — demand a strong,
            # unique peak.
            if coarse_score < 0.60:
                raise LocalizationNotConverged(
                    f"Fine matching failed and coarse score too low ({coarse_score:.3f})"
                )
            if coarse_peak_ratio > 0.9:
                raise LocalizationNotConverged(
                    f"Fine matching failed and coarse peak is ambiguous "
                    f"(second/first = {coarse_peak_ratio:.2f})"
                )
            mx = ccx / map_scale
            my = ccy / map_scale
            confidence = float(np.clip(0.40 * coarse_score, 0.0, 0.55))
            diagnostics = {
                "method": "coarse_only",
                "coarse_score": float(coarse_score),
                "coarse_peak_ratio": float(coarse_peak_ratio),
                "n_inliers": 0,
                "map_scale": map_scale,
            }
        else:
            M = fine.M
            affine_scale = float(np.hypot(M[0, 0], M[1, 0]))
            lo, hi = self.scale_bounds
            if affine_scale < lo or affine_scale > hi:
                raise LocalizationNotConverged(
                    f"Implausible scale {affine_scale:.2f} vs expected 1.0 "
                    f"(check altitude / camera FOV)"
                )
            # Lowe's ratio test drops descriptors with two equally good matches,
            # so exact repeats are invisible to the fine stage; the correlation
            # map still shows them as a second peak of the same height. Weak
            # peaks (tilted or cross-date frames) are flat and say nothing.
            if coarse_score >= 0.7 and coarse_peak_ratio > 0.9:
                raise LocalizationNotConverged(
                    f"Ambiguous match: second correlation peak is "
                    f"{coarse_peak_ratio:.2f} of the first (repetitive terrain)"
                )
            if fine.ambiguity_ratio > self.max_ambiguity:
                raise LocalizationNotConverged(
                    f"Ambiguous match: second hypothesis {fine.second_offset_px:.0f} px "
                    f"away has {fine.second_inliers}/{fine.n_inliers} inliers"
                )

            # Query center in query_work coords → ROI → map_work → full map pixels.
            qcx = query_work.shape[1] / 2.0
            qcy = query_work.shape[0] / 2.0
            pt = np.array([[[qcx, qcy]]], dtype=np.float32)
            mapped = cv2.transform(pt, M)[0, 0]
            mx = (mapped[0] + x0) / map_scale
            my = (mapped[1] + y0) / map_scale

            conf_inliers = min(1.0, fine.n_inliers / 40.0)
            conf_ratio = fine.inlier_ratio
            conf_residual = float(np.clip(1.0 - fine.residual_px / 8.0, 0.0, 1.0))
            conf_coarse = max(float(coarse_score), 0.0)
            confidence = float(
                np.clip(
                    0.30 * conf_inliers
                    + 0.30 * conf_ratio
                    + 0.20 * conf_residual
                    + 0.20 * conf_coarse,
                    0.0,
                    1.0,
                )
                * (1.0 - 0.5 * fine.ambiguity_ratio)
            )
            # Scale and rotation of the fit are measurements too (altitude, yaw error).
            gsd_measured_m = plan.gsd_m * affine_scale
            altitude_from_scale_m = (
                gsd_measured_m
                * plan.image_width_px
                / (2.0 * math.tan(math.radians(plan.hfov_deg) / 2.0))
            )
            diagnostics = {
                "method": "coarse_plus_features",
                "search_area": search_area,
                "coarse_score": float(coarse_score),
                "coarse_peak_ratio": float(coarse_peak_ratio),
                "n_inliers": int(fine.n_inliers),
                "second_hypothesis_inliers": int(fine.second_inliers),
                "ambiguity_ratio": float(fine.ambiguity_ratio),
                "n_matches": int(fine.n_matches),
                "inlier_ratio": float(fine.inlier_ratio),
                "residual_px": float(fine.residual_px),
                "residual_m": float(fine.residual_px * map_gsd_work_m),
                "affine_scale": affine_scale,
                "residual_rotation_deg": float(math.degrees(math.atan2(M[1, 0], M[0, 0]))),
                "gsd_measured_m": float(gsd_measured_m),
                "altitude_from_scale_m": float(altitude_from_scale_m),
                "map_scale": map_scale,
                "feature_backend": fine.backend,
            }

            if fine.n_inliers < self.min_inliers and coarse_score < 0.5:
                raise LocalizationNotConverged(
                    f"Too few inliers ({fine.n_inliers}) and weak coarse score"
                )

        if confidence < self.min_confidence:
            raise LocalizationNotConverged(
                f"Confidence {confidence:.3f} below threshold {self.min_confidence}"
            )

        lat, lon = map_raster.pixel_to_latlon(mx, my)
        diagnostics.update(
            {
                "map_pixel_x": float(mx),
                "map_pixel_y": float(my),
                "map_gsd_m": float(map_raster.meters_per_pixel),
                "query_scale_to_map": float(query_scale),
                "query_work_size_px": [int(query_work.shape[1]), int(query_work.shape[0])],
                "yaw_applied_deg": float(-plan.yaw_deg),
                "pitch_deg": float(plan.pitch_deg),
                "roll_deg": float(plan.roll_deg),
                "nadir_warp_applied": nadir_applied,
                "footprint_offset_north_m": float(plan.footprint_offset_north_m),
                "footprint_offset_east_m": float(plan.footprint_offset_east_m),
                "map_source": map_raster.source,
                "map_zoom": map_raster.zoom,
                "gsd_m": plan.gsd_m,
            }
        )
        return LocalizationResult(
            lat_deg=float(lat),
            lon_deg=float(lon),
            confidence=confidence,
            diagnostics=diagnostics,
        )

    def _coarse_locate(
        self, query: np.ndarray, map_img: np.ndarray, rotation_deg: float
    ) -> tuple[float, float, float, float] | None:
        """Return (center_x, center_y, score, second_score) in map_img coords.

        second_score is the best peak outside the template footprint around
        the first one: close to score on repetitive or textureless terrain.
        """
        q_gray = self._preprocess(query)
        m_gray = self._preprocess(map_img)

        # Template = largest centered rectangle free of rotation-border artifacts;
        # its center coincides with the query center.
        h, w = q_gray.shape[:2]
        k = self._inscribed_factor(w, h, rotation_deg)
        tw, th = max(8, int(w * k)), max(8, int(h * k))
        tx0, ty0 = (w - tw) // 2, (h - th) // 2
        template = q_gray[ty0 : ty0 + th, tx0 : tx0 + tw]

        # Same factor for map and template keeps them at equal ground resolution.
        m_small, m_s = self._downscale_gray(m_gray, self.coarse_max_side)
        q_small = self._resize(template, m_s, cv2.INTER_AREA)

        if q_small.shape[0] >= m_small.shape[0] or q_small.shape[1] >= m_small.shape[1]:
            return None
        if min(q_small.shape[:2]) < 8:
            return None
        # Reject nearly uniform queries (no texture → unreliable match).
        if float(q_small.std()) < 2.0:
            return None

        result = cv2.matchTemplate(m_small, q_small, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if not np.isfinite(max_val):
            return None

        th, tw = q_small.shape[:2]
        suppressed = result.copy()
        sx0, sy0 = max(0, max_loc[0] - tw // 2), max(0, max_loc[1] - th // 2)
        suppressed[sy0 : max_loc[1] + th // 2 + 1, sx0 : max_loc[0] + tw // 2 + 1] = -1.0
        second_val = float(suppressed.max()) if suppressed.size else -1.0

        cx = (max_loc[0] + tw / 2.0) / m_s
        cy = (max_loc[1] + th / 2.0) / m_s
        return cx, cy, float(max_val), max(second_val, 0.0)

    def _fine_match(
        self, query: np.ndarray, query_mask: np.ndarray, roi: np.ndarray
    ) -> _FineMatch | None:
        q_gray = self._preprocess(query)
        r_gray = self._preprocess(roi)
        kp_q, des_q, backend = self._detect_describe(q_gray, query_mask)
        kp_r, des_r, _ = self._detect_describe(r_gray, None, force=backend)
        if des_q is None or des_r is None or len(kp_q) < 8 or len(kp_r) < 8:
            return None

        norm = cv2.NORM_L2 if backend == "sift" else cv2.NORM_HAMMING
        knn = cv2.BFMatcher(norm).knnMatch(des_q, des_r, k=2)
        good: list[cv2.DMatch] = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good.append(m)

        if len(good) < self.min_inliers:
            return None

        src = np.float32([kp_q[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp_r[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        M, mask = cv2.estimateAffinePartial2D(
            src,
            dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=5.0,
            maxIters=4000,
            confidence=0.99,
        )
        if M is None or mask is None:
            return None

        inliers = int(mask.ravel().sum())
        if inliers < self.min_inliers:
            return None

        is_inlier = mask.ravel() == 1
        inlier_src = src[is_inlier]
        inlier_dst = dst[is_inlier]
        pred = cv2.transform(inlier_src, M)
        residual = float(np.linalg.norm(pred - inlier_dst, axis=2).mean())
        second_inliers, second_offset = self._second_hypothesis(
            src[~is_inlier], dst[~is_inlier], M, query.shape[:2]
        )
        return _FineMatch(
            M=M,
            n_inliers=inliers,
            inlier_ratio=inliers / max(len(good), 1),
            residual_px=residual,
            n_matches=len(good),
            backend=backend,
            second_inliers=second_inliers,
            second_offset_px=second_offset,
        )

    def _second_hypothesis(
        self,
        src: np.ndarray,
        dst: np.ndarray,
        M_best: np.ndarray,
        query_shape: tuple[int, int],
    ) -> tuple[int, float]:
        """Fit RANSAC again on the leftover matches.

        Counts only a plausible-scale model that puts the query center at least
        a quarter of the query size away from the best one; a nearby second
        model is the same place, not a competing one.
        """
        if len(src) < self.min_inliers:
            return 0, 0.0
        M2, mask2 = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0,
            maxIters=2000, confidence=0.99,
        )
        if M2 is None or mask2 is None:
            return 0, 0.0
        n2 = int(mask2.ravel().sum())
        scale2 = float(np.hypot(M2[0, 0], M2[1, 0]))
        lo, hi = self.scale_bounds
        if n2 < self.min_inliers or not lo <= scale2 <= hi:
            return 0, 0.0
        h, w = query_shape
        center = np.array([[[w / 2.0, h / 2.0]]], dtype=np.float32)
        offset = float(
            np.linalg.norm(cv2.transform(center, M2) - cv2.transform(center, M_best))
        )
        if offset < 0.25 * max(h, w):
            return 0, offset
        return n2, offset

    @staticmethod
    def _detect_describe(
        gray: np.ndarray, mask: np.ndarray | None = None, force: str | None = None
    ):
        if force in (None, "sift"):
            sift = cv2.SIFT_create(nfeatures=4000)
            kp, des = sift.detectAndCompute(gray, mask)
            if force == "sift" or (des is not None and len(kp) >= 8):
                return kp, des, "sift"
        orb = cv2.ORB_create(nfeatures=4000)
        kp, des = orb.detectAndCompute(gray, mask)
        return kp, des, "orb"

    @staticmethod
    def _preprocess(bgr: np.ndarray) -> np.ndarray:
        if bgr.ndim == 3:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = bgr
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    @staticmethod
    def _warp_to_nadir(
        image: np.ndarray,
        hfov_deg: float,
        vfov_deg: float,
        pitch_deg: float,
        roll_deg: float,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Undo pitch/roll via planar homography so the frame looks nadir.

        Camera convention: +Z optical axis, +X right, +Y down (OpenCV).
        pitch > 0 looks forward, roll > 0 looks right. Flat ground assumed;
        buildings/relief still violate the model (see README error budget).
        """
        if abs(pitch_deg) < 1e-3 and abs(roll_deg) < 1e-3:
            h, w = image.shape[:2]
            return image, np.full((h, w), 255, dtype=np.uint8), False

        h, w = image.shape[:2]
        fx = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        fy = (h / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
        K = np.array(
            [[fx, 0.0, w / 2.0], [0.0, fy, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        # R_from_nadir: rotate nadir camera into the tilted attitude.
        p = math.radians(pitch_deg)
        r = math.radians(roll_deg)
        # Pitch about +X (right): positive pitch tips optical axis forward (−Y in cam).
        Rx = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(p), -math.sin(p)],
                [0.0, math.sin(p), math.cos(p)],
            ],
            dtype=np.float64,
        )
        # Roll about +Y (down in image ≈ forward on ground when looking down):
        # positive roll tips optical axis to the right (+X).
        Ry = np.array(
            [
                [math.cos(r), 0.0, math.sin(r)],
                [0.0, 1.0, 0.0],
                [-math.sin(r), 0.0, math.cos(r)],
            ],
            dtype=np.float64,
        )
        R_from_nadir = Ry @ Rx
        R_to_nadir = R_from_nadir.T
        H = K @ R_to_nadir @ np.linalg.inv(K)

        warped = cv2.warpPerspective(
            image, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        mask = np.full((h, w), 255, dtype=np.uint8)
        mask = cv2.warpPerspective(
            mask, H, (w, h), flags=cv2.INTER_NEAREST, borderValue=0
        )
        mask = cv2.erode(mask, np.ones((9, 9), dtype=np.uint8))
        return warped, mask, True

    @staticmethod
    def _rotate_image(
        image: np.ndarray, angle_deg: float
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Rotate in-place (same canvas). Keeps optical center = image center."""
        if abs(angle_deg) < 1e-3:
            return image, None
        h, w = image.shape[:2]
        center = (w / 2.0, h / 2.0)
        M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        rotated = cv2.warpAffine(
            image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
        )
        return rotated, M

    @staticmethod
    def _rotated_valid_mask(shape: tuple[int, int], rot_m: np.ndarray | None) -> np.ndarray:
        """255 where the rotated query has real pixels, 0 on reflected borders."""
        h, w = shape
        mask = np.full((h, w), 255, dtype=np.uint8)
        if rot_m is None:
            return mask
        mask = cv2.warpAffine(
            mask, rot_m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0
        )
        # SIFT descriptors span ~16 px; keep them off the reflection seam.
        return cv2.erode(mask, np.ones((9, 9), dtype=np.uint8))

    @staticmethod
    def _inscribed_factor(w: int, h: int, angle_deg: float) -> float:
        """Largest k such that a centered (k·w × k·h) box fits in a w×h box rotated by angle."""
        c = abs(math.cos(math.radians(angle_deg)))
        s = abs(math.sin(math.radians(angle_deg)))
        return min(1.0, w / (w * c + h * s), h / (w * s + h * c))

    @staticmethod
    def _resize(image: np.ndarray, scale: float, interpolation: int) -> np.ndarray:
        if abs(scale - 1.0) < 1e-3:
            return image
        h, w = image.shape[:2]
        size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        return cv2.resize(image, size, interpolation=interpolation)

    @staticmethod
    def _downscale(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
        h, w = image.shape[:2]
        side = max(h, w)
        if side <= max_side:
            return image, 1.0
        scale = max_side / side
        out = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return out, scale

    @staticmethod
    def _downscale_gray(gray: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
        h, w = gray.shape[:2]
        side = max(h, w)
        if side <= max_side:
            return gray, 1.0
        scale = max_side / side
        out = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return out, scale
