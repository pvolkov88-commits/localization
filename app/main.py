"""FastAPI entrypoint: GET /health, POST /localize, demo UI."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.exceptions import LocalizationNotConverged, MapFetchError
from app.models import (
    ErrorResponse,
    HealthResponse,
    LocalizationRequest,
    LocalizationResponse,
)
from app.pipeline import LocalizationPipeline
from app.visualize import make_map_view

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="UAV Visual Localization",
    version=__version__,
    description=(
        "Prototype service: refine UAV lat/lon by matching a nadir image to a map. "
        "Demo UI: GET /. Swagger: /docs — можно загрузить meta.json файлом."
    ),
)

pipeline = LocalizationPipeline()
app.mount("/examples-static", StaticFiles(directory=str(EXAMPLES)), name="examples-static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo_page() -> HTMLResponse:
    return HTMLResponse((STATIC / "demo.html").read_text(encoding="utf-8"))


@app.get("/examples", include_in_schema=False)
def list_examples() -> list[dict]:
    cases = []
    for path in sorted(EXAMPLES.glob("case_*")):
        if not (path / "meta.json").exists():
            continue
        expect_success = True
        expected = path / "expected.json"
        if expected.exists():
            expect_success = bool(
                json.loads(expected.read_text(encoding="utf-8")).get(
                    "expect_success", True
                )
            )
        cases.append({"name": path.name, "expect_success": expect_success})
    return cases


@app.get("/examples/{case_name}/{filename}", include_in_schema=False)
def example_file(case_name: str, filename: str) -> FileResponse:
    if ".." in case_name or ".." in filename or "/" in filename or "\\" in filename:
        return JSONResponse(status_code=400, content={"detail": "Invalid path"})
    allowed = {
        "meta.json",
        "query.jpg",
        "expected.json",
        "result.json",
        "visualization.png",
        "map_view.png",
    }
    if filename not in allowed:
        return JSONResponse(status_code=404, content={"detail": "Not found"})
    path = EXAMPLES / case_name / filename
    if not path.is_file():
        return JSONResponse(status_code=404, content={"detail": "Not found"})
    return FileResponse(path)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


def _build_request(
    *,
    meta_file: UploadFile | None,
    lat_deg: float | None,
    lon_deg: float | None,
    altitude_m: float | None,
    yaw_deg: float | None,
    pitch_deg: float | None,
    roll_deg: float | None,
    focal_mm: float | None,
    sensor_w_mm: float | None,
    sensor_h_mm: float | None,
    hfov_deg: float | None,
    search_radius_m: float | None,
) -> LocalizationRequest:
    data: dict = {}
    if meta_file is not None and meta_file.filename:
        raw = meta_file.file.read()
        if not raw:
            raise ValueError("Empty meta.json upload")
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"meta.json is not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("meta.json must be a JSON object")
        data.update(parsed)

    # Explicit form fields override values from the JSON file.
    overrides = {
        "lat_deg": lat_deg,
        "lon_deg": lon_deg,
        "altitude_m": altitude_m,
        "yaw_deg": yaw_deg,
        "pitch_deg": pitch_deg,
        "roll_deg": roll_deg,
        "focal_mm": focal_mm,
        "sensor_w_mm": sensor_w_mm,
        "sensor_h_mm": sensor_h_mm,
        "hfov_deg": hfov_deg,
        "search_radius_m": search_radius_m,
    }
    for key, value in overrides.items():
        if value is not None:
            data[key] = value

    return LocalizationRequest(**data)


def _encode_map_view_b64(
    *,
    map_raster,
    request: LocalizationRequest,
    query_bgr,
    result_lat: float | None,
    result_lon: float | None,
) -> str:
    h, w = query_bgr.shape[:2]
    overlay = make_map_view(
        map_raster,
        request.lat_deg,
        request.lon_deg,
        result_lat,
        result_lon,
        yaw_deg=request.yaw_deg,
        altitude_m=request.altitude_m,
        hfov_deg=request.hfov_deg
        if request.hfov_deg is not None
        else None,
        aspect_h_over_w=h / max(w, 1),
    )
    ok, buf = cv2.imencode(".png", overlay)
    if not ok:
        raise RuntimeError("Failed to encode map_view PNG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


@app.post(
    "/localize",
    response_model=LocalizationResponse,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def localize(
    image: UploadFile = File(..., description="PNG/JPEG UAV frame"),
    meta: UploadFile | None = File(
        None,
        description="Optional meta.json — same fields as Form; form values override JSON",
    ),
    lat_deg: float | None = Form(None),
    lon_deg: float | None = Form(None),
    altitude_m: float | None = Form(None),
    yaw_deg: float | None = Form(None),
    pitch_deg: float | None = Form(None),
    roll_deg: float | None = Form(None),
    focal_mm: float | None = Form(None),
    sensor_w_mm: float | None = Form(None),
    sensor_h_mm: float | None = Form(None),
    hfov_deg: float | None = Form(None),
    search_radius_m: float | None = Form(None),
    include_map_view: bool = Form(
        False, description="If true, attach map_view_base64 PNG to the JSON response"
    ),
) -> LocalizationResponse | JSONResponse:
    content_type = (image.content_type or "").lower()
    if content_type and content_type not in {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "application/octet-stream",
    }:
        return JSONResponse(
            status_code=400,
            content={"detail": f"Unsupported content type: {image.content_type}"},
        )

    try:
        request = _build_request(
            meta_file=meta,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            altitude_m=altitude_m,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            focal_mm=focal_mm,
            sensor_w_mm=sensor_w_mm,
            sensor_h_mm=sensor_h_mm,
            hfov_deg=hfov_deg,
            search_radius_m=search_radius_m,
        )
    except Exception as exc:  # pydantic ValidationError / ValueError
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    # Sync endpoint: FastAPI runs it in a threadpool, so blocking OpenCV and
    # tile downloads do not stall the event loop.
    raw = image.file.read()
    if not raw:
        return JSONResponse(status_code=400, content={"detail": "Empty image upload"})

    try:
        run = pipeline.run(raw, request)
        response = run.response
        if include_map_view:
            # hfov may come only from focal/sensor; plan already resolved it.
            hfov = request.hfov_deg
            if hfov is None:
                hfov = float(response.diagnostics.get("hfov_deg") or 0) or None
            req_for_viz = request.model_copy(update={"hfov_deg": hfov}) if hfov else request
            response.map_view_base64 = _encode_map_view_b64(
                map_raster=run.map_raster,
                request=req_for_viz,
                query_bgr=run.query_bgr,
                result_lat=response.lat_deg,
                result_lon=response.lon_deg,
            )
        return response
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"detail": str(exc)})
    except LocalizationNotConverged as exc:
        payload: dict = {"detail": str(exc)}
        if include_map_view and exc.viz_ctx:
            try:
                meta_req = exc.viz_ctx["meta"]
                plan = exc.viz_ctx.get("plan")
                hfov = meta_req.hfov_deg
                if hfov is None and plan is not None:
                    hfov = float(plan.hfov_deg)
                req_for_viz = (
                    meta_req.model_copy(update={"hfov_deg": hfov}) if hfov else meta_req
                )
                payload["map_view_base64"] = _encode_map_view_b64(
                    map_raster=exc.viz_ctx["map_raster"],
                    request=req_for_viz,
                    query_bgr=exc.viz_ctx["query_bgr"],
                    result_lat=None,
                    result_lon=None,
                )
            except Exception:  # noqa: BLE001 — viz is best-effort
                pass
        return JSONResponse(status_code=422, content=payload)
    except MapFetchError as exc:
        return JSONResponse(status_code=500, content={"detail": str(exc)})
    except Exception as exc:  # noqa: BLE001 — last-resort 500 for prototype
        return JSONResponse(status_code=500, content={"detail": f"Internal error: {exc}"})
