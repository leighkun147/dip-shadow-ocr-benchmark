"""FastAPI wrapper for the classical document-processing pipeline."""

import base64
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pytesseract
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from starlette.staticfiles import StaticFiles

from src.pipeline import PIPELINE_MODES, process_document


APP_VERSION = "0.1.0"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
LANGUAGE_OPTIONS = ["tur+eng", "tur", "eng", "amh"]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    available_modes: list[str]
    language_options: list[str]
    tesseract_available: bool
    tesseract_languages: list[str]


class SelectorDiagnostics(BaseModel):
    warped: bool
    i_illum: float
    eta: float | None


class StageTimings(BaseModel):
    preprocess: float
    binarize_or_select: float
    ocr: float
    layout: float
    total: float


class ProcessResponse(BaseModel):
    mode: str
    selected_method: str
    selector: SelectorDiagnostics
    engine: str
    lang: str
    ocr_items: list[tuple[list[int], str, float]]
    ocr_count: int
    plain_text: str
    markdown: str
    layout_json: str
    timings_ms: StageTimings
    dl_metadata: dict | None = None
    cascade_trace: dict | None = None
    cleaned_img_base64: str = Field(
        description="Base64-encoded PNG bytes without a data URL prefix."
    )
    overlay_img_base64: str = Field(
        description="Base64-encoded PNG bytes without a data URL prefix."
    )


app = FastAPI(
    title="ShadowDoc AI API",
    version=APP_VERSION,
    description="Classical document enhancement and OCR API.",
)


def _installed_tesseract_languages() -> tuple[bool, list[str]]:
    try:
        languages = sorted(set(pytesseract.get_languages(config="")))
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError, OSError):
        return False, []
    return True, languages


def _encode_png_base64(image: np.ndarray) -> str:
    encoded, buffer = cv2.imencode(".png", image)
    if not encoded:
        raise HTTPException(
            status_code=500, detail="Could not encode a pipeline image as PNG."
        )
    return base64.b64encode(buffer.tobytes()).decode("ascii")


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    tesseract_available, languages = _installed_tesseract_languages()
    return HealthResponse(
        status="ok",
        available_modes=PIPELINE_MODES,
        language_options=LANGUAGE_OPTIONS,
        tesseract_available=tesseract_available,
        tesseract_languages=languages,
    )


@app.post("/api/process", response_model=ProcessResponse)
async def process(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
    lang: str = Form("tur+eng"),
) -> ProcessResponse:
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Upload exceeds the 10 MB limit.")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if not file.content_type or not file.content_type.lower().startswith("image/"):
        raise HTTPException(
            status_code=415, detail="Upload must use an image content type."
        )

    encoded = np.frombuffer(content, dtype=np.uint8)
    try:
        img_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise HTTPException(status_code=400, detail="Uploaded image bytes are invalid.") from exc
    if img_bgr is None or img_bgr.size == 0:
        raise HTTPException(status_code=400, detail="Uploaded image bytes are invalid.")

    try:
        cleaned_img, overlay_img, result = await run_in_threadpool(
            process_document,
            img_bgr,
            mode=mode,
            lang=lang,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(
            status_code=501,
            detail=f"Requested OCR runtime is unavailable: {exc}",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"OCR runtime is unavailable: {exc}",
        ) from exc

    response_data = {
        **result,
        "cleaned_img_base64": _encode_png_base64(cleaned_img),
        "overlay_img_base64": _encode_png_base64(overlay_img),
    }
    return ProcessResponse(**response_data)


if Path("web").is_dir():
    app.mount("/", StaticFiles(directory="web", html=True), name="web")
