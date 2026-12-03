import base64
import datetime
import io
import json
import os
import cv2
import numpy as np
import pydicom
from fastapi.responses import FileResponse
from pydantic import BaseModel

import threading
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, APIRouter, File, HTTPException, UploadFile

from ai import ai_service, config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TEAM_NUMBER = 2
PREFIX = f"/aiinference/{TEAM_NUMBER}"
PORT = 9000 + TEAM_NUMBER
MAX_UPLOAD_MB = 30

@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=ai_service.get_backend, daemon=True).start()
    yield


app = FastAPI(title="PACS Diagnostic API", lifespan=lifespan)
router = APIRouter(prefix=PREFIX)


def read_dicom_bytes(raw_bytes: bytes):
    dicom_data = pydicom.dcmread(io.BytesIO(raw_bytes))
    pixel_array = dicom_data.pixel_array.astype(float)
    if pixel_array.ndim == 3:
        pixel_array = pixel_array[..., 0] if pixel_array.shape[-1] in (3, 4) else pixel_array[0]
    if str(getattr(dicom_data, "PhotometricInterpretation", "")) == "MONOCHROME1":
        pixel_array = pixel_array.max() - pixel_array
    pixel_array -= pixel_array.min()
    if pixel_array.max() > 0:
        pixel_array = (np.maximum(pixel_array, 0) / pixel_array.max()) * 255.0

    laterality = str(getattr(dicom_data, "ImageLaterality", "") or getattr(dicom_data, "Laterality", "")).upper()
    view = str(getattr(dicom_data, "ViewPosition", "")).upper()
    info = {
        "name": str(getattr(dicom_data, "PatientName", "") or ""),
        "patient_id": str(getattr(dicom_data, "PatientID", "") or ""),
        "laterality": laterality[:1] if laterality[:1] in ("L", "R") else None,
        "view": "MLO" if "MLO" in view else ("CC" if "CC" in view else None),
    }
    return np.uint8(pixel_array), info


def decode_uploaded_file(raw_bytes: bytes, filename: str):
    if len(raw_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File too large (max {MAX_UPLOAD_MB} MB)")
    try:
        if filename.lower().endswith(".dcm"):
            pixels, info = read_dicom_bytes(raw_bytes)
        else:
            arr = np.frombuffer(raw_bytes, np.uint8)
            pixels = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if pixels is None:
                raise ValueError("unsupported image format")
            info = {}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to load image: {e}")

    pixels = np.ascontiguousarray(pixels)
    laterality = info.get("laterality") or ai_service.guess_laterality(pixels)
    upper_name = filename.upper()
    view = info.get("view") or ("MLO" if "MLO" in upper_name else ("CC" if "CC" in upper_name else ""))
    meta = {
        "patient": info.get("name") or "ANONYMOUS",
        "patient_id": info.get("patient_id") or "—",
        "laterality": laterality,
        "side": "Right" if laterality == "R" else "Left",
        "view": view,
        "file": filename,
    }
    return pixels, meta


def encode_png_base64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def build_heatmap_rgba(heatmap: np.ndarray) -> str:
    if heatmap is None or heatmap.max() <= 1e-6:
        return ""
    normalised = heatmap / heatmap.max()
    colored = cv2.applyColorMap((normalised * 255).astype(np.uint8), cv2.COLORMAP_JET)
    bgra = np.zeros((*heatmap.shape, 4), np.uint8)
    bgra[..., :3] = colored
    bgra[..., 3] = (np.clip((normalised - 0.25) / 0.75, 0, 1) * 235).astype(np.uint8)
    return encode_png_base64(bgra)


@router.get("/")
def index():
    # Caută index.html atât în static/, cât și direct lângă app.py
    for path in (os.path.join(BASE_DIR, "static", "index.html"), os.path.join(BASE_DIR, "index.html")):
        if os.path.exists(path):
            return FileResponse(path)
    raise HTTPException(status_code=404, detail="index.html not found")


@router.get("/health")
def health():
    backend = ai_service._backend
    return {"status": "ok", "model": backend.name if backend else "loading"}

@router.post("/api/preview")
def preview_image(file: UploadFile = File(...)):
    raw_bytes = file.file.read()
    filename = os.path.basename(file.filename or "upload.png")
    pixels, meta = decode_uploaded_file(raw_bytes, filename)
    h, w = pixels.shape
    return {
        **meta,
        "width": w,
        "height": h,
        "image_b64": encode_png_base64(pixels),
    }


@router.post("/api/analyse")
def analyse_image(file: UploadFile = File(...)):
    raw_bytes = file.file.read()
    filename = os.path.basename(file.filename or "upload.png")
    pixels, meta = decode_uploaded_file(raw_bytes, filename)

    result = ai_service.analyse(pixels, meta["laterality"], meta["view"], filename)
    study = {
        "laterality": meta["laterality"],
        "view": meta["view"],
        "accession": filename,
        "_bbox": ai_service.breast_bbox(pixels.astype(np.float32)),
    }
    explanation, explanation_source = ai_service.explain(result, study)

    h, w = pixels.shape
    return {
        **meta,
        "width": w,
        "height": h,
        "priority": result.priority,
        "malignant": float(result.malignant),
        "benign": float(result.benign),
        "explanation": explanation,
        "model": result.model,
        "explanation_source": explanation_source,
        "rois": result.rois[:3],
        "heatmap_b64": build_heatmap_rgba(result.heatmap),
    }


class FeedbackRequest(BaseModel):
    file: str
    feedback: str
    priority: str | None = None
    malignant: float | None = None
    model: str | None = None


@router.post("/api/feedback")
def submit_feedback(payload: FeedbackRequest):
    os.makedirs(config.LOG_DIR, exist_ok=True)
    with open(os.path.join(config.LOG_DIR, "feedback.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "time": datetime.datetime.now().isoformat(timespec="seconds"),
            **payload.model_dump(),
        }) + "\n")
    return {"status": "recorded"}


app.include_router(router)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT)