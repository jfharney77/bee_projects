"""Bee frame analyzer: API plus the static front end."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from analyzer import pipeline

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "samples"
CACHE = ROOT / "cache"
FRONTEND = ROOT.parent / "frontend"
MAX_UPLOAD = 15 * 1024 * 1024

app = FastAPI(title="Bee frame analyzer")
_lock = threading.Lock()  # one analysis at a time keeps memory and CPU bounded

ATTRIBUTION = json.loads((SAMPLES / "attribution.json").read_text(encoding="utf-8"))


def sample_path(slug: str) -> Path:
    if slug not in ATTRIBUTION:
        raise HTTPException(404, "No sample photo with that name.")
    return SAMPLES / f"{slug}.jpg"


def sample_analysis(slug: str) -> dict:
    """Analysis for a bundled photo, computed once and kept on disk."""
    path = sample_path(slug)
    cached = CACHE / f"{slug}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    with _lock:
        result = pipeline.analyze_bytes(path.read_bytes())
    CACHE.mkdir(exist_ok=True)
    cached.write_text(json.dumps(result))
    return result


def sample_thumb(slug: str) -> Path:
    path = sample_path(slug)
    thumb = CACHE / f"{slug}.thumb.jpg"
    if not thumb.exists():
        img = cv2.imread(str(path))
        s = 320 / max(img.shape[:2])
        CACHE.mkdir(exist_ok=True)
        cv2.imwrite(str(thumb), cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 80])
    return thumb


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/samples")
def samples():
    return [
        {"slug": slug, **meta, "image": f"/api/samples/{slug}/image", "thumb": f"/api/samples/{slug}/thumb"}
        for slug, meta in ATTRIBUTION.items()
    ]


@app.get("/api/samples/{slug}/image")
def sample_image(slug: str):
    return FileResponse(sample_path(slug), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/samples/{slug}/thumb")
def sample_thumbnail(slug: str):
    return FileResponse(sample_thumb(slug), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/samples/{slug}/analysis")
def sample_result(slug: str):
    return sample_analysis(slug)


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...)):
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "That photo is larger than 15 MB. Resize it or export a smaller copy and try again.")
    if not data:
        raise HTTPException(400, "The upload was empty. Choose a photo and try again.")
    try:
        img = pipeline.decode(data)
    except pipeline.BadImage as exc:
        raise HTTPException(400, str(exc))
    with _lock:
        return JSONResponse(pipeline.analyze(img))


app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
