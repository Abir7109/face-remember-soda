"""
Railway-deployed face encoding service.
STATELESS — accepts a JPEG image, returns a 128-d face embedding vector.
No storage on Railway. SODA handles all comparison and naming locally.

Uses insightface (ONNX Runtime) — no system dependencies, works in any container.
"""
import os
import numpy as np
from fastapi import FastAPI, UploadFile, File
import cv2

app = FastAPI(title="SODA Face Encoder")

# Lazy-load the model so the app starts fast
_model = None

def _get_model():
    global _model
    if _model is None:
        import insightface
        from insightface.app import FaceAnalysis
        app_model = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        app_model.prepare(ctx_id=0, det_size=(640, 640))
        _model = app_model
    return _model


def _image_to_encoding(file_bytes: bytes):
    img_array = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        return None
    model = _get_model()
    faces = model.get(img)
    if not faces:
        return None
    return faces[0].normed_embedding.tolist()


@app.post("/encode")
async def encode(file: UploadFile = File(...)):
    contents = await file.read()
    embedding = _image_to_encoding(contents)
    if embedding is None:
        return {"error": "No face detected"}
    return {"embedding": embedding}


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": _model is not None}
