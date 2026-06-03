"""
Railway-deployed face encoding service.
STATELESS — accepts a JPEG image, returns a 128-d face embedding vector.
No storage on Railway. SODA handles all comparison and naming locally.
"""
import os
import numpy as np
from fastapi import FastAPI, UploadFile, File

app = FastAPI(title="SODA Face Encoder")

_analysis = None

def _get_analysis():
    global _analysis
    if _analysis is None:
        import cv2
        import insightface
        from insightface.app import FaceAnalysis
        a = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        a.prepare(ctx_id=0, det_size=(640, 640))
        _analysis = a
    return _analysis


def _image_to_encoding(file_bytes: bytes):
    import cv2
    img_array = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        return None, "Could not decode image"
    model = _get_analysis()
    faces = model.get(img)
    if not faces:
        return None, "No face detected"
    return faces[0].normed_embedding.tolist(), None


@app.post("/encode")
async def encode(file: UploadFile = File(...)):
    contents = await file.read()
    if not contents:
        return {"error": "Empty file"}
    embedding, err = _image_to_encoding(contents)
    if err:
        return {"error": err}
    return {"embedding": embedding}


@app.get("/health")
async def health():
    return {"status": "ok"}
