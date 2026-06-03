"""
Railway-deployed face encoding service.
STATELESS — accepts a JPEG image, returns a 128-d face embedding vector.
No storage on Railway. SODA handles all comparison and naming locally.
"""
from fastapi import FastAPI, UploadFile, File
import face_recognition
import numpy as np
from io import BytesIO

app = FastAPI(title="SODA Face Encoder")


def _image_to_encoding(file_bytes: bytes):
    image = face_recognition.load_image_file(BytesIO(file_bytes))
    encodings = face_recognition.face_encodings(image)
    return encodings[0].tolist() if len(encodings) > 0 else None


@app.post("/encode")
async def encode(file: UploadFile = File(...)):
    contents = await file.read()
    embedding = _image_to_encoding(contents)
    if embedding is None:
        return {"error": "No face detected"}
    return {"embedding": embedding}


@app.get("/health")
async def health():
    return {"status": "ok"}
