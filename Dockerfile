FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Verify cv2 and insightface import correctly
RUN python -c "import cv2; print('cv2 OK')"
RUN python -c "import insightface; from insightface.app import FaceAnalysis; a = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider']); a.prepare(ctx_id=0, det_size=(640, 640)); print('insightface OK')"

COPY main.py .

EXPOSE 8000
CMD uvicorn main:app --host 0.0.0.0 --port 8000
