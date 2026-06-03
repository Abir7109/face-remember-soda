FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libx11-6 libxcb1 libxext6 libxrender1 libsm6 libice6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .

EXPOSE 8000
CMD uvicorn main:app --host 0.0.0.0 --port 8000
