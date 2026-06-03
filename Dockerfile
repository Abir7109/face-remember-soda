FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py warmup.py .

# Pre-download insightface model during build
RUN python warmup.py

EXPOSE 8000
CMD uvicorn main:app --host 0.0.0.0 --port 8000
