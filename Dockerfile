FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md ./
COPY mlforge ./mlforge
COPY frontend ./frontend

RUN pip install --upgrade pip && pip install -r requirements.txt && pip install -e .

RUN mkdir -p /app/storage/datasets /app/storage/models /app/storage/reports /app/mlruns

EXPOSE 8000 8501 5000

CMD ["uvicorn", "mlforge.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
