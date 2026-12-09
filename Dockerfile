FROM python:3.13.16-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

RUN python -m pip uninstall -y \
    opencv-python \
    opencv-python-headless \
    opencv-contrib-python \
    opencv-contrib-python-headless \
    || true

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt 

COPY . .

EXPOSE 7860

RUN python s3_batch_cleanup.py \
  --bucket MusicAnnotationProject-storage \
  --batch-id 61a7e5cefebe482aaf15bd0b4742dfd1 \
  --prefix debolton

# CMD ["sh", "-c", "python startup_gate.py && exec uvicorn app.main:app --host 0.0.0.0 --port 7860"]