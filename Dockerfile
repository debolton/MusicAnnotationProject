FROM python:3.13.16-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

COPY app/yolo_library /app/app/yolo_library
COPY templates/training_library.html /app/templates/training_library.html
COPY static/yolo-library /app/static/yolo-library
RUN pip install --no-cache-dir -r /app/requirements-addon.txt


COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860

CMD ["sh", "-c", "python startup_gate.py && exec uvicorn app.main:app --host 0.0.0.0 --port 7860"]