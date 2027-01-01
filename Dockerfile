FROM python:3.13.16-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        curl \
        wget \
        procps \
        git \
        git-lfs \
        libgl1 \
        libglib2.0-0 \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 user \
    && mkdir /app \
    && chown user:user /app \
    && ln -s /app /code

ENV HOME=/home/user
WORKDIR /app

RUN python -m pip uninstall -y \
    opencv-python \
    opencv-python-headless \
    opencv-contrib-python \
    opencv-contrib-python-headless \
    || true

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt 

COPY --chown=1000:1000 . .

USER 1000

EXPOSE 7860

CMD ["sh", "-c", "python startup_gate.py && exec uvicorn app.main:app --host 0.0.0.0 --port 7860"]