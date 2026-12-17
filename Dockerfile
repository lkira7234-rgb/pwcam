FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ffmpeg/ffprobe нужны для сборки настоящего video note
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY . .

# Модели YuNet и YOLOv8n-pose уже лежат в models/; если чего-то нет — пробуем скачать на этапе сборки.
RUN python -c "from pwcam.processing import DEFAULT_MODEL_PATH, DEFAULT_POSE_MODEL_PATH, ensure_model, ensure_pose_model; ensure_model(DEFAULT_MODEL_PATH); ensure_pose_model(DEFAULT_POSE_MODEL_PATH)"

ENV PORT=8080
EXPOSE 8080

CMD ["python", "-m", "pwcam.web"]
