# ── Stage: base image ─────────────────────────────────────────────────────────
FROM python:3.11-slim

# Keeps Python output unbuffered so build logs are visible in real time
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# ── Stage: install dependencies ───────────────────────────────────────────────
# Copy requirements first so Docker can cache this layer independently.
# Re-installation is only triggered when requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Stage: copy source ────────────────────────────────────────────────────────
COPY train.py .
COPY app.py .

# ── Stage: train and bake the model into the image ───────────────────────────
# The 20 Newsgroups dataset is downloaded from the internet during build,
# the pipeline is trained, and model/classifier.pkl + model/categories.json
# are written into this layer — no training happens at container start.
RUN python train.py

# ── Runtime ───────────────────────────────────────────────────────────────────
EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
