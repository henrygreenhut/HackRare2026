FROM python:3.11-slim

# ── system deps: Java 21 (for Exomiser) + ChromeDriver ──
RUN apt-get update && apt-get install -y --no-install-recommends \
        openjdk-21-jre-headless \
        chromium-driver \
        wget curl git \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
ENV CHROMEDRIVER_PATH=/usr/bin/chromedriver

WORKDIR /app

# ── DeepRare source (cloned repo, copied as-is) ──
COPY DeepRare/ /app/DeepRare/

# ── install DeepRare's own dependencies ──
RUN pip install --no-cache-dir -r /app/DeepRare/requirements.txt 2>/dev/null || true

# ── sidecar dependencies ──
COPY deeprare_sidecar/requirements.txt /app/sidecar_requirements.txt
RUN pip install --no-cache-dir -r /app/sidecar_requirements.txt

# ── sidecar app ──
COPY deeprare_sidecar/app.py /app/app.py

# Database is mounted as a volume at runtime
VOLUME /app/DeepRare/database

EXPOSE 8090
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8090"]
