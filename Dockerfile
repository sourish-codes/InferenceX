FROM node:24-bookworm-slim@sha256:57701ab7c5e907b8a28c043c4ae5dad66156fc2016bc05602f07d688cf2c0202 AS ui
WORKDIR /build
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.14-slim@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0 AS engine
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir --upgrade pip==26.3.1 setuptools==84.2.1
COPY inferencex ./inferencex
COPY scripts ./scripts
COPY --from=ui /build/dist ./frontend/dist
COPY benchmarks/optimization.json ./benchmarks/optimization.json
RUN mkdir -p models data .inferencex && useradd --create-home --uid 10001 engine && chown -R engine:engine /app
USER engine
EXPOSE 8008
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8008/health', timeout=3)"
# Container network binding is intentional; Compose only publishes to the host loopback.
CMD ["python","-m","inferencex.container"]
