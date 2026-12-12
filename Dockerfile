# FedCare — API + doctor dashboard container.
#
# What this image does: serves the FastAPI app and dashboard on :8000.
# What it does NOT do: run federated training as a service. The Flower gRPC
# round trip happens inside `scripts/run_demo.py`, which this container runs
# only on first boot if the model artifacts are missing.
#
# Build context: source only. `data/` and `artifacts/` are excluded by
# .dockerignore so that the same commit always builds the same image; the
# first boot generates the synthetic data and trains, then a named volume
# keeps the result (README → Deployment).
#
# NOT BUILT WHERE IT WAS WRITTEN: no Docker (or podman) is installed on the
# machine this project was developed on, so this file has never been built
# there. What IS verified there: scripts/docker_entrypoint.py (the CMD), the
# serve path it calls, and the compose YAML. The image itself is not — build
# it before relying on it.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# torch (CPU build) FIRST from the PyTorch index, then the rest — the order
# requirements.txt documents, because the plain PyPI default pulls CUDA wheels.
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

COPY . .

# Create the two volume mountpoints *inside the image*, as the runtime user.
# .dockerignore excludes data/ and artifacts/, so COPY does not create them;
# if a path is missing from the image, Docker creates the mountpoint for a
# named volume as root:root and the non-root user below cannot write to it —
# the first boot would die with PermissionError on artifacts/audit.log.
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin fedcare \
 && mkdir -p /app/data /app/artifacts \
 && chown -R fedcare:fedcare /app
USER fedcare

# The only port worth publishing. 8093 (Flower gRPC) is loopback-only inside
# the container and is never EXPOSEd.
EXPOSE 8000

# `/` serves the dashboard without touching the models, so this stays cheap
# even while the first request is still loading checkpoints.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/', timeout=4)"

# 0.0.0.0, not 127.0.0.1 — inside a container the latter is unreachable
# from outside.
CMD ["python", "scripts/docker_entrypoint.py", "--host", "0.0.0.0", "--port", "8000"]
