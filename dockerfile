FROM python:3.11.18-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

ARG TORCH_INDEX_URL=""

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgfortran5 \
    libgomp1 \
    libopenmpi3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml README.md LICENSE ./
COPY gqe_qsci/ gqe_qsci/

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install pip==25.3 && \
    if [ -n "$TORCH_INDEX_URL" ]; then \
        python3 -m pip install --extra-index-url "$TORCH_INDEX_URL" -e .; \
    else \
        python3 -m pip install -e .; \
    fi && python3 -m pip check

RUN apt-get update && apt-get install -y --no-install-recommends openmpi-bin \
    && rm -rf /var/lib/apt/lists/*

COPY . .
