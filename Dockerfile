# Stage 1: dependencies (changes rarely, so this layer is cached between rebuilds)
FROM python:3.11-slim AS deps

WORKDIR /app

# libgomp1: OpenMP runtime needed by LightGBM and PyTorch wheels
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install the generation, quality and LLM extras without the source tree: a
# placeholder package lets pip resolve pyproject.toml, then it is removed.
# CPU-only PyTorch wheels keep the image several GB smaller than CUDA ones.
COPY pyproject.toml README.md ./
RUN mkdir -p src/synthforge && touch src/synthforge/__init__.py \
    && pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        ".[ml,quality,llm]" \
    && pip uninstall -y synthforge \
    && rm -rf src


# Stage 2: application
FROM deps AS app

COPY src/ src/
COPY configs/ configs/
RUN pip install --no-cache-dir --no-deps .

# Unprivileged user for runtime
RUN useradd -m synthforge
USER synthforge

ENTRYPOINT ["synthforge"]
CMD ["--help"]
