# Stage 1: dependency layer (changes rarely → layer cached between rebuilds)
FROM python:3.11-slim AS deps

WORKDIR /app

# Install system deps needed by torch/scipy/lightgbm
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
# Install only runtime deps (no dev extras) into the layer
RUN pip install --no-cache-dir -e "." --no-build-isolation || \
    pip install --no-cache-dir hatchling && pip install --no-cache-dir -e "."


# Stage 2: application layer
FROM deps AS app

COPY src/ src/
COPY configs/ configs/

# Re-install in editable mode so the source copy is picked up
RUN pip install --no-cache-dir -e "." --no-deps

# Unprivileged user for runtime
RUN useradd -m synthforge
USER synthforge

ENTRYPOINT ["synthforge"]
CMD ["--help"]
