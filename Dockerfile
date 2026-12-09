FROM nvidia/cuda:12.6.3-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3-pip python3.11-venv libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3.11 /usr/local/bin/python

WORKDIR /app
COPY pyproject.toml README.md ./
RUN python -m pip install --upgrade pip \
    && python -m pip install '.[czi-write,dev]'
COPY src ./src
COPY tests ./tests
RUN python -m pip install --no-deps .

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import aicspylibczi, lf4d_alignment, psutil, SimpleITK" || exit 1

ENTRYPOINT ["lf4d-align"]
CMD ["--help"]

