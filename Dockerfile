# syntax=docker/dockerfile:1

FROM python:3.12-slim

ARG UID=1000
ARG GID=1000
ARG UV_SYNC_EXTRA_ARGS="--extra onnx --extra heic --extra geo"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:${PATH}"

# Runtime tools required by photo_app:
# - openssh-client & rsync: remote atomic push to kitchen-display Pi (#9)
# - fonts-dejavu-core: DejaVuSans.ttf for Waveshare slide captions (#11)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        fonts-dejavu-core \
        openssh-client \
        rsync \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

RUN groupadd --gid "${GID}" photoapp \
    && useradd --uid "${UID}" --gid "${GID}" --create-home --shell /bin/bash photoapp

WORKDIR /app

# Install locked third-party dependencies first for layer caching.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project ${UV_SYNC_EXTRA_ARGS}

# Copy application source and install photo_app non-editably into /app/.venv.
COPY src ./src
RUN uv sync --locked --no-dev --no-editable ${UV_SYNC_EXTRA_ARGS} \
    && mkdir -p /data /home/photoapp/.ssh \
    && chmod 700 /home/photoapp/.ssh \
    && chown -R photoapp:photoapp /app /data /home/photoapp

USER photoapp

VOLUME ["/data"]

ENTRYPOINT ["photo-app"]
CMD ["--help"]
