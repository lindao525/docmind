FROM ghcr.io/astral-sh/uv:0.12.3@sha256:2d890623d310b57771ce840f0da5eed5fc6d657da05ffaa45d82797b53fa3abc AS uv
FROM python:3.11.15-slim-bookworm@sha256:d29f48a31a8b408ed19272ca1e7b10ebae13b240a27e862d3d4217c528e2e0c3
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never \
    UV_CACHE_DIR=/opt/uv-cache \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/docmind/.venv/bin:$PATH \
    TMPDIR=/opt/docmind/data/tmp
WORKDIR /opt/docmind
COPY pyproject.toml uv.lock ./
RUN mkdir -p /opt/docmind/data/tmp /opt/docmind/data/parse-jobs \
    && uv sync --locked --no-dev --no-install-project --no-cache \
    && find /opt/docmind/data/tmp -maxdepth 1 -type f -empty -delete \
    && useradd --uid 10001 --create-home --home-dir /home/docmind docmind \
    && chown -R docmind:docmind /opt/docmind/data
COPY --chown=docmind:docmind app ./app
USER 10001:10001
