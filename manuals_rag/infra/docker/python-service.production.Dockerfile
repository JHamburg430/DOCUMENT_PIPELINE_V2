# Production builds must pass a digest-pinned base, for example:
# python:3.12.12-slim@sha256:<verified-digest>
ARG PYTHON_BASE_IMAGE
FROM ${PYTHON_BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPYCACHEPREFIX=/tmp/pycache \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace/manuals_rag

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libxcb1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 manuals-rag \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin manuals-rag

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --requirement /tmp/requirements.txt

# Copy only runtime code and the fixtures used by the operator evaluation UI.
# Local reports, credentials, caches, and arbitrary workspace files never enter
# the production image build context or final filesystem.
COPY --chown=10001:10001 apps /workspace/manuals_rag/apps
COPY --chown=10001:10001 packages /workspace/manuals_rag/packages
COPY --chown=10001:10001 scripts /workspace/manuals_rag/scripts
COPY --chown=10001:10001 tests/fixtures /workspace/manuals_rag/tests/fixtures

USER 10001:10001
