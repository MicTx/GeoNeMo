# syntax=docker/dockerfile:1
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# CPU-first runtime for the shared GeoNeMo service plane. Provider inference is
# remote; this image deliberately contains no CUDA runtime or GPU reservation.
ARG GEONEMO_UV_IMAGE=ghcr.io/astral-sh/uv:0.12.5
ARG GEONEMO_PYTHON_IMAGE=python:3.12.12-slim-bookworm

FROM ${GEONEMO_UV_IMAGE} AS uv

FROM ${GEONEMO_PYTHON_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    GEONEMO_SERVICES_CONFIG=/app/configs/services.yaml \
    GEONEMO_STATE_ROOT=/var/lib/geonemo/state \
    GEONEMO_GKB_ROOT=/var/lib/geonemo/gkb \
    GEONEMO_EXTENSION_REGISTRY_ROOT=/app/extensions \
    GEONEMO_MCP_SKILLS_ROOT=/app/skills \
    PATH=/app/.venv/bin:$PATH

COPY --from=uv /uv /uvx /bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libexpat1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install locked third-party dependencies without the workspace packages.
# Application/client/tool edits reuse this layer; the second sync installs them.
# The server (geonemo-server: core/, knowledge/, tools/) and every part it mounts in the
# same API process are workspace members, so --all-packages installs the full server.
COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
COPY contracts/client/pyproject.toml ./contracts/client/pyproject.toml
COPY core/mcp/pyproject.toml ./core/mcp/pyproject.toml
COPY packs/sentinel/pyproject.toml ./packs/sentinel/pyproject.toml
COPY packs/maritime/pyproject.toml ./packs/maritime/pyproject.toml
COPY packs/clay/pyproject.toml ./packs/clay/pyproject.toml
COPY packs/nemotron/pyproject.toml ./packs/nemotron/pyproject.toml
COPY reference/application/monitoring/pyproject.toml ./reference/application/monitoring/pyproject.toml
COPY reference/orchestration/agent-service/pyproject.toml ./reference/orchestration/agent-service/pyproject.toml
RUN uv sync --frozen --no-dev --no-install-workspace --all-packages \
    --extra retrieval --extra imports --no-cache

COPY contracts/client/README.md contracts/client/LICENSE contracts/client/NOTICE ./contracts/client/
COPY contracts/client/src ./contracts/client/src
COPY core/ ./core/
COPY knowledge/ ./knowledge/
COPY tools/ ./tools/
COPY packs/ ./packs/
COPY reference/application/monitoring/ ./reference/application/monitoring/
COPY reference/orchestration/agent-service/ ./reference/orchestration/agent-service/
COPY core/mcp/src/geonemo/mcp/_skills ./skills
RUN uv sync --frozen --no-dev --no-editable --all-packages \
    --extra retrieval --extra imports --no-cache \
    && .venv/bin/python -c "import pyarrow.parquet; import pymilvus"

COPY deploy/images/third-party/opentelemetry-util-http/ /usr/share/geonemo/third-party/opentelemetry-util-http/
COPY deploy/images/third-party/ngcsdk/ /usr/share/geonemo/third-party/ngcsdk/
COPY deploy/images/third-party/nvidia-ml-py/ /usr/share/geonemo/third-party/nvidia-ml-py/
COPY deploy/images/verify_dependency_notices.py /tmp/verify_dependency_notices.py
RUN .venv/bin/python /tmp/verify_dependency_notices.py /app/uv.lock /usr/share/geonemo/third-party \
    && rm /tmp/verify_dependency_notices.py

# /app/configs keeps the files and names it had before the configs were split (L22): the
# files every environment shares come from deploy/configs/, the others from their homes.
COPY deploy/configs ./configs
COPY deploy/production/mcp-scope.json ./configs/mcp-production-scope.json
COPY deploy/production/gpu-controls.json ./configs/production-gpu-controls.json
COPY deploy/images/nemo-platform/nemo-platform.yaml ./configs/
COPY deploy/images/nemo-platform/nemo-platform-job-capabilities.json ./configs/
COPY packs/clay/configs/clay-gateway-production.yaml ./configs/
COPY contracts/openapi/direct-inference-api-transition.json ./configs/
COPY knowledge/embedding_retrieval/retrieval.example.json ./configs/
# The deployment's parts list, which core loads (decision P135). A stack with its own list
# builds with --build-arg GEONEMO_PARTS_LIST=deploy/<environment>/parts.yaml.
ARG GEONEMO_PARTS_LIST=deploy/production/parts.yaml
COPY ${GEONEMO_PARTS_LIST} ./parts.yaml
ENV GEONEMO_PARTS_FILE=/app/parts.yaml
# The maritime use case's tool requirements, which configs/services.yaml names.
COPY reference/orchestration/maritime/tool-requirements.yaml ./orchestration/maritime/
COPY knowledge/gkb/extensions ./extensions
# The manifest pins the toolkit's GKB review schema, whose only copy is in contracts/.
COPY contracts/schemas/gkb/gkb.review-v1.schema.json ./extensions/
# Each installed part adds the schemas its own manifest pins, so /app/extensions keeps one
# manifest that lists them all (P68).
RUN .venv/bin/python -c "from geonemo.knowledge.gkb.extensions import assemble_parts; assemble_parts('extensions')"
COPY deploy/production/canary-production-mcp.py ./scripts/canary-production-mcp.py
COPY packs/clay/scripts/canary-production-clay.py deploy/production/preflight-clay-products.py ./scripts/
COPY deploy/development/seed-development.py ./scripts/seed-development.py
COPY knowledge/scripts/synthetic-embedding-fixture.py ./scripts/synthetic-embedding-fixture.py
COPY deploy/disposable/smoke-mcp.py ./scripts/smoke-mcp.py
COPY knowledge/scripts/smoke-shared-retrieval.py ./scripts/smoke-shared-retrieval.py
COPY --chmod=0444 packs/clay/scripts/smoke-retrieval-contracts.py reference/orchestration/agent-service/scripts/check-agent-runtime-archives.py ./scripts/
COPY deploy/production/smoke-live-rollout.py ./scripts/smoke-live-rollout.py
COPY --chmod=0444 reference/orchestration/agent-service/scripts/check-platform-management-guard.py ./scripts/check-platform-management-guard.py
COPY --chmod=0444 reference/application/monitoring/scripts/check-runtime-telemetry.py ./scripts/check-runtime-telemetry.py
COPY reference/orchestration/agent-service/scripts/smoke-platform-environments.py ./scripts/smoke-platform-environments.py
COPY reference/orchestration/agent-service/scripts/smoke-platform-jobs.py ./scripts/smoke-platform-jobs.py
COPY packs/maritime/scripts/smoke-vessel-reconciliation.py ./scripts/smoke-vessel-reconciliation.py
COPY packs/maritime/scripts/preflight-vessel-products.py ./scripts/preflight-vessel-products.py
COPY packs/maritime/scripts/s1_release.py packs/maritime/scripts/s1_acceptance.py ./scripts/
COPY deploy/production/image_retention.py deploy/production/post_deploy_images.py deploy/production/live_services_rollout.py deploy/production/rollout_reconciler.py ./scripts/
COPY deploy/production/retrieval_production.py ./scripts/
RUN .venv/bin/python -c "import sys; sys.path.insert(0, 'scripts'); import live_services_rollout"
RUN chmod 0644 ./configs/*.yaml ./configs/*.json ./parts.yaml \
    ./orchestration/maritime/tool-requirements.yaml \
    && chmod -R a+rX ./extensions \
    && chmod 0555 ./scripts/seed-development.py ./scripts/smoke-mcp.py \
        ./scripts/canary-production-mcp.py ./scripts/smoke-shared-retrieval.py \
        ./scripts/smoke-platform-environments.py ./scripts/smoke-platform-jobs.py \
        ./scripts/smoke-vessel-reconciliation.py \
        ./scripts/preflight-vessel-products.py

RUN groupadd --gid 10001 geonemo \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin geonemo \
    && install -d -o geonemo -g geonemo /var/lib/geonemo/state /var/lib/geonemo/gkb \
        /var/lib/geonemo/collection-assets \
        /var/lib/geonemo-vessel-jobs

ARG GEONEMO_SERVICES_GIT_SHA=unknown
ENV GEONEMO_SERVICES_GIT_SHA=${GEONEMO_SERVICES_GIT_SHA}

USER geonemo

EXPOSE 8000 8200

CMD ["geonemo-services", "api", "--host", "0.0.0.0", "--port", "8000"]
