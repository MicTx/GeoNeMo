# syntax=docker/dockerfile:1
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# uv exports the locked packages (s1-worker/uv.lock) as hashed requirements for pip.
FROM ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1 AS uv
# Digest-pinned CUDA/PyTorch base; the S1 source, model, and command remain independent.
FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime@sha256:7db0e1bf4b1ac274ea09cf6358ab516f8a5c7d3d0e02311bed445f7e236a5d80
USER root
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/geonemo-vessel/src:/opt/geonemo-vessel/client-src \
    PATH=/opt/geonemo-vessel/venv/bin:$PATH \
    GEONEMO_VESSEL_COMPILED_PROFILE=s1-circlenet-b5-fold0-v2
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*
COPY packs/maritime/images/s1-worker/pyproject.toml packs/maritime/images/s1-worker/uv.lock /opt/geonemo-vessel/s1-worker/
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    uv export --frozen --no-header --no-annotate --no-emit-project --project /opt/geonemo-vessel/s1-worker \
      --only-group build -o /opt/geonemo-vessel/build-s1.txt && \
    uv export --frozen --no-header --no-annotate --no-emit-project --project /opt/geonemo-vessel/s1-worker \
      -o /opt/geonemo-vessel/requirements-s1.txt
COPY packs/maritime/images/vendor/pytorch-toolbelt/LICENSE /usr/share/licenses/pytorch-toolbelt/LICENSE
RUN echo 'f4412b623f883070a8bda5c8a06966d3976f2f0a00e97b17b44364314b5f1c0c  /usr/share/licenses/pytorch-toolbelt/LICENSE' | sha256sum -c -
RUN python3 -m venv /opt/geonemo-vessel/venv && \
    /opt/geonemo-vessel/venv/bin/python3 -m pip install --no-cache-dir --require-hashes \
    -r /opt/geonemo-vessel/build-s1.txt && \
    /opt/geonemo-vessel/venv/bin/python3 -m pip install --no-cache-dir --require-hashes --no-build-isolation \
    -r /opt/geonemo-vessel/requirements-s1.txt
# Supplied only by the protected artifact job after license approval and safe conversion.
COPY packs/maritime/vendor/vessel-models/xview3 /opt/geonemo-vessel/models/xview3
COPY packs/maritime/vendor/vessel-models/s1/model-config.json /opt/geonemo-vessel/models/s1/model-config.json
COPY packs/maritime/vendor/vessel-models/s1/model.safetensors /opt/geonemo-vessel/models/s1/model.safetensors
COPY packs/maritime/vendor/vessel-models/s1/conversion-manifest.json /opt/geonemo-vessel/models/s1/conversion-manifest.json
# The server's source, laid out as its import packages (each folder is its package), and
# the old geonemo_services names that job commands still use (phase 5, #88).
COPY core /opt/geonemo-vessel/src/geonemo/core
COPY knowledge /opt/geonemo-vessel/src/geonemo/knowledge
COPY tools /opt/geonemo-vessel/src/geonemo/tools
COPY packs/sentinel /opt/geonemo-vessel/src/geonemo/packs/sentinel
COPY packs/maritime/__init__.py /opt/geonemo-vessel/src/geonemo/packs/maritime/__init__.py
COPY packs/maritime/api /opt/geonemo-vessel/src/geonemo/packs/maritime/api
COPY packs/maritime/client /opt/geonemo-vessel/src/geonemo/packs/maritime/client
COPY packs/maritime/gkb /opt/geonemo-vessel/src/geonemo/packs/maritime/gkb
COPY packs/maritime/vessel_detection /opt/geonemo-vessel/src/geonemo/packs/maritime/vessel_detection
COPY packs/clay /opt/geonemo-vessel/src/geonemo/packs/clay
COPY packs/nemotron /opt/geonemo-vessel/src/geonemo/packs/nemotron
COPY reference/application/monitoring /opt/geonemo-vessel/src/geonemo/reference/application/monitoring
COPY reference/orchestration/agent-service /opt/geonemo-vessel/src/geonemo/reference/orchestration/agent_service
COPY core/compat/geonemo_services /opt/geonemo-vessel/src/geonemo_services
COPY LICENSE NOTICE /opt/geonemo-vessel/
# client-src is a named build context: contracts/client/src (--build-context client-src=...).
COPY --from=client-src . /opt/geonemo-vessel/client-src
# Preserve executable bits: they are part of the verified Git tree identity.
RUN chmod -R a+rX /opt/geonemo-vessel
USER 65532:65532
RUN python3 -m geonemo_services.tools.vessel_detection.runtime_s1_bundle && \
    python3 -c "from geonemo_services.tools.vessel_detection.runtime_inference import _load_s1_model; _load_s1_model(device='cpu')"
ENTRYPOINT ["python3", "-m", "geonemo_services.tools.vessel_detection.runtime_entrypoint"]
