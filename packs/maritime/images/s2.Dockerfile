# syntax=docker/dockerfile:1
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# uv exports the locked GPU packages (s2-worker/uv.lock) as hashed requirements for pip.
FROM ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1 AS uv
FROM ghcr.io/allenai/sentinel2-vessel-detection@sha256:0ce4cbee15337138ead556f41aa099eb0512ae4b1bc4b3d4d6773ba90aa3672c
USER root
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/geonemo-vessel/src:/opt/geonemo-vessel/client-src \
    GEONEMO_VESSEL_COMPILED_PROFILE=s2-allenai-nine-band-v1
COPY packs/maritime/images/requirements.txt /opt/geonemo-vessel/requirements.txt
RUN python3 -m pip install --no-cache-dir -r /opt/geonemo-vessel/requirements.txt
COPY packs/maritime/images/s2-worker/pyproject.toml packs/maritime/images/s2-worker/uv.lock /opt/geonemo-vessel/s2-worker/
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    uv export --frozen --no-header --no-annotate --no-emit-project --project /opt/geonemo-vessel/s2-worker \
      -o /opt/geonemo-vessel/s2-gpu.txt && \
    python3 -m pip install --no-cache-dir --require-hashes --no-deps --only-binary=:all: \
    -r /opt/geonemo-vessel/s2-gpu.txt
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
RUN test "$(stat -c %s /project_data/projects/sentinel2_vessels/data_20250213_02_all_bands/best.ckpt)" = "1150160105" && \
    test "$(sha256sum /project_data/projects/sentinel2_vessels/data_20250213_02_all_bands/best.ckpt | cut -d' ' -f1)" = \
    "2547ad10516cecc2471bfcdfdb0ff195b2a95a7c94385a46a3827025a0621f72"
USER 65532:65532
ENTRYPOINT ["python3", "-m", "geonemo_services.tools.vessel_detection.runtime_entrypoint"]
