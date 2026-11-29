# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

ARG NEMO_PLATFORM_BASE_IMAGE=nvcr.io/nvidia/nemo-platform/nmp-api:0.5.0@sha256:691d1b27eb5d31284c38c7bc9b736dd92cceb38ec53287265fefa98f7ea88864
FROM ${NEMO_PLATFORM_BASE_IMAGE}

# The official Platform image starts its service runner through ENTRYPOINT.
# Compose supplies the complete invocation so clear it in this derived image.
ENTRYPOINT []

ARG NEMO_PLATFORM_RELEASE=0.5.0
ARG NEMO_PLATFORM_REVISION=a8b4f52ec31a993c8f4bdc0f0ce2f562a798da72
ARG NEMO_PLATFORM_WHEEL_SHA256=04aa4e81c016b66fae4e31842d0510346e987691e29ba4344b219099aa666b68

USER 0:0
WORKDIR /tmp/geonemo-agents

COPY pyproject.toml ./
COPY .build/vendor/geonemo_services_client-0.3.0-py3-none-any.whl /tmp/vendor/
COPY .build/platform-wheel/nemo_platform-0.5.0-py3-none-any.whl /tmp/platform/

RUN python -c "import hashlib, pathlib; p=pathlib.Path('/tmp/platform/nemo_platform-0.5.0-py3-none-any.whl'); actual=hashlib.sha256(p.read_bytes()).hexdigest(); expected='${NEMO_PLATFORM_WHEEL_SHA256}'; assert actual == expected, f'Platform wheel digest mismatch: {actual}'" \
    && python -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/platform/nemo_platform-0.5.0-py3-none-any.whl \
    && python -m pip install --no-cache-dir \
      /tmp/vendor/geonemo_services_client-0.3.0-py3-none-any.whl \
    && python -c "import pathlib,tomllib; p=tomllib.loads(pathlib.Path('pyproject.toml').read_text()); pathlib.Path('/tmp/bridge-requirements.txt').write_text('\\n'.join(p['project']['dependencies']))" \
    && python -m pip install --no-cache-dir -r /tmp/bridge-requirements.txt \
    && python -c "import importlib.metadata as m; assert m.version('nemo-platform') == '${NEMO_PLATFORM_RELEASE}'" \
    && rm -rf /tmp/platform /tmp/vendor /tmp/bridge-requirements.txt \
    && python -c "import os; [os.makedirs(path, exist_ok=True) for path in ('/var/lib/nemo', '/var/lib/nemo/home')]; [os.chown(path, 1000, 1000) for path in ('/var/lib/nemo/home', '/var/lib/nemo')]"

COPY README.md LICENSE NOTICE ./
COPY src ./src
RUN python -m pip install --no-cache-dir --no-deps /tmp/geonemo-agents \
    && rm -rf /tmp/geonemo-agents

LABEL com.nvidia.nemo.platform.release=${NEMO_PLATFORM_RELEASE} \
      com.nvidia.nemo.platform.revision=${NEMO_PLATFORM_REVISION} \
      com.nvidia.nemo.platform.wheel.sha256=${NEMO_PLATFORM_WHEEL_SHA256}
WORKDIR /workspace
USER 1000:1000
