# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# One dependency image per locked release, reused by every role image.
FROM ghcr.io/astral-sh/uv:0.9.14@sha256:fef8e5fb8809f4b57069e919ffcd1529c92b432a2c8d8ad1768087b0b018d840 AS uv
FROM python:3.13.7-slim-bookworm@sha256:adafcc17694d715c905b4c7bebd96907a1fd5cf183395f0ebc4d3428bd22d92d
COPY --from=uv /uv /usr/local/bin/uv
# Rasterio's manylinux GDAL wheel dynamically loads Expat from the host image.
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1 \
    VIRTUAL_ENV=/workspace/.venv PATH="/workspace/.venv/bin:$PATH" \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
WORKDIR /workspace
COPY platform/runtime/pyproject.toml platform/runtime/uv.lock /tmp/runtime/lock/
RUN uv export --frozen --no-header --no-annotate --no-emit-project --project /tmp/runtime/lock \
      -o /tmp/runtime/requirements.txt \
    && uv venv --python /usr/local/bin/python3.13 /workspace/.venv \
    && uv pip install --require-hashes --only-binary=:all: -r /tmp/runtime/requirements.txt
# Keep upstream code and wheel identity intact. Its default metadata describes
# the full Platform CLI/SDK; the runtime closure is explicitly locked above.
COPY .build/platform-wheel/nemo_platform-0.5.0-py3-none-any.whl /tmp/runtime/
COPY .build/vendor/geonemo_services_client-0.3.0-py3-none-any.whl /tmp/runtime/
COPY nvidia-platform.lock.toml ci/verify_platform_wheel.py ci/verify_services_wheel.py /tmp/runtime/
RUN python /tmp/runtime/verify_platform_wheel.py --lock /tmp/runtime/nvidia-platform.lock.toml \
      --wheel /tmp/runtime/nemo_platform-0.5.0-py3-none-any.whl \
    && python /tmp/runtime/verify_services_wheel.py --repository-root /tmp/runtime \
      --wheel /tmp/runtime/geonemo_services_client-0.3.0-py3-none-any.whl \
    && uv pip install --no-deps /tmp/runtime/*.whl
COPY pyproject.toml README.md LICENSE NOTICE /tmp/project/
COPY src /tmp/project/src
COPY ci/verify_agent_runtime.py /tmp/runtime/
RUN --network=none uv pip install --no-deps --no-build-isolation /tmp/project \
    && python /tmp/runtime/verify_agent_runtime.py --lock /tmp/runtime/requirements.txt \
    && rm -rf /tmp/project /tmp/runtime \
    && groupadd -g 1000 agent && useradd -u 1000 -g agent -m agent \
    && chown agent:agent /workspace
LABEL com.geonemo.agent.runtime-profile="deepagents-relay-v1" \
      com.nvidia.nemo.platform.release="0.5.0" \
      com.nvidia.nemo.platform.wheel.sha256="04aa4e81c016b66fae4e31842d0510346e987691e29ba4344b219099aa666b68"
USER 1000:1000
