# syntax=docker/dockerfile:1@sha256:4edf897a3ffa55b89f906fc8cc78afdb3f1834cc9c7083565e611a8a7d5fe99e
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build context: packs/sentinel/pipelines/ingest, with the named context "cugeo": the cuGeo
# checkout packs/sentinel/scripts/fetch-cugeo.sh makes from cuGeo main.
FROM ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1 AS uv
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS build
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-dev python3-venv git curl ca-certificates \
      build-essential pkg-config libproj-dev libtiff-dev \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o /tmp/rustup.sh \
    && sh /tmp/rustup.sh -y --profile minimal --default-toolchain 1.85.1 \
    && rm /tmp/rustup.sh
ENV PATH=/root/.cargo/bin:$PATH \
    RUSTUP_TOOLCHAIN=1.85.1 UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy \
    UV_SYSTEM_CERTS=true UV_LINK_MODE=copy \
    CUDA_HOME=/usr/local/cuda CUDACXX=/usr/local/cuda/bin/nvcc \
    LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs
WORKDIR /opt/pipeline
COPY . .
COPY --from=cugeo . /opt/cugeo
ARG CUGEO_BUILD_REVISION
RUN test -n "$CUGEO_BUILD_REVISION" \
    && test "$(git -C /opt/cugeo rev-parse HEAD)" = "$CUGEO_BUILD_REVISION" \
    && test -z "$(git -C /opt/cugeo status --porcelain)"
# Build the CUDA projection wheel and install the codec SDK before compiling
# cugeo-raster. Its build uses the same projection wheel as the runtime.
RUN uv venv --python /usr/bin/python3 .venv \
    && sdk=$(python3 -c 'import tomllib; print(tomllib.load(open("/opt/cugeo/cugeo-raster/pyproject.toml", "rb"))["project"]["optional-dependencies"]["nvjpeg2k"][0])') \
    && uv pip install --python .venv/bin/python "$sdk" 'setuptools>=77' wheel cupy-cuda13x \
    && CUGEO_PROJ_BUILD_CUDA=1 CUGEO_PROJ_CUDA_MAJOR=13 \
       uv pip install --python .venv/bin/python /opt/cugeo/cugeo-proj
# The driver stub lets the dynamic linker load cugeo-proj during compilation
# without a GPU. Only the build stage can see this stub.
RUN mkdir /opt/build-driver \
    && ln -s /usr/local/cuda/lib64/stubs/libcuda.so /opt/build-driver/libcuda.so.1
RUN --mount=type=secret,id=build_ca,target=/etc/ssl/certs/ca-certificates.crt \
    --mount=type=cache,id=geonemo-sentinel-uv,target=/root/.cache/uv \
    export NVJPEG2K_ROOT=/opt/pipeline/.venv/lib/python3.12/site-packages/nvidia/nvjpeg2k \
      CUGEO_RASTER_BUILD_NVJPEG2K=1 CUGEO_PROJ_BUILD_CUDA=1 CUGEO_PROJ_CUDA_MAJOR=13 \
      LD_LIBRARY_PATH="/opt/build-driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; \
    uv lock --upgrade-package cugeo-proj --upgrade-package cugeo-raster \
    && uv sync --locked --no-dev --no-editable --extra raster-gpu --extra cuvs --extra clay \
      --no-build-isolation-package cugeo-raster --reinstall-package cugeo-raster

FROM nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:6a0e31b59e70890446f2c17356d6efc0d54260090a8c63d6ca7c2ad049db95d2
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 libproj25 proj-data libtiff6 libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/* \
    && groupadd --gid 10001 pipeline \
    && useradd --uid 10001 --gid 10001 --create-home pipeline \
    && mkdir /work && chown pipeline:pipeline /work
ARG CUGEO_BUILD_REVISION
LABEL io.geonemo.cugeo.revision=$CUGEO_BUILD_REVISION
COPY --from=build /opt/pipeline/uv.lock /opt/pipeline/uv.lock
COPY --from=build /opt/pipeline/.venv /opt/pipeline/.venv
RUN printf '%s\n' "$CUGEO_BUILD_REVISION" > /opt/pipeline/cugeo-revision
ENV PATH=/opt/pipeline/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HOME=/home/pipeline HF_HOME=/home/pipeline/.cache/huggingface
USER 10001:10001
WORKDIR /work
ENTRYPOINT ["cugeo-pipeline"]
CMD ["--help"]
