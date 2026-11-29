# syntax=docker/dockerfile:1
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# L1B pipeline worker for the Sentinel-2 L1B similarity sample.
# Built locally by ../build-l1b-image.sh; this image is not published.
# It adds cuGeo's experimental L1B native libraries to the ordinary pipeline
# image built from packs/sentinel/pipelines/images/ingest/Dockerfile.
ARG PIPELINE_IMAGE=geonemo-pipeline:local

FROM ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1 AS uv

FROM nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS build
ARG CUDA_ARCH
ARG CUGEO_BUILD_REVISION
COPY --from=uv /uv /usr/local/bin/uv
RUN test -n "$CUDA_ARCH" && test "$CUDA_ARCH" -eq "$CUDA_ARCH" \
    && apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-dev python3-venv git curl ca-certificates \
      build-essential pkg-config binutils libproj-dev libtiff-dev \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o /tmp/rustup.sh \
    && sh /tmp/rustup.sh -y --profile minimal --default-toolchain 1.85.1 \
    && rm /tmp/rustup.sh
ENV PATH=/root/.cargo/bin:$PATH \
    RUSTUP_TOOLCHAIN=1.85.1 UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy \
    UV_SYSTEM_CERTS=true \
    CUDA_HOME=/usr/local/cuda CUDACXX=/usr/local/cuda/bin/nvcc \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    CARGO_HOME=/opt/build/cargo CARGO_TARGET_DIR=/opt/build/target \
    UV_CACHE_DIR=/opt/build/uv CUPY_CACHE_DIR=/opt/build/cupy \
    CUGEO_GPU_LOCK_DIR=/opt/build/gpu-locks \
    NVJPEG2K_ROOT=/opt/l1b/sdk/nvjpeg2k \
    CUGEO_PROJ_LIBRARY=/opt/l1b/build/proj/libcugeo_proj.so
WORKDIR /opt/l1b

COPY --from=cugeo . cugeo
RUN test -n "$CUGEO_BUILD_REVISION" \
    && test "$(git -C cugeo rev-parse HEAD)" = "$CUGEO_BUILD_REVISION" \
    && test -z "$(git -C cugeo status --porcelain)" \
    && printf '%s\n' "$CUGEO_BUILD_REVISION" > /opt/l1b/cugeo-revision

RUN uv venv --python /usr/bin/python3 /opt/build/tools \
    && sdk=$(python3 -c 'import tomllib; print(tomllib.load(open("cugeo/cugeo-raster/pyproject.toml", "rb"))["project"]["optional-dependencies"]["nvjpeg2k"][0])') \
    && uv pip install --python /opt/build/tools/bin/python "$sdk" build \
    && mkdir -p sdk "$CARGO_HOME" "$CARGO_TARGET_DIR" "$UV_CACHE_DIR" "$CUGEO_GPU_LOCK_DIR" \
    && cp -a /opt/build/tools/lib/python3.12/site-packages/nvidia/nvjpeg2k sdk/nvjpeg2k

# Fetch the selected cuGeo checkout's locked Cargo dependencies.
RUN --mount=type=secret,id=build_ca,target=/etc/ssl/certs/ca-certificates.crt \
    cargo fetch --locked --manifest-path cugeo/cugeo-raster/Cargo.toml \
    && cargo fetch --locked --manifest-path \
      cugeo/cugeo-raster/experiments/native_ortho/physical_native/Cargo.toml

# CUDA cugeo-proj. Build from a copy so the checkout stays unmodified; the L1B
# loader refuses a checkout with changes.
RUN cp -a cugeo/cugeo-proj /opt/build/proj-src \
    && cd /opt/build/proj-src \
    && CUGEO_PROJ_BUILD_CUDA=1 CUGEO_PROJ_CUDA_MAJOR=13 \
       CUGEO_PROJ_CUDA_ARCHS="$CUDA_ARCH" \
       /opt/build/tools/bin/python -m build --wheel --outdir /opt/build/proj-wheel \
    && /opt/build/tools/bin/python -m zipfile -e /opt/build/proj-wheel/*.whl /opt/build/proj-wheel/x \
    && mkdir -p /opt/l1b/build/proj \
    && cp /opt/build/proj-wheel/x/cugeo/proj/libcugeo_proj_cuda13.so "$CUGEO_PROJ_LIBRARY"

# Native ERFA, the warp session library and the physical model. These steps
# compile only; cuGeo's admission wrapper runs without touching a GPU.
WORKDIR /opt/l1b/cugeo
RUN export PYTHONPATH=/opt/l1b/cugeo/cugeo-raster \
      GPU_RUN=/opt/l1b/cugeo/cugeo-geometry/tools/gpu_run \
      NATIVE=cugeo-raster/experiments/native_ortho \
    && python3 "$NATIVE/physical_native/math/build_erfa.py" --output /opt/build/erfa \
    && python3 "$GPU_RUN" --exclusive --timeout 1800 -- \
       python3 "$NATIVE/build_cuda.py" --session-library \
         --output /opt/l1b/build/warp --gpu-run "$GPU_RUN" --arch "$CUDA_ARCH" \
    && python3 "$GPU_RUN" --exclusive --timeout 1800 -- \
       python3 "$NATIVE/build_cuda.py" --physical-library \
         --erfa-prefix /opt/build/erfa \
         --output /opt/l1b/build/physical --gpu-run "$GPU_RUN" --arch "$CUDA_ARCH" \
    && test -z "$(git status --porcelain --untracked-files=no)"

FROM ${PIPELINE_IMAGE}
USER root
ARG CUGEO_BUILD_REVISION
RUN test "$(cat /opt/pipeline/cugeo-revision)" = "$CUGEO_BUILD_REVISION"
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/* \
    && git config --system --add safe.directory /opt/l1b/cugeo
COPY --from=build /opt/l1b /opt/l1b
# Expose the source extension under the same namespace as the installed wheel.
RUN ln -s ../../../extensions/sentinel2/python \
    /opt/l1b/cugeo/cugeo-raster/cugeo/raster/extensions/sentinel2
USER 10001:10001
