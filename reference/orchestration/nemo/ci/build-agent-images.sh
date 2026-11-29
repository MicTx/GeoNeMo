#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Complete functional inputs; release commit aliases are recorded separately.
set -eu
. ci/reuse-image.sh
component=${1:?toolchain or runtime}
output=${2:?output env file}
mkdir -p "$(dirname "$output")"
case "$component" in
  toolchain)
    case "$NEMO_PLATFORM_BASE_IMAGE" in *@sha256:*) true ;; *) echo "base image must be digest-pinned" >&2; exit 1 ;; esac
    key=$(python3 ci/image_lifecycle.py fingerprint \
      --input ci/build-agent-images.sh --input platform/Dockerfile --input pyproject.toml --input README.md --input LICENSE --input NOTICE --input src \
      --input .build/vendor/geonemo_services_client-0.3.0-py3-none-any.whl \
      --input "$NEMO_PLATFORM_WHEEL" \
      --argument "base=$NEMO_PLATFORM_BASE_IMAGE" --argument "release=$NEMO_PLATFORM_RELEASE" \
      --argument "platform-revision=$NEMO_PLATFORM_REVISION" \
      --argument "wheel-sha=$NEMO_PLATFORM_WHEEL_SHA256" \
      --argument "platform=$(docker version --format '{{.Server.Os}}/{{.Server.Arch}}')")
    ci_image_build toolchain "$key" -f platform/Dockerfile \
      --build-arg "NEMO_PLATFORM_BASE_IMAGE=$NEMO_PLATFORM_BASE_IMAGE" \
      --build-arg "NEMO_PLATFORM_RELEASE=$NEMO_PLATFORM_RELEASE" \
      --build-arg "NEMO_PLATFORM_REVISION=$NEMO_PLATFORM_REVISION" \
      --build-arg "NEMO_PLATFORM_WHEEL_SHA256=$NEMO_PLATFORM_WHEEL_SHA256" \
      .
    ci_image_digest
    printf 'GEONEMO_TOOLCHAIN_IMAGE=%s\nGEONEMO_TOOLCHAIN_CACHE_REF=%s\n' "$ci_digest" "$ci_reference" > "$output"
    ;;
  runtime)
    key=$(python3 ci/image_lifecycle.py fingerprint \
      --input platform/runtime --input pyproject.toml --input README.md --input LICENSE --input NOTICE --input src \
      --input .build/vendor/geonemo_services_client-0.3.0-py3-none-any.whl \
      --input "$NEMO_PLATFORM_WHEEL" --input nvidia-platform.lock.toml \
      --input ci/verify_platform_wheel.py --input ci/verify_services_wheel.py \
      --input ci/verify_agent_runtime.py \
      --argument "platform=$(docker version --format '{{.Server.Os}}/{{.Server.Arch}}')")
    ci_image_build runtime "$key" -f platform/runtime/Dockerfile .
    ci_image_digest
    printf 'GEONEMO_AGENT_RUNTIME_IMAGE=%s\nGEONEMO_RUNTIME_CACHE_REF=%s\n' "$ci_digest" "$ci_reference" > "$output"
    ;;
  *) exit 2 ;;
esac
