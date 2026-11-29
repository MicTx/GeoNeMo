#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Build the L1B pipeline worker image for this sample on your own machine.
#
# GeoNeMo does not publish this image. The script builds two local images:
#   1. the ordinary pipeline image (../similar-chips/build-pipeline-image.sh)
#   2. that image plus cuGeo's L1B native libraries (l1b-image/Dockerfile)
#
# Requirements: Docker with BuildKit, read access to the cuGeo repository, and an
# NVIDIA GPU to run the resulting image.
#
# Usage:
#   ./build-l1b-image.sh [--arch 90] [--tag NAME]
#
# --arch    GPU compute capability without the dot, for example 89 or 90.
#           Defaults to GPU 0 as reported by nvidia-smi.
# --tag     Name of the L1B image. Default: geonemo-l1b-pipeline:local
#
# Environment:
#   CUGEO_REPOSITORY          Override the cuGeo repository URL or local mirror.
#                             Both images use one snapshot of its latest main.
#   GEONEMO_PIPELINE_BUILD_CA Optional CA bundle for a TLS inspection proxy.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../.." && pwd)"
tag="geonemo-l1b-pipeline:local"
arch=""

die() { printf 'build-l1b-image: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --arch) arch="${2:?--arch needs a value}"; shift 2 ;;
    --tag) tag="${2:?--tag needs a value}"; shift 2 ;;
    -h|--help) sed -n '4,22p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

command -v docker >/dev/null || die "docker is not installed"
docker buildx version >/dev/null 2>&1 || die "docker buildx (BuildKit) is required"

if [ -z "$arch" ]; then
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found; pass --arch"
  arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i 0 | tr -d '. \r')"
fi
case "$arch" in
  ''|*[!0-9]*) die "--arch must be digits, for example 90 (got '$arch')" ;;
esac

if ! docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia; then
  printf 'build-l1b-image: warning: no nvidia runtime in Docker; install the NVIDIA Container Toolkit to run the image\n' >&2
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
sh "$root/packs/sentinel/scripts/fetch-cugeo.sh" "$work/cugeo"
revision=$(git -C "$work/cugeo" rev-parse HEAD)
pipeline_tag="geonemo-pipeline:$(basename "$work")"
printf 'Building both images from cuGeo %s\n' "$revision"

secrets=()
if [ -n "${GEONEMO_PIPELINE_BUILD_CA:-}" ]; then
  [ -f "$GEONEMO_PIPELINE_BUILD_CA" ] || die "GEONEMO_PIPELINE_BUILD_CA is not a file"
  secrets+=(--secret "id=build_ca,src=$GEONEMO_PIPELINE_BUILD_CA")
fi

printf '==> 1/3 Building the pipeline image (%s)\n' "$pipeline_tag"
"$here/../similar-chips/build-pipeline-image.sh" --tag "$pipeline_tag" --cugeo-checkout "$work/cugeo"

printf '==> 2/3 Building the L1B image for sm_%s (%s)\n' "$arch" "$tag"
DOCKER_BUILDKIT=1 docker build "${secrets[@]}" --build-context "cugeo=$work/cugeo" \
  --build-arg "CUGEO_BUILD_REVISION=$revision" \
  --build-arg "PIPELINE_IMAGE=$pipeline_tag" --build-arg "CUDA_ARCH=$arch" \
  -f "$here/l1b-image/Dockerfile" -t "$tag" "$here/l1b-image"

printf '==> 3/3 Checking the image\n'
docker run --rm "$tag" --help >/dev/null
docker run --rm --entrypoint sh "$tag" -ec '
  for f in build/warp/libcugeo_raster.so build/warp/libnative_ortho_inverse.so \
           build/warp/libnative_ortho_helpers.so build/physical/libcugeo_local_physical.so \
           build/physical/libcugeo_physical_terrain.so build/proj/libcugeo_proj.so \
           sdk/nvjpeg2k/lib/libnvjpeg2k.so.0; do
    test -f "/opt/l1b/$f" || { echo "missing /opt/l1b/$f" >&2; exit 1; }
  done
  git -C /opt/l1b/cugeo diff --quiet HEAD -- cugeo-raster cugeo-proj'

printf 'Built %s (%s)\n' "$tag" "$(docker image inspect --format '{{.Id}}' "$tag")"
