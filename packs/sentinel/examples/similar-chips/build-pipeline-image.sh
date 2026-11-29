#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Build the Sentinel-2 pipeline worker image on your own machine.
#
# GeoNeMo does not publish this image. It holds cugeo-pipeline with cuGeo's GPU
# JPEG 2000 decoder, Clay and cuVS
# (packs/sentinel/pipelines/images/ingest/Dockerfile).
#
# Requirements: Docker with BuildKit, read access to the cuGeo repository, and an
# NVIDIA GPU to run the result (not to build it).
#
# Usage:
#   ./build-pipeline-image.sh [--tag NAME] [--cugeo-checkout PATH]
#
# --tag     Name of the image. Default: geonemo-pipeline:local
# --cugeo-checkout  Reuse the checkout already fetched by the L1B builder.
#
# Environment:
#   CUGEO_REPOSITORY          Override the default GitHub cuGeo repository.
#   GEONEMO_PIPELINE_BUILD_CA Optional CA bundle for a TLS inspection proxy.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../.." && pwd)"
tag="geonemo-pipeline:local"
checkout=""

die() { printf 'build-pipeline-image: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --tag) tag="${2:?--tag needs a value}"; shift 2 ;;
    --cugeo-checkout) checkout="${2:?--cugeo-checkout needs a path}"; shift 2 ;;
    -h|--help) sed -n '4,22p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

command -v docker >/dev/null || die "docker is not installed"
docker buildx version >/dev/null 2>&1 || die "docker buildx (BuildKit) is required"

if ! docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia; then
  printf 'build-pipeline-image: warning: no nvidia runtime in Docker; install the NVIDIA Container Toolkit to run the image\n' >&2
fi

if [ -z "$checkout" ]; then
  work=$(mktemp -d)
  trap 'rm -rf "$work"' EXIT
  checkout="$work/cugeo"
  sh "$root/packs/sentinel/scripts/fetch-cugeo.sh" "$checkout"
fi
revision=$(git -C "$checkout" rev-parse HEAD)

secrets=()
if [ -n "${GEONEMO_PIPELINE_BUILD_CA:-}" ]; then
  [ -f "$GEONEMO_PIPELINE_BUILD_CA" ] || die "GEONEMO_PIPELINE_BUILD_CA is not a file"
  secrets+=(--secret "id=build_ca,src=$GEONEMO_PIPELINE_BUILD_CA")
fi

printf '==> Building the pipeline image (%s)\n' "$tag"
DOCKER_BUILDKIT=1 docker build "${secrets[@]}" \
  --build-context "cugeo=$checkout" --build-arg "CUGEO_BUILD_REVISION=$revision" \
  -f "$root/packs/sentinel/pipelines/images/ingest/Dockerfile" -t "$tag" \
  "$root/packs/sentinel/pipelines/ingest"

printf '==> Checking the image\n'
docker run --rm "$tag" --no-log-file --help >/dev/null
# The GPU decoder is compiled in when its library sits beside cugeo.raster.
docker run --rm --entrypoint python "$tag" -c '
from pathlib import Path
import cugeo.proj, cugeo.raster
assert Path(cugeo.raster.__file__).with_name("libnvjpeg2k.so.0").is_file()'

printf 'Built %s (%s)\n' "$tag" "$(docker image inspect --format '{{.Id}}' "$tag")"
