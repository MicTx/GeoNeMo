#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Embed the chips of Sentinel-2 L2A scenes on a GPU.
#
# It runs cugeo-pipeline in the image from build-pipeline-image.sh: cuGeo reads
# the JPEG 2000 bands on the GPU and resamples them, and Clay v1.5 encodes each
# 128-pixel chip. The result is a vector table that serve-table.sh serves.
#
# Usage:
#   ./embed-scenes.sh SCENES OUT_DIR [--bbox W,S,E,N] [--limit N]
#                     [--gpu N] [--image NAME]
#
# SCENES    One unpacked L2A SAFE product, or a folder of them.
# OUT_DIR   Where the table goes: OUT_DIR/vectors/sentinel2. The Clay
#           checkpoint is kept in OUT_DIR/cache between runs.
# --bbox    Embed only the chips whose center is inside this box, in degrees:
#           WEST,SOUTH,EAST,NORTH.
# --limit   Most chips to embed from each scene.
# --gpu     GPU index. Default 0.
# --image   Pipeline image. Default: geonemo-pipeline:local
#
# Give --bbox, --limit or both: the development stack serves fewer than 1024
# chips, and one full scene holds about 7000.
#
# Environment:
#   HF_TOKEN    Optional, for the first download of the Clay checkpoint.
set -euo pipefail

image="geonemo-pipeline:local"
limit=""
bbox=""
gpu=0
args=()

die() { printf 'embed-scenes: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --bbox) bbox="${2:?--bbox needs a value}"; shift 2 ;;
    --limit) limit="${2:?--limit needs a value}"; shift 2 ;;
    --gpu) gpu="${2:?--gpu needs a value}"; shift 2 ;;
    --image) image="${2:?--image needs a value}"; shift 2 ;;
    -h|--help) sed -n '4,27p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) die "unknown argument: $1" ;;
    *) args+=("$1"); shift ;;
  esac
done

[ ${#args[@]} -eq 2 ] || die "give the scenes and the output directory"
[ -n "$bbox$limit" ] || die "give --bbox or --limit; see --help"
case "$limit" in *[!0-9]*) die "--limit must be a number" ;; esac
scenes="$(realpath "${args[0]}")"
[ -d "$scenes" ] || die "$scenes is not a directory"
[ -n "$(find "$scenes" -maxdepth 2 -name MTD_MSIL2A.xml -print -quit)" ] ||
  die "$scenes holds no unpacked L2A SAFE product"
docker image inspect "$image" >/dev/null 2>&1 ||
  die "no image $image; run build-pipeline-image.sh first"

out="$(mkdir -p "${args[1]}" && realpath "${args[1]}")"
[ ! -e "$out/vectors/sentinel2" ] ||
  die "$out/vectors/sentinel2 exists; a pinned table cannot change. Use a new OUT_DIR."
mkdir -p "$out/vectors" "$out/work" "$out/cache"

options=()
[ -z "$bbox" ] || options+=("--bbox=$bbox")
[ -z "$limit" ] || options+=(--limit "$limit")
hf=()
[ -z "${HF_TOKEN:-}" ] || hf=(--env HF_TOKEN)

# Run as the calling user, not the image's own, so the output folders stay
# writable by their owner only. HOME moves to the work folder, which that user owns.
docker run --rm --gpus "device=$gpu" --shm-size=2g "${hf[@]}" \
  --user "$(id -u):$(id -g)" \
  --env HOME=/work --env HF_HOME=/work/.cache/huggingface \
  --mount "type=bind,src=$scenes,dst=/data/$(basename "$scenes"),readonly" \
  --mount "type=bind,src=$out/vectors,dst=/out" \
  --mount "type=bind,src=$out/work,dst=/work" \
  --mount "type=bind,src=$out/cache,dst=/work/.cache" \
  --workdir /work "$image" pipeline "/data/$(basename "$scenes")" \
  --size 128 --run-mode inprocess "${options[@]}" \
  --db-uri /out --table sentinel2

# The pipeline writes the table readable only by its owner; the stack reads it
# as another user.
chmod -R a+rX "$out/vectors/sentinel2"

printf '\nTable: %s/vectors/sentinel2\n' "$out"
