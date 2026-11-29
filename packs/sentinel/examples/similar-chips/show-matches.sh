#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Draw the query chip and its matches as one picture.
#
# The tour (docs/examples/similar_chips_tour.py) writes matches.json beside the
# scope file. This script cuts those chips from the scenes, in true color, and
# writes matches.png beside it. cuGeo decodes the bands on the GPU.
#
# Usage:
#   ./show-matches.sh MATCHES.json SCENES [--gpu N] [--image NAME]
#
# MATCHES.json  The file the tour wrote.
# SCENES        The folder of SAFE products that was embedded.
# --gpu         GPU index. Default 0.
# --image       Pipeline image. Default: geonemo-pipeline:local
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
image="geonemo-pipeline:local"
gpu=0
args=()

die() { printf 'show-matches: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) gpu="${2:?--gpu needs a value}"; shift 2 ;;
    --image) image="${2:?--image needs a value}"; shift 2 ;;
    -h|--help) sed -n '4,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) die "unknown argument: $1" ;;
    *) args+=("$1"); shift ;;
  esac
done

[ ${#args[@]} -eq 2 ] || die "give matches.json and the scenes folder"
matches="$(realpath "${args[0]}")"
scenes="$(realpath "${args[1]}")"
[ -f "$matches" ] || die "$matches is not a file; run the tour first"
[ -d "$scenes" ] || die "$scenes is not a directory"
out="$(dirname "$matches")"

# Run as the calling user, so the image can read the caller's files whatever their
# mode. It writes the picture to the container's scratch space; HOME moves there too.
docker run --rm --gpus "device=$gpu" \
  --user "$(id -u):$(id -g)" --env HOME=/tmp \
  --mount "type=bind,src=$here/render_matches.py,dst=/sample/render_matches.py,readonly" \
  --mount "type=bind,src=$matches,dst=/sample/matches.json,readonly" \
  --mount "type=bind,src=$scenes,dst=/data/scenes,readonly" \
  --entrypoint sh "$image" -c \
  'python /sample/render_matches.py /sample/matches.json /data/scenes /tmp/matches.png >&2 &&
   cat /tmp/matches.png' > "$out/matches.png.part"
mv "$out/matches.png.part" "$out/matches.png"

printf 'Picture: %s/matches.png\n' "$out"
