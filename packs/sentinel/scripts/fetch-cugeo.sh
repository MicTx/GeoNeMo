#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Fetch the latest cuGeo main into a new detached checkout.
# Usage: fetch-cugeo.sh [DESTINATION]
# CUGEO_REPOSITORY can point to another cuGeo mirror. Git handles authentication.
set -eu
[ "$#" -le 1 ] || { echo "usage: fetch-cugeo.sh [DESTINATION]" >&2; exit 2; }
root=$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)
destination=${1:-$root/packs/sentinel/pipelines/cugeo}
repository=${CUGEO_REPOSITORY:-https://github.com/NVIDIA/cugeo.git}
if [ -e "$destination" ] || [ -L "$destination" ]; then
  echo "fetch-cugeo: $destination exists. Choose a new path for a fresh checkout." >&2
  exit 2
fi
partial=$(mktemp -d "$destination.partial.XXXXXX")
trap 'rm -rf "$partial"' EXIT
git init -q "$partial"
git -C "$partial" fetch -q --depth 1 --no-tags --no-write-fetch-head -- \
  "$repository" refs/heads/main:refs/geonemo/cugeo
git -C "$partial" -c core.hooksPath=/dev/null checkout -q --detach refs/geonemo/cugeo
mv -T -n -- "$partial" "$destination"
[ ! -d "$partial" ] || { echo "fetch-cugeo: $destination was created during fetch" >&2; exit 2; }
printf 'Checked out cuGeo %s at %s\n' "$(git -C "$destination" rev-parse HEAD)" "$destination"
