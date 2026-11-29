#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Prepare the skills bundled by the local server image and MCP bridge.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
target=core/mcp/src/geonemo/mcp/_skills
if [ -e "$target" ] || [ -L "$target" ]; then
  printf '%s\n' "Skills already exist at $target. Move the directory aside to regenerate it." >&2
  exit 1
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/geonemo-skills.XXXXXX")
trap 'rm -rf "$work"' EXIT
sh skills/catalog/assemble.sh "$work/catalog"
find "$work/catalog/skills" -type d -name evals -prune -exec rm -rf {} +
mv -T -n -- "$work/catalog/skills" "$target"
test ! -d "$work/catalog/skills"
printf '%s\n' "Installed the local skills catalog at $target."
