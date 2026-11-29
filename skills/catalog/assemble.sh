#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Assemble the skills catalog: the toolkit's skills plus the skills of each part in the
# deployment's parts list (design L19, decision P137), as <output>/skills/<skill>/. The
# list is GEONEMO_SKILLS_PARTS_LIST, by default deploy/production/parts.yaml; a part's
# skills folder is its "skills:" key. A part whose folder is missing is skipped, and a
# skill name may appear only once. The output is the build context for catalog/Dockerfile.
# usage: sh catalog/assemble.sh <output-dir> [part ...]   (default: every listed part)
set -eu
[ "$#" -ge 1 ] || { echo "usage: $0 <output-dir> [part ...]" >&2; exit 2; }
output=$1
shift
component=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
repository=$(dirname -- "$component")
parts_list=${GEONEMO_SKILLS_PARTS_LIST:-$repository/deploy/production/parts.yaml}
[ -f "$parts_list" ] || { echo "no parts list: $parts_list" >&2; exit 1; }
# "<part> <skills folder>" for each listed part with skills, from either entry form the
# plain parts-list format allows: one key per line, or one line - {name: ..., skills: ...}
# (ci/check_parts.py checks that deploy/parts_list.py reads the lists as PyYAML does; this
# job's image has no Python).
# Keys may come in any order within an entry, and only the parts: section has entries.
listed=$(awk '
  function field(key,    value) {
    if (!match($0, "[{ ,]" key ": *[^,} ]+")) return ""
    value = substr($0, RSTART + 1, RLENGTH - 1)
    sub("^" key ": *", "", value)
    return value
  }
  function flush() { if (skills != "") print name, skills; name = ""; skills = "" }
  { sub(/ #.*/, "") }
  /^[^ #]/ { flush(); section = $0; sub(/:.*/, "", section); next }
  section != "parts" { next }
  /^  - \{/ { flush(); name = field("name"); skills = field("skills"); flush(); next }
  /^  - / { flush(); sub(/^  - /, "    ") }
  /^    name: / { name = $2 }
  /^    skills: / { skills = $2 }
  END { flush() }
' "$parts_list")
rm -rf "$output"
mkdir -p "$output/skills"
cp "$component/catalog/Dockerfile.dockerignore" "$output/.dockerignore"

copy_skills() {
  for skill in "$1"/*/; do
    [ -f "$skill/SKILL.md" ] || continue
    name=$(basename "$skill")
    if [ -e "$output/skills/$name" ]; then
      echo "skill $name is in more than one skills folder" >&2
      exit 1
    fi
    cp -R "$skill" "$output/skills/$name"
  done
}

for wanted in "$@"; do
  printf '%s\n' "$listed" | grep -q "^$wanted " \
    || { echo "unknown part: $wanted" >&2; exit 1; }
done
copy_skills "$component/skills"
while read -r part path; do
  case "$part" in '' | '#'*) continue ;; esac
  if [ "$#" -gt 0 ]; then
    selected=false
    for wanted in "$@"; do [ "$wanted" = "$part" ] && selected=true; done
    [ "$selected" = true ] || continue
  fi
  [ -d "$repository/$path" ] || continue
  copy_skills "$repository/$path"
done <<EOF
$listed
EOF
