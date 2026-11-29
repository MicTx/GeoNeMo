#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Serve a cugeo-pipeline vector table on the development stack, ready to search.
#
# It pins the table as a retrieval dataset, starts the development stack with
# retrieval, loads and indexes the dataset, waits until it is searchable, and
# writes the MCP scope file an agent needs to search it.
#
# Usage:
#   ./serve-table.sh TABLE_DIR [--dataset-id ID] [--no-build]
#
# TABLE_DIR      The table the pipeline wrote: <db-uri>/<table>, holding
#                manifest.json and parts/. Fewer than 1024 chips.
# --dataset-id   Dataset and corpus name. Default: s2-sample
# --no-build     Start the stack from images that are already built.
#
# Files written beside the table, in its parent directory:
#   retrieval.json       the retrieval configuration (do not edit)
#   geonemo-scope.json   the scope file for the MCP stdio bridge
#
# Requirements: the workspace .venv and the release inputs of the local stack.
# "Set up the repository" in docs/get-started/similar-chips.md has the commands.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../.." && pwd)"
dev="$root/deploy/development/dev.sh"
python="$root/.venv/bin/python"
dataset="s2-sample"
build=(--build)
table=""

die() { printf 'serve-table: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --dataset-id) dataset="${2:?--dataset-id needs a value}"; shift 2 ;;
    --no-build) build=(); shift ;;
    -h|--help) sed -n '4,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) die "unknown argument: $1" ;;
    *) [ -z "$table" ] || die "give one table directory"; table="$1"; shift ;;
  esac
done

[ -n "$table" ] || die "give the table directory, <db-uri>/<table>"
[ -f "$table/manifest.json" ] || die "$table has no manifest.json"
setup="see 'Set up the repository' in docs/get-started/similar-chips.md"
[ -x "$python" ] || die "no workspace .venv; $setup"
[ -d "$root/core/mcp/src/geonemo/mcp/_skills" ] \
  || die "the release inputs are not prepared; $setup"
table="$(realpath "$table")"
data="$(dirname "$table")"
config="$data/retrieval.json"
scope="$data/geonemo-scope.json"

# The API and the retrieval worker read the table as UID 10001.
if [ -n "$(find "$table" ! -perm -o=r -print -quit)" ]; then
  die "$table is not world-readable; see the embed step for the chmod command"
fi

# These commands log to stderr even when they succeed; show it only on failure.
retrieval() {
  local errors
  errors="$(mktemp)"
  if ! "$dev" retrieval "$@" 2>"$errors"; then
    cat "$errors" >&2
    rm -f "$errors"
    die "dev.sh retrieval $1 failed"
  fi
  rm -f "$errors"
}
status() { "$dev" retrieval dataset-status "$dataset" 2>/dev/null | tail -n 1; }
state() {
  "$python" -c 'import json,sys
try: print(json.loads(sys.stdin.read() or "{}").get("state", ""))
except ValueError: print("")'
}

printf '==> 1/4 Pinning %s as dataset %s\n' "$table" "$dataset"
# A dataset that is already pinned keeps its producer revision: a new one would
# change the space, and the stack refuses a changed dataset.
revision="$("$python" - "$table/manifest.json" "$config" <<'PY'
import hashlib, json, sys
digest = hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()
try:
    space = json.load(open(sys.argv[2]))["external_spaces"][0]
except (OSError, ValueError, LookupError):
    space = {}
print(space.get("preparation_revision", "") if space.get("dataset_revision") == digest else "")
PY
)"
[ -n "$revision" ] || revision="$(git -C "$root" rev-parse HEAD)"
ids="$("$python" "$here/../l1b-similarity/retrieval_config.py" "$table" \
  --dataset-id "$dataset" --producer-revision "$revision" 2>&1 >"$config.tmp")" ||
  { rm -f "$config.tmp"; die "$ids"; }
mv "$config.tmp" "$config"
space="$(printf '%s\n' "$ids" | awk '$1 == "space_id" {print $2}')"
[ -n "$space" ] || die "could not derive the space ID: $ids"
grep -q '"index_type": "FLAT"' "$config" ||
  die "the table has 1024 chips or more; the development stack serves fewer"

printf '==> 2/4 Starting the development stack with retrieval\n'
"$dev" up "${build[@]}" --retrieval "$config" --retrieval-data "$data"

printf '==> 3/4 Loading and indexing the dataset\n'
if [ "$(status | state)" != ready ]; then
  retrieval dataset-provision "$dataset" "$dataset" "$space"
  # A rerun after a failed build finds the dataset past the import; the import
  # command accepts only the importing state, and the build command resumes.
  case "$(status | state)" in
    importing) retrieval dataset-import "$dataset" ;;
    building|compacting) ;;
    *) die "dataset $dataset is in an unexpected state: $(status)" ;;
  esac
  retrieval dataset-build "$dataset"
  for _ in $(seq 60); do
    [ "$(status | state)" = ready ] && break
    sleep 5
  done
fi
[ "$(status | state)" = ready ] || die "dataset $dataset is not ready: $(status)"

printf '==> 4/4 Writing the MCP scope file\n'
cat >"$scope" <<JSON
{
  "services_endpoint": "http://127.0.0.1:${GEONEMO_SERVICES_PORT:-8101}",
  "project_id": "default",
  "allowed_collections": ["*"],
  "allowed_datasets": ["$dataset"],
  "allowed_tools": [
    "catalog_list_collections",
    "catalog_search",
    "catalog_get_record",
    "retrieval_contracts",
    "retrieval_list_corpora",
    "retrieval_corpus",
    "retrieval_list_artifacts",
    "retrieval_search",
    "gkb_get_artifact",
    "gkb_publish"
  ],
  "allowed_gkb_projects": [],
  "capabilities": ["gkb.write"]
}
JSON

printf '\nDataset %s is searchable.\n' "$dataset"
printf 'Console:    http://127.0.0.1:3101 (Embeddings)\n'
printf 'Scope file: %s\n' "$scope"
