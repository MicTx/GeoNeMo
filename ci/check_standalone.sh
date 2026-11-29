#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Design section 2.7: deleting packs/ and reference/ leaves a toolkit that builds, runs and
# passes its tests. Check that in a throwaway copy of the checkout without them: the import
# check, an environment of the server without the parts, the pipeline rendered without them
# and the toolkit's lint, the server's and support folders' test suites, the root
# tests, the server's OpenAPI command, the toolkit's contract file and the toolkit's wheels.
# Runs no stack (decision L13). Usage: ci/check_standalone.sh [DIR], default a temporary dir.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
copy=${1:-$(mktemp -d "${TMPDIR:-/tmp}/geonemo-standalone.XXXXXX")}
rm -rf "$copy"
mkdir -p "$copy"
trap 'rm -rf "$copy"' EXIT HUP INT TERM
# The checkout without the optional parts, its environments, caches and outputs.
tar -C "$root" --exclude=./packs --exclude=./reference --exclude=./.git --exclude=.venv \
  --exclude=./.cache --exclude=./artifacts --exclude=./dist --exclude=node_modules \
  --exclude=__pycache__ --exclude='*.egg-info' --exclude=.pytest_cache -cf - . \
  | tar -C "$copy" -xf -
cd "$copy"

python3 ci/import_rules.py
# The lock names the parts as workspace members, so the environment is resolved without them.
export UV_PROJECT_ENVIRONMENT="$copy/.venv" UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
uv sync --all-packages --extra dev
export PATH="$copy/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 GEONEMO_TRACING_ENABLED=0
# The pipeline rendered without the parts: no job needs one or runs one without testing
# that it is here (decision P172).
python ci/render_pipelines.py
python ci/check_pipeline_parts.py
# The toolkit's lint, as server:python_lint runs it without the parts.
ruff check core knowledge tools deploy contracts/client/src contracts/tools contracts/client/tests ci conftest.py
# Every test folder of the root pytest configuration that is still here.
python -m pytest -p no:cacheprovider
python -m unittest discover -s tests
mkdir -p artifacts/standalone
# The server starts and serves its document; the tests check it against v1.json. The split
# cuts and checks the toolkit's contract file and skips the missing parts'; the docs
# snapshots of the CLI and settings are checked the same way.
geonemo-services openapi --output artifacts/standalone/openapi.json
python ci/split_openapi.py --check
python ci/docs_snapshots.py --check
for project in . contracts/client core/mcp; do
  python -m build --no-isolation --wheel --outdir artifacts/standalone/dist "$project"
done
echo "toolkit standalone: import check, pipeline, lint, tests, OpenAPI and wheels pass without packs/ and reference/"
