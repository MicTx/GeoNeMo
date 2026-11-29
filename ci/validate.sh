#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Offline validation only: no service lifecycle, image publication, or live calls.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
# Never read or refresh a developer's real GeoNeMo login during fixture tests.
validation_config=$(mktemp -d /tmp/geonemo-migration-config.XXXXXX)
export XDG_CONFIG_HOME="$validation_config"
trap 'rm -rf "$validation_config"' EXIT HUP INT TERM
case "${1:-}" in
  services)
    # The server and its parts, from the repository root (phase 5).
    export PATH="$root/.venv/bin:$PATH"
    export PYTHONDONTWRITEBYTECODE=1 GEONEMO_TRACING_ENABLED=0 NVIDIA_API_KEY=
    # The collection workflow tests run the maritime pack's skill scripts.
    export GEONEMO_TEST_SKILLS_ROOT="$root/packs/maritime" GEONEMO_TEST_AGENTS_ROOT="$root/reference/orchestration/nemo"
    rm -rf artifacts/migration core/mcp/src/geonemo/mcp/_skills
    mkdir -p artifacts/migration
    ruff check core knowledge tools packs reference/application/monitoring reference/orchestration/agent-service \
      deploy contracts/client/src contracts/tools contracts/client/tests ci conftest.py
    python -m pytest --deselect=packs/sentinel/tests \
      --junitxml=artifacts/migration/python.xml
    sentinel_tmp=$(mktemp -d /dev/shm/geonemo-migration-sentinel.XXXXXX)
    trap 'rm -rf "$sentinel_tmp" "$validation_config"' EXIT HUP INT TERM
    TMPDIR="$sentinel_tmp" python -m pytest packs/sentinel/tests \
      --basetemp="$sentinel_tmp/pytest" --junitxml=artifacts/migration/sentinel.xml
    sh ci/prepare-public-skills.sh
    geonemo-services openapi --output artifacts/migration/openapi.json
    cmp contracts/openapi/v1.json artifacts/migration/openapi.json
    python ci/split_openapi.py --check
    python ci/docs_snapshots.py --check
    export SOURCE_DATE_EPOCH=1791590400
    python -m build --no-isolation --wheel --outdir dist/client contracts/client
    for project in . packs/sentinel packs/maritime packs/clay packs/nemotron \
      reference/application/monitoring reference/orchestration/agent-service; do
      python -m build --no-isolation --wheel --outdir dist/service "$project"
    done
    python -m build --no-isolation --wheel --outdir dist/tools core/mcp
    python ci/check_openapi.py
    ;;
  skills)
    cd skills
    export PATH="$PWD/.venv/bin:$PATH"
    export PYTHONDONTWRITEBYTECODE=1
    mkdir -p artifacts/migration
    python -m pytest tests script_tests --junitxml=artifacts/migration/python.xml
    python tests/skill_contracts.py --skills-dir skills \
      --tool-catalog contracts/geonemo-services-tools.json \
      --output-dir artifacts/migration/contracts \
      --script-smoke tests/run_standalone_script_smokes.py --uv "$(command -v uv)"
    # The parts' skills get the same checks from their own folders; a missing part is skipped.
    cd "$root"
    if [ -d packs/maritime/skills ]; then
      python -m pytest packs/maritime/tests/skills packs/maritime/script_tests \
        --junitxml=skills/artifacts/migration/maritime.xml
      python skills/tests/skill_contracts.py --skills-dir packs/maritime/skills \
        --expected-skill geonemo-sentinel-1-vessel-detection \
        --expected-skill geonemo-sentinel-2-vessel-detection \
        --expected-skill geonemo-ship-knowledge \
        --tool-catalog skills/contracts/geonemo-services-tools.json \
        --output-dir skills/artifacts/migration/maritime-contracts \
        --script-smoke packs/maritime/tests/skills/run_standalone_script_smokes.py \
        --uv "$(command -v uv)"
    fi
    if [ -d reference/orchestration/templates/skills ]; then
      python -m pytest reference/orchestration/templates/tests/skills \
        --junitxml=skills/artifacts/migration/templates.xml
      python skills/tests/skill_contracts.py \
        --skills-dir reference/orchestration/templates/skills \
        --expected-skill geonemo-agent-execution \
        --tool-catalog skills/contracts/geonemo-services-tools.json \
        --output-dir skills/artifacts/migration/templates-contracts
    fi
    ;;
  agents)
    cd reference/orchestration/nemo
    export PATH="$PWD/.venv/bin:$PATH"
    export PYTHONDONTWRITEBYTECODE=1
    export GEONEMO_SKILLS_COMMIT="$(cat skills.commit)"
    export GEONEMO_TEST_SKILLS_SOURCE="$PWD/.build/skills-source"
    export GEONEMO_TEST_BUNDLES_ROOT="$PWD/.build/releases" GEONEMO_REQUIRE_TEST_INPUTS=1
    export GEONEMO_SOURCE_REVISION="$(git -C "$root" rev-parse HEAD)"
    export CI_COMMIT_SHA="$GEONEMO_SOURCE_REVISION"
    rm -rf .build/exports .build/package .build/releases artifacts/migration
    mkdir -p artifacts/migration
    ruff check src tests ci
    ruff format --check src tests ci
    sh ci/materialize_release_trees.sh
    python -m pytest -m 'not native_runtime' --junitxml=artifacts/migration/python.xml
    python -m build --no-isolation --outdir dist .
    ;;
  pipeline)
    cd packs/sentinel/pipelines/ingest
    export CUDA_VISIBLE_DEVICES="" CUGEO_PIPELINE_SESSION_LOG=off
    mkdir -p artifacts
    uv run --locked --extra dev --no-sync ruff check .
    uv run --locked --extra dev --no-sync pytest tests -q -ra --junitxml=artifacts/tests.xml
    uv build --out-dir dist
    uv run --locked --extra dev --no-sync python "$root/ci/check_pipeline_package.py"
    ;;
  docs)
    # The documentation site: a strict Sphinx build (docs/conf.py), from the repository root.
    uv sync --project docs --frozen
    uv run --project docs sphinx-build -W --keep-going -n -b html docs docs/_build/html
    ;;
  client)
    cd contracts/client
    .venv/bin/python -m pytest tests
    ;;
  console)
    cd reference/application/console
    npm run check-generated
    npm run typecheck
    npm test
    ;;
  compose)
    python3 ci/check_parts.py
    disposable=deploy/disposable/disposable.env
    # The toolkit stack alone: every optional part is optional.
    docker compose --env-file "$disposable" -f deploy/compose.yml config --quiet
    docker compose --env-file "$disposable" -f deploy/compose.yml --profile gkb-backup config --quiet
    # Each stack with the overlays of the parts its parts.yaml lists (deploy/compose_files.py).
    # A missing part is skipped; production's parts are required.
    for stack in "disposable" "development deploy/development/lifecycle.yml" \
      "disposable deploy/media.yml" "disposable deploy/gateway-poc.yml deploy/embedding-fixture.yml"
    do
      # shellcheck disable=SC2086
      files=$(python3 deploy/compose_files.py $stack)
      # shellcheck disable=SC2086
      docker compose --env-file "$disposable" $files config --quiet
    done
    files=$(python3 deploy/compose_files.py development deploy/development/compose.yml)
    # shellcheck disable=SC2086
    docker compose --env-file deploy/development/development.env $files config --quiet
    # The development stack with its opt-in retrieval overlay (dev.sh up --retrieval).
    # shellcheck disable=SC2086
    GEONEMO_DEV_RETRIEVAL_CONFIG=/nonexistent/retrieval.json \
      GEONEMO_DEV_RETRIEVAL_DATA=/nonexistent/datasets \
      docker compose --env-file deploy/development/development.env $files \
      -f deploy/development/retrieval.yml --profile retrieval config --quiet
    # The Sentinel pack's opt-in L1B ortho overlay (dev.sh up --l1b-ortho).
    if [ -f packs/sentinel/compose/l1b-ortho.yml ]; then
      # shellcheck disable=SC2086
      GEONEMO_L1B_ORTHO_INDEX=/nonexistent/l1b.json GEONEMO_L1B_ORTHO_DATA=/nonexistent \
        docker compose --env-file deploy/development/development.env $files \
        -f packs/sentinel/compose/l1b-ortho.yml config --quiet
    fi
    if [ -f reference/application/console/compose.yml ]; then
      GEONEMO_CONSOLE_API_URL=http://services-api.invalid:8100 \
        docker compose -f reference/application/console/compose.yml config --quiet
    fi
    # Production fails here if its parts.yaml lists a missing part. Its separate API
    # processes mirror services-api as the live rollout admits them (#94).
    files=$(python3 deploy/compose_files.py --require production \
      deploy/production/compose.yml deploy/media.yml)
    # shellcheck disable=SC2086
    docker compose --env-file "$disposable" $files config --format json \
      | python3 deploy/production/check_api_split.py
    ;;
  *) echo 'usage: ci/validate.sh services|skills|agents|pipeline|client|console|compose|docs' >&2; exit 2 ;;
esac
