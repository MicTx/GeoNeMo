#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Isolated host-local acceptance environment; never reuses the existing dev stack.
set -euo pipefail
root_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export GEONEMO_GKB_DATABASE_URL= GEONEMO_CATALOG_DATABASE_URL= GEONEMO_AGENTS_DATABASE_URL=
export GEONEMO_TELEMETRY_DATABASE_URL= GEONEMO_TOOLS_DATABASE_URL=
export GEONEMO_PHOENIX_ENDPOINT=http://phoenix:6006
export GEONEMO_OTLP_ENDPOINT=http://phoenix:4317
export GEONEMO_GKB_STORAGE_SOURCE=gkb_data
export GEONEMO_SERVICES_API_ENDPOINT=http://services-api:8000
export GEONEMO_MCP_ENDPOINT=http://services-mcp:8200
export COMPOSE_PROJECT_NAME=geonemo-87-canary
export GEONEMO_AGENT_RUNTIME_NETWORK=geonemo-87-canary-agent-runtime
export GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE=geonemo-87-canary-agents
export GEONEMO_NEMO_JOBS_VOLUME=geonemo-87-canary-nemo-jobs
export GEONEMO_GKB_WRITER_SET_ID=geonemo-87-canary
export GEONEMO_DOCKER_GID=${GEONEMO_DOCKER_GID:-$(stat -c '%g' /var/run/docker.sock)}
# The canary overlay names the reference orchestration's, the reference application's and
# the maritime pack's services, so it runs only with all three parts.
for part in reference/orchestration reference/application packs/maritime; do
  if [[ ! -d $root_dir/$part ]]; then
    echo "The collection canary needs $part, which is missing." >&2
    exit 2
  fi
done
# The toolkit stack and the development parts' overlays, then the canary overlay.
compose_files_text=$(python3 "$root_dir/deploy/compose_files.py" --absolute development \
  reference/orchestration/compose/collection-canary.yml)
mapfile -t compose_files <<<"$compose_files_text"
compose() {
  local binding_files=()
  if [[ -n ${GEONEMO_CANARY_MODEL_BINDINGS_FILE:-} ]]; then
    binding_files+=(--env-file "$GEONEMO_CANARY_MODEL_BINDINGS_FILE")
  fi
  docker compose "${binding_files[@]}" --env-file "${GEONEMO_CANARY_ENV_FILE:-$root_dir/deploy/development/development.env}" \
    --project-name geonemo-87-canary "${compose_files[@]}" "$@"
}
verify_isolation() {
  compose config --format json | python3 "$root_dir/deploy/development/verify-collection-workflow-development.py"
}
case ${1:-render} in
  render) verify_isolation ;;
  bootstrap|up)
    : "${GEONEMO_SERVICES_IMAGE:?set the reviewed Services development image}"
    : "${GEONEMO_CONSOLE_IMAGE:?set the reviewed Console development image}"
    : "${GEONEMO_VESSEL_S2_WORKER_IMAGE:?set the digest-pinned reviewed real S2 worker}"
    : "${GEONEMO_AGENT_REGISTRY_AUTH_FILE:?set a private registry auth file}"
    verify_isolation
    compose up -d --wait --wait-timeout 180 postgres phoenix
    if [[ ${1:-} == bootstrap ]]; then
      # Host-local migrations require stopped controllers and no interrupted work.
      compose stop agent-controller vessel-controller
      compose run --rm --no-deps database-admin geonemo-services database migrate
    fi
    # Platform mounts the job volume first, so initialize ownership explicitly.
    compose run --rm --no-deps --user 0:0 vessel-controller \
      install -d -o 10001 -g 10001 -m 0750 /var/lib/geonemo-vessel-jobs
    compose up -d --wait --wait-timeout 180 services-api services-mcp gkb-worker \
      gkb-maintenance health-monitor telemetry-retention nemo-platform \
      vessel-controller agent-controller console
    ;;
  refresh-api)
    verify_isolation
    compose up -d --no-deps --wait --wait-timeout 180 services-api
    ;;
  status) compose ps ;;
  down) compose down --remove-orphans ;;
  *) echo "Usage: $0 [render|bootstrap|up|refresh-api|status|down]" >&2; exit 2 ;;
esac
