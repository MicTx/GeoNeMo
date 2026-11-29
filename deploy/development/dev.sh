#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# The repository root.
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
ENV_FILE="$ROOT_DIR/deploy/development/development.env"
# The toolkit stack and the development overlay, each joined by the overlays of the parts
# deploy/development/parts.yaml lists; a missing part is skipped with a note.
COMPOSE_FILES_TEXT=$(python3 "$ROOT_DIR/deploy/compose_files.py" --absolute development \
  deploy/development/compose.yml)
mapfile -t COMPOSE_FILES <<<"$COMPOSE_FILES_TEXT"
CONSOLE_FILE="$ROOT_DIR/reference/application/console/compose.yml"
TUNNEL_PID_FILE="$ROOT_DIR/.dev-tunnel.pid"
EMPTY_REGISTRY_AUTH_FILE="$ROOT_DIR/deploy/registry-auth.empty.json"
STAGED_REGISTRY_AUTH_DIR="$ROOT_DIR/.build/dev-registry-auth"
STAGED_REGISTRY_AUTH_FILE="$STAGED_REGISTRY_AUTH_DIR/config.json"
RETRIEVAL_FILE="$ROOT_DIR/deploy/development/retrieval.yml"
ORTHO_FILE="$ROOT_DIR/packs/sentinel/compose/l1b-ortho.yml"
STACK_OPTIONS_FILE="$ROOT_DIR/.build/dev-stack.env"

prepare_agent_runtime_environment() {
  if [[ -z ${GEONEMO_DOCKER_GID:-} ]]; then
    if [[ -S /var/run/docker.sock ]]; then
      GEONEMO_DOCKER_GID=$(stat -c '%g' /var/run/docker.sock)
    else
      GEONEMO_DOCKER_GID=0
    fi
  fi
  [[ $GEONEMO_DOCKER_GID =~ ^[0-9]+$ ]] || {
    echo "GEONEMO_DOCKER_GID must be the numeric group ID of /var/run/docker.sock" >&2
    exit 2
  }
  export GEONEMO_DOCKER_GID

  registry_auth_source=${GEONEMO_AGENT_REGISTRY_AUTH_FILE:-}
  if [[ -z $registry_auth_source ]]; then
    docker_config_directory=${DOCKER_CONFIG:-${HOME}/.docker}
    if [[ -r "$docker_config_directory/config.json" ]]; then
      registry_auth_source="$docker_config_directory/config.json"
    else
      registry_auth_source="$EMPTY_REGISTRY_AUTH_FILE"
    fi
  fi
  [[ -r $registry_auth_source ]] || {
    echo "GEONEMO_AGENT_REGISTRY_AUTH_FILE must name a readable Docker config.json" >&2
    exit 2
  }
  registry_auth_source=$(realpath "$registry_auth_source")
  mkdir -p "$STAGED_REGISTRY_AUTH_DIR"
  chmod 0700 "$STAGED_REGISTRY_AUTH_DIR"
  if [[ $registry_auth_source != "$STAGED_REGISTRY_AUTH_FILE" ]]; then
    install -m 0600 "$registry_auth_source" "$STAGED_REGISTRY_AUTH_FILE"
  fi
  GEONEMO_AGENT_REGISTRY_AUTH_FILE="$STAGED_REGISTRY_AUTH_FILE"
  export GEONEMO_AGENT_REGISTRY_AUTH_FILE
}

compose_dev() {
  docker compose --env-file "$ENV_FILE" "${COMPOSE_FILES[@]}" "$@"
}

# The named services this stack defines, in order: a missing part's services are skipped.
defined_services() {
  local services selected=()
  services=$(compose_dev config --services) || return 1
  for service in "$@"; do
    if grep -qxF -- "$service" <<<"$services"; then selected+=("$service"); fi
  done
  echo "${selected[*]}"
}

compose_console() {
  COMPOSE_PROJECT_NAME=geonemo-services-console-dev \
    GEONEMO_CONSOLE_API_URL=${GEONEMO_CONSOLE_API_URL:-http://host.docker.internal:18100} \
    docker compose -f "$CONSOLE_FILE" "$@"
}

stop_tunnel() {
  if [[ -f "$TUNNEL_PID_FILE" ]]; then
    pid=$(<"$TUNNEL_PID_FILE")
    if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid"
    fi
    rm -f "$TUNNEL_PID_FILE"
  fi
}

stop_prod_backed_console() {
  compose_console down --remove-orphans 2>/dev/null || true
  stop_tunnel
}

# Options an `up` chose (retrieval, ortho, sign-in) are kept here until `down`, so later
# commands address the same stack.
save_stack_options() {
  mkdir -p "$(dirname "$STACK_OPTIONS_FILE")"
  {
    if [[ -n $retrieval_config ]]; then
      printf 'GEONEMO_DEV_RETRIEVAL_CONFIG=%q\n' "$retrieval_config"
      printf 'GEONEMO_DEV_RETRIEVAL_DATA=%q\n' "$retrieval_data"
    fi
    # Explicit either way, so the option wins over a value inherited from the shell.
    if $sign_in; then printf 'GEONEMO_AUTH_ENABLED=1\n'; else printf 'GEONEMO_AUTH_ENABLED=0\n'; fi
    if [[ -n $ortho_index ]]; then
      printf 'GEONEMO_L1B_ORTHO_INDEX=%q\n' "$ortho_index"
      printf 'GEONEMO_L1B_ORTHO_DATA=%q\n' "$ortho_data"
      printf 'GEONEMO_L1B_ORTHO_GPU=%q\n' "$ortho_gpu"
    fi
  } >"$STACK_OPTIONS_FILE"
}

# The Sentinel pack's opt-in L1B ortho overlay; skipped with a note when the pack is absent.
check_ortho_options() {
  [[ -f $ORTHO_FILE ]] || {
    echo "--l1b-ortho needs the Sentinel pack ($ORTHO_FILE is missing)" >&2
    exit 2
  }
  [[ -f $ortho_index && -r $ortho_index ]] || {
    echo "--l1b-ortho must name a readable L1B index" >&2
    exit 2
  }
  [[ -n $ortho_data && -d $ortho_data ]] || {
    echo "--l1b-ortho requires --l1b-ortho-data DIR, the directory holding its inputs" >&2
    exit 2
  }
  [[ $ortho_gpu =~ ^([0-9]+|GPU-[0-9a-fA-F-]+)$ ]] || {
    echo "--l1b-ortho-gpu must be a GPU index or UUID" >&2
    exit 2
  }
  ortho_index=$(realpath "$ortho_index")
  ortho_data=$(realpath "$ortho_data")
  [[ $ortho_index == "$ortho_data"/* ]] || {
    echo "the L1B index must be inside --l1b-ortho-data" >&2
    exit 2
  }
}

load_stack_options() {
  if [[ -f $STACK_OPTIONS_FILE ]]; then
    # shellcheck source=/dev/null
    source "$STACK_OPTIONS_FILE"
  fi
  if [[ -n ${GEONEMO_DEV_RETRIEVAL_CONFIG:-} ]]; then
    export GEONEMO_DEV_RETRIEVAL_CONFIG GEONEMO_DEV_RETRIEVAL_DATA
    COMPOSE_FILES+=(-f "$RETRIEVAL_FILE" --profile retrieval)
  fi
  if [[ -n ${GEONEMO_AUTH_ENABLED:-} ]]; then export GEONEMO_AUTH_ENABLED; fi
  if [[ -n ${GEONEMO_L1B_ORTHO_INDEX:-} ]]; then
    export GEONEMO_L1B_ORTHO_INDEX GEONEMO_L1B_ORTHO_DATA GEONEMO_L1B_ORTHO_GPU
    COMPOSE_FILES+=(-f "$ORTHO_FILE")
  fi
}

# Every dataset root in the retrieval configuration must be inside the data directory,
# which the overlay mounts at the same path.
check_retrieval_options() {
  [[ -f $retrieval_config && -r $retrieval_config ]] || {
    echo "--retrieval must name a readable configuration file" >&2
    exit 2
  }
  [[ -n $retrieval_data && -d $retrieval_data ]] || {
    echo "--retrieval requires --retrieval-data DIR, the directory holding its datasets" >&2
    exit 2
  }
  retrieval_config=$(realpath "$retrieval_config")
  retrieval_data=$(realpath "$retrieval_data")
  python3 - "$retrieval_config" "$retrieval_data" <<'PY' || exit 2
import json
import sys
from pathlib import Path

config, data = sys.argv[1], Path(sys.argv[2])
outside = [
    dataset["root"]
    for dataset in json.loads(Path(config).read_text()).get("datasets", [])
    if not Path(dataset["root"]).is_relative_to(data)
]
if outside:
    sys.exit(f"dataset roots outside --retrieval-data {data}: {', '.join(outside)}")
PY
}

command=${1:-help}
shift || true
prepare_agent_runtime_environment
case "$command" in
  up)
    build=false
    seed=true
    # This isolated stack runs without sign-in unless --sign-in asks for it.
    sign_in=false
    sign_in_option=false
    retrieval_config=""
    retrieval_data=""
    ortho_index=""
    ortho_data=""
    ortho_gpu=0
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --build) build=true; shift ;;
        --no-seed) seed=false; shift ;;
        --sign-in) sign_in=true; sign_in_option=true; shift ;;
        --no-sign-in) sign_in=false; sign_in_option=true; shift ;;
        --l1b-ortho) ortho_index=${2:?--l1b-ortho requires an index}; shift 2 ;;
        --l1b-ortho-data) ortho_data=${2:?--l1b-ortho-data requires a directory}; shift 2 ;;
        --l1b-ortho-gpu) ortho_gpu=${2:?--l1b-ortho-gpu requires a GPU}; shift 2 ;;
        --retrieval) retrieval_config=${2:?--retrieval requires a file}; shift 2 ;;
        --retrieval-data) retrieval_data=${2:?--retrieval-data requires a directory}; shift 2 ;;
        *) echo "Unknown up option: $1" >&2; exit 2 ;;
      esac
    done
    if [[ -n $retrieval_config ]]; then
      check_retrieval_options
    elif [[ -n $retrieval_data ]]; then
      echo "--retrieval-data requires --retrieval FILE" >&2
      exit 2
    fi
    if [[ -n $ortho_index ]]; then
      check_ortho_options
    elif [[ -n $ortho_data ]]; then
      echo "--l1b-ortho-data requires --l1b-ortho INDEX" >&2
      exit 2
    fi
    if $sign_in && $seed; then
      echo "--sign-in requires --no-seed: the seed step has no credentials" >&2
      exit 2
    fi
    # Any option replaces every kept one; a plain up keeps them.
    if [[ -n $retrieval_config || -n $ortho_index ]] || $sign_in_option ||
      [[ ! -f $STACK_OPTIONS_FILE ]]; then
      save_stack_options
    else
      echo "Keeping the options of the last up ($STACK_OPTIONS_FILE); down clears them." >&2
    fi
    load_stack_options
    # Sign-in, chosen now or kept from the last up, leaves the seed step without credentials.
    if [[ ${GEONEMO_AUTH_ENABLED:-1} != 0 ]] && $seed; then
      echo "Sign-in is on for this stack; add --no-seed (the seed step has no credentials)" >&2
      exit 2
    fi
    stop_prod_backed_console
    if cmp -s "$GEONEMO_AGENT_REGISTRY_AUTH_FILE" "$EMPTY_REGISTRY_AUTH_FILE"; then
      echo "Warning: no Docker registry login was found; private agent image pulls will fail." >&2
    fi
    native_services=()
    case "${GEONEMO_DEV_NATIVE_RUNTIME:-0}" in
      0) ;;
      1) native_services=(nemo-platform agent-controller) ;;
      *) echo "GEONEMO_DEV_NATIVE_RUNTIME must be 0 or 1" >&2; exit 2 ;;
    esac
    # Service names have no spaces, so each list splits into words.
    # shellcheck disable=SC2086
    if $build; then
      services=$(defined_services services-api services-mcp postgres console)
      compose_dev build $services
    fi
    services=$(defined_services postgres phoenix)
    # shellcheck disable=SC2086
    compose_dev up -d --wait --wait-timeout 180 $services
    compose_dev run --rm --no-deps database-admin geonemo-services database migrate
    retrieval_services=""
    if [[ -n ${GEONEMO_DEV_RETRIEVAL_CONFIG:-} ]]; then
      compose_dev run --rm --no-deps database-admin \
        geonemo-services database migrate-retrieval
      retrieval_services="milvus retrieval-worker"
    fi
    services=$(defined_services \
      services-api monitoring-api agent-service-api services-mcp gkb-worker gkb-maintenance \
      health-monitor telemetry-retention "${native_services[@]}" console \
      $retrieval_services)
    # The ortho service validates every granule's inputs before it is healthy; its
    # healthcheck allows up to 360 s (packs/sentinel/compose/l1b-ortho.yml).
    wait_timeout=180
    if [[ -n ${GEONEMO_L1B_ORTHO_INDEX:-} ]]; then wait_timeout=420; fi
    # shellcheck disable=SC2086
    compose_dev up -d --wait --wait-timeout "$wait_timeout" $services
    if $seed; then compose_dev --profile seed run --rm seed; fi
    echo "Console: http://127.0.0.1:3101"
    echo "API:     http://127.0.0.1:8101/docs"
    echo "MCP:     http://127.0.0.1:8201/mcp"
    ;;
  prod-backed)
    host=""
    api_url=""
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --host) host=${2:?--host requires a host}; shift 2 ;;
        --api) api_url=${2:?--api requires a URL}; shift 2 ;;
        *) echo "Unknown prod-backed option: $1" >&2; exit 2 ;;
      esac
    done
    if [[ -z "$api_url" && -z "$host" ]]; then
      echo "prod-backed requires --host HOST or --api URL" >&2
      exit 2
    fi
    stop_tunnel
    compose_dev stop console 2>/dev/null || true
    compose_dev rm -f console 2>/dev/null || true
    if [[ -n "$host" ]]; then
      ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18100:127.0.0.1:8000 "$host" &
      tunnel_pid=$!
      printf '%s\n' "$tunnel_pid" > "$TUNNEL_PID_FILE"
      api_url="http://127.0.0.1:18100"
    fi
    echo "================================================================" >&2
    echo "PRODUCTION-BACKED DEVELOPMENT: Catalog and GKB writes are live." >&2
    echo "The target is fixed until this console is stopped and restarted." >&2
    echo "================================================================" >&2
    trap 'stop_tunnel' ERR
    GEONEMO_CONSOLE_API_URL="$api_url" GEONEMO_CONSOLE_PORT=3101 \
      compose_console up -d --build console
    trap - ERR
    echo "Console: http://127.0.0.1:3101"
    ;;
  status)
    load_stack_options
    compose_dev ps
    compose_console ps 2>/dev/null || true
    ;;
  urls)
    echo "Isolated console: http://127.0.0.1:3101"
    echo "Isolated API:     http://127.0.0.1:8101/docs"
    echo "Unified MCP:      http://127.0.0.1:8201/mcp"
    echo "Phoenix:          http://127.0.0.1:16006"
    ;;
  down)
    volumes=false
    if [[ ${1:-} == "-v" ]]; then volumes=true; shift; fi
    [[ $# -eq 0 ]] || { echo "Unknown down option: $1" >&2; exit 2; }
    load_stack_options
    if $volumes; then compose_dev down -v --remove-orphans; else compose_dev down --remove-orphans; fi
    rm -f "$STACK_OPTIONS_FILE"
    stop_prod_backed_console
    ;;
  retrieval)
    # Host-local retrieval administration in the API container, such as
    # `dev.sh retrieval dataset-status CORPUS`.
    load_stack_options
    [[ -n ${GEONEMO_DEV_RETRIEVAL_CONFIG:-} ]] || {
      echo "The stack was not started with --retrieval" >&2
      exit 2
    }
    compose_dev exec services-api geonemo-services retrieval "$@"
    ;;
  *)
    echo "Usage: deploy/development/dev.sh up [--build] [--no-seed] [--sign-in]"
    echo "         [--retrieval FILE --retrieval-data DIR]"
    echo "         [--l1b-ortho INDEX --l1b-ortho-data DIR [--l1b-ortho-gpu N]]"
    echo "       deploy/development/dev.sh retrieval COMMAND [ARGS...]"
    echo "       deploy/development/dev.sh prod-backed (--host HOST | --api URL)"
    echo "       deploy/development/dev.sh status | urls | down [-v]"
    ;;
esac
