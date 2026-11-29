#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eu

ENV_FILE=${1:-.env.production}
DEPLOYMENT_ENV_FILE=$ENV_FILE
LIVE_ROLLOUT=0
LIVE_ROLLOUT_CONFIG=
REVIEWED_INGRESS_TEMPLATE=
SERVICES_API_ROLE=services-api
SERVICES_MCP_ROLE=services-mcp
API_CHECK_ENDPOINT=http://127.0.0.1:8000
MCP_CHECK_ENDPOINT=http://127.0.0.1:8200
CONSOLE_CHECK_ENDPOINT=http://127.0.0.1:3000
# Runs from the repository root; the Compose files and ingress template are in deploy/.
DEPLOY_DIR=deploy
# The deployment's parts list, which core loads from the image (decision P135); the
# Compose files of its parts come from deploy/compose_files.py.
PARTS_LIST=$DEPLOY_DIR/production/parts.yaml
DEFAULT_DCGM_EXPORTER_IMAGE='nvcr.io/nvidia/k8s/dcgm-exporter:4.4.1-4.6.0-ubuntu22.04@sha256:b7a4241c608253aa829041cc3575ea57082491251a4a626bcdddc68eaf9a3101'
GEONEMO_DCGM_EXPORTER_IMAGE=${GEONEMO_DCGM_EXPORTER_IMAGE:-$DEFAULT_DCGM_EXPORTER_IMAGE}

umask 077
: > "$ENV_FILE"
cleanup_preflight() {
  status=$?
  rm -f -- "$ENV_FILE"
  rm -f -- "${LIVE_ROLLOUT_CONFIG:-}" "${REVIEWED_INGRESS_TEMPLATE:-}"
  if [ -n "${CLAY_BACKEND_RECEIPT:-}" ]; then
    rm -f -- "$CLAY_BACKEND_RECEIPT"
    rmdir "$CLAY_BACKEND_DIR"
  fi
  rm -f -- "${ROLLBACK_ENV:-}" "${ROLLBACK_OVERLAY:-}" "${RELEASE_OVERLAY:-}" "${DEPLOYMENT_CHECK_FILE:-}"
  exit "$status"
}
trap cleanup_preflight EXIT

curl() {
  case "$*" in
    *'/v1/'*|*'/api/services/'*) command curl -H "Authorization: Bearer $GEONEMO_DEPLOYMENT_API_TOKEN" "$@" ;;
    *) command curl "$@" ;;
  esac
}

fail() {
  echo "Production deployment preflight failed: $*" >&2
  exit 1
}

boolean_value() {
  variable_name=$1
  eval "variable_value=\${$variable_name:-0}"
  case "$variable_value" in
    0|1) ;;
    *) fail "$variable_name must be 0 or 1" ;;
  esac
}

require_digest_image() {
  variable_name=$1
  eval "image_value=\${$variable_name:-}"
  case "$image_value" in
    *@sha256:*) image_digest=${image_value##*@sha256:} ;;
    *) fail "$variable_name must be an immutable image@sha256 digest" ;;
  esac
  [ "${#image_digest}" -eq 64 ] \
    || fail "$variable_name must have a 64-character SHA-256 digest"
  case "$image_digest" in
    *[!0-9a-f]*) fail "$variable_name digest must be lowercase hexadecimal" ;;
  esac
}

require_vessel_canary() {
  sensor=$1
  eval "collection=\${GEONEMO_VESSEL_${sensor}_CANARY_COLLECTION:-}"
  eval "record_id=\${GEONEMO_VESSEL_${sensor}_CANARY_RECORD_ID:-}"
  [ -n "$collection" ] && [ -n "$record_id" ] \
    || fail "enabled vessel sensor $sensor requires collection and record ID canaries"
  case "$collection$record_id" in
    *[!A-Za-z0-9_./:@%+=,~-]*) fail "vessel $sensor canary identifiers are unsafe" ;;
  esac
}

required_value() {
  variable_name=$1
  eval "variable_value=\${$variable_name:-}"
  [ -n "$variable_value" ] || fail "$variable_name is required"
  case "$variable_value" in
    *[!A-Za-z0-9_./:@%+=,~-]*)
      fail "$variable_name contains characters unsafe for a Compose environment file"
      ;;
  esac
  [ "${#variable_value}" -ge 16 ] || fail "$variable_name must contain at least 16 characters"
}

required_database_password() {
  required_value "$1"
  eval "database_password=\${$1}"
  case "$database_password" in
    *[!A-Za-z0-9_.~-]*)
      fail "$1 must use only URI-unreserved characters"
      ;;
  esac
}

for database_secret_name in \
  GEONEMO_POSTGRES_ADMIN_PASSWORD \
  GEONEMO_GKB_POSTGRES_MIGRATOR_PASSWORD \
  GEONEMO_GKB_POSTGRES_RUNTIME_PASSWORD \
  GEONEMO_CATALOG_POSTGRES_MIGRATOR_PASSWORD \
  GEONEMO_CATALOG_POSTGRES_RUNTIME_PASSWORD \
  GEONEMO_TELEMETRY_POSTGRES_MIGRATOR_PASSWORD \
  GEONEMO_TELEMETRY_POSTGRES_RUNTIME_PASSWORD \
  GEONEMO_AGENTS_POSTGRES_MIGRATOR_PASSWORD \
  GEONEMO_AGENTS_POSTGRES_RUNTIME_PASSWORD \
  GEONEMO_ACCESS_POSTGRES_RUNTIME_PASSWORD
do
  required_database_password "$database_secret_name"
done
required_value GEONEMO_OIDC_ISSUER
required_value GEONEMO_OIDC_CLIENT_ID
required_value GEONEMO_OIDC_CLIENT_SECRET
required_value GEONEMO_MCP_DELEGATION_KEY
required_value GEONEMO_PUBLIC_MCP_ENDPOINT
required_value GEONEMO_PUBLIC_SERVICES_ENDPOINT
required_value GEONEMO_PUBLIC_CONSOLE_ENDPOINT
required_value GEONEMO_OIDC_CALLBACK_URL
[ "${GEONEMO_DIRECT_INFERENCE_CUTOVER_APPROVED:-}" = "1" ] || fail "direct inference cutover requires explicit host-local approval"
case "$GEONEMO_PUBLIC_SERVICES_ENDPOINT $GEONEMO_PUBLIC_CONSOLE_ENDPOINT $GEONEMO_OIDC_ISSUER" in
  https://*' https://'*' https://'*) ;;
  *) fail "OIDC and public origins must use HTTPS" ;;
esac
required_value GEONEMO_AGENT_PROTECTED_CI_TOKEN
require_digest_image GEONEMO_DCGM_EXPORTER_IMAGE

boolean_value GEONEMO_AGENT_EVENT_WAKES_ENABLED

boolean_value GEONEMO_CLAY_ENABLED
boolean_value GEONEMO_CLAY_ACTIVATION
CLAY_ENABLED=${GEONEMO_CLAY_ENABLED:-0}
CLAY_ACTIVATION=${GEONEMO_CLAY_ACTIVATION:-0}
[ "$CLAY_ACTIVATION" = 0 ] || [ "$CLAY_ENABLED" = 1 ] \
  || fail "Clay activation requires GEONEMO_CLAY_ENABLED=1"
# Clay's production overlay; compose() adds it when Clay is enabled. deploy/compose_files.py
# adds a part's overlays only when it is given them, so the script still names this one.
CLAY_COMPOSE=packs/clay/compose/production.yml
CLAY_BACKEND_RECEIPT=
if [ "$CLAY_ENABLED" = 1 ]; then
  # Use this protected pipeline's immutable releases unless an operator pins
  # another reviewed digest. Never resolve mutable runtime tags on the host.
  if [ -z "${GEONEMO_CLAY_IMAGE:-}" ] || [ -z "${GEONEMO_CLAY_GATEWAY_IMAGE:-}" ]; then
    [ -r artifacts/ci-images/releases.tsv ] || fail "Clay release manifest is unavailable"
    clay_release_image() {
      awk -F '\t' -v component="$1" '$1 == component { count++; image=$2 } END { if (count != 1) exit 1; print image }' \
        artifacts/ci-images/releases.tsv || fail "Clay release manifest needs one $1 image"
    }
    GEONEMO_CLAY_IMAGE=${GEONEMO_CLAY_IMAGE:-$(clay_release_image clay)}
    GEONEMO_CLAY_GATEWAY_IMAGE=${GEONEMO_CLAY_GATEWAY_IMAGE:-$(clay_release_image clay-gateway)}
  fi
  require_digest_image GEONEMO_CLAY_IMAGE
  require_digest_image GEONEMO_CLAY_GATEWAY_IMAGE
  required_value GEONEMO_CLAY_GATEWAY_API_KEY
  : "${GEONEMO_CLAY_GPU_UUID:?set the reviewed reserved GPU UUID}"
  : "${GEONEMO_CLAY_CHECKPOINT:?set the checksum-verified checkpoint host path}"
  : "${GEONEMO_CLAY_CANARY_COLLECTION:?set a small approved canary collection}"
  : "${GEONEMO_CLAY_CANARY_RECORD_ID:?set a complete Sentinel-2 L2A canary record}"
  : "${GEONEMO_CLAY_CANARY_SEARCH_CORPUS:?set an existing published shared retrieval corpus}"
fi

for vessel_boolean in \
  GEONEMO_VESSEL_DETECTION_ENABLED \
  GEONEMO_VESSEL_DETECTION_S1_ENABLED \
  GEONEMO_VESSEL_DETECTION_S2_ENABLED \
  GEONEMO_VESSEL_S1_LICENSE_APPROVED \
  GEONEMO_VESSEL_S1_AZIMUTH_NOISE_ACCEPTED
do
  boolean_value "$vessel_boolean"
done
VESSEL_ENABLED=${GEONEMO_VESSEL_DETECTION_ENABLED:-0}
VESSEL_S1_ENABLED=${GEONEMO_VESSEL_DETECTION_S1_ENABLED:-0}
VESSEL_S2_ENABLED=${GEONEMO_VESSEL_DETECTION_S2_ENABLED:-0}
if [ "$VESSEL_ENABLED" = 1 ]; then
  [ "$VESSEL_S1_ENABLED" = 1 ] || [ "$VESSEL_S2_ENABLED" = 1 ] \
    || fail "vessel detection requires at least one enabled sensor"
else
  [ "$VESSEL_S1_ENABLED" = 0 ] && [ "$VESSEL_S2_ENABLED" = 0 ] \
    || fail "sensor-specific vessel flags require GEONEMO_VESSEL_DETECTION_ENABLED=1"
fi
if [ "$VESSEL_S1_ENABLED" = 1 ]; then
  require_digest_image GEONEMO_VESSEL_S1_WORKER_IMAGE
  require_vessel_canary S1
  [ "${GEONEMO_VESSEL_S1_LICENSE_APPROVED:-0}" = 1 ] \
    || fail "S1 vessel activation requires license approval"
  [ "${GEONEMO_VESSEL_S1_AZIMUTH_NOISE_ACCEPTED:-0}" = 1 ] \
    || fail "S1 vessel activation requires explicit azimuth-noise acceptance"
fi
if [ "$VESSEL_S2_ENABLED" = 1 ]; then
  require_vessel_canary S2
fi

# The toolkit stack, the production overlay and the media mounts, each joined by the
# overlays of the parts deploy/production/parts.yaml lists (design section 2.8). A listed
# part that is missing fails here, before any Docker command.
COMPOSE_FILES=$(python3 deploy/compose_files.py --require production \
  deploy/production/compose.yml deploy/media.yml) \
  || fail "deploy/production/parts.yaml lists a part that is missing"

: "${CI_REGISTRY_IMAGE:?CI_REGISTRY_IMAGE is required}"
: "${CI_COMMIT_SHA:?CI_COMMIT_SHA is required}"
: "${CI_DEFAULT_BRANCH:?CI_DEFAULT_BRANCH is required}"
case "$CI_REGISTRY_IMAGE" in
  *[!A-Za-z0-9_./:@-]*) fail "CI_REGISTRY_IMAGE contains unsafe characters" ;;
esac
# Checked here, before any rollout: the reconciler install after the cutover selects the
# image history ledger by this registry, and the agent image prefixes are built from
# the legacy prefix.
[ "${GEONEMO_RELEASE_REGISTRY:-}" = "$CI_REGISTRY_IMAGE" ] \
  || fail "set the GEONEMO_RELEASE_REGISTRY CI/CD variable to this project's registry ($CI_REGISTRY_IMAGE)"
[ -n "${GEONEMO_LEGACY_AGENT_IMAGE_PREFIX:-}" ] \
  || fail "set the GEONEMO_LEGACY_AGENT_IMAGE_PREFIX CI/CD variable"
case "$CI_COMMIT_SHA" in
  *[!0-9a-f]*) fail "CI_COMMIT_SHA must be lowercase hexadecimal" ;;
esac
[ "${#CI_COMMIT_SHA}" -eq 40 ] \
  || fail "CI_COMMIT_SHA must be a 40-character commit ID"

# Routine main updates use current commit images and the configured immutable S1
# worker. Historical S1 acceptance manifests and promotion switches do not select
# an older Services image set or require a new manual approval for each commit.


PRODUCTION_HOST=${GEONEMO_PRODUCTION_HOST:?set the GEONEMO_PRODUCTION_HOST CI/CD variable to the production DNS hostname}
export GEONEMO_PRODUCTION_HOST="$PRODUCTION_HOST"
case "$PRODUCTION_HOST" in
  *[!A-Za-z0-9.-]*|.*|*.) fail "GEONEMO_PRODUCTION_HOST must be a DNS hostname" ;;
esac

GEONEMO_AGENT_PHOENIX_PROJECT=${GEONEMO_AGENT_PHOENIX_PROJECT:-default}
case "$GEONEMO_AGENT_PHOENIX_PROJECT" in
  [A-Za-z0-9]*) ;;
  *) fail "GEONEMO_AGENT_PHOENIX_PROJECT must start with an alphanumeric character" ;;
esac
case "$GEONEMO_AGENT_PHOENIX_PROJECT" in
  *[!A-Za-z0-9._-]*) fail "GEONEMO_AGENT_PHOENIX_PROJECT contains unsafe characters" ;;
esac
[ "${#GEONEMO_AGENT_PHOENIX_PROJECT}" -le 128 ] \
  || fail "GEONEMO_AGENT_PHOENIX_PROJECT exceeds 128 characters"

GKB_ROOT=${GEONEMO_PRODUCTION_GKB_ROOT:-}
STORAGE_ROOT=${GEONEMO_PRODUCTION_STORAGE_ROOT:-/srv/example-geonemo}
case "$STORAGE_ROOT" in
  /|*/|*[!A-Za-z0-9_./-]*|*//*|*/../*|*/..|*/./*|*/.)
    fail "GEONEMO_PRODUCTION_STORAGE_ROOT must be a normalized, dedicated absolute path" ;;
  /*) ;;
  *) fail "GEONEMO_PRODUCTION_STORAGE_ROOT must be absolute" ;;
esac
case "$GKB_ROOT" in
  "$STORAGE_ROOT"/*) ;;
  *) fail "GEONEMO_PRODUCTION_GKB_ROOT must be below GEONEMO_PRODUCTION_STORAGE_ROOT" ;;
esac

[ "$GKB_ROOT" != "$STORAGE_ROOT/" ] || fail "the GKB root cannot be broad"
case "$GKB_ROOT" in
  *[!A-Za-z0-9_./-]*|*//*|*/../*|*/..|*/./*|*/.)
    fail "GEONEMO_PRODUCTION_GKB_ROOT must be a normalized safe absolute path"
    ;;
esac
[ "${GEONEMO_PLAYGROUND_RETIREMENT_CONFIRMED:-}" = "retired-and-drained" ] \
  || fail "GEONEMO_PLAYGROUND_RETIREMENT_CONFIRMED must confirm retired-and-drained"

[ "$GEONEMO_PUBLIC_SERVICES_ENDPOINT" = "https://${PRODUCTION_HOST}" ] \
  && [ "$GEONEMO_PUBLIC_CONSOLE_ENDPOINT" = "https://${PRODUCTION_HOST}" ] \
  && [ "$GEONEMO_PUBLIC_MCP_ENDPOINT" = "https://${PRODUCTION_HOST}/mcp" ] \
  && [ "$GEONEMO_OIDC_CALLBACK_URL" = "https://${PRODUCTION_HOST}/api/services/v1/auth/callback" ] \
  || fail "public origins and callback must match the production HTTPS ingress"

# Keep the approved host certificate private and outside release checkouts.
for tls_path_name in GEONEMO_TLS_KEY_FILE GEONEMO_TLS_CHAIN_FILE GEONEMO_TLS_CA_FILE; do
  eval "tls_path=\${$tls_path_name:-}"
  case "$tls_path" in /*) ;; *) fail "$tls_path_name must be an absolute host path" ;; esac
  [ -f "$tls_path" ] && [ ! -L "$tls_path" ] || fail "$tls_path_name must be a regular host file"
done
case "$(stat -c '%a' "$GEONEMO_TLS_KEY_FILE")" in 400|600) ;; *) fail "TLS key must be owner-readable only" ;; esac
GEONEMO_TLS_UID=$(stat -c '%u' "$GEONEMO_TLS_KEY_FILE")
[ "$GEONEMO_TLS_UID" != 0 ] || fail "TLS key must belong to an unprivileged ingress owner"
GEONEMO_TLS_GID=$(stat -c '%g' "$GEONEMO_TLS_KEY_FILE")
export GEONEMO_TLS_UID GEONEMO_TLS_GID
GEONEMO_INGRESS_CONFIG_FILE=${GEONEMO_TLS_KEY_FILE%/*}/nginx.production.conf.template

if [ -n "${GEONEMO_DOCKER_GID:-}" ]; then
  AGENT_DOCKER_GID=$GEONEMO_DOCKER_GID
else
  [ -S /var/run/docker.sock ] \
    || fail "/var/run/docker.sock is required for the private NeMo Platform"
  AGENT_DOCKER_GID=$(stat -c '%g' /var/run/docker.sock)
fi
case "$AGENT_DOCKER_GID" in
  ''|*[!0-9]*) fail "GEONEMO_DOCKER_GID must be numeric" ;;
esac

if [ -n "${GEONEMO_AGENT_REGISTRY_AUTH_FILE:-}" ]; then
  AGENT_REGISTRY_AUTH_FILE=$GEONEMO_AGENT_REGISTRY_AUTH_FILE
else
  AGENT_REGISTRY_AUTH_FILE=${DOCKER_CONFIG:-${HOME}/.docker}/config.json
fi
case "$AGENT_REGISTRY_AUTH_FILE" in
  /*) ;;
  *) fail "GEONEMO_AGENT_REGISTRY_AUTH_FILE must be an absolute path" ;;
esac
case "$AGENT_REGISTRY_AUTH_FILE" in
  *[!A-Za-z0-9_./:@%+=,~-]*)
    fail "GEONEMO_AGENT_REGISTRY_AUTH_FILE contains unsafe characters"
    ;;
esac
registry_host=${CI_REGISTRY_IMAGE%%/*}

# The restored production catalog points at the established production imagery
# tree. Keep the source fixed and read-only; callers still resolve media only
# through authoritative catalog records.
MEDIA_ROOT=${GEONEMO_PRODUCTION_MEDIA_ROOT:-/storage}
case "$MEDIA_ROOT" in
  /|*/|*[!A-Za-z0-9_./-]*|*//*|*/../*|*/..|*/./*|*/.)
    fail "GEONEMO_PRODUCTION_MEDIA_ROOT must be a normalized, dedicated absolute path" ;;
  /*) ;;
  *) fail "GEONEMO_PRODUCTION_MEDIA_ROOT must be absolute" ;;
esac
[ -d "$MEDIA_ROOT" ] || fail "the configured production media source is unavailable"

COMPOSE_PROJECT_NAME=geonemo-services-production
GEONEMO_SERVICES_IMAGE="${CI_REGISTRY_IMAGE}/services:${CI_COMMIT_SHA}"
GEONEMO_CONSOLE_IMAGE="${CI_REGISTRY_IMAGE}/console:${CI_COMMIT_SHA}"
GEONEMO_POSTGRES_IMAGE="${CI_REGISTRY_IMAGE}/postgres:${CI_COMMIT_SHA}"
GEONEMO_NEMO_PLATFORM_IMAGE="${CI_REGISTRY_IMAGE}/nemo-platform:${CI_COMMIT_SHA}"
DCGM_EXPORTER_IMAGE=$GEONEMO_DCGM_EXPORTER_IMAGE
VESSEL_S2_WORKER_IMAGE=
if [ "$VESSEL_S2_ENABLED" = 1 ]; then
  vessel_s2_worker_tag="${CI_REGISTRY_IMAGE}/vessel-worker-s2:${CI_COMMIT_SHA}"
  docker pull "$vessel_s2_worker_tag" >/dev/null \
    || fail "could not pull the commit-addressed S2 vessel worker image"
  vessel_s2_repo_digest=
  for repo_digest in $(docker image inspect --format \
    '{{range .RepoDigests}}{{println .}}{{end}}' "$vessel_s2_worker_tag"); do
    case "$repo_digest" in
      "${CI_REGISTRY_IMAGE}/vessel-worker-s2"@sha256:*)
        [ -z "$vessel_s2_repo_digest" ] \
          || fail "S2 vessel worker resolved to multiple repository digests"
        vessel_s2_repo_digest=$repo_digest
        ;;
    esac
  done
  [ -n "$vessel_s2_repo_digest" ] \
    || fail "S2 vessel worker did not expose an immutable repository digest"
  VESSEL_S2_WORKER_IMAGE=$vessel_s2_repo_digest
  require_digest_image VESSEL_S2_WORKER_IMAGE
fi

# Compose gives exported CI variables precedence over --env-file. Replace any
# stale deployment identity or S2 worker override with this pipeline's values.
GEONEMO_SERVICES_GIT_SHA=$CI_COMMIT_SHA
GEONEMO_VESSEL_S2_WORKER_IMAGE=$VESSEL_S2_WORKER_IMAGE
export GEONEMO_SERVICES_GIT_SHA GEONEMO_VESSEL_S2_WORKER_IMAGE

append_env() {
  printf '%s=%s\n' "$1" "$2" >> "$ENV_FILE"
}

append_env GEONEMO_PRODUCTION_HOST "$PRODUCTION_HOST"
append_env GEONEMO_TLS_KEY_FILE "$GEONEMO_TLS_KEY_FILE"
append_env GEONEMO_TLS_CHAIN_FILE "$GEONEMO_TLS_CHAIN_FILE"
append_env GEONEMO_TLS_UID "$GEONEMO_TLS_UID"
append_env GEONEMO_TLS_GID "$GEONEMO_TLS_GID"
append_env GEONEMO_INGRESS_CONFIG_FILE "$GEONEMO_INGRESS_CONFIG_FILE"
append_env COMPOSE_PROJECT_NAME "$COMPOSE_PROJECT_NAME"
append_env GEONEMO_SERVICES_IMAGE "$GEONEMO_SERVICES_IMAGE"
append_env GEONEMO_CONSOLE_IMAGE "$GEONEMO_CONSOLE_IMAGE"
append_env GEONEMO_POSTGRES_IMAGE "$GEONEMO_POSTGRES_IMAGE"
append_env GEONEMO_NEMO_PLATFORM_IMAGE "$GEONEMO_NEMO_PLATFORM_IMAGE"
append_env GEONEMO_PUBLIC_SERVICES_ENDPOINT "$GEONEMO_PUBLIC_SERVICES_ENDPOINT"
append_env GEONEMO_PUBLIC_CONSOLE_ENDPOINT "$GEONEMO_PUBLIC_CONSOLE_ENDPOINT"
append_env GEONEMO_OIDC_ISSUER "$GEONEMO_OIDC_ISSUER"
append_env GEONEMO_OIDC_CLIENT_ID "$GEONEMO_OIDC_CLIENT_ID"
append_env GEONEMO_OIDC_CLIENT_SECRET "$GEONEMO_OIDC_CLIENT_SECRET"
append_env GEONEMO_OIDC_CALLBACK_URL "$GEONEMO_OIDC_CALLBACK_URL"
append_env GEONEMO_MCP_DELEGATION_KEY "$GEONEMO_MCP_DELEGATION_KEY"
append_env GEONEMO_SERVICES_GIT_SHA "$CI_COMMIT_SHA"
# The protected operator setting is retained in the generated Compose environment.
# Initial activation is separately checked under the rollout supervisor lease.
RETRIEVAL_CONFIG_PATH=$(python3 deploy/production/retrieval_production.py)
case "${GEONEMO_RETRIEVAL_CONFIG_FILE:-}" in
  ''|"$RETRIEVAL_CONFIG_PATH") ;;
  *) fail "retrieval configuration must use the reviewed private state path" ;;
esac
append_env GEONEMO_RETRIEVAL_CONFIG_FILE "${GEONEMO_RETRIEVAL_CONFIG_FILE:-}"
RETRIEVAL_WORKER_REQUIRED=0
if [ -n "${GEONEMO_RETRIEVAL_CONFIG_FILE:-}" ]; then RETRIEVAL_WORKER_REQUIRED=1; fi
append_env GEONEMO_RETRIEVAL_WORKER_REQUIRED "$RETRIEVAL_WORKER_REQUIRED"
# Collection layers are a protected operator setting. Enabling an existing
# installation is admitted only by the rollout's one-time approval check.
COLLECTION_LAYERS_ENABLED=${GEONEMO_COLLECTION_LAYERS_ENABLED:-0}
case "$COLLECTION_LAYERS_ENABLED" in
  0|1) ;;
  *) fail "GEONEMO_COLLECTION_LAYERS_ENABLED must be 0 or 1" ;;
esac
append_env GEONEMO_COLLECTION_LAYERS_ENABLED "$COLLECTION_LAYERS_ENABLED"
append_env GEONEMO_SERVICES_BIND_ADDRESS 127.0.0.1
append_env GEONEMO_SERVICES_PORT 8000
append_env GEONEMO_MCP_BIND_ADDRESS 127.0.0.1
append_env GEONEMO_MCP_PORT 8200
append_env GEONEMO_PUBLIC_MCP_ENDPOINT "$GEONEMO_PUBLIC_MCP_ENDPOINT"
append_env GEONEMO_CONSOLE_BIND_ADDRESS 127.0.0.1
append_env GEONEMO_CONSOLE_PORT 3000
append_env GEONEMO_CONSOLE_ENVIRONMENT production
append_env GEONEMO_CONSOLE_API_URL http://services-api:8000
# The launch pool and operator grant are reviewed source configuration, rather
# than optional CI settings which silently default to an unavailable dashboard.
gpu_launch_settings=$(python3 deploy/production/production_gpu_controls.py)
GEONEMO_GPU_POOL_UUIDS=$(printf '%s' "$gpu_launch_settings" | jq -er '.GEONEMO_GPU_POOL_UUIDS')
GEONEMO_GPU_OPERATOR_USER_IDS=$(printf '%s' "$gpu_launch_settings" | jq -er '.GEONEMO_GPU_OPERATOR_USER_IDS')
GEONEMO_GPU_ALL_AUTHENTICATED_OPERATORS=$(printf '%s' "$gpu_launch_settings" | jq -er '.GEONEMO_GPU_ALL_AUTHENTICATED_OPERATORS')
export GEONEMO_GPU_POOL_UUIDS GEONEMO_GPU_OPERATOR_USER_IDS GEONEMO_GPU_ALL_AUTHENTICATED_OPERATORS
append_env GEONEMO_GPU_POOL_UUIDS "$GEONEMO_GPU_POOL_UUIDS"
append_env GEONEMO_GPU_OPERATOR_USER_IDS "$GEONEMO_GPU_OPERATOR_USER_IDS"
append_env GEONEMO_GPU_ALL_AUTHENTICATED_OPERATORS "$GEONEMO_GPU_ALL_AUTHENTICATED_OPERATORS"
if [ "$CLAY_ENABLED" = 1 ]; then
  append_env GEONEMO_CLAY_IMAGE "$GEONEMO_CLAY_IMAGE"
  append_env GEONEMO_CLAY_GATEWAY_IMAGE "$GEONEMO_CLAY_GATEWAY_IMAGE"
  append_env GEONEMO_CLAY_GATEWAY_API_KEY "$GEONEMO_CLAY_GATEWAY_API_KEY"
  append_env GEONEMO_CLAY_GPU_UUID "$GEONEMO_CLAY_GPU_UUID"
  append_env GEONEMO_CLAY_CHECKPOINT "$GEONEMO_CLAY_CHECKPOINT"
fi
append_env GEONEMO_ENVIRONMENT_IDENTITY production
append_env GEONEMO_SERVER_IDENTITY geonemo-services-production

append_env GEONEMO_POSTGRES_PORT 5432
append_env GEONEMO_PHOENIX_BIND_ADDRESS 0.0.0.0
append_env GEONEMO_PHOENIX_HTTP_PORT 6006
append_env GEONEMO_AGENT_PHOENIX_PROJECT "${GEONEMO_AGENT_PHOENIX_PROJECT:-default}"
append_env GEONEMO_OTLP_BIND_ADDRESS 0.0.0.0
append_env GEONEMO_PHOENIX_GRPC_PORT 4317
append_env GEONEMO_PUBLIC_PHOENIX_ENDPOINT "http://${PRODUCTION_HOST}:6006"
append_env GEONEMO_PUBLIC_OTLP_ENDPOINT "http://${PRODUCTION_HOST}:4317"
append_env GEONEMO_CORS_ORIGINS "[\"${GEONEMO_PUBLIC_CONSOLE_ENDPOINT}\"]"
append_env GEONEMO_BACKEND_NETWORK geonemo-services-production-backend
append_env GEONEMO_AGENT_RUNTIME_NETWORK geonemo-services-production-agent-runtime
append_env GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE geonemo-services-production-agents
append_env GEONEMO_POSTGRES_VOLUME geonemo-services-production-postgres
append_env GEONEMO_PHOENIX_VOLUME geonemo-services-production-phoenix
append_env GEONEMO_STATE_VOLUME geonemo-services-production-state
append_env GEONEMO_HEALTH_VOLUME geonemo-services-production-health
append_env GEONEMO_GKB_VOLUME geonemo-services-production-gkb
append_env GEONEMO_MEDIA_VOLUME geonemo-services-production-media
append_env GEONEMO_NEMO_PLATFORM_VOLUME geonemo-services-production-nemo-platform
append_env GEONEMO_NEMO_JOBS_VOLUME geonemo-services-production-nemo-jobs
append_env GEONEMO_AGENT_MONITOR_VOLUME geonemo-services-production-agent-monitor
append_env GEONEMO_DCGM_EXPORTER_IMAGE "$DCGM_EXPORTER_IMAGE"
append_env GEONEMO_AGENT_EVENT_WAKES_ENABLED "${GEONEMO_AGENT_EVENT_WAKES_ENABLED:-0}"
append_env GEONEMO_VESSEL_DETECTION_ENABLED "$VESSEL_ENABLED"
append_env GEONEMO_VESSEL_DETECTION_S1_ENABLED "$VESSEL_S1_ENABLED"
append_env GEONEMO_VESSEL_DETECTION_S2_ENABLED "$VESSEL_S2_ENABLED"
append_env GEONEMO_VESSEL_S1_LICENSE_APPROVED "${GEONEMO_VESSEL_S1_LICENSE_APPROVED:-0}"
append_env GEONEMO_VESSEL_S1_AZIMUTH_NOISE_ACCEPTED "${GEONEMO_VESSEL_S1_AZIMUTH_NOISE_ACCEPTED:-0}"
append_env GEONEMO_VESSEL_S1_WORKER_IMAGE "${GEONEMO_VESSEL_S1_WORKER_IMAGE:-}"
append_env GEONEMO_VESSEL_S2_WORKER_IMAGE "$VESSEL_S2_WORKER_IMAGE"
append_env GEONEMO_VESSEL_S2_WARM_WORKER_ENABLED "${GEONEMO_VESSEL_S2_WARM_WORKER_ENABLED:-1}"
append_env GEONEMO_MEDIA_STORAGE_SOURCE "$MEDIA_ROOT"
append_env GEONEMO_MEDIA_ROOTS '["/storage"]'
append_env GEONEMO_MEDIA_GATEWAY_ENABLED 1
append_env GEONEMO_GKB_STORAGE_SOURCE "$GKB_ROOT"
append_env GEONEMO_GKB_WRITER_SET_ID geonemo-services-production
append_env GEONEMO_POSTGRES_ADMIN_PASSWORD "$GEONEMO_POSTGRES_ADMIN_PASSWORD"
append_env GEONEMO_GKB_POSTGRES_MIGRATOR_PASSWORD "$GEONEMO_GKB_POSTGRES_MIGRATOR_PASSWORD"
append_env GEONEMO_GKB_POSTGRES_RUNTIME_PASSWORD "$GEONEMO_GKB_POSTGRES_RUNTIME_PASSWORD"
append_env GEONEMO_CATALOG_POSTGRES_MIGRATOR_PASSWORD "$GEONEMO_CATALOG_POSTGRES_MIGRATOR_PASSWORD"
append_env GEONEMO_CATALOG_POSTGRES_RUNTIME_PASSWORD "$GEONEMO_CATALOG_POSTGRES_RUNTIME_PASSWORD"
append_env GEONEMO_TELEMETRY_POSTGRES_MIGRATOR_PASSWORD "$GEONEMO_TELEMETRY_POSTGRES_MIGRATOR_PASSWORD"
append_env GEONEMO_TELEMETRY_POSTGRES_RUNTIME_PASSWORD "$GEONEMO_TELEMETRY_POSTGRES_RUNTIME_PASSWORD"
append_env GEONEMO_AGENTS_POSTGRES_MIGRATOR_PASSWORD "$GEONEMO_AGENTS_POSTGRES_MIGRATOR_PASSWORD"
append_env GEONEMO_AGENTS_POSTGRES_RUNTIME_PASSWORD "$GEONEMO_AGENTS_POSTGRES_RUNTIME_PASSWORD"
# The access records' own login (decision P217): its own secret, so the toolkit's API
# process, which reads only the access records, holds no agents database credential.
append_env GEONEMO_ACCESS_POSTGRES_RUNTIME_PASSWORD "$GEONEMO_ACCESS_POSTGRES_RUNTIME_PASSWORD"
# Production is one trusted Services environment. Keep the tools database and
# roles distinct, but do not create redundant CI secrets for processes that
# already share the Services runtime and migration credential boundary.
append_env GEONEMO_TOOLS_POSTGRES_MIGRATOR_PASSWORD "$GEONEMO_AGENTS_POSTGRES_MIGRATOR_PASSWORD"
append_env GEONEMO_TOOLS_POSTGRES_RUNTIME_PASSWORD "$GEONEMO_AGENTS_POSTGRES_RUNTIME_PASSWORD"
append_env GEONEMO_AGENT_PROTECTED_CI_TOKEN "$GEONEMO_AGENT_PROTECTED_CI_TOKEN"
append_env GEONEMO_AGENT_DEFAULT_BRANCH "$CI_DEFAULT_BRANCH"
append_env GEONEMO_DOCKER_GID "$AGENT_DOCKER_GID"
append_env GEONEMO_AGENT_REGISTRY_AUTH_FILE "$AGENT_REGISTRY_AUTH_FILE"

RELEASE_OVERLAY=
ROLLBACK_ENV=
ROLLBACK_OVERLAY=
compose() {
  set -- --profile agent-monitoring "$@"
  if [ "$RETRIEVAL_WORKER_REQUIRED" = 1 ]; then set -- --profile retrieval "$@"; fi
  if [ -n "$RELEASE_OVERLAY" ]; then set -- -f "$RELEASE_OVERLAY" "$@"; fi
  if [ "$CLAY_ENABLED" = 1 ]; then set -- -f "$CLAY_COMPOSE" "$@"; fi
  # COMPOSE_FILES is one -f or path per line; word splitting keeps each whole.
  # shellcheck disable=SC2086
  docker compose --env-file "$ENV_FILE" $COMPOSE_FILES "$@"
}

rollback_s1_release() {
  [ -n "$ROLLBACK_ENV" ] || return 1
  compose stop services-api agent-service-api monitoring-api services-mcp retrieval-worker \
    gkb-worker gkb-maintenance health-monitor telemetry-retention agent-controller agent-monitor \
    vessel-controller console nemo-platform || return 1
  python3 packs/maritime/scripts/s1_release.py stop-rollback-workers \
    --snapshot artifacts/deployment/s1-previous-images.json \
    --output artifacts/deployment/s1-rollback-workers.json || return 1
  ENV_FILE=$ROLLBACK_ENV
  RELEASE_OVERLAY=$ROLLBACK_OVERLAY
  # Compose gives exported CI variables precedence over its env file.
  unset GEONEMO_VESSEL_DETECTION_S1_ENABLED GEONEMO_VESSEL_S1_WORKER_IMAGE \
    GEONEMO_VESSEL_S1_LICENSE_APPROVED GEONEMO_VESSEL_S1_AZIMUTH_NOISE_ACCEPTED \
    GEONEMO_VESSEL_S2_WORKER_IMAGE GEONEMO_SERVICES_GIT_SHA
  # Rollback is armed only after exact program/dependency compatibility checks.
  # A changed schema/migration program never restores older application images.
  compose up -d --wait postgres phoenix nemo-platform \
    services-api agent-service-api monitoring-api services-mcp gkb-worker gkb-maintenance \
    health-monitor telemetry-retention agent-controller agent-monitor dcgm-exporter \
    vessel-controller console || return 1
  echo 'S1 disabled; prior production image digests restored.' >&2
}

diagnostics() {
  status=$?
  if [ "$status" -ne 0 ]; then
    echo "Production deployment failed; recent bounded diagnostics follow." >&2
    compose ps >&2 || true
    compose logs --tail=120 \
      services-api agent-service-api monitoring-api services-mcp console postgres phoenix \
      gkb-worker gkb-maintenance health-monitor telemetry-retention \
      nemo-platform agent-controller agent-monitor dcgm-exporter vessel-controller >&2 || true
    if [ "$LIVE_ROLLOUT" = 1 ] && [ -f artifacts/deployment/live-rollout.json ]; then
      python3 deploy/production/live_services_rollout.py --rollback \
        --config "$LIVE_ROLLOUT_CONFIG" --sha "$CI_COMMIT_SHA" \
        --output artifacts/deployment/live-rollout.json \
        || echo 'Live route restoration requires host-local inspection.' >&2
    elif [ -n "$ROLLBACK_ENV" ]; then
      rollback_s1_release || echo 'S1 rollback did not complete; host-local recovery is required.' >&2
    fi
  fi
  rm -f -- "$ENV_FILE" "$DEPLOYMENT_ENV_FILE"
  rm -f -- "$LIVE_ROLLOUT_CONFIG" "$REVIEWED_INGRESS_TEMPLATE" "$ROLLBACK_ENV" "$ROLLBACK_OVERLAY" \
    "$RELEASE_OVERLAY" "${DEPLOYMENT_CHECK_FILE:-}"
  exit "$status"
}

# Readiness and failure handling apply to cold starts and live upgrades.
wait_for_http() {
  service_name=$1
  url=$2
  attempts=${3:-60}
  for attempt in $(seq 1 "$attempts"); do
    if curl --connect-timeout 2 --max-time 5 -fsS "$url" >/dev/null; then
      return 0
    fi
    sleep 2
  done
  fail "$service_name did not become ready at $url"
}

wait_for_forwarded() {
  service_name=$1
  url=$2
  attempts=${3:-60}
  for attempt in $(seq 1 "$attempts"); do
    code=$(curl --connect-timeout 2 --max-time 5 -s -o /dev/null -w '%{http_code}' "$url") \
      || code=000
    # Any answer below 500 (401 without credentials) reached the process. A 5xx, or no
    # answer, means it is not ready yet.
    case "$code" in
      000 | 5??) sleep 2 ;;
      *) return 0 ;;
    esac
  done
  fail "$service_name did not answer through services-api at $url"
}

# A retry of an older successful pipeline must never roll production backward
# across roll-forward migrations. Verify this job still represents main's tip.
: "${CI_REPOSITORY_URL:?CI_REPOSITORY_URL is required}"
verify_current_tip() {
  default_branch_ref=$(git ls-remote --exit-code "$CI_REPOSITORY_URL" \
    "refs/heads/${CI_DEFAULT_BRANCH}") \
    || fail "could not verify the current default-branch tip"
  set -- $default_branch_ref
  [ "$#" -eq 2 ] && [ "$2" = "refs/heads/${CI_DEFAULT_BRANCH}" ] \
    || fail "default-branch response was malformed"
  default_branch_sha=$1
  case "$default_branch_sha" in
    *[!0-9a-f]*) fail "default-branch response contained an invalid commit ID" ;;
  esac
  [ "${#default_branch_sha}" -eq 40 ] \
    || fail "default-branch response contained an invalid commit ID"
  [ "$default_branch_sha" = "$CI_COMMIT_SHA" ] \
    || fail "this pipeline is stale; default branch now points at $default_branch_sha"
}
verify_current_tip

compose config --quiet
compose pull services-api services-mcp console postgres phoenix nemo-platform web-ingress
compose pull dcgm-exporter
# Validate the collector contract inside the exact digest-pinned image through
# the host daemon. No runner or host filesystem path is involved.
docker run --rm --network none --read-only \
  --entrypoint /bin/sh "$DCGM_EXPORTER_IMAGE" \
  -c 'set -eu
metrics=/etc/dcgm-exporter/default-counters.csv
test -f "$metrics"
for field in \
  DCGM_FI_DEV_GPU_UTIL \
  DCGM_FI_DEV_FB_USED \
  DCGM_FI_DEV_POWER_USAGE \
  DCGM_FI_DEV_GPU_TEMP \
  DCGM_FI_DEV_XID_ERRORS
do
  grep -q "^${field}," "$metrics"
done' \
  || fail "pinned DCGM Exporter image lacks required collector metrics"
# Prove the exact Platform image can reach NVML through the host's NVIDIA
# Container Toolkit before changing any running production service.
docker run --rm --network none --read-only --gpus all --runtime nvidia \
  --entrypoint python "$GEONEMO_NEMO_PLATFORM_IMAGE" \
  -c 'import pynvml
pynvml.nvmlInit()
try:
    raise SystemExit(0 if pynvml.nvmlDeviceGetCount() > 0 else 1)
finally:
    pynvml.nvmlShutdown()' \
  || fail "NVIDIA Container Toolkit did not expose a host GPU to NeMo Platform"
# Preserve stable live routes in the on-host template across ingress restarts.
REVIEWED_INGRESS_TEMPLATE=$(mktemp /tmp/geonemo-ingress-template.XXXXXX)
if [ -n "$(docker ps -q --filter label=com.docker.compose.project=geonemo-services-production \
  --filter label=com.docker.compose.service=services-live)" ]; then
  sed 's@http://services-api:8000@http://services-live:8000@g;s@http://services-mcp:8200@http://services-live:8200@g;s@http://console:3100@http://services-live:3100@g' \
    "$DEPLOY_DIR/production/nginx.production.conf.template" > "$REVIEWED_INGRESS_TEMPLATE"
else
  cat "$DEPLOY_DIR/production/nginx.production.conf.template" > "$REVIEWED_INGRESS_TEMPLATE"
fi
# The CI checkout is not a host-daemon bind source. Install the reviewed public
# nginx template atomically beside the private host TLS files, using their owner.
docker run --rm -i --network none --read-only \
  --user "${GEONEMO_TLS_UID}:${GEONEMO_TLS_GID}" --cap-drop ALL \
  --security-opt no-new-privileges \
  --mount "type=bind,src=${GEONEMO_TLS_KEY_FILE%/*},dst=/run/ingress-config" \
  --entrypoint python "$GEONEMO_SERVICES_IMAGE" -c '
import os, pathlib, sys, tempfile
root = pathlib.Path("/run/ingress-config")
content = sys.stdin.buffer.read(65537)
if not content or len(content) > 65536:
    raise SystemExit("nginx template must be bounded and nonempty")
fd, name = tempfile.mkstemp(prefix=".nginx-", dir=root)
try:
    with os.fdopen(fd, "wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(name, root / "nginx.production.conf.template")
finally:
    if os.path.exists(name):
        os.unlink(name)
' < "$REVIEWED_INGRESS_TEMPLATE" \
  || fail "could not install the reviewed host ingress configuration"
# The Docker executor's checkout filesystem is private to the CI container,
# while bind mounts are resolved by the host daemon. Validate the persistent
# host path from that daemon's perspective without printing its credentials.
docker run --rm --network none --read-only --user 0:0 \
  --entrypoint python \
  --volume "${AGENT_REGISTRY_AUTH_FILE}:/run/geonemo-registry/config.json:ro" \
  "$GEONEMO_SERVICES_IMAGE" \
  -c 'import json, sys
config = json.load(open("/run/geonemo-registry/config.json", encoding="utf-8"))
raise SystemExit(0 if sys.argv[1] in config.get("auths", {}) else 1)' \
  "$registry_host" \
  || fail "host Docker config is unreadable or has no credentials for $registry_host"

# Explicit names must be absent or already owned by this Compose project. This
# prevents silently attaching unrelated state before the legacy outage begins.
for production_volume in \
  geonemo-services-production-postgres \
  geonemo-services-production-phoenix \
  geonemo-services-production-state \
  geonemo-services-production-health \
  geonemo-services-production-gkb \
  geonemo-services-production-media \
  geonemo-services-production-nemo-platform \
  geonemo-services-production-nemo-jobs \
  geonemo-services-production-agent-monitor
do
  if docker volume inspect "$production_volume" >/dev/null 2>&1; then
    resource_owner=$(docker volume inspect --format \
      '{{ index .Labels "com.docker.compose.project" }}' "$production_volume")
    [ "$resource_owner" = "$COMPOSE_PROJECT_NAME" ] \
      || fail "volume $production_volume is not owned by $COMPOSE_PROJECT_NAME"
  fi
done
if docker network inspect geonemo-services-production-backend >/dev/null 2>&1; then
  resource_owner=$(docker network inspect --format \
    '{{ index .Labels "com.docker.compose.project" }}' \
    geonemo-services-production-backend)
  [ "$resource_owner" = "$COMPOSE_PROJECT_NAME" ] \
    || fail "production backend network is not owned by $COMPOSE_PROJECT_NAME"
fi
if docker network inspect geonemo-services-production-agent-runtime >/dev/null 2>&1; then
  resource_owner=$(docker network inspect --format \
    '{{ index .Labels "com.docker.compose.project" }}' \
    geonemo-services-production-agent-runtime)
  [ "$resource_owner" = "$COMPOSE_PROJECT_NAME" ] \
    || fail "production agent runtime network is not owned by $COMPOSE_PROJECT_NAME"
fi

# Fail before stopping Playground when a third-party container owns any port
# that the replacement must publish. Existing Playground and Services containers
# are expected owners during a replacement or an in-place Services upgrade.
# A short-lived unrelated container may disappear between listing and inspection.
# The helper admits disappearance only after an exact NotFound and a successful
# fresh full-ID listing, and otherwise fails closed on inspection/daemon errors.
container_ports=$(python3 deploy/production/deployment_container_ports.py)

# Console and API reclaim the legacy application ports. A running Playground or
# Services container is an expected temporary owner and is stopped below. When
# neither approved project owns a target, prove that no non-container listener
# can block the replacement after the current application is quiesced.
for target_port in 443 3000 8000 8200 18000 18200 13000; do
  approved_container_owner=$(printf '%s\n' "$container_ports" | jq --arg port "$target_port" '
    [.[] | select(.project == "agent-harness" or .project == "geonemo-services-production")
      | .ports[] | select(. == $port)] | length')
  if [ "$approved_container_owner" -eq 0 ]; then
    # Host networking retains the host's privileged-port policy. Give only this
    # short-lived socket probe permission to bind 443; the ingress stays non-root.
    docker run --rm --network host --user 0 --cap-drop ALL --cap-add NET_BIND_SERVICE \
      --read-only --security-opt no-new-privileges \
      --entrypoint python "$GEONEMO_SERVICES_IMAGE" -c '
import socket
import sys
sock = socket.socket()
try:
    sock.bind(("0.0.0.0", int(sys.argv[1])))
finally:
    sock.close()
' "$target_port" || fail "replacement port $target_port is already in use"
  fi
done

# Docker's bind syntax fails when the source is absent. The runtime image runs
# as UID/GID 10001, so this also checks access as the actual service identity.
docker run --rm --entrypoint sh \
  --mount "type=bind,src=${GKB_ROOT},dst=/var/lib/geonemo/gkb" \
  "$GEONEMO_SERVICES_IMAGE" \
  -c 'test -r /var/lib/geonemo/gkb && test -w /var/lib/geonemo/gkb' \
  || fail "the provisioned GKB root is not readable and writable by service UID 10001"

docker run --rm --entrypoint sh \
  --mount "type=bind,src=${MEDIA_ROOT},dst=/storage,readonly" \
  "$GEONEMO_SERVICES_IMAGE" \
  -c 'test -r /storage && test ! -w /storage' \
  || fail "the approved /storage media root is not readable and read-only for service UID 10001"

# The image must install every part and provider of the parts list, and load this very
# list, before anything changes (decision P138). The list arrives on standard input, so
# the image's user needs no access to the checkout.
mkdir -p artifacts/deployment
docker run --rm -i --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges:true \
  "$GEONEMO_SERVICES_IMAGE" geonemo-services parts check --file - \
  < "$DEPLOY_DIR/production/parts.yaml" > artifacts/deployment/parts-check.json \
  || fail "the image does not install the parts list's parts and providers"

# Capture a bounded, non-secret inventory before stopping the legacy runtime.
# Container environment and inspect payloads are deliberately excluded because
# they can contain provider and database credentials.
mkdir -p artifacts/deployment
docker ps -a --filter label=com.docker.compose.project=agent-harness \
  --format '{{json .}}' > artifacts/deployment/legacy-containers.jsonl
legacy_ids=$(docker ps -aq --filter label=com.docker.compose.project=agent-harness)
if [ -n "$legacy_ids" ]; then
  : > artifacts/deployment/legacy-mounts.jsonl
  for legacy_id in $legacy_ids; do
    docker inspect "$legacy_id" \
      | jq -c '.[0] | {id: .Id, name: .Name, image: .Config.Image, mounts: .Mounts}' \
      >> artifacts/deployment/legacy-mounts.jsonl
  done
fi

# Existing installations use staged, compatible application generations. Keep
# stable infrastructure and legacy bridge endpoints available for active agents.
current_api_id=$(docker ps -aq \
  --filter label=com.docker.compose.project=geonemo-services-production \
  --filter label=com.geonemo.rollout.role=services-api)
if [ -z "$current_api_id" ]; then
  current_api_id=$(compose ps -q services-api services-live)
fi
# Pulls and host preflights can take time. Recheck immediately before the first
# service mutation so a newer merge cannot leave this job knowingly stale.
verify_current_tip

# From this point onward failure diagnostics include bounded production logs.
trap diagnostics EXIT

if [ "$CLAY_ENABLED" = 1 ] && [ -z "$current_api_id" ]; then
  fail "Clay activation requires an existing reviewed production Services/Platform deployment"
fi
if [ -n "$current_api_id" ]; then
  LIVE_ROLLOUT=1
  LIVE_ROLLOUT_CONFIG=$(mktemp /tmp/geonemo-live-base.XXXXXX)
  LIVE_EXECUTION_CONFIG=$(mktemp /tmp/geonemo-live-execution.XXXXXX)
  DEPLOYMENT_CHECK_FILE=$(mktemp /tmp/geonemo-deployment-check.XXXXXX)
  # Render before adding the execution overlay; it contains secrets and is
  # removed by diagnostics/cleanup, never uploaded as a deployment artifact.
  compose --profile administration config --format json > "$LIVE_ROLLOUT_CONFIG"
  if [ "$CLAY_ENABLED" = 1 ]; then
    # Prepare the stable private backend before starting a serving generation.
    compose pull clay local-gateway
    compose run --rm --no-deps services-api python /app/scripts/preflight-clay-products.py \
      --collection "$GEONEMO_CLAY_CANARY_COLLECTION" \
      --record-id "$GEONEMO_CLAY_CANARY_RECORD_ID" \
      > artifacts/deployment/clay-product-preflight.json
    CLAY_BACKEND_DIR=$(mktemp -d /tmp/geonemo-clay-backend.XXXXXX)
    CLAY_BACKEND_RECEIPT=$CLAY_BACKEND_DIR/receipt.json
    set --
    if [ "$CLAY_ACTIVATION" = 1 ]; then set -- --activate; fi
    python3 deploy/production/clay_production.py --gpu-activation --config "$LIVE_ROLLOUT_CONFIG" \
      --receipt "$CLAY_BACKEND_RECEIPT" "$@"
  fi
  RELEASE_OVERLAY=$LIVE_EXECUTION_CONFIG
  set --
  if [ "$CLAY_ACTIVATION" = 1 ]; then set -- --clay-activation; fi
  python3 deploy/production/live_services_rollout.py \
    --gpu-activation \
    --config "$LIVE_ROLLOUT_CONFIG" --sha "$CI_COMMIT_SHA" \
    --execution-config "$LIVE_EXECUTION_CONFIG" --check-tokens "$DEPLOYMENT_CHECK_FILE" \
    --output artifacts/deployment/live-rollout.json "$@"
  SERVICES_API_ROLE=$(jq -er '.names["services-api"]' artifacts/deployment/live-rollout.json)
  SERVICES_MCP_ROLE=$(jq -er '.names["services-mcp"]' artifacts/deployment/live-rollout.json)
  GEONEMO_DEPLOYMENT_API_TOKEN=$(jq -er '.api.token' "$DEPLOYMENT_CHECK_FILE")
  GEONEMO_DEPLOYMENT_MCP_TOKEN=$(jq -er '.mcp.token' "$DEPLOYMENT_CHECK_FILE")
  rm -f -- "$DEPLOYMENT_CHECK_FILE"
  API_CHECK_ENDPOINT=http://127.0.0.1:18000
  MCP_CHECK_ENDPOINT=http://127.0.0.1:18200
  CONSOLE_CHECK_ENDPOINT=http://127.0.0.1:13000
else
# Preserve automatic S1 rollback for compatible updates without binding normal
# delivery to an old acceptance manifest. First deployments and changed durable
# programs/dependencies proceed with rollback disarmed and bounded diagnostics.
ROLLBACK_SETTINGS_COMPATIBLE=1
for migration_override in \
  GEONEMO_SERVICES_CONFIG GEONEMO_EXTENSION_REGISTRY_ROOT \
  GEONEMO_STATE_ROOT GEONEMO_GKB_ROOT \
  GEONEMO_EMBEDDING_MODELS_FILE \
  GEONEMO_AGENT_MONITORING_RETENTION_DAYS \
  GEONEMO_GKB_DATABASE_URL GEONEMO_CATALOG_DATABASE_URL \
  GEONEMO_TELEMETRY_DATABASE_URL GEONEMO_AGENTS_DATABASE_URL GEONEMO_TOOLS_DATABASE_URL \
  GEONEMO_GKB_MIGRATION_DATABASE_URL GEONEMO_CATALOG_MIGRATION_DATABASE_URL \
  GEONEMO_TELEMETRY_MIGRATION_DATABASE_URL GEONEMO_AGENTS_MIGRATION_DATABASE_URL \
  GEONEMO_TOOLS_MIGRATION_DATABASE_URL \
  GEONEMO_GKB_POSTGRES_DB GEONEMO_CATALOG_POSTGRES_DB \
  GEONEMO_TELEMETRY_POSTGRES_DB GEONEMO_AGENTS_POSTGRES_DB GEONEMO_TOOLS_POSTGRES_DB
do
  eval "migration_override_is_set=\${$migration_override+x}"
  if [ -n "$migration_override_is_set" ]; then
    ROLLBACK_SETTINGS_COMPATIBLE=0
  fi
done
if [ "$VESSEL_S1_ENABLED" = 1 ] && [ "$VESSEL_S2_ENABLED" = 1 ] \
  && [ "$ROLLBACK_SETTINGS_COMPATIBLE" = 1 ]; then
  if python3 packs/maritime/scripts/s1_release.py capture-rollback \
      --output artifacts/deployment/s1-previous-images.json \
    && python3 packs/maritime/scripts/s1_release.py rollback-compatibility \
      --snapshot artifacts/deployment/s1-previous-images.json \
      --registry "$CI_REGISTRY_IMAGE" --main-sha "$CI_COMMIT_SHA" \
      --worker-image "$GEONEMO_VESSEL_S1_WORKER_IMAGE" \
      --output artifacts/deployment/s1-rollback-compatibility.json \
    && jq -e '.status == "compatible"' artifacts/deployment/s1-rollback-compatibility.json >/dev/null; then
    ROLLBACK_ENV=/tmp/geonemo-s1-previous-production.env
    ROLLBACK_OVERLAY=/tmp/geonemo-s1-previous-production-images.json
    python3 packs/maritime/scripts/s1_release.py prepare-rollback \
      --snapshot artifacts/deployment/s1-previous-images.json --environment "$ENV_FILE" \
      --output "$ROLLBACK_ENV"
    python3 packs/maritime/scripts/s1_release.py image-overlay --images artifacts/deployment/s1-previous-images.json \
      --output "$ROLLBACK_OVERLAY"
  else
    echo 'Automatic S1 rollback unavailable or incompatible; failures require host-local recovery.' >&2
  fi
elif [ "$VESSEL_S1_ENABLED" = 1 ]; then
  echo 'Automatic S1 rollback disarmed for configuration overrides or unavailable S2 fallback; failures require host-local recovery.' >&2
fi

# Cold-start rollback compatibility checks can take time; recheck their tip
# immediately before the first mutation as well.
verify_current_tip
if [ -n "$legacy_ids" ]; then
  echo "Stopping the deprecated Agent Playground runtime before replacement."
  docker stop --time 60 $legacy_ids >/dev/null
fi
[ -z "$(docker ps -q --filter label=com.docker.compose.project=agent-harness)" ] \
  || fail "one or more Agent Playground containers remained running"

# During an in-place upgrade, quiesce every existing reader/writer before
# replacing dependencies or applying roll-forward schema migrations.
current_application_ids=$(compose ps -q services-api agent-service-api monitoring-api \
  services-mcp gkb-worker gkb-maintenance health-monitor telemetry-retention agent-controller \
  agent-monitor dcgm-exporter vessel-controller console)
if [ -n "$current_application_ids" ]; then
  compose stop services-api agent-service-api monitoring-api services-mcp retrieval-worker \
    gkb-worker gkb-maintenance health-monitor telemetry-retention agent-controller \
    agent-monitor dcgm-exporter vessel-controller console
fi

compose up -d postgres phoenix

# An older Phoenix container can have a manually attached runtime endpoint
# without Compose's service alias. Compose does not repair aliases on unchanged
# containers. Recreate only that service when needed; its named volume survives.
phoenix_container_id=$(compose ps -q phoenix)
if ! docker inspect "$phoenix_container_id" | jq -e \
  '((.[0].NetworkSettings.Networks["geonemo-services-production-agent-runtime"].Aliases // []) | index("phoenix")) != null' \
  >/dev/null; then
  compose up -d --no-deps --force-recreate phoenix
fi

for attempt in $(seq 1 60); do
  if compose exec -T postgres pg_isready -U geonemo_admin -d postgres >/dev/null 2>&1; then
    postgres_ready=1
    break
  fi
  sleep 2
done
[ "${postgres_ready:-0}" = 1 ] || fail "PostgreSQL did not become ready"
# The image initialization hook is deliberately idempotent. Re-run it during
# upgrades so a new service domain (for example geonemo_agents) is provisioned
# in an existing production PostgreSQL volume before its schema migration.
compose exec -T postgres /docker-entrypoint-initdb.d/01-service-databases.sh
wait_for_http phoenix http://127.0.0.1:6006/
docker run --rm --network geonemo-services-production-agent-runtime \
  --user 10001:10001 --cap-drop ALL --security-opt no-new-privileges:true \
  "$GEONEMO_SERVICES_IMAGE" python /app/scripts/check-runtime-telemetry.py \
  --otlp-endpoint http://phoenix:4317 --phoenix-endpoint http://phoenix:6006 \
  --project "${GEONEMO_AGENT_PHOENIX_PROJECT:-default}" \
  > artifacts/deployment/runtime-telemetry.json
jq -e '.status == "ready" and .span_count > 0' artifacts/deployment/runtime-telemetry.json \
  >/dev/null || fail "runtime telemetry did not reach Phoenix"

# Migrations remain an explicit administration process and finish before any
# continuously running service process receives traffic.
compose --profile administration run --rm --no-deps database-admin \
  geonemo-services database migrate | tee /tmp/geonemo-services-migration.json
jq -e '.applied == ["gkb", "catalog", "telemetry", "agents", "tools"]' \
  /tmp/geonemo-services-migration.json >/dev/null
# Layer registry DDL is idempotent and runs only for an enabled installation,
# with the catalog migration role, before any service process receives traffic.
if [ "$COLLECTION_LAYERS_ENABLED" = 1 ]; then
  compose --profile administration run --rm --no-deps database-admin \
    geonemo-services database migrate-layers | tee /tmp/geonemo-services-layer-migration.json
  jq -e '.applied == ["collection-layers"]' \
    /tmp/geonemo-services-layer-migration.json >/dev/null \
    || fail "collection layer migration did not complete"
fi

# Mint separate, one-hour check audiences through host-local administration on
# every deployment. Captured values never enter Compose, artifacts or CI logs.
DEPLOYMENT_CHECK_FILE=$(mktemp /tmp/geonemo-deployment-check.XXXXXX)
compose --profile administration run --rm --no-deps database-admin \
  geonemo-services access issue-deployment-check --publication > "$DEPLOYMENT_CHECK_FILE"
GEONEMO_DEPLOYMENT_API_TOKEN=$(jq -er '.api.token' "$DEPLOYMENT_CHECK_FILE")
GEONEMO_DEPLOYMENT_MCP_TOKEN=$(jq -er '.mcp.token' "$DEPLOYMENT_CHECK_FILE")
required_value GEONEMO_DEPLOYMENT_API_TOKEN
required_value GEONEMO_DEPLOYMENT_MCP_TOKEN
rm -f -- "$DEPLOYMENT_CHECK_FILE"

# A newly created named volume is owned by root. Initialize only its root so
# the non-root vessel controller can create bounded per-job staging trees.
compose run --rm --no-deps --user root vessel-controller \
  chown geonemo:geonemo /var/lib/geonemo-vessel-jobs

# Validate authoritative representative products before an enabled controller
# can claim work. This performs catalog/media reads only and submits no jobs.
if [ "$VESSEL_ENABLED" = 1 ]; then
  set --
  if [ "$VESSEL_S1_ENABLED" = 1 ]; then
    set -- "$@" \
      --s1-collection "$GEONEMO_VESSEL_S1_CANARY_COLLECTION" \
      --s1-record-id "$GEONEMO_VESSEL_S1_CANARY_RECORD_ID"
  fi
  if [ "$VESSEL_S2_ENABLED" = 1 ]; then
    set -- "$@" \
      --s2-collection "$GEONEMO_VESSEL_S2_CANARY_COLLECTION" \
      --s2-record-id "$GEONEMO_VESSEL_S2_CANARY_RECORD_ID"
  fi
  compose run --rm --no-deps vessel-controller \
    python /app/scripts/preflight-vessel-products.py "$@" \
    | tee artifacts/deployment/vessel-product-preflight.json
  jq -e '.status == "ready" and .mutations == 0 and .jobs_submitted == 0' \
    artifacts/deployment/vessel-product-preflight.json >/dev/null \
    || fail "representative vessel product preflight failed"
fi

fi

MONITOR_GATE_FROM=$(date -u '+%Y-%m-%dT%H:%M:%SZ')
if [ "$LIVE_ROLLOUT" = 0 ]; then
compose up -d \
  services-api agent-service-api monitoring-api services-mcp gkb-worker gkb-maintenance \
  health-monitor telemetry-retention nemo-platform agent-controller dcgm-exporter agent-monitor \
  vessel-controller console web-ingress
if [ "$RETRIEVAL_WORKER_REQUIRED" = 1 ]; then compose up -d retrieval-worker; fi
fi

wait_for_http services-api ${API_CHECK_ENDPOINT}/v1/health/live 90
# services-api forwards the agent service's and monitoring's paths to their own processes
# (phase 7, #94). A 502 means a process is unreachable; any other status means it answered.
wait_for_forwarded agent-service-api ${API_CHECK_ENDPOINT}/v1/agents 90
wait_for_forwarded monitoring-api ${API_CHECK_ENDPOINT}/v1/agent-monitoring 90
wait_for_http services-mcp ${MCP_CHECK_ENDPOINT}/readyz 90
wait_for_http services-mcp-public ${MCP_CHECK_ENDPOINT}/readyz 30
curl -fsS ${MCP_CHECK_ENDPOINT}/catalogz \
  | jq -e \
    '.status == "ready"' >/dev/null
wait_for_http console ${CONSOLE_CHECK_ENDPOINT}/api/config 60
curl -fsS ${CONSOLE_CHECK_ENDPOINT}/api/services/v1/status/gpus \
  > artifacts/deployment/gpu-status.json
python3 deploy/production/check-production-gpu-status.py artifacts/deployment/gpu-status.json \
  --canary-plan > artifacts/deployment/gpu-canary-plan.json
clay_canary_allowed=$(jq -er '.clay | tostring' artifacts/deployment/gpu-canary-plan.json)
vessel_canaries_allowed=$(jq -er '.vessel | tostring' artifacts/deployment/gpu-canary-plan.json)
if [ "$VESSEL_ENABLED" = 1 ] && [ "$vessel_canaries_allowed" = true ]; then
  set --
  if [ "$VESSEL_S1_ENABLED" = 1 ]; then set -- "$@" --sensor S1; fi
  if [ "$VESSEL_S2_ENABLED" = 1 ]; then set -- "$@" --sensor S2; fi
  # Feed reviewed code to the existing Platform: use its actual admitted digests
  # and registry credentials even when the serving rollout retains older workers.
  # This image preparation budget is separate from Platform's short job-start deadline.
  compose exec -T nemo-platform python - --timeout-seconds 1800 "$@" \
    < packs/maritime/scripts/prepare-vessel-images.py > artifacts/deployment/vessel-images.json \
    || fail "vessel worker image preparation failed; see bounded progress diagnostics"
  jq -e '.status == "ready"' artifacts/deployment/vessel-images.json >/dev/null \
    || fail "vessel worker image preparation did not produce readiness evidence"
  verify_current_tip
fi
if [ "$CLAY_ENABLED" = 1 ] && [ "$clay_canary_allowed" = true ]; then
  compose exec -T -e GEONEMO_SERVICES_TOKEN="$GEONEMO_DEPLOYMENT_API_TOKEN" "$SERVICES_API_ROLE" \
    python /app/scripts/canary-production-clay.py \
      --services-url "http://127.0.0.1:8000" \
      --collection "$GEONEMO_CLAY_CANARY_COLLECTION" \
      --record-id "$GEONEMO_CLAY_CANARY_RECORD_ID" \
      --search-corpus "$GEONEMO_CLAY_CANARY_SEARCH_CORPUS" \
      > artifacts/deployment/clay-canary.json
  jq -e '.status == "passed"' artifacts/deployment/clay-canary.json >/dev/null \
    || fail "Clay production canary failed"
  # A full-scene Clay check may consume most of the one-hour check lifetime.
  # Give the existing ship-finding/publication checks fresh bounded audiences.
  DEPLOYMENT_CHECK_FILE=$(mktemp /tmp/geonemo-deployment-check.XXXXXX)
  compose exec -T "$SERVICES_API_ROLE" \
    geonemo-services access issue-deployment-check --publication > "$DEPLOYMENT_CHECK_FILE"
  GEONEMO_DEPLOYMENT_API_TOKEN=$(jq -er '.api.token' "$DEPLOYMENT_CHECK_FILE")
  GEONEMO_DEPLOYMENT_MCP_TOKEN=$(jq -er '.mcp.token' "$DEPLOYMENT_CHECK_FILE")
  required_value GEONEMO_DEPLOYMENT_API_TOKEN
  required_value GEONEMO_DEPLOYMENT_MCP_TOKEN
  rm -f -- "$DEPLOYMENT_CHECK_FILE"
elif [ "$CLAY_ENABLED" = 1 ]; then
  printf '%s\n' '{"status":"skipped","reason":"GPU admission disabled by operator"}' \
    > artifacts/deployment/clay-canary.json
fi
# Launch at most one canary per enabled sensor. Each worker still uses Platform's
# allocator. Operator-disabled capacity is recorded explicitly, never re-enabled.
s2_canary_pid=
s1_canary_pid=
if [ "$VESSEL_S2_ENABLED" = 1 ] && [ "$vessel_canaries_allowed" = true ]; then
  compose exec -T -e GEONEMO_MCP_TOKEN="$GEONEMO_DEPLOYMENT_MCP_TOKEN" "$SERVICES_MCP_ROLE" \
    python /app/scripts/canary-production-mcp.py \
      --endpoint http://127.0.0.1:8200/mcp \
      --collection "$GEONEMO_VESSEL_S2_CANARY_COLLECTION" \
      --record-id "$GEONEMO_VESSEL_S2_CANARY_RECORD_ID" \
      --deployment-sha "$CI_COMMIT_SHA" --deployment-job-id "$CI_JOB_ID" \
    > artifacts/deployment/production-mcp-canary.json &
  s2_canary_pid=$!
elif [ "$VESSEL_S2_ENABLED" = 1 ]; then
  printf '%s\n' '{"status":"skipped","reason":"GPU admission disabled by operator","sensor":"sentinel-2"}' \
    > artifacts/deployment/production-mcp-canary.json
fi
if [ "$VESSEL_S1_ENABLED" = 1 ] && [ "$vessel_canaries_allowed" = true ]; then
  compose exec -T -e GEONEMO_MCP_TOKEN="$GEONEMO_DEPLOYMENT_MCP_TOKEN" "$SERVICES_MCP_ROLE" \
    python /app/scripts/canary-production-mcp.py \
      --endpoint http://127.0.0.1:8200/mcp \
      --sensor sentinel-1 --all-results \
      --collection "$GEONEMO_VESSEL_S1_CANARY_COLLECTION" \
      --record-id "$GEONEMO_VESSEL_S1_CANARY_RECORD_ID" \
      --deployment-sha "$CI_COMMIT_SHA" --deployment-job-id "$CI_JOB_ID" \
    > artifacts/deployment/production-mcp-s1-canary.json &
  s1_canary_pid=$!
elif [ "$VESSEL_S1_ENABLED" = 1 ]; then
  printf '%s\n' '{"status":"skipped","reason":"GPU admission disabled by operator","sensor":"sentinel-1"}' \
    > artifacts/deployment/production-mcp-s1-canary.json
fi
# Collect both exit statuses before validating evidence or entering diagnostics
# and rollback. A failing sibling must not outlive service replacement.
s2_canary_status=0
s1_canary_status=0
if [ -n "$s2_canary_pid" ]; then
  if wait "$s2_canary_pid"; then :; else s2_canary_status=$?; fi
fi
if [ -n "$s1_canary_pid" ]; then
  if wait "$s1_canary_pid"; then :; else s1_canary_status=$?; fi
fi
canary_failure=
if [ -n "$s2_canary_pid" ]; then
  cat artifacts/deployment/production-mcp-canary.json
  if [ "$s2_canary_status" -ne 0 ] || ! jq -e \
    '.status == "passed" and .sensor == "sentinel-2"' \
    artifacts/deployment/production-mcp-canary.json >/dev/null; then
    canary_failure="production MCP Sentinel-2 visual-report canary failed"
    echo "$canary_failure (process exit $s2_canary_status)" >&2
  fi
fi
if [ -n "$s1_canary_pid" ]; then
  if [ "$s1_canary_status" -ne 0 ] || ! jq -e \
    '.status == "passed" and .sensor == "sentinel-1"
      and ((.visual_report.resources | length) >= 2)' \
    artifacts/deployment/production-mcp-s1-canary.json >/dev/null; then
    s1_failure="production MCP Sentinel-1 visual-report canary failed"
    echo "$s1_failure (process exit $s1_canary_status)" >&2
    canary_failure="${canary_failure:+${canary_failure}; }${s1_failure}"
  fi
fi
[ -z "$canary_failure" ] || fail "$canary_failure"
for attempt in $(seq 1 90); do
  status_code=$(curl --connect-timeout 2 --max-time 10 -sS \
    -o /tmp/geonemo-services-ready.json -w '%{http_code}' \
    ${API_CHECK_ENDPOINT}/v1/health/ready || true)
  if [ "$status_code" = 200 ] \
    && jq -e '.ready == true' /tmp/geonemo-services-ready.json >/dev/null; then
    break
  fi
  sleep 2
done
[ "${status_code:-}" = 200 ] || fail "the services API did not report ready"
jq -e '.ready == true' /tmp/geonemo-services-ready.json >/dev/null \
  || fail "the services API readiness payload was not ready"

# Monitoring degrades independently from API readiness, so require its private
# resource and process contracts explicitly before declaring production ready.
for attempt in $(seq 1 60); do
  if compose exec -T "$SERVICES_API_ROLE" python -c \
    "import urllib.request as u; data=u.urlopen('http://dcgm-exporter:9400/metrics', timeout=3).read(); raise SystemExit(0 if b'DCGM_FI_DEV_' in data else 1)" \
    >/dev/null 2>&1; then
    dcgm_ready=1
    break
  fi
  sleep 2
done
[ "${dcgm_ready:-0}" = 1 ] || fail "DCGM Exporter did not expose GPU metrics"

for attempt in $(seq 1 60); do
  if compose exec -T nemo-platform python -c \
    "import json; from datetime import UTC, datetime; d=json.load(open('/var/lib/geonemo/agent-monitor/workloads.json', encoding='utf-8')); observed=datetime.fromisoformat(str(d['observed_at']).replace('Z', '+00:00')); raise SystemExit(0 if d.get('schema_version') == 1 and isinstance(d.get('containers'), list) and (datetime.now(UTC)-observed).total_seconds() <= 45 else 1)" \
    >/dev/null 2>&1; then
    resource_snapshot_ready=1
    break
  fi
  sleep 2
done
[ "${resource_snapshot_ready:-0}" = 1 ] \
  || fail "NeMo Platform did not publish a fresh agent resource snapshot"

for attempt in $(seq 1 60); do
  if curl --connect-timeout 2 --max-time 5 -fsS \
    "${API_CHECK_ENDPOINT}/v1/telemetry/events?service_id=agent-monitor&event_type=service-heartbeat&from=${MONITOR_GATE_FROM}&limit=1" \
    | jq -e '.total >= 1 and .items[0].outcome == "ready"' >/dev/null; then
    agent_monitor_ready=1
    break
  fi
  sleep 2
done
[ "${agent_monitor_ready:-0}" = 1 ] \
  || fail "the agent monitor did not publish a process heartbeat"

if [ "$RETRIEVAL_WORKER_REQUIRED" = 1 ]; then
  for attempt in $(seq 1 60); do
    if curl --connect-timeout 2 --max-time 5 -fsS \
      "${API_CHECK_ENDPOINT}/v1/telemetry/events?service_id=retrieval-worker&event_type=service-heartbeat&from=${MONITOR_GATE_FROM}&limit=1" \
      | jq -e '.total >= 1 and .items[0].outcome == "ready"' >/dev/null; then
      retrieval_worker_ready=1
      break
    fi
    sleep 2
  done
  [ "${retrieval_worker_ready:-0}" = 1 ] \
    || fail "the retrieval worker did not publish a process heartbeat"
fi

curl -fsS ${API_CHECK_ENDPOINT}/v1/discovery \
  | jq -e \
    --arg phoenix "http://${PRODUCTION_HOST}:6006" \
    --arg otlp "http://${PRODUCTION_HOST}:4317" \
    --arg mcp "$GEONEMO_PUBLIC_MCP_ENDPOINT" \
    '.service == "geonemo-services"
      and .endpoints.mcp == $mcp
      and .endpoints.phoenix == $phoenix
      and .endpoints.otlp == $otlp
      and any(.capabilities[]; .name == "media" and .available == true)' >/dev/null

wait_for_http console ${CONSOLE_CHECK_ENDPOINT}/api/config 60
curl -fsS ${CONSOLE_CHECK_ENDPOINT}/api/config \
  | jq -e '.environment == "production"' >/dev/null
curl -fsS ${CONSOLE_CHECK_ENDPOINT}/api/services/v1/discovery \
  | jq -e '.service == "geonemo-services"' >/dev/null
# The deployment-check bearer deliberately has no gpu:manage permission. This
# verifies live observation through the browser proxy without granting control
# to CI or changing the operator's persisted enable/disable choices.
curl -fsS ${CONSOLE_CHECK_ENDPOINT}/api/services/v1/status/gpus \
  > artifacts/deployment/gpu-status.json
python3 deploy/production/check-production-gpu-status.py artifacts/deployment/gpu-status.json
curl -fsS ${CONSOLE_CHECK_ENDPOINT}/api/services/v1/console/mcp/catalog \
  | jq -e '.status == "ready" and (.resources | type == "array") and (.tools | type == "array")' >/dev/null

# Exercise the read-only contracts that back the new fleet and interaction
# surfaces through both the API and the browser-facing BFF. Repository-backed
# definition inventory is checked after the companion geonemo-agents catalog
# lands because that protected pipeline publishes the initial catalog to this
# freshly deployed synchronization endpoint.
curl -fsS "${API_CHECK_ENDPOINT}/v1/agents?limit=1" \
  | jq -e '.items | type == "array"' >/dev/null
curl -fsS ${API_CHECK_ENDPOINT}/v1/agent-definitions \
  | jq -e '.items | type == "array"' >/dev/null
curl -fsS ${API_CHECK_ENDPOINT}/v1/agent-monitoring \
  | jq -e '.items | type == "array"' >/dev/null
curl -fsS "${CONSOLE_CHECK_ENDPOINT}/api/services/v1/agents?limit=1" \
  | jq -e '.items | type == "array"' >/dev/null
curl -fsS ${CONSOLE_CHECK_ENDPOINT}/api/services/v1/agent-definitions \
  | jq -e '.items | type == "array"' >/dev/null
curl -fsS ${CONSOLE_CHECK_ENDPOINT}/api/services/v1/agent-monitoring \
  | jq -e '.items | type == "array"' >/dev/null

# Recording happens only after all readiness/canary gates. It does not delete
# images. A failed recording blocks optional cleanup without undoing deployment.
# Verify the persistent public HTTPS route with the approved corporate CA.
command curl --cacert "$GEONEMO_TLS_CA_FILE" -fsS --max-time 15 \
  "$GEONEMO_PUBLIC_CONSOLE_ENDPOINT/api/config" >/dev/null
command curl --cacert "$GEONEMO_TLS_CA_FILE" -fsS --max-time 15 \
  -H "Authorization: Bearer $GEONEMO_DEPLOYMENT_API_TOKEN" \
  "$GEONEMO_PUBLIC_SERVICES_ENDPOINT/v1/inference-gateways" >/dev/null

# Reconciliation is required before accepting a release, and shares the
# supervisor's host-volume lock with preparation, canaries and route rollback.
if [ "$LIVE_ROLLOUT" = 0 ]; then
  LIVE_ROLLOUT_CONFIG=$(mktemp /tmp/geonemo-live-base.XXXXXX)
  compose --profile administration config --format json > "$LIVE_ROLLOUT_CONFIG"
fi
python3 deploy/production/live_services_rollout.py --install-reconciler \
  --config "$LIVE_ROLLOUT_CONFIG" --sha "$CI_COMMIT_SHA" \
  --output artifacts/deployment/reconciler.json
if [ "$LIVE_ROLLOUT" = 1 ]; then
  python3 deploy/production/live_services_rollout.py --accept \
    --config "$LIVE_ROLLOUT_CONFIG" --sha "$CI_COMMIT_SHA" \
    --output artifacts/deployment/live-rollout.json
fi

if ! sh deploy/production/post-deploy-images.sh record; then
  echo "Image history could not be verified; post-deploy cleanup will skip." >&2
fi

echo "GeoNeMo Services ${CI_COMMIT_SHA} is ready on ${PRODUCTION_HOST}."


# The persistent reconciler records image ownership before retiring containers.
# It retries independently after streams and execution owners finish.
