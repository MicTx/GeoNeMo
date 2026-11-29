#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Shared state lives on the target Docker daemon, not in a runner checkout.
set -eu
export DOCKER_HOST=unix:///var/run/docker.sock
unset DOCKER_CONTEXT DOCKER_TLS_VERIFY DOCKER_CERT_PATH
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
volume=geonemo-ci-image-leases-v1
if docker volume inspect "$volume" >/dev/null 2>&1; then
  owner=$(docker volume inspect --format '{{index .Labels "com.geonemo.ci.state"}}' "$volume")
  [ "$owner" = v1 ] || { echo 'CI state volume ownership differs' >&2; exit 1; }
else
  docker volume create --label com.geonemo.ci.state=v1 "$volume" >/dev/null
fi
network=none
if [ "${1:-}" = sweep ]; then
  : "${GEONEMO_CI_SWEEP_TOKEN:?Read-only GitLab API token required for orphan recovery}"
  : "${CI_SERVER_URL:?The GitLab URL (https://...) is required for orphan recovery}"
  network=bridge
fi
# Same locked Python image as the shared agent runtime. No dependency installation.
helper=python:3.13.7-slim-bookworm@sha256:adafcc17694d715c905b4c7bebd96907a1fd5cf183395f0ebc4d3428bd22d92d
exec docker run --rm -i --network "$network" --read-only --user 0:0 \
  --cap-drop ALL --security-opt no-new-privileges:true \
  --label com.geonemo.ci.helper=v1 \
  --mount type=bind,src=/var/run/docker.sock,dst=/var/run/docker.sock \
  --mount "type=volume,src=$volume,dst=/state" \
  --env CI_PROJECT_ID --env CI_JOB_ID --env GEONEMO_CI_SWEEP_TOKEN --env CI_SERVER_URL \
  --env CI_COMMIT_BRANCH --env CI_DEFAULT_BRANCH --env CI_COMMIT_REF_PROTECTED \
  --entrypoint python "$helper" - "$@" < "$script_dir/image_lifecycle.py"
