#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Resolve the exact running build container on the local Docker executor.
set -eu
: "${CI_JOB_ID:?}" "${CI_PROJECT_ID:?}"
case "$CI_JOB_ID:$CI_PROJECT_ID" in *[!0-9:]*|:*|*:) exit 2 ;; esac
export DOCKER_HOST=unix:///var/run/docker.sock
unset DOCKER_CONTEXT DOCKER_TLS_VERIFY DOCKER_CERT_PATH
# Runner hostnames omit the randomized suffix and container type used in Docker
# names. Job/project/type labels identify the build container without guessing.
container_ids=$(docker ps --quiet --no-trunc \
  --filter "label=com.gitlab.gitlab-runner.job.id=$CI_JOB_ID" \
  --filter "label=com.gitlab.gitlab-runner.project.id=$CI_PROJECT_ID" \
  --filter label=com.gitlab.gitlab-runner.managed=true \
  --filter label=com.gitlab.gitlab-runner.type=build)
set -f
set -- $container_ids
if [ "$#" -ne 1 ]; then
  echo 'Expected exactly one running GitLab build container for this job and project.' >&2
  exit 2
fi
ci_container_id=$1
case "$ci_container_id" in *[!0-9a-f]*) exit 2 ;; esac
[ "${#ci_container_id}" -eq 64 ] || exit 2
identity=$(docker inspect --format \
  '{{.Id}} {{.State.Running}} {{index .Config.Labels "com.gitlab.gitlab-runner.job.id"}} {{index .Config.Labels "com.gitlab.gitlab-runner.project.id"}} {{index .Config.Labels "com.gitlab.gitlab-runner.managed"}} {{index .Config.Labels "com.gitlab.gitlab-runner.type"}}' \
  "$ci_container_id")
if [ "$identity" != "$ci_container_id true $CI_JOB_ID $CI_PROJECT_ID true build" ]; then
  echo 'GitLab build container identity changed or is incomplete.' >&2
  exit 2
fi
printf '%s\n' "$ci_container_id"
