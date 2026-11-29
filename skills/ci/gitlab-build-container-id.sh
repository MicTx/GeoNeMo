#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eu

: "${CI_JOB_ID:?CI_JOB_ID is required}"

case "$CI_JOB_ID" in
  *[!0-9]*|'') echo "invalid CI job ID" >&2; exit 2 ;;
esac

build_container="$(
  docker ps --quiet --no-trunc \
    --filter "label=com.gitlab.gitlab-runner.job.id=$CI_JOB_ID" \
    --filter "label=com.gitlab.gitlab-runner.type=build"
)"

case "$build_container" in
  ''|*'
'*)
    echo "expected exactly one GitLab build container for job $CI_JOB_ID" >&2
    exit 2
    ;;
esac
case "$build_container" in
  *[!0-9a-f]*) echo "invalid GitLab build container ID" >&2; exit 2 ;;
esac
test "${#build_container}" -eq 64 || {
  echo "invalid GitLab build container ID" >&2
  exit 2
}

printf '%s\n' "$build_container"
