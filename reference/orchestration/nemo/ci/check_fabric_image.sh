#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Exercise only an owned disposable container, with no external network or deployment scope.
set -eu
image=${1:?usage: check_fabric_image.sh IMAGE [PYTHON]}
python=${2:-python}
for proof in check_fabric_trace_context.py check_native_telemetry.py check_step_progress.py; do
  trace_check_container=$(docker create --network none \
    --label "com.geonemo.ci.job=${CI_PROJECT_ID:-local}-${CI_JOB_ID:-local}" \
    --tmpfs /tmp:rw,exec,nosuid,size=128m --entrypoint "$python" "$image" \
    /workspace/"$proof")
  trap 'docker rm -f "$trace_check_container" >/dev/null 2>&1 || true' EXIT
  docker cp "ci/$proof" "$trace_check_container:/workspace/"
  docker cp ci/fake_otlp.py "$trace_check_container:/workspace/"
  docker start -a "$trace_check_container"
  test "$(docker inspect --format '{{.State.ExitCode}}' "$trace_check_container")" = 0
  docker rm "$trace_check_container"
  trap - EXIT
done
