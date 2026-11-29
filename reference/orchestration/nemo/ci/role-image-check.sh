#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eu
mode=${1:?snapshot or verify}
image=${2:?image}
owner="${CI_PROJECT_ID:-local}-${CI_JOB_ID:-local}"
if [ "$mode" = snapshot ]; then
  docker run --rm --network none --label "com.geonemo.ci.job=$owner" -i \
    --entrypoint /workspace/.venv/bin/python "$image" - --snapshot < ci/verify_role_image.py > "${3:?output}"
else
  key=${3:?agent directory key}
  container=$(docker create --network none --label "com.geonemo.ci.job=$owner" \
    --tmpfs /tmp:rw,exec,nosuid,size=128m --entrypoint /workspace/.venv/bin/python \
    "$image" /workspace/verify_role_image.py)
  trap 'docker rm -f "$container" >/dev/null 2>&1 || true' EXIT
  docker cp ci/verify_role_image.py "$container:/workspace/verify_role_image.py"
  # docker cp creates the transient fixture directory, rather than writing to the image.
  fixture=$(mktemp -d)
  mkdir -p "$fixture/canonical"
  cp ".build/releases/$key/agent.yaml" "$fixture/canonical/agent.yaml"
  cp .build/package-results/runtime-identity.json "$fixture/runtime-identity.json"
  docker image inspect --format '{{json .Config.Entrypoint}}' "$image" > "$fixture/launcher.json"
  chmod 755 "$fixture" "$fixture/canonical"
  chmod 644 "$fixture"/*.json "$fixture/canonical/agent.yaml"
  docker cp "$fixture/." "$container:/workspace/ci-role-inputs"
  rm -rf "$fixture"
  docker start -a "$container"
  test "$(docker inspect --format '{{.State.ExitCode}}' "$container")" = 0
  docker rm "$container"
  trap - EXIT
fi
