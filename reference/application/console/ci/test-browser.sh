#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Exercise the exact packaged Console image using a job-owned offline browser fixture.
set -eu
: "${CI_JOB_ID:?CI job identity required}"
case "$CI_JOB_ID" in *[!0-9]*|'') exit 1 ;; esac
project="geonemo-services-ci-$CI_JOB_ID"
export COMPOSE_PROJECT_NAME="$project"
. ci/server/reuse-image.sh
trap ci_image_exit EXIT
sh ci/server/image-control.sh begin
ci_image_control register
sh ci/server/use-smoke-images.sh artifacts/ci-images/smoke.env console
set -a
. artifacts/ci-images/smoke.local.env
set +a
network="$project-browser"
docker network create --internal --label "com.docker.compose.project=$project" "$network" >/dev/null
console_container="$project-console"
browser_container="$project-browser"
cleanup_browser() {
  browser_status=$?
  trap - EXIT
  for container in "$browser_container" "$console_container"; do
    if docker container inspect "$container" >/dev/null 2>&1; then
      docker logs --tail=80 "$container" || true
      docker rm -f "$container" >/dev/null 2>&1 || true
    fi
  done
  docker network rm "$network" >/dev/null 2>&1 || true
  ci_image_cleanup || true
  exit "$browser_status"
}
trap cleanup_browser EXIT
docker create --name "$console_container" \
  --label "com.docker.compose.project=$project" --label "com.geonemo.ci.stack=$project" \
  --network "$network" --network-alias console-browser \
  --cap-drop ALL --security-opt no-new-privileges:true \
  --tmpfs /tmp:rw,nosuid,size=64m \
  --env GEONEMO_SERVICES_API_URL=http://browser-fixture:3299 \
  --env GEONEMO_CONSOLE_ENVIRONMENT=production-backed-development \
  "$GEONEMO_CONSOLE_IMAGE" >/dev/null
docker start "$console_container" >/dev/null
browser_image=mcr.microsoft.com/playwright:v1.62.1-noble
docker pull "$browser_image"
docker create --name "$browser_container" \
  --label "com.docker.compose.project=$project" --label "com.geonemo.ci.stack=$project" \
  --network "$network" --network-alias browser-fixture --shm-size=512m \
  --cap-drop ALL --security-opt no-new-privileges:true \
  --env GEONEMO_TEST_CONSOLE_URL=http://127.0.0.1:3199 \
  --env GEONEMO_TEST_CONSOLE_UPSTREAM=http://console-browser:3100 \
  --env GEONEMO_TEST_FIXTURE_HOST=0.0.0.0 \
  --workdir /work/console "$browser_image" \
  node node_modules/@playwright/test/cli.js test >/dev/null
tar -cf - -C reference/application/console e2e playwright.config.ts package.json tsconfig.json \
  | docker cp - "$browser_container:/work/console"
docker cp artifacts/browser/node_modules "$browser_container:/work/console/node_modules"
console_ready=0
for attempt in $(seq 1 60); do
  if docker exec "$console_container" wget -T 3 -q -O /dev/null http://127.0.0.1:3100/api/config; then
    console_ready=1
    break
  fi
  sleep 1
done
[ "$console_ready" = 1 ] || { echo 'Packaged Console did not become ready' >&2; exit 1; }
docker start -a "$browser_container" || true
browser_status=$(docker wait "$browser_container")
mkdir -p reference/application/console/test-results
docker cp "$browser_container:/work/console/test-results/." \
  reference/application/console/test-results/ || true
[ "$browser_status" = 0 ]
