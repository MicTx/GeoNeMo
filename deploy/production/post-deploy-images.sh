#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Run administration on the deployment host, using the deployed Python runtime.
set -eu
umask 077
mode=${1:?record or clean is required}
case "$mode" in record|clean) ;; *) exit 2 ;; esac
mkdir -p artifacts/deployment
case "$mode" in
  record) receipt=artifacts/deployment/image-release.json ;;
  clean) receipt=artifacts/deployment/image-cleanup.json ;;
esac
helper_report="${receipt}.helper"
reason='cleanup wrapper preflight did not complete'
helper_receipt=0
helper_started=0
write_failure() {
  if [ "$helper_started" -eq 1 ]; then
    printf '{"schema_version":1,"status":"unknown","removed":null,"reason":"%s"}\n' \
      "$reason" >"$receipt"
  else
    printf '{"schema_version":1,"status":"skipped","removed":[],"reason":"%s"}\n' \
      "$reason" >"$receipt"
  fi
}
finish() {
  status=$?
  trap - EXIT
  if [ "$status" -ne 0 ] && [ "$helper_receipt" -eq 0 ]; then
    write_failure
  fi
  rm -f -- "$helper_report"
  cat "$receipt"
  exit "$status"
}
write_failure
trap finish EXIT
: "${CI_REGISTRY_IMAGE:?}" "${CI_COMMIT_SHA:?}" "${CI_JOB_ID:?}" "${CI_PROJECT_ID:?}"
case "$CI_JOB_ID:$CI_PROJECT_ID" in *[!0-9:]*|:*|*:) exit 2 ;; esac
export DOCKER_HOST=unix:///var/run/docker.sock
unset DOCKER_CONTEXT DOCKER_TLS_VERIFY DOCKER_CERT_PATH
reason='runner build container discovery failed'
script_dir=$(CDPATH='' cd "$(dirname "$0")" && pwd)
ci_container_id=$(sh "$script_dir/ci-build-container.sh")
reason='image history volume preflight failed'
volume=geonemo-services-image-history
if docker volume inspect "$volume" >/dev/null 2>&1; then
  owner=$(docker volume inspect --format '{{index .Labels "geonemo.owner"}}' "$volume")
  [ "$owner" = geonemo-services-production ] || {
    echo 'Image history volume belongs to another owner; cleanup skipped.' >&2
    exit 2
  }
else
  docker volume create --label geonemo.owner=geonemo-services-production "$volume" >/dev/null
fi
reason='deployed runtime image inspection failed'
runtime=$(docker image inspect --format '{{.Id}}' "${CI_REGISTRY_IMAGE}/services:${CI_COMMIT_SHA}")
run_helper() {
  docker run --rm -i --pull never --uts host --network none --read-only \
    --user 0:0 --cap-drop ALL --security-opt no-new-privileges:true \
    --label "geonemo.post-deploy.job=$CI_JOB_ID" \
    --env "GEONEMO_RELEASE_REGISTRY=${GEONEMO_RELEASE_REGISTRY:-}" \
    --mount type=bind,src=/var/run/docker.sock,dst=/var/run/docker.sock \
    --mount "type=volume,src=$volume,dst=/history" \
    --entrypoint /usr/local/bin/python "$runtime" \
    /app/scripts/post_deploy_images.py "$mode" \
    --registry "$CI_REGISTRY_IMAGE" --commit "$CI_COMMIT_SHA" \
    --job-id "$CI_JOB_ID" --ci-container-id "$ci_container_id"
}
if [ "$mode" = record ]; then
  reason='history helper failed before writing a valid receipt'
  helper_status=0
  helper_started=1
  run_helper </dev/null >"$helper_report" || helper_status=$?
else
  reason='successful deployment receipt is missing or invalid'
  if ! jq -se 'length == 1 and (.[0] | .schema_version == 1 and .status == "recorded")' \
    artifacts/deployment/image-release.json >/dev/null 2>&1; then
    # Carry the recording refusal into this job's artifact and log. Invalid
    # input retains the generic preflight failure receipt created above.
    if jq -se 'length == 1 and (.[0] | .schema_version == 1 and .status == "skipped" and
        (.removed | type) == "array" and (.removed | length) == 0 and
        (.reason | type) == "string")' artifacts/deployment/image-release.json >/dev/null 2>&1; then
      jq '{schema_version: 1, status: "skipped", removed: [],
          reason: ("deployment recording blocked cleanup: " + .reason)}' \
        artifacts/deployment/image-release.json >"$receipt"
      helper_receipt=1
    fi
    exit 2
  fi
  reason='cleanup helper failed before writing a valid receipt'
  helper_started=1
  # The host's shared runners almost always have some job running. Wait out
  # only that refusal, for a bounded time; every retry re-runs all checks.
  busy='another CI job is running on the deployment host'
  busy_wait_limit=900
  busy_interval=60
  waited=0
  while :; do
    helper_receipt=0
    helper_status=0
    run_helper <artifacts/deployment/image-release.json >"$helper_report" || helper_status=$?
    [ "$helper_status" -eq 2 ] && [ "$waited" -lt "$busy_wait_limit" ] || break
    jq -se --arg busy "$busy" 'length == 1 and (.[0] | .schema_version == 1 and
        .status == "skipped" and .removed == [] and .reason == $busy)' \
      "$helper_report" >/dev/null 2>&1 || break
    # Keep the accurate skip receipt if the job ends while waiting.
    cp -- "$helper_report" "$receipt"
    helper_receipt=1
    echo "Cleanup skipped: $busy; retrying in ${busy_interval}s" \
      "(waited ${waited}s of ${busy_wait_limit}s)." >&2
    sleep "$busy_interval"
    waited=$((waited + busy_interval))
  done
fi
if jq -se 'length == 1 and (.[0] | .schema_version == 1 and
    (.status == "recorded" or .status == "complete" or .status == "skipped" or .status == "partial") and
    (.removed == null or (.removed | type) == "array"))' "$helper_report" >/dev/null 2>&1; then
  mv -- "$helper_report" "$receipt"
  helper_receipt=1
else
  exit 2
fi
exit "$helper_status"
