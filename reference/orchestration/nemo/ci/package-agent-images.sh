#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eu
component_dir=${GEONEMO_COMPONENT_DIR:-$CI_PROJECT_DIR}
. ci/reuse-image.sh
mkdir -p .build/package-results
: > .build/package-results/images.tsv
job_container_id=$(sh ci/build-container.sh)
# Acquire both leases before pulling dependencies on this daemon.
ci_image_prepare toolchain "${GEONEMO_TOOLCHAIN_CACHE_REF##*:content-}"
[ "$ci_needs_build" = false ]
docker pull "$GEONEMO_TOOLCHAIN_IMAGE"
ci_image_prepare runtime "${GEONEMO_RUNTIME_CACHE_REF##*:content-}"
[ "$ci_needs_build" = false ]
docker pull "$GEONEMO_AGENT_RUNTIME_IMAGE"
native_check_container=$(docker create --network none --label "com.geonemo.ci.job=$CI_PROJECT_ID-$CI_JOB_ID" \
  --tmpfs /tmp:rw,exec,nosuid,size=128m --env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  --env PYTHONPATH=/workspace/ci-test-tools --entrypoint /workspace/.venv/bin/python \
  "$GEONEMO_AGENT_RUNTIME_IMAGE" -m pytest /workspace/ci-tests/test_direct_inference.py -m native_runtime -p no:cacheprovider -q)
trap 'docker rm -f "$native_check_container" >/dev/null 2>&1 || true' EXIT
docker cp .build/test-tools/. "$native_check_container:/workspace/ci-test-tools"
docker cp tests/. "$native_check_container:/workspace/ci-tests"
docker start -a "$native_check_container"
test "$(docker inspect --format '{{.State.ExitCode}}' "$native_check_container")" = 0
docker rm "$native_check_container"
trap - EXIT
# Production aliases are created only after the source contracts and shared runtime proofs pass.
if [ "${CI_COMMIT_BRANCH:-}" = "$CI_DEFAULT_BRANCH" ] && [ "$CI_COMMIT_REF_PROTECTED" = true ]; then
  ci_reference=$GEONEMO_TOOLCHAIN_CACHE_REF
  ci_image_promote "$CI_REGISTRY_IMAGE/toolchain:$CI_COMMIT_SHA"
  ci_reference=$GEONEMO_RUNTIME_CACHE_REF
  ci_image_promote "$CI_REGISTRY_IMAGE/runtime:$CI_COMMIT_SHA"
fi
while IFS= read -r config; do
  key=$(basename "${config%/agent.yaml}")
  context="$component_dir/.build/package/$key"
  agent_name=$(docker run --rm --label "com.geonemo.ci.job=$CI_PROJECT_ID-$CI_JOB_ID" \
    --volumes-from "$job_container_id" "$GEONEMO_TOOLCHAIN_IMAGE" python -c \
    "from nemo_agents_plugin.agent_config import load_agent_config; from pathlib import Path; print(load_agent_config(Path('$context/agent.yaml')).name)")
  input_key=$(python3 ci/image_lifecycle.py fingerprint --input ci/package-agent-images.sh --input ".build/package/$key" \
    --argument "runtime=$GEONEMO_AGENT_RUNTIME_IMAGE" \
    --argument "toolchain=$GEONEMO_TOOLCHAIN_IMAGE" \
    --argument "platform-wheel=$NEMO_PLATFORM_WHEEL_SHA256" \
    --argument "platform=$(docker version --format '{{.Server.Os}}/{{.Server.Arch}}')")
  # Directory keys are controlled by the catalog; the helper rejects unsafe names.
  ci_image_prepare "agent-$key" "$input_key"
  image_tag=$ci_reference
  if [ "$ci_needs_build" = true ]; then
    docker run --rm --user 0:0 --label "com.geonemo.ci.job=$CI_PROJECT_ID-$CI_JOB_ID" \
      --env DOCKER_CONFIG="$DOCKER_CONFIG" \
      --env GEONEMO_AGENT_RUNTIME_IMAGE="$GEONEMO_AGENT_RUNTIME_IMAGE" \
      --env GEONEMO_CI_INPUT_SHA256="$input_key" \
      --env NEMO_AGENTS_WHEEL="$component_dir/$NEMO_PLATFORM_WHEEL" \
      --volumes-from "$job_container_id" \
      --volume /var/run/docker.sock:/var/run/docker.sock \
      --volume /bin/docker:/usr/local/bin/docker:ro \
      --volume /usr/libexec/docker:/usr/local/libexec/docker:ro \
      --workdir "$component_dir" "$GEONEMO_TOOLCHAIN_IMAGE" \
      nemo agents package --agent "$context/agent.yaml" --pyproject "$context/pyproject.toml" \
        --tag "$image_tag" --publish --registry "$CI_REGISTRY_IMAGE/ci-cache" --push-tag "$image_tag"
    ci_image_complete
  fi
  ci_image_digest
  digest=$ci_digest
  sh ci/role-image-check.sh verify "$digest" "$key"
  python3 ci/verify_agent_image.py --base "$GEONEMO_AGENT_RUNTIME_IMAGE" \
    --image "$digest" --output ".build/package-results/$key-size.json"
  if [ "$ci_trust" = protected ]; then
    ci_image_promote "$CI_REGISTRY_IMAGE/agents/$agent_name:$CI_COMMIT_SHA"
    digest="$CI_REGISTRY_IMAGE/agents/$agent_name@$ci_release_digest"
  fi
  printf '%s\t%s\t%s\n' "$key" "$agent_name" "$digest" >> .build/package-results/images.tsv
done < .build/agent-paths.txt
