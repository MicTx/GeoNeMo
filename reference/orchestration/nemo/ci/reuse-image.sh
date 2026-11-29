#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Source this library after installing python3 and logging in to the registry.
ci_image_control() {
  sh ci/image-control.sh "$@"
}
ci_image_prepare() {
  ci_component=$1
  ci_key=$2
  case "$ci_component" in ''|*[!a-z0-9-]*) return 1 ;; esac
  case "$ci_key" in ''|*[!a-f0-9]*) return 1 ;; esac
  [ "${#ci_key}" -eq 64 ] || return 1
  ci_trust=review
  if [ "${CI_COMMIT_BRANCH:-}" = "${CI_DEFAULT_BRANCH:-main}" ] && [ "${CI_COMMIT_REF_PROTECTED:-false}" = true ]; then
    ci_trust=protected
  fi
  ci_reference="$CI_REGISTRY_IMAGE/ci-cache-$ci_trust/$ci_component:content-$ci_key"
  ci_needs_build=true
  ci_image_id=
  ci_attempt=0
  while [ "$ci_attempt" -lt 300 ]; do
    ci_result=$(ci_image_control acquire --reference "$ci_reference") || return 1
    ci_status=$(printf '%s' "$ci_result" | python3 -c 'import json,sys; print(json.load(sys.stdin)["status"])') || return 1
    case "$ci_status" in
      ready)
        # A local cache can outlive registry retention. Restore its manifest
        # if needed before handing a digest to a job on another runner.
        docker pull "$ci_reference" || docker push "$ci_reference" || return 1
        ci_result=$(ci_image_control acquire --reference "$ci_reference") || return 1
        ci_needs_build=false
        ci_image_id=$(printf '%s' "$ci_result" | python3 -c 'import json,sys; print(json.load(sys.stdin)["image_id"])')
        return 0 ;;
      build)
        # A build reservation whose owner's build container has stopped passes to
        # this job; the stopped job keeps its other lease records for cleanup.
        case "$ci_result" in
          *replaced_builder*) printf 'Took over a stopped build reservation: %s\n' "$ci_result" >&2 ;;
        esac
        # Review and protected main use separate cache namespaces. A protected
        # build never consumes a review cache. Release promotion is main-only.
        if docker pull "$ci_reference"; then
          ci_image_complete || return 1
          ci_needs_build=false
        fi
        return 0 ;;
      wait) sleep 2 ;;
      *) return 1 ;;
    esac
    ci_attempt=$((ci_attempt + 1))
  done
  printf '%s\n' "$ci_result" >&2
  echo 'Another job still owns this input build; retry after it finishes' >&2
  return 1
}
ci_image_complete() {
  ci_result=$(ci_image_control complete --reference "$ci_reference") || return 1
  ci_image_id=$(printf '%s' "$ci_result" | python3 -c 'import json,sys; print(json.load(sys.stdin)["image_id"])') || return 1
}
ci_image_build() {
  # remaining arguments are the exact docker build arguments and context.
  ci_image_prepare "$1" "$2" || return 1
  shift 2
  if [ "$ci_needs_build" = true ]; then
    docker build --label "com.geonemo.ci.schema=1" \
      --label "com.geonemo.ci.input=$ci_key" -t "$ci_reference" "$@" || return 1
    docker push "$ci_reference" || return 1
    ci_image_complete || return 1
  fi
  [ -n "$ci_image_id" ] || return 1
}
ci_image_cleanup() {
  mkdir -p artifacts/ci-images
  ci_cleanup_status=0
  ci_receipt="artifacts/ci-images/cleanup-$(date -u +%Y%m%dT%H%M%SZ)-$$.json"
  sh ci/image-control.sh cleanup > "$ci_receipt" || ci_cleanup_status=$?
  cp "$ci_receipt" artifacts/ci-images/cleanup.json
  cat "$ci_receipt"
  return "$ci_cleanup_status"
}

ci_image_digest() {
  ci_digest=$(docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "$ci_reference" \
    | awk -v repository="${ci_reference%:*}" 'index($0, repository "@sha256:") == 1 {print; exit}')
  case "$ci_digest" in *@sha256:*) true ;; *) return 1 ;; esac
}
ci_image_promote() {
  ci_release_tag=$1
  [ "${CI_COMMIT_BRANCH:-}" = "${CI_DEFAULT_BRANCH:-main}" ] || return 1
  [ "${CI_COMMIT_REF_PROTECTED:-false}" = true ] || return 1
  ci_image_digest || return 1
  # Pin first on shared/unknown daemons. A registry-only release alias cannot
  # be discovered by local Docker inspection after the producer lease ends.
  ci_image_control pin-release --reference "$ci_reference" \
    --release-reference "${ci_release_tag%:*}@${ci_digest##*@}" || return 1
  docker buildx imagetools create --prefer-index=false --tag "$ci_release_tag" "$ci_digest" || return 1
  ci_release_digest=$(ci_registry_digest "$ci_release_tag") || return 1
  [ "$ci_release_digest" = "${ci_digest##*@}" ] || return 1
}

ci_registry_digest() {
  docker buildx imagetools inspect --format '{{json .Manifest}}' "$1" \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["digest"])'
}

ci_image_exit() {
  ci_exit_status=$?
  trap - EXIT
  ci_image_cleanup || true
  exit "$ci_exit_status"
}
