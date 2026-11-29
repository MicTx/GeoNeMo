#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Caller owns registry login and the existing CI image lifecycle lease.
ci_clay_images() {
  # Clay uses a content fingerprint so unrelated Services commits reuse its runtime.
  key=$(python3 ci/server/image_lifecycle.py fingerprint --input packs/clay/images/Dockerfile --input packs/clay/images/model_repository \
    --input packs/clay --input packs/clay/images/Dockerfile.dockerignore --input LICENSE --input NOTICE \
    --argument "platform=$(docker version --format '{{.Server.Os}}/{{.Server.Arch}}')")
  ci_image_build clay "$key" -f packs/clay/images/Dockerfile .
  docker run --rm --network none --entrypoint python3 "$ci_reference" -c \
    'from geonemo.packs.clay.encoder import ClayEncoder; from claymodel.finetune.embedder.factory import EmbeddingEncoder; import torch; assert torch.version.cuda'
  if [ "$1" = promote ]; then
    ci_image_promote "$CI_REGISTRY_IMAGE/clay:$CI_COMMIT_SHA"
    printf 'clay\t%s@%s\n' "$CI_REGISTRY_IMAGE/clay" "$ci_release_digest" >> artifacts/ci-images/releases.tsv
  fi

  key=$(python3 ci/server/image_lifecycle.py fingerprint --input packs/clay/images/gateway.Dockerfile \
    --input packs/clay/configs/clay-gateway-production.yaml --input packs/clay/images/gateway.Dockerfile.dockerignore \
    --argument "platform=$(docker version --format '{{.Server.Os}}/{{.Server.Arch}}')")
  ci_image_build clay-gateway "$key" -f packs/clay/images/gateway.Dockerfile .
  docker run --rm --network none -e GEONEMO_CLAY_GATEWAY_API_KEY=ci-fixture-only "$ci_reference" \
    -f /app/clay-gateway-production.yaml --validate-only
  if [ "$1" = promote ]; then
    ci_image_promote "$CI_REGISTRY_IMAGE/clay-gateway:$CI_COMMIT_SHA"
    printf 'clay-gateway\t%s@%s\n' "$CI_REGISTRY_IMAGE/clay-gateway" "$ci_release_digest" >> artifacts/ci-images/releases.tsv
  fi
}
