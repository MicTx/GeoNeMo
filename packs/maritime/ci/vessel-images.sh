#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Compile/import validation requires no GPU, provider, or production data.
# Callers hold the normal CI image lifecycle lease and registry login.
ci_s2_image() {
  key=$(python3 ci/server/image_lifecycle.py fingerprint --input packs/maritime/images/s2.Dockerfile \
    --input packs/maritime/images/requirements.txt --input packs/maritime/images/s2-worker \
    --input packs/maritime/images/s2.Dockerfile.dockerignore --input core --input knowledge \
    --input tools --input packs --input reference/application/monitoring \
    --input reference/orchestration/agent-service --input contracts/client/src \
    --input LICENSE --input NOTICE \
    --argument "platform=$(docker version --format '{{.Server.Os}}/{{.Server.Arch}}')")
  ci_image_build vessel-worker-s2 "$key" --build-context client-src=contracts/client/src \
    -f packs/maritime/images/s2.Dockerfile .
  docker run --rm --network none --read-only --cap-drop ALL \
    --security-opt no-new-privileges:true --entrypoint python3 "$ci_reference" -c \
    'import torch, rasterio; from geonemo_services.gpu_control import worker_admission; from geonemo_services.tools.vessel_detection import runtime_entrypoint, runtime_s2_model; from geonemo_services.tools.vessel_detection.runtime_profiles import PROFILES; assert torch.version.cuda; assert "s2-allenai-nine-band-v1" in PROFILES; assert callable(runtime_entrypoint.main) and callable(worker_admission)'
}
