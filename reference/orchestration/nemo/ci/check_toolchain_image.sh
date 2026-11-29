#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eu
image=${1:?toolchain image}
docker run --rm --network none --label "com.geonemo.ci.job=${CI_PROJECT_ID:-local}-${CI_JOB_ID:-local}" \
  --entrypoint python "$image" -c '
import importlib.metadata as m
import geonemo_agents.mcp_server
assert m.version("nemo-platform") == "0.5.0"
assert m.version("nemo-fabric") == "0.3.0b1"
assert m.version("nemo-fabric-adapters-deepagents") == "0.3.0b1"
assert m.version("nemo-relay") == "0.7.3"
'
docker run --rm --network none --label "com.geonemo.ci.job=${CI_PROJECT_ID:-local}-${CI_JOB_ID:-local}" \
  --entrypoint nemo "$image" agents package --help
