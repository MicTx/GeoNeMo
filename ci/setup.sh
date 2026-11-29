#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Install build/test dependencies only; ci/validate.sh performs offline checks.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
export UV_LINK_MODE=copy
export UV_PYTHON_DOWNLOADS=never
case "${1:-}" in
  services)
    # The server and every part it mounts, in the workspace's environment at the root.
    uv sync --locked --all-packages --extra dev
    ;;
  skills)
    # The Skills tests' locked packages (skills/tests/environment/uv.lock).
    UV_PROJECT_ENVIRONMENT="$root/skills/.venv" \
      uv sync --locked --project skills/tests/environment
    ;;
  agents)
    python3 reference/orchestration/nemo/ci/verify_services_wheel.py \
      --wheel reference/orchestration/nemo/.build/vendor/geonemo_services_client-0.3.0-py3-none-any.whl
    uv venv --clear reference/orchestration/nemo/.venv
    uv pip install --python reference/orchestration/nemo/.venv/bin/python \
      -e './reference/orchestration/nemo[dev]' build==1.5.0 hatchling==1.32.4 \
      reference/orchestration/nemo/.build/vendor/geonemo_services_client-0.3.0-py3-none-any.whl
    ;;
  pipeline)
    uv lock --project packs/sentinel/pipelines/ingest \
      --upgrade-package cugeo-proj --upgrade-package cugeo-raster
    uv sync --project packs/sentinel/pipelines/ingest --locked --extra dev
    ;;
  client)
    uv venv --clear contracts/client/.venv
    # The toolkit client and the parts' light clients (#99), without the server.
    uv pip install --python contracts/client/.venv/bin/python \
      -e contracts/client ./packs/sentinel/client ./packs/maritime/client \
      ./reference/application/monitoring/client ./reference/orchestration/agent-service/client \
      pytest==8.4.2
    ;;
  *) echo 'usage: ci/setup.sh services|skills|agents|pipeline|client' >&2; exit 2 ;;
esac
