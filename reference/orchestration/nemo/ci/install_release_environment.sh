#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Shared by the real publisher and its executable MR contract fixture.
set -eu
release_python=${GEONEMO_RELEASE_PYTHON:-python}
"$release_python" ci/verify_services_wheel.py --wheel .build/vendor/geonemo_services_client-0.3.0-py3-none-any.whl
"$release_python" -m pip install "httpx==0.28.1" "PyYAML>=6,<7"
"$release_python" -m pip install --no-deps .build/vendor/geonemo_services_client-0.3.0-py3-none-any.whl -e .
