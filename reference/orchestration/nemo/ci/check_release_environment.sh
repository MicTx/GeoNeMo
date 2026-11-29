#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eu
python -m venv .build/release-check-env
export GEONEMO_RELEASE_PYTHON="$PWD/.build/release-check-env/bin/python"
sh ci/install_release_environment.sh
python ci/release_contract_fixture.py --python "$GEONEMO_RELEASE_PYTHON"
