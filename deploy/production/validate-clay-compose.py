#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate rendered Clay hosting and independent backend graphs without deployment."""

import json
import sys

from clay_production import Docker, RolloutError, backend_config, configured_gpu

try:
    config = json.load(sys.stdin)
    configured_gpu(config)
    docker = Docker()
    for roles in (
        ["nemo-platform"],
        ["clay", "local-gateway"],
        ["nemo-platform", "clay", "local-gateway"],
    ):
        docker.compose(backend_config(config, roles), "config", "--quiet")
except (RolloutError, KeyError, ValueError):
    raise SystemExit("invalid production Clay backend configuration") from None
