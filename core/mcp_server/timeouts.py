# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The old name of :mod:`geonemo.mcp.timeouts`, kept for one release (see the package)."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("geonemo.mcp.timeouts")
