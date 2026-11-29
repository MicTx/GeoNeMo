# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The maritime pack's modules under their old geonemo_services names (decision P37).

Moved from core/tests/test_old_import_names.py.
"""

from __future__ import annotations

import subprocess
import sys


def test_python_dash_m_runs_the_moved_module():
    # Platform job specs run the vessel worker by its old name (decision P37).
    result = subprocess.run(
        [sys.executable, "-m", "geonemo_services.tools.vessel_detection.runtime_entrypoint"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "packs/maritime/vessel_detection/runtime_entrypoint.py" in result.stderr
    assert "RuntimeContractError" in result.stderr
