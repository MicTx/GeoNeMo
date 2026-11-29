# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Monitoring reads agents and runs only through the agent service's reader (#89)."""

from pathlib import Path

MONITORING = Path(__file__).resolve().parents[1]


def test_monitoring_never_reads_the_agent_store():
    readers = [
        path.relative_to(MONITORING).as_posix()
        for path in MONITORING.rglob("*.py")
        if "tests" not in path.relative_to(MONITORING).parts
        and "agent_store" in path.read_text(encoding="utf-8")
    ]
    assert readers == []
