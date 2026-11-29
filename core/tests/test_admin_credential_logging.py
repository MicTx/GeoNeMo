# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Administration failures must not print settings or once-only credentials."""

import os
import subprocess
import sys


def test_admin_exception_omits_credential_locals():
    code = """
from geonemo.core.cli import app
from geonemo.core.access.security import AccessService
def fail(self, **kwargs):
    once_only_token = 'fixture-once-only-value-never-log'
    assert once_only_token
    raise RuntimeError('forced-administration-fixture')
AccessService.deployment_check_credentials = fail
app(['access', 'issue-deployment-check'])
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "GEONEMO_AGENTS_DATABASE_URL": "postgresql://fixture.invalid/offline"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert "forced-administration-fixture" in output
    assert "fixture-once-only-value-never-log" not in output

