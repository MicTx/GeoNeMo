# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent service's PostgreSQL fixture admits only test-owned or CI-disposable databases."""

from __future__ import annotations

import pytest

from ci_fixtures import postgres_options


@pytest.mark.parametrize("host", ["production", "localhost", "127.0.0.1", "postgres"])
def test_postgres_fixture_refuses_unowned_tcp_targets(monkeypatch, host):
    monkeypatch.delenv("GEONEMO_CI_DISPOSABLE_FIXTURES", raising=False)
    monkeypatch.delenv("GEONEMO_TEST_AGENT_PG_SOCKET_ROOT", raising=False)
    with pytest.raises((AssertionError, ValueError)):
        postgres_options(f"host={host} user=postgres dbname=postgres")


def test_postgres_ci_target_requires_job_scoped_database(monkeypatch):
    monkeypatch.setenv("CI_JOB_ID", "123")
    monkeypatch.setenv("GEONEMO_CI_DISPOSABLE_FIXTURES", "1")
    dsn = "host=postgres user=geonemo_admin password=ci-disposable-admin dbname=geonemo_ci_123"
    assert postgres_options(dsn)["dbname"] == "geonemo_ci_123"
    with pytest.raises(ValueError):
        postgres_options(dsn.replace("geonemo_ci_123", "geonemo_ci_456"))
