# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A new database on the explicit disposable PostgreSQL test fixture, for opt-in tests.

The fixture is the one the agent service's PostgreSQL tests use (``GEONEMO_TEST_AGENT_PG_DSN``):
a test-owned socket, or this CI job's disposable PostgreSQL service. Anything else is refused.
"""

from __future__ import annotations

import os
import uuid
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

SOCKETS = {"/tmp/geonemo-agent-instance-pg", "/tmp/geonemo-agent-instance-pg-137"}


def _checked(dsn):
    from psycopg.conninfo import conninfo_to_dict

    options = conninfo_to_dict(dsn)
    if options.get("host") == "postgres":
        job = os.getenv("CI_JOB_ID", "")
        if not (
            job.isdigit()
            and os.getenv("GEONEMO_CI_DISPOSABLE_FIXTURES") == "1"
            and options.get("dbname") == f"geonemo_ci_{job}"
            and options.get("user") == "geonemo_admin"
            and options.get("password") == "ci-disposable-admin"
        ):
            raise ValueError("only this CI job's disposable PostgreSQL service is allowed")
        return options
    expected = os.getenv("GEONEMO_TEST_AGENT_PG_SOCKET_ROOT")
    if expected:
        assert expected.startswith("/tmp/geonemo-agent-instance-pg")
        assert options.get("host") == expected, "only the test-owned socket is allowed"
    else:
        assert options.get("host") in SOCKETS, "only the test-owned socket is allowed"
    return options


@contextmanager
def disposable_database(prefix):
    """Yield an object whose ``dsn`` names a new database; skip without the fixture."""
    dsn = os.getenv("GEONEMO_TEST_AGENT_PG_DSN")
    if not dsn:
        pytest.skip("requires the explicit disposable PostgreSQL socket fixture")
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    options = _checked(dsn)
    name = prefix + uuid.uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as admin:
        if options.get("host") == "postgres":
            marker = admin.execute("SHOW cluster_name").fetchone()[0]
            assert marker == "geonemo-ci-disposable", "PostgreSQL fixture ownership differs"
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        yield SimpleNamespace(dsn=make_conninfo(dsn, dbname=name))
    finally:
        with psycopg.connect(dsn, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))
