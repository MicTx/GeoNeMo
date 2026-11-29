# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Restrict opt-in PostgreSQL administration tests to explicit disposable fixtures."""

import os

from psycopg.conninfo import conninfo_to_dict


def postgres_options(dsn):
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
    else:
        expected = os.getenv("GEONEMO_TEST_AGENT_PG_SOCKET_ROOT")
        if expected:
            assert expected.startswith("/tmp/geonemo-agent-instance-pg")
            assert options.get("host") == expected, "only the test-owned socket is allowed"
        else:
            assert options.get("host") in {
                "/tmp/geonemo-agent-instance-pg",
                "/tmp/geonemo-agent-instance-pg-137",
            }, "only the test-owned socket is allowed"
    return options
