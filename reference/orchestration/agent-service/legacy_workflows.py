# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The retired collection workflows' records: count them, or purge them (#91, decision P111).

The code-driven collection sweeps and regional missions are removed. Their records stay in
``geonemo_agents.collection_workflows`` and ``geonemo_agents.collection_work_items`` until
an operator removes them with ``geonemo-services agents purge-legacy-workflows``. That is
host-local administration: no migration, deployment or API request deletes them.

Without a confirmation the command only counts. With the exact confirmation phrase it
drops both tables, which deletes their rows, in one transaction with the migration role.
No other table refers to them, and the trace relations that name a legacy workflow stay
as run trace data. The tables are not created again: ``database migrate`` records agent
schema version 6 without them (decision P112).
"""

from __future__ import annotations

from typing import Any

CONFIRMATION = "purge legacy collection workflows"
# Child table first: work items refer to their workflow.
TABLES = ("collection_work_items", "collection_workflows")
# The agent schema's migration lock (schema.apply_agent_schema), so a purge never runs
# beside a migration.
_MIGRATION_LOCK = 734063075


def _counts(connection) -> dict[str, int | None]:
    """Rows per legacy table, or None for a table that is not there."""
    counts: dict[str, int | None] = {}
    for table in TABLES:
        present = connection.execute(
            "SELECT to_regclass(%s) IS NOT NULL AS present", (f"geonemo_agents.{table}",)
        ).fetchone()["present"]
        counts[table] = (
            connection.execute(f"SELECT count(*) AS rows FROM geonemo_agents.{table}").fetchone()[
                "rows"
            ]
            if present
            else None
        )
    return counts


def purge_legacy_workflows(connection, *, confirmation: str | None = None) -> dict[str, Any]:
    """Count the legacy workflow records; drop them only with the exact confirmation.

    ``connection`` is a psycopg connection with the agents migration role and dict rows.
    The caller commits it.
    """
    connection.execute("SET LOCAL lock_timeout = '5s'")
    connection.execute("SELECT pg_advisory_xact_lock(%s)", (_MIGRATION_LOCK,))
    counts = _counts(connection)
    present = [table for table in TABLES if counts[table] is not None]
    if confirmation is None:
        return {
            "tables": counts,
            "purged": False,
            "next": (
                f"to delete these records and drop their tables, run again with "
                f"--confirmation '{CONFIRMATION}'"
                if present
                else "nothing to purge"
            ),
        }
    if confirmation != CONFIRMATION:
        raise ValueError(f"purge requires --confirmation '{CONFIRMATION}'")
    for table in present:
        connection.execute(f"DROP TABLE geonemo_agents.{table}")
    return {"tables": counts, "purged": True, "dropped": present}
