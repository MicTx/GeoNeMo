# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The trace backfill after the retired workflow table is gone (#91)."""

from geonemo.reference.application.monitoring import trace_backfill


class Connection:
    def __init__(self, present):
        self.present = present
        self.statements = []

    def execute(self, statement, params=()):
        self.statements.append(statement)
        present = self.present

        class Result:
            def fetchone(self):
                return {"present": present}

            def __iter__(self):
                return iter(())

        return Result()


def test_the_lock_leaves_out_a_missing_retired_table():
    gone = Connection(present=False)
    trace_backfill._lock(gone)
    lock = next(s for s in gone.statements if s.startswith("LOCK TABLE"))
    assert "collection_work_items" not in lock and "geonemo_agents.runs" in lock
    assert trace_backfill.snapshot(gone)["work"] == []

    kept = Connection(present=True)
    trace_backfill._lock(kept)
    assert "geonemo_agents.collection_work_items" in next(
        s for s in kept.statements if s.startswith("LOCK TABLE")
    )
