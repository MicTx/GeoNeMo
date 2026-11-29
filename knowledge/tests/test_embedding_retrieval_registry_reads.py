# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded immutable receipt reads do not create one transaction per candidate."""

from unittest.mock import MagicMock

import psycopg
import pytest

from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry, PostgresRegistry


def test_memory_receipt_batch_is_scoped_and_detached():
    registry = MemoryRegistry()
    with registry.transaction("corpus") as tx:
        tx.put("corpus", "dataset_fragment", "a", {"value": [1]})
        tx.put("other", "dataset_fragment", "a", {"value": [2]})
        tx.put("corpus", "other", "a", {"value": [3]})
    records = registry.read_many("corpus", "dataset_fragment", ["a", "a", "missing"])
    assert records == {"a": {"value": [1]}}
    records["a"]["value"].append(99)
    assert registry.read_many("corpus", "dataset_fragment", ["a"]) == {"a": {"value": [1]}}
    assert registry.read_many("corpus", "dataset_fragment", []) == {}
    with pytest.raises(ValueError, match="receipt budget"):
        registry.read_many("corpus", "dataset_fragment", map(str, range(1001)))


def test_postgres_receipt_batch_uses_one_bound_statement_without_writer_lock(monkeypatch):
    connection = MagicMock()
    connection.__enter__.return_value = connection
    connection.execute.return_value.fetchall.return_value = [("a", {"value": 1})]
    connect = MagicMock(return_value=connection)
    monkeypatch.setattr(psycopg, "connect", connect)
    registry = PostgresRegistry("unused-offline-fixture")
    assert registry.read_many("corpus", "dataset_fragment", ["a", "a", "missing"]) == {
        "a": {"value": 1}
    }
    connect.assert_called_once_with("unused-offline-fixture")
    connection.execute.assert_called_once()
    sql, arguments = connection.execute.call_args.args
    assert "pg_advisory" not in sql
    assert "key=ANY(%s)" in sql
    assert arguments == ("corpus", "dataset_fragment", ["a", "missing"])
    assert connection.__exit__.call_count == 1
    with pytest.raises(RuntimeError, match="requires its corpus"):
        registry.get("corpus", "dataset_fragment", "a")
    connect.reset_mock()
    assert registry.read_many("corpus", "dataset_fragment", []) == {}
    with pytest.raises(ValueError, match="receipt budget"):
        registry.read_many("corpus", "dataset_fragment", map(str, range(1001)))
    connect.assert_not_called()


@pytest.mark.parametrize("size", [1, 25, 1000])
def test_workspace_inventory_batches_in_one_read_only_snapshot(monkeypatch, size):
    connection = MagicMock()
    connection.__enter__.return_value = connection
    connection.execute.return_value.fetchall.side_effect = [
        [(str(i), {"id": str(i)}) for i in range(size)],
        [("0", "dataset", "visibility", {"datasets": ["release"]})],
        [("0", "running", 3)],
    ]
    connect = MagicMock(return_value=connection)
    monkeypatch.setattr(psycopg, "connect", connect)
    result = PostgresRegistry("unused-offline-fixture").workspace_inventory("alice")
    assert len(result) == size
    assert result[0] == (
        "0",
        {"corpus": {"id": "0"}, "visibility": {"datasets": ["release"]}},
        {"running": 3},
    )
    connect.assert_called_once()
    calls = connection.execute.call_args_list
    assert len(calls) == 4
    assert calls[0].args == ("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY",)
    assert all("pg_advisory" not in call.args[0] for call in calls)
    assert calls[-1].args[1] == ([str(i) for i in range(size)], "alice")


def test_memory_workspace_inventory_is_compact_detached_and_account_scoped():
    registry = MemoryRegistry()
    for identifier in ["a", "b"]:
        registry.put(identifier, "corpus", identifier, {"id": identifier})
        registry.put(identifier, "metadata", "display", {"tags": ["research"]})
        registry.put(identifier, "artifact", "private", {"private": True})
        for owner in ["alice", "bob"]:
            registry.put(
                identifier, "job", owner, {"request": {"owner_id": owner}, "state": "running"}
            )
    rows = registry.workspace_inventory("alice")
    assert rows[0] == (
        "a",
        {"corpus": {"id": "a"}, "display": {"tags": ["research"]}},
        {"running": 1},
    )
    rows[0][1]["display"]["tags"].append("changed")
    assert registry.workspace_inventory("alice")[0][1]["display"]["tags"] == ["research"]
    assert len(registry.workspace_inventory("alice", limit=1)) == 2  # overflow sentinel
    with pytest.raises(ValueError):
        registry.workspace_inventory("alice", limit=1001)
