# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connection reuse retains neither transactions nor an unbounded queue."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import psycopg
import pytest

from geonemo.knowledge.gkb.connections import ConnectionPool


class Connection:
    closed = False

    def __init__(self):
        self.info = SimpleNamespace(transaction_status=psycopg.pq.TransactionStatus.IDLE)
        self.commits = self.rollbacks = 0

    @contextmanager
    def transaction(self):
        try:
            yield self
        except Exception:
            self.rollbacks += 1
            raise
        else:
            self.commits += 1

    def close(self):
        self.closed = True


def test_pool_reuses_only_completed_transactions_and_closes_on_shutdown(monkeypatch):
    connection = Connection()
    connect = Mock(return_value=connection)
    monkeypatch.setattr(psycopg, "connect", connect)
    pool = ConnectionPool("postgresql://offline.invalid")
    with pool.connection() as first:
        assert first is connection
    with pytest.raises(ValueError), pool.connection() as second:
        assert second is connection
        raise ValueError("request failed")
    assert connect.call_count == 1 and connection.commits == connection.rollbacks == 1
    with pool.connection():
        pool.close()
        assert not connection.closed
    assert connection.closed and not pool.idle
    with pytest.raises(RuntimeError, match="closed"), pool.connection():
        pass


def test_exhausted_pool_has_a_bounded_acquisition_and_no_connect(monkeypatch):
    connect = Mock(side_effect=AssertionError("connect"))
    monkeypatch.setattr(psycopg, "connect", connect)
    pool = ConnectionPool("postgresql://offline.invalid")
    acquire = Mock(return_value=False)
    pool.slots = SimpleNamespace(acquire=acquire)
    with pytest.raises(TimeoutError), pool.connection():
        pass
    acquire.assert_called_once_with(timeout=2)
    connect.assert_not_called()


def test_pool_discards_connections_whose_transaction_did_not_cleanly_finish(monkeypatch):
    connection = Connection()
    monkeypatch.setattr(psycopg, "connect", Mock(return_value=connection))
    pool = ConnectionPool("postgresql://offline.invalid")
    with pool.connection():
        connection.info.transaction_status = psycopg.pq.TransactionStatus.INERROR
    assert connection.closed and not pool.idle


@pytest.mark.parametrize("configured", ["dsn", "environment"])
def test_pool_preserves_configured_postgres_options_while_enforcing_deadlines(
    monkeypatch, configured
):
    connection = Connection()
    connect = Mock(return_value=connection)
    monkeypatch.setattr(psycopg, "connect", connect)
    monkeypatch.setenv("PGOPTIONS", "-csearch_path=environment_fixture")
    dsn = "postgresql://offline.invalid/gkb"
    if configured == "dsn":
        dsn += "?options=-csearch_path%3Ddsn_fixture"
    with ConnectionPool(dsn).connection():
        pass
    options = connect.call_args.kwargs["options"]
    assert f"-csearch_path={configured}_fixture" in options
    assert "statement_timeout=10000" in options and "lock_timeout=2000" in options
    if configured == "dsn":
        assert "environment_fixture" not in options
