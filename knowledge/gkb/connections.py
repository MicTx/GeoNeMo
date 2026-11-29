# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small bounded psycopg connection reuse; transactions never cross requests."""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager


class ConnectionPool:
    def __init__(self, dsn: str, *, size: int = 8):
        self.dsn = dsn
        self.slots = threading.BoundedSemaphore(size)
        self.guard = threading.Lock()
        self.idle = []
        self.closed = False

    @contextmanager
    def connection(self, *, connect_timeout: int = 3):
        import psycopg

        if not self.slots.acquire(timeout=2):
            raise TimeoutError("GKB database connection capacity is exhausted")
        conn = None
        try:
            with self.guard:
                if self.closed:
                    raise RuntimeError("GKB database pool is closed")
                while self.idle:
                    candidate, returned = self.idle.pop()
                    if not candidate.closed and time.monotonic() - returned < 60:
                        conn = candidate
                        break
                    candidate.close()
            if conn is None:
                configured = psycopg.conninfo.conninfo_to_dict(self.dsn).get(
                    "options", os.getenv("PGOPTIONS", "")
                )
                conn = psycopg.connect(
                    self.dsn,
                    connect_timeout=connect_timeout,
                    options=f"{configured} -c statement_timeout=10000 -c lock_timeout=2000".strip(),
                )
            with conn.transaction():
                yield conn
        finally:
            if conn is not None:
                with self.guard:
                    if (
                        not self.closed
                        and not conn.closed
                        and conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
                    ):
                        self.idle.append((conn, time.monotonic()))
                    else:
                        conn.close()
            self.slots.release()

    def close(self):
        with self.guard:
            self.closed = True
            for conn, _ in self.idle:
                conn.close()
            self.idle.clear()
