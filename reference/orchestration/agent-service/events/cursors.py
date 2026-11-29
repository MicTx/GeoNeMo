# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where the wake consumer stands in each toolkit event feed (decision P93).

A position is the last catalog revision or GKB sequence the consumer journaled and
routed, per feed (``catalog`` or ``gkb``) and key (a collection or a project). The table
is the agent service's own (schema version 13), apart from the wake journal.
"""

from __future__ import annotations

import threading


class MemoryCursorStore:
    def __init__(self, positions=None):
        self.positions = dict(positions or {})
        self._lock = threading.Lock()

    def get(self, feed, key):
        with self._lock:
            return self.positions.get((feed, key))

    def save(self, feed, key, position):
        with self._lock:
            self.positions[feed, key] = int(position)

    def empty(self):
        with self._lock:
            return not self.positions


class PostgresCursorStore:
    def __init__(self, agent_store):
        self.agent_store = agent_store

    def get(self, feed, key):
        with self.agent_store._connect() as conn:
            row = conn.execute(
                "SELECT position FROM geonemo_agents.event_cursors WHERE feed=%s AND key=%s",
                (feed, key),
            ).fetchone()
        return None if row is None else int(_value(row, "position"))

    def save(self, feed, key, position):
        with self.agent_store._connect() as conn:
            conn.execute(
                "INSERT INTO geonemo_agents.event_cursors(feed, key, position) "
                "VALUES (%s, %s, %s) ON CONFLICT (feed, key) DO UPDATE "
                "SET position=EXCLUDED.position, updated_at=now()",
                (feed, key, int(position)),
            )

    def empty(self):
        with self.agent_store._connect() as conn:
            row = conn.execute(
                "SELECT NOT EXISTS (SELECT 1 FROM geonemo_agents.event_cursors) AS empty"
            ).fetchone()
        return bool(_value(row, "empty"))


def _value(row, name):
    """A column from a dict row (the agent store's default) or a tuple row."""
    return row[name] if isinstance(row, dict) else row[0]


__all__ = ["MemoryCursorStore", "PostgresCursorStore"]
