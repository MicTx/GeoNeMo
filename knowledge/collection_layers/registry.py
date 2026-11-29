# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Catalog-owned durable layer state, separate from rebuildable embedding state."""

from __future__ import annotations

from ..embedding_retrieval.registry import PostgresRegistry

# The layer-to-corpus binding scope and its transient coordination marker. A
# marker is service-owned workflow state, never collection source data.
BINDING_SCOPE = "collection-corpus-bindings"
COORDINATION_MARKERS = frozenset({(BINDING_SCOPE, "pending")})


def require_deletable(scope, kind):
    """The only deletions the catalog layer registry admits at runtime.

    Source data, bindings, snapshots and dependency declarations are never
    deleted through the runtime registry; source deletion remains a host-local
    source-authority administration operation.
    """
    if (scope, kind) not in COORDINATION_MARKERS:
        raise RuntimeError("source deletion requires source-authority administration")


class PostgresLayerRegistry(PostgresRegistry):
    """Reuse transactional fencing, but keep canonical imports in the catalog domain.

    Resetting/rebuilding an embedding corpus must never delete collection source
    data. Schema creation remains an explicit host-local migration operation.
    """

    def migrate(self):
        import psycopg

        with psycopg.connect(self.database_url) as connection:
            connection.execute("CREATE SCHEMA IF NOT EXISTS catalog")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS catalog.layer_registry (
                    corpus_id text NOT NULL,
                    kind text NOT NULL,
                    key text NOT NULL,
                    document jsonb NOT NULL,
                    PRIMARY KEY (corpus_id, kind, key)
                )
            """)

    def get(self, scope, kind, key):
        row = (
            self._connection(scope)
            .execute(
                "SELECT document FROM catalog.layer_registry "
                "WHERE corpus_id=%s AND kind=%s AND key=%s",
                (scope, kind, key),
            )
            .fetchone()
        )
        return row[0] if row else None

    def put(self, scope, kind, key, value):
        from psycopg.types.json import Jsonb

        self._connection(scope).execute(
            "INSERT INTO catalog.layer_registry(corpus_id,kind,key,document) VALUES (%s,%s,%s,%s) "
            "ON CONFLICT(corpus_id,kind,key) DO UPDATE SET document=EXCLUDED.document",
            (scope, kind, key, Jsonb(value)),
        )

    def page(self, scope, kind, *, after="", limit=256):
        if not 1 <= limit <= 1000:
            raise ValueError("registry page limit must be between 1 and 1000")
        return (
            self._connection(scope)
            .execute(
                "SELECT key,document FROM catalog.layer_registry WHERE corpus_id=%s AND kind=%s "
                "AND key>%s ORDER BY key LIMIT %s",
                (scope, kind, after, limit),
            )
            .fetchall()
        )

    def get_many(self, scope, kind, keys):
        if len(keys) > 1000:
            raise ValueError("registry batch exceeds bounds")
        return dict(
            self._connection(scope)
            .execute(
                "SELECT key,document FROM catalog.layer_registry "
                "WHERE corpus_id=%s AND kind=%s AND key=ANY(%s)",
                (scope, kind, list(keys)),
            )
            .fetchall()
        )

    def read_many(self, scope, kind, keys):
        with self.transaction(scope) as tx:
            return tx.get_many(scope, kind, keys)

    def delete(self, scope, kind, key):
        require_deletable(scope, kind)
        # Runs on the caller's scope transaction, like get/put.
        self._connection(scope).execute(
            "DELETE FROM catalog.layer_registry WHERE corpus_id=%s AND kind=%s AND key=%s",
            (scope, kind, key),
        )

    def runnable(self, **kwargs):
        raise RuntimeError("collection source registry does not dispatch retrieval jobs")
