# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transactional catalog outbox, including writes outside the HTTP ingestion path."""

from __future__ import annotations

from . import models
from .feed import RETENTION, CursorExpired, FeedPage, expired


def apply_catalog_events(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS catalog.event_revisions (
            collection text PRIMARY KEY, revision bigint NOT NULL
        );
        CREATE TABLE IF NOT EXISTS catalog.event_outbox (
            id text PRIMARY KEY, record jsonb NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            acknowledged_at timestamptz, lease_until timestamptz
        );
        CREATE INDEX IF NOT EXISTS catalog_events_pending
            ON catalog.event_outbox(created_at) WHERE acknowledged_at IS NULL;
        CREATE OR REPLACE FUNCTION catalog.event_snapshot(r catalog.image_records)
        RETURNS jsonb LANGUAGE sql IMMUTABLE AS $fn$
            SELECT jsonb_build_object(
                'source_locator', r.source_locator, 'source_checksum', r.source_checksum,
                'raster', r.raster, 'scene_id', r.scene_id,
                'platform', r.platform, 'sensor', r.sensor, 'modality', r.modality,
                'product', r.product, 'location_id', r.location_id, 'port', r.port,
                'acquired_start', r.acquired_start, 'acquired_end', r.acquired_end,
                'footprint', ST_AsGeoJSON(r.footprint)::jsonb,
                'geometry_basis', r.geometry_basis,
                'horizontal_accuracy_m', r.horizontal_accuracy_m,
                'quality_flags', r.quality_flags,
                'metadata', COALESCE((SELECT jsonb_object_agg(key, value)
                    FROM jsonb_each(r.metadata)
                    WHERE key NOT LIKE '\\_embedding\\_%' ESCAPE '\\'
                      AND key NOT LIKE '\\_collection\\_%' ESCAPE '\\'
                      AND key NOT IN ('vector_status', 'updated_at', 'indexed_at',
                                      '_index_status', '_index_error')), '{}'::jsonb)
            )
        $fn$;
        CREATE OR REPLACE FUNCTION catalog.emit_record_event()
        RETURNS trigger LANGUAGE plpgsql AS $fn$
        DECLARE previous jsonb; current_value jsonb; rev bigint; event_id text;
        BEGIN
            IF TG_OP = 'UPDATE' THEN previous := catalog.event_snapshot(OLD); END IF;
            current_value := catalog.event_snapshot(NEW);
            IF previous IS NOT DISTINCT FROM current_value THEN RETURN NEW; END IF;
            INSERT INTO catalog.event_revisions(collection, revision)
            VALUES (NEW.collection, 1) ON CONFLICT(collection) DO UPDATE
                SET revision=catalog.event_revisions.revision+1
                RETURNING revision INTO rev;
            event_id := 'catalog:' || NEW.collection || ':' || rev;
            INSERT INTO catalog.event_outbox(id, record) VALUES(event_id,
                jsonb_build_object('id', event_id, 'type', 'catalog.record.changed.v1',
                    'occurred_at', clock_timestamp(), 'collection', NEW.collection,
                    'revision', rev, 'record_id', NEW.source_id,
                    'before', previous, 'after', current_value));
            RETURN NEW;
        END $fn$;
        DROP TRIGGER IF EXISTS services_record_event ON catalog.image_records;
        CREATE TRIGGER services_record_event AFTER INSERT OR UPDATE
            ON catalog.image_records FOR EACH ROW EXECUTE FUNCTION catalog.emit_record_event();
    """)


class CatalogEventSource:
    """The catalog's event feed: one collection's outbox rows, by revision (decision P89).

    The trigger above gives each collection's changes consecutive revisions. The revision
    counter's row lock is held until commit, so a collection's revisions become visible in
    order and a reader never sees a later revision before an earlier one.
    """

    def __init__(self, catalog):
        self.catalog = catalog

    def read(self, collection, *, after=0, limit=100):
        with self.catalog._connect() as conn:
            # One snapshot for the bounds and the page, so a concurrent prune cannot
            # remove events between the expiry check and the read.
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            row = conn.execute(
                "SELECT revision FROM catalog.event_revisions WHERE collection=%s",
                (collection,),
            ).fetchone()
            latest = int(row[0]) if row else 0
            row = conn.execute(
                "SELECT min((record->>'revision')::bigint) FROM catalog.event_outbox "
                "WHERE record->>'collection'=%s",
                (collection,),
            ).fetchone()
            earliest = int(row[0]) if row and row[0] is not None else None
            pruned_through = latest if earliest is None else earliest - 1
            if expired(after, latest=latest, pruned_through=pruned_through):
                raise CursorExpired(latest, earliest)
            rows = conn.execute(
                "SELECT record FROM catalog.event_outbox "
                "WHERE record->>'collection'=%s AND (record->>'revision')::bigint > %s "
                "ORDER BY (record->>'revision')::bigint LIMIT %s",
                (collection, after, limit),
            ).fetchall()
        return FeedPage([r[0] for r in rows], latest, earliest)

    def prune(self, *, now=None, batch=1000, batches=10):
        """Drop each collection's events older than the retention, oldest revision first.

        Rows go in revision order, as a prefix of each collection, so the feed never has a
        hole that a reader could skip without noticing. At most ``batch * batches`` rows.
        """
        cutoff = (now or models.now()) - RETENTION
        removed = 0
        with self.catalog._connect() as conn:
            for _ in range(batches):
                deleted = conn.execute(
                    """
                    WITH aged AS (
                        SELECT record->>'collection' AS collection,
                               max((record->>'revision')::bigint) AS through
                        FROM catalog.event_outbox WHERE created_at < %s
                        GROUP BY record->>'collection'
                    ), doomed AS (
                        SELECT o.id FROM catalog.event_outbox o
                        JOIN aged a ON o.record->>'collection' = a.collection
                            AND (o.record->>'revision')::bigint <= a.through
                        ORDER BY a.collection, (o.record->>'revision')::bigint
                        LIMIT %s
                    )
                    DELETE FROM catalog.event_outbox e USING doomed WHERE e.id = doomed.id
                    """,
                    (cutoff, batch),
                ).rowcount
                conn.commit()
                removed += max(deleted, 0)
                if deleted < batch:
                    break
        return removed
