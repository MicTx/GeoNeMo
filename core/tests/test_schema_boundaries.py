# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import pytest

from geonemo.knowledge.gkb.catalog import (
    GKB_TABLES,
    SCHEMA_VERSION,
    GkbSchemaUnavailableError,
    PostgresArtifactCatalog,
)
from geonemo.knowledge.spatial_catalog.base import SpatialQuery
from geonemo.knowledge.spatial_catalog.postgres import PostgresSpatialCatalog


class _Result:
    def __init__(self, row: Any) -> None:
        self._row = row

    def fetchone(self) -> Any:
        return self._row

    def fetchall(self) -> list[Any]:
        return list(self._row or [])


class _SqlSpyConnection:
    def __init__(self, responder: Callable[[str], Any]) -> None:
        self.responder = responder
        self.statements: list[str] = []

    def __enter__(self) -> _SqlSpyConnection:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def close(self) -> None:
        return None

    def execute(self, sql: str, _params: object = None) -> _Result:
        self.statements.append(sql)
        return _Result(self.responder(sql))


def _assert_no_ddl(connection: _SqlSpyConnection) -> None:
    assert connection.statements
    assert all(
        re.search(r"\b(CREATE|ALTER|DROP)\b", statement, re.IGNORECASE) is None
        for statement in connection.statements
    )


def test_gkb_healthcheck_only_verifies_initialized_schema(monkeypatch) -> None:
    expected_relations = ("gkb_schema_migrations", *GKB_TABLES)

    def respond(sql: str) -> tuple[Any, ...]:
        if "max(version)" in sql:
            return (SCHEMA_VERSION,)
        if "to_regclass" in sql:
            return tuple(expected_relations)
        return (0,)

    connection = _SqlSpyConnection(respond)
    catalog = PostgresArtifactCatalog("postgresql://unused")
    monkeypatch.setattr(catalog, "_connect", lambda **_kwargs: connection)

    catalog.healthcheck()
    assert catalog.latest_completed_sequence() == 0
    assert not hasattr(catalog, "verify_embedding_index")

    assert catalog._schema_ready is True
    _assert_no_ddl(connection)


def test_gkb_missing_schema_is_unavailable_without_migration(monkeypatch) -> None:
    connection = _SqlSpyConnection(lambda _sql: (None,) * (len(GKB_TABLES) + 1))
    catalog = PostgresArtifactCatalog("postgresql://unused")
    monkeypatch.setattr(catalog, "_connect", lambda **_kwargs: connection)

    with pytest.raises(GkbSchemaUnavailableError, match="database migrate"):
        catalog.latest_completed_sequence()

    _assert_no_ddl(connection)


@pytest.mark.parametrize("version", [2, 3])
def test_gkb_application_serves_installed_baseline_without_activating_browse(monkeypatch, version):
    relations = ("gkb_schema_migrations", *GKB_TABLES)
    connection = _SqlSpyConnection(lambda sql: (version,) if "max(version)" in sql else relations)
    catalog = PostgresArtifactCatalog("postgresql://unused")
    monkeypatch.setattr(catalog, "_connect", lambda **_kwargs: connection)

    catalog.healthcheck()

    assert catalog._schema_ready
    assert catalog._browse_ready is (version == 3)
    _assert_no_ddl(connection)
    assert not any("INSERT" in sql or "UPDATE" in sql for sql in connection.statements)


def test_online_deployment_verifies_gkb_without_running_offline_backfill(monkeypatch):
    from unittest.mock import MagicMock

    from geonemo.core import cli, core_schema
    from geonemo.knowledge.gkb import catalog
    from geonemo.knowledge.spatial_catalog import postgres

    # The toolkit's own schemas. Each part's tests check the schemas the part registers.
    monkeypatch.setattr(
        cli._CLI, "migrations", [m for m in cli._CLI.migrations if m.name in {"gkb", "catalog"}]
    )
    stores = []
    for module, name in (
        (catalog, "PostgresArtifactCatalog"),
        (postgres, "PostgresSpatialCatalog"),
    ):
        instance = MagicMock()
        stores.append(instance)
        monkeypatch.setattr(module, name, MagicMock(return_value=instance))
    monkeypatch.setattr(cli, "get_settings", MagicMock())
    core_tables = {}
    for step in ("verify", "ensure"):
        for tables in ("status", "access"):
            core_tables[step, tables] = MagicMock()
            monkeypatch.setattr(core_schema, f"{step}_{tables}_schema", core_tables[step, tables])
    # The event feed index is the only core step online; it builds concurrently (P90).
    feed_index = MagicMock()
    monkeypatch.setattr(core_schema, "ensure_event_feed_index", feed_index)

    cli.database_migrate(online=True)

    for instance in stores:
        instance.verify_schema.assert_called_once_with()
        instance.ensure_schema.assert_not_called()
        instance.ensure_embedding_index.assert_not_called()
    # No part creates core's tables here, so core verifies them and creates none online.
    for tables in ("status", "access"):
        core_tables["verify", tables].assert_called_once()
        core_tables["ensure", tables].assert_not_called()
    feed_index.assert_called_once()


def test_spatial_ping_only_verifies_initialized_schema(monkeypatch) -> None:
    def respond(sql: str) -> Any:
        if "information_schema.columns" in sql:
            return ("catalog.image_records", "catalog.coverage_cells", 8, True)
        if "GROUP BY collection" in sql:
            return [("catalog-only", 592), ("imagery", 1)]
        return []

    connection = _SqlSpyConnection(respond)
    catalog = PostgresSpatialCatalog("postgresql://unused", collection="imagery")
    monkeypatch.setattr(catalog, "_connect", lambda: connection)

    assert catalog.ping() is True
    assert catalog.scroll(limit=1) == ([], None)
    assert catalog.collection_counts() == {"catalog-only": 592, "imagery": 1}
    assert catalog._schema_ready is True
    _assert_no_ddl(connection)


def test_retired_vector_status_filters_facets_and_cold_schema(monkeypatch) -> None:
    connection = _SqlSpyConnection(lambda sql: (0,))
    catalog = PostgresSpatialCatalog("postgresql://unused", collection="imagery")
    catalog._schema_ready = True
    monkeypatch.setattr(catalog, "_connect", lambda: connection)
    with pytest.raises(ValueError, match="retired"):
        catalog.count({"vector_status": "ready"})
    with pytest.raises(ValueError, match="retired"):
        catalog.facet("vector_status")
    assert not connection.statements
    import inspect

    schema = inspect.getsource(PostgresSpatialCatalog.ensure_schema)
    assert "vector_status" not in schema
    assert "DROP COLUMN" not in schema


def test_spatial_missing_schema_reports_unavailable_without_migration(monkeypatch) -> None:
    connection = _SqlSpyConnection(lambda _sql: (None, None, 0, False))
    catalog = PostgresSpatialCatalog("postgresql://unused", collection="imagery")
    monkeypatch.setattr(catalog, "_connect", lambda: connection)

    with pytest.raises(ConnectionError, match="database migrate"):
        catalog.scroll(limit=1)

    _assert_no_ddl(connection)


def test_spatial_filename_query_is_literal_parameterized_metadata_equality(monkeypatch):
    connection = _SqlSpyConnection(lambda _sql: [])
    catalog = PostgresSpatialCatalog("postgresql://unused", collection="imagery")
    catalog._schema_ready = True
    monkeypatch.setattr(catalog, "_connect", lambda: connection)
    assert catalog.query_records(SpatialQuery(filename="scene_%.SAFE")) == []
    sql = connection.statements[-1]
    assert "metadata ->> 'filename' = %s" in sql
    assert "scene_%.SAFE" not in sql and "ILIKE" not in sql
