# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typer command surface for the host-local Sentinel collector."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

app = typer.Typer(no_args_is_help=True, help="Collect Sentinel-1 and Sentinel-2 SAFE data.")


def _emit(value: Any) -> None:
    typer.echo(json.dumps(value, sort_keys=True, indent=2, default=str))


def _fail(exc: Exception) -> None:
    typer.echo(f"sentinel: {exc}", err=True)
    raise typer.Exit(code=1) from exc


@app.command("plan")
def plan_command(
    request: Annotated[Path, typer.Argument(help="Sentinel request YAML path.")],
    destination: Annotated[Path, typer.Option("--destination", help="Managed destination.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Immutable plan JSON path.")],
) -> None:
    """Discover products and exact expanded SAFE bytes without downloading imagery."""
    from .workflow import build_plan

    try:
        _emit(build_plan(request, destination=destination, output=output, audit=False))
    except Exception as exc:  # noqa: BLE001 - CLI translates bounded domain failures
        _fail(exc)


@app.command("audit")
def audit_command(
    request: Annotated[Path, typer.Argument(help="Sentinel request YAML path.")],
    destination: Annotated[Path, typer.Option("--destination", help="Managed destination.")],
) -> None:
    """Force full provider discovery and record durable audit state."""
    from .workflow import build_plan

    try:
        _emit(build_plan(request, destination=destination, output=None, audit=True))
    except Exception as exc:  # noqa: BLE001
        _fail(exc)


@app.command("sync")
def sync_command(
    plan: Annotated[Path, typer.Argument(help="Immutable plan JSON path.")],
    destination: Annotated[Path, typer.Option("--destination", help="Managed destination.")],
    media_root: Annotated[
        Path | None,
        typer.Option(
            "--media-root",
            help="Container-visible ancestor used for zero-copy media paths.",
        ),
    ] = None,
    api: Annotated[
        str | None,
        typer.Option("--api", help="GeoNeMo server API origin override."),
    ] = None,
    download_only: Annotated[
        bool,
        typer.Option(
            "--download-only",
            help="Download and verify SAFE products without catalog publication.",
        ),
    ] = False,
) -> None:
    """Resume, verify, and catalog every product selected by an immutable plan."""
    from .workflow import sync_plan

    try:
        _emit(
            sync_plan(
                plan,
                destination=destination,
                api_endpoint=api,
                media_root=media_root,
                download_only=download_only,
            )
        )
    except Exception as exc:  # noqa: BLE001
        _fail(exc)


@app.command("adopt")
def adopt_command(
    plan: Annotated[Path, typer.Argument(help="Immutable plan JSON path.")],
    destination: Annotated[Path, typer.Option("--destination", help="Dedicated destination.")],
) -> None:
    """Inventory existing SAFE directories as external, never utility-owned, data."""
    from .workflow import adopt_plan

    try:
        _emit(adopt_plan(plan, destination=destination))
    except Exception as exc:  # noqa: BLE001
        _fail(exc)


@app.command("status")
def status_command(
    destination: Annotated[Path, typer.Option("--destination", help="Managed destination.")],
) -> None:
    """Report local collection, revision, lifecycle, and byte counts."""
    from .workflow import destination_status

    try:
        _emit(destination_status(destination))
    except Exception as exc:  # noqa: BLE001
        _fail(exc)


@app.command("verify")
def verify_command(
    destination: Annotated[Path, typer.Option("--destination", help="Managed destination.")],
    full: Annotated[bool, typer.Option("--full", help="Rehash every object.")] = False,
) -> None:
    """Verify managed and adopted SAFE products without contacting CDSE."""
    from .workflow import verify_destination

    try:
        _emit(verify_destination(destination, full=full))
    except Exception as exc:  # noqa: BLE001
        _fail(exc)


@app.command("prune")
def prune_command(
    plan: Annotated[Path, typer.Argument(help="Immutable plan JSON path.")],
    destination: Annotated[Path, typer.Option("--destination", help="Managed destination.")],
    apply: Annotated[bool, typer.Option("--apply", help="Apply the displayed deletion.")] = False,
    confirmation: Annotated[
        str | None,
        typer.Option("--confirmation", help="Required managed collection ID."),
    ] = None,
) -> None:
    """Preview or explicitly apply guarded utility-owned product pruning."""
    from .workflow import prune_plan

    try:
        _emit(
            prune_plan(
                plan,
                destination=destination,
                apply=apply,
                confirmation=confirmation,
            )
        )
    except Exception as exc:  # noqa: BLE001
        _fail(exc)


@app.command("catalog")
def catalog_command(
    destination: Annotated[Path, typer.Option("--destination", help="Managed destination.")],
    media_root: Annotated[
        Path | None,
        typer.Option(
            "--media-root",
            help="Container-visible ancestor used for zero-copy media paths.",
        ),
    ] = None,
    api: Annotated[
        str | None,
        typer.Option("--api", help="GeoNeMo server API origin override."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Compare local and remote IDs and planned catalog batches without writes.",
        ),
    ] = False,
    record_id: Annotated[
        list[str] | None,
        typer.Option(
            "--record-id",
            help="Publish one exact record ID; repeat for a bounded canary set.",
        ),
    ] = None,
) -> None:
    """Idempotently publish verified source metadata and media through the catalog API."""
    from .workflow import catalog_destination

    try:
        _emit(
            catalog_destination(
                destination,
                api_endpoint=api,
                media_root=media_root,
                dry_run=dry_run,
                record_ids=tuple(record_id or ()),
            )
        )
    except Exception as exc:  # noqa: BLE001
        _fail(exc)


@app.command("install-media-manifests")
def install_media_manifests_command(
    destination: Annotated[Path, typer.Option("--destination", help="Managed destination.")],
    media_root: Annotated[
        Path,
        typer.Option(
            "--media-root",
            help="Container-visible ancestor used for zero-copy media paths.",
        ),
    ],
    collection: Annotated[
        str,
        typer.Option("--collection", help="Exact target catalog collection."),
    ],
    record_id: Annotated[
        list[str] | None,
        typer.Option(
            "--record-id",
            help="Exact catalog record ID; repeat for 1-20 records.",
        ),
    ] = None,
    apply: Annotated[
        bool,
        typer.Option("--apply", help="Apply the displayed manifest-only updates."),
    ] = False,
    confirmation: Annotated[
        str | None,
        typer.Option(
            "--confirmation",
            help="Required exact collection name when --apply is used.",
        ),
    ] = None,
    upgrade_legacy_v2: Annotated[
        bool,
        typer.Option(
            "--upgrade-legacy-v2",
            help="Replace only a compatible contract 2.0 manifest with verified contract 2.1.",
        ),
    ] = False,
) -> None:
    """Dry-run or install checksum-bound manifests into exact catalog rows."""
    from geonemo.core.config import get_settings

    from .manifest_installer import install_media_manifests

    try:
        settings = get_settings()
        _emit(
            install_media_manifests(
                destination,
                media_root=media_root,
                dsn=settings.resolve_catalog_database_url(),
                collection=collection,
                record_ids=tuple(record_id or ()),
                apply=apply,
                confirmation=confirmation,
                upgrade_legacy_v2=upgrade_legacy_v2,
            )
        )
    except Exception as exc:  # noqa: BLE001
        _fail(exc)


__all__ = ["app"]
