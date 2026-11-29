# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local trace administration. Deliberately absent from HTTP and MCP."""

import json
import os
from pathlib import Path
from typing import Annotated

import typer

from . import phoenix_repair

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)


@app.command("export-mappings")
def export_mappings(output: Annotated[Path, typer.Option()]):
    """Export only durable, proven identities; report unmapped legacy runs."""
    store = _durable_store()
    mappings, unknown, offset = [], [], 0
    while True:
        rows, total = store.list_runs(limit=500, offset=offset)
        for run in rows:
            if run.trace_context and run.trace_id:
                mappings.append(
                    {"context": run.trace_context.model_dump(mode="json"), "trace_id": run.trace_id}
                )
            else:
                unknown.append(run.id)
        offset += len(rows)
        if offset >= total or not rows:
            break
    with output.open("x") as stream:
        os.chmod(output, 0o600)
        json.dump({"mappings": mappings, "unknown_runs": unknown}, stream, indent=2)
    typer.echo(json.dumps({"mapped_runs": len(mappings), "unknown_runs": len(unknown)}))


@app.command("repair-dry-run")
def dry_run(
    database: Annotated[Path, typer.Option(exists=True)],
    mappings: Annotated[Path, typer.Option(exists=True)],
    manifest: Annotated[Path, typer.Option()],
    backup: Annotated[Path, typer.Option()],
):
    """Inspect a local Phoenix SQLite database and create a verified backup/manifest."""
    result = phoenix_repair.dry_run(
        database, json.loads(mappings.read_text())["mappings"], manifest=manifest, backup=backup
    )
    typer.echo(json.dumps({"changed_rows": len(result["changes"]), "report": result["report"]}))


@app.command("repair-apply")
def apply(
    database: Annotated[Path, typer.Option(exists=True)],
    mappings: Annotated[Path, typer.Option(exists=True)],
    manifest: Annotated[Path, typer.Option(exists=True)],
    journal: Annotated[Path, typer.Option()],
    writers_stopped: Annotated[
        bool, typer.Option(help="Confirm Phoenix writers are stopped.")
    ] = False,
):
    """Apply an unchanged dry-run manifest in one exclusive SQLite transaction."""
    typer.echo(
        json.dumps(
            phoenix_repair.apply(
                database,
                json.loads(mappings.read_text())["mappings"],
                manifest=manifest,
                journal=journal,
                writers_stopped=writers_stopped,
            )
        )
    )


@app.command("repair-rollback")
def rollback(
    database: Annotated[Path, typer.Option(exists=True)],
    journal: Annotated[Path, typer.Option(exists=True)],
    writers_stopped: Annotated[
        bool, typer.Option(help="Confirm Phoenix writers are stopped.")
    ] = False,
):
    """Restore affected rows from a verified local rollback journal."""
    phoenix_repair.rollback(database, journal=journal, writers_stopped=writers_stopped)
    typer.echo("Trace repair rolled back")


def _durable_store():
    """The durable store of agent runs, from the part that keeps them (``add_run_store``)."""
    from geonemo.core.parts import command_settings, load_parts

    factories = load_parts().run_stores
    if not factories:
        raise RuntimeError("trace administration needs the agent service part: it keeps the runs")
    return factories[0](command_settings())


@app.command("backfill-dry-run")
def backfill_dry_run(
    environment: Annotated[str, typer.Option(help="Verified historical environment identity.")],
    phoenix_project: Annotated[
        str, typer.Option(help="Verified historical Phoenix project; never relocate traces.")
    ],
    manifest: Annotated[Path, typer.Option()],
    backup: Annotated[Path, typer.Option()],
):
    """Review durable legacy identities and proven associations without mutation."""
    from . import trace_backfill

    result = trace_backfill.dry_run(
        _durable_store(),
        environment=environment,
        phoenix_project=phoenix_project,
        manifest=manifest,
        backup=backup,
    )
    typer.echo(
        json.dumps(
            {
                "deployments": len(result["deployments"]),
                "contexts": len(result["contexts"]),
                "associations": len(result["associations"]),
                "report": result["report"],
            }
        )
    )


@app.command("backfill-apply")
def backfill_apply(
    manifest: Annotated[Path, typer.Option(exists=True)],
    journal: Annotated[Path, typer.Option()],
    writers_stopped: Annotated[
        bool, typer.Option(help="Confirm the GeoNeMo server writers are stopped.")
    ] = False,
):
    """Apply an unchanged durable backfill manifest with a verified rollback journal."""
    from . import trace_backfill

    typer.echo(
        json.dumps(
            trace_backfill.apply(
                _durable_store(),
                manifest=manifest,
                journal=journal,
                writers_stopped=writers_stopped,
            )
        )
    )


@app.command("backfill-rollback")
def backfill_rollback(
    journal: Annotated[Path, typer.Option(exists=True)],
    writers_stopped: Annotated[
        bool, typer.Option(help="Confirm the GeoNeMo server writers are stopped.")
    ] = False,
):
    """Roll back durable backfill while preserving intervening records."""
    from . import trace_backfill

    trace_backfill.rollback(_durable_store(), journal=journal, writers_stopped=writers_stopped)
    typer.echo("Durable trace backfill rolled back")
