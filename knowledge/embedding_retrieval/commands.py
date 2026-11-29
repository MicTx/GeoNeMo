# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local retrieval provisioning and the separate bounded worker process."""

import json
import signal
import threading
from typing import Annotated

import typer

from geonemo.core.runtime import ServiceRuntime

app = typer.Typer(no_args_is_help=True, help="Operate the configured shared retrieval service.")


def configured_runtime():
    runtime = ServiceRuntime.from_environment()
    if runtime.retrieval_host is None:
        runtime.close()
        raise typer.BadParameter("set GEONEMO_RETRIEVAL_CONFIG_FILE to a private deployment file")
    return runtime


@app.command()
def provision():
    """Explicitly create the registry schema and enabled physical space collections."""
    runtime = configured_runtime()
    try:
        host = runtime.retrieval_host
        host.lifecycle.registry.migrate()
        for space in host.spaces.values():
            host.index.provision(space)
        typer.echo(json.dumps({"provisioned_spaces": list(host.spaces)}))
    finally:
        runtime.close()


@app.command()
def import_parquet(
    dataset_id: str,
    space_id: str,
    corpus_prefix: str,
    owner_id: Annotated[str, typer.Option(help="Account recorded as the import owner.")],
    producer: str = "cugeo-pipeline",
    start_fragment: Annotated[int, typer.Option(min=0)] = 0,
    limit: Annotated[int, typer.Option(min=1, max=1000000)] = 32,
):
    """Import a bounded page of pinned Parquet fragments without model execution.

    Run on the operator host with the imports extra and private dataset configuration.
    Each JSON line records a committed batch and its restart position.
    """
    from geonemo.core.access.security import Principal

    from .parquet import import_dataset

    runtime = configured_runtime()
    try:
        principal = Principal(owner_id, frozenset({"services:read", "tools:execute"}))
        for result in import_dataset(
            runtime.retrieval_host,
            principal,
            dataset_id,
            space_id,
            corpus_prefix=corpus_prefix,
            producer=producer,
            start=start_fragment,
            limit=limit,
        ):
            typer.echo(json.dumps(result))
    finally:
        runtime.close()


@app.command()
def worker(
    once: bool = False,
    build_indexes: Annotated[
        bool, typer.Option(help="Construct indexes; disable explicitly for retained-vector runs.")
    ] = True,
    poll_seconds: Annotated[float, typer.Option(min=0.1, max=60)] = 1.0,
    limit: Annotated[int, typer.Option(min=1, max=256)] = 32,
):
    """Process durable jobs; never start a worker in the API process."""
    runtime = configured_runtime()
    from geonemo.core.heartbeats import start_component_heartbeat

    heartbeat = start_component_heartbeat(runtime, "retrieval-worker")
    stop = threading.Event()
    previous = {}
    try:
        if not once:
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.signal(signum, lambda *_: stop.set())
        host = runtime.retrieval_host
        if once:
            typer.echo(json.dumps(host.run_once(limit=limit, build_indexes=build_indexes)))
        else:
            host.run(stop, interval_seconds=poll_seconds, limit=limit, build_indexes=build_indexes)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        heartbeat.close()
        runtime.close()


def dataset_operator(runtime):
    operator = runtime.retrieval_host.service.dataset_corpora
    if operator is None:
        raise typer.BadParameter("configure a pinned dataset and import-only space")
    return operator


@app.command()
def dataset_provision(
    corpus_id: str, dataset_id: str, space_id: str, producer: str = "cugeo-pipeline"
):
    """Create one fixed corpus and physical collection for the entire pinned release."""
    runtime = configured_runtime()
    try:
        result = dataset_operator(runtime).provision(
            corpus_id, dataset_id, space_id, producer=producer
        )
        typer.echo(json.dumps(result))
    finally:
        runtime.close()


@app.command()
def dataset_import(corpus_id: str, limit: Annotated[int, typer.Option(min=1, max=1000000)] = 32):
    """Resume collection-wide ingestion; checkpoints retain the next fragment automatically."""
    runtime = configured_runtime()
    try:
        for result in dataset_operator(runtime).ingest(corpus_id, limit=limit):
            typer.echo(json.dumps(result))
    finally:
        runtime.close()


@app.command()
def dataset_build(corpus_id: str):
    """Build/publish the complete release with admitted GPU construction and its receipt."""
    runtime = configured_runtime()
    try:
        typer.echo(json.dumps(dataset_operator(runtime).build(corpus_id)))
    finally:
        runtime.close()


@app.command()
def dataset_status(corpus_id: str):
    """Report import/build state without exposing private storage or backend coordinates."""
    runtime = configured_runtime()
    try:
        typer.echo(json.dumps(dataset_operator(runtime).status(corpus_id)))
    finally:
        runtime.close()
