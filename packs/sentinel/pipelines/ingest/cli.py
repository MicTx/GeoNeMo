# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command line entry point: ``cugeo-pipeline``."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import typer

from cugeo.pipeline.chipper import ChipSpec, chip_product, read_manifest
from cugeo.pipeline.clay_embed import ClayUnavailableError
from cugeo.pipeline.ingest import (
    DEFAULT_TABLE_NAME,
    EmbeddingEndpointError,
    MissingCredentialsError,
    default_db_uri,
    ingest_chips,
)
from cugeo.pipeline.safe import SafeProduct, SafeProductError
from cugeo.pipeline.vectorstore import BACKENDS, DEFAULT_BACKEND

app = typer.Typer(
    help="Ingest Sentinel-2 imagery and search stored chip vectors.",
    no_args_is_help=True,
)

_BACKEND_HELP = (
    f"Vector store backend ({' or '.join(BACKENDS)}). Default is cuvs (CUDA 13). Use lancedb on CPU-only hosts."
)
_ENDPOINT_HELP = "NVIDIA NIM image embedding URL."
_EMBED_MODEL_HELP = "NVIDIA NIM image embedding model id."
_EMBED_BACKEND_HELP = "Image encoder: 'nim' (hosted NVIDIA image embeddings)."
_RASTER_BACKEND_HELP = (
    "SAFE JPEG2000 decoder: 'cugeo_raster'."
)


@app.callback()
def _cli_options(
    log_file: Path | None = typer.Option(
        None,
        "--log-file",
        help="Tee stdout and stderr to this file (still printed). Default: outputs/logs/cugeo-pipeline-<timestamp>.log",
    ),
    no_log_file: bool = typer.Option(False, "--no-log-file", help="Do not write a session log."),
) -> None:
    """Global options applied to every command."""
    from cugeo.pipeline.session_log import SESSION_LOG_ENV, attach_session_log

    if no_log_file:
        import os

        os.environ[SESSION_LOG_ENV] = "off"
        return
    path = attach_session_log(log_file)
    if path:
        print(f"Session log: {path}", file=sys.stderr)


def _resolve_backend_uri(backend: str, db_uri: str | None) -> str:
    if backend not in BACKENDS:
        typer.secho(f"Unknown backend {backend!r}; expected one of {', '.join(BACKENDS)}", fg=typer.colors.RED)
        raise typer.Exit(code=2)
    return db_uri or default_db_uri(backend)


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@app.command()
def info(
    product: Path = typer.Argument(..., help="SAFE product directory."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Summarise a Sentinel-2 SAFE product without decoding any imagery."""
    _configure_logging(verbose)
    safe = _load(product)
    typer.echo(json.dumps(safe.to_dict(), indent=2))
    with safe.open_catalog() as catalog:
        with catalog.open_band("B02", resolution_metres=10) as band:
            transform = band.transform
            typer.echo(
                f"\n10 m grid: {band.width} x {band.height} px, "
                f"origin ({transform.c:.0f}, {transform.f:.0f}), pixel {transform.a:g} m"
            )
        typer.echo(f"Bands:     {', '.join(sorted({band.name for band in catalog.bands}))}")

    typer.echo(f"TCI:       {safe.tci_path}")


@app.command()
def chip(
    product: Path = typer.Argument(..., help="SAFE product directory."),
    out_dir: Path = typer.Option(Path("outputs/chips"), "--out-dir", "-o"),
    size: int = typer.Option(512, "--size", help="Chip edge length in pixels."),
    stride: int | None = typer.Option(None, "--stride", help="Pixel step between chips. Defaults to --size."),
    max_nodata: float = typer.Option(0.10, "--max-nodata", help="Drop chips with more nodata than this."),
    limit: int | None = typer.Option(None, "--limit", help="Stop after this many chips."),
    stretch: bool = typer.Option(True, "--stretch/--no-stretch", help="Apply a tile-global contrast stretch."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Cut the true-colour tile into georeferenced PNG chips."""
    _configure_logging(verbose)
    safe = _load(product)
    chips = chip_product(
        safe,
        out_dir,
        ChipSpec(size=size, stride=stride, max_nodata_fraction=max_nodata, limit=limit, stretch=stretch),
    )
    if not chips:
        typer.secho("No chips passed the nodata filter.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=1)
    ground_km = chips[0].ground_width_m / 1000
    typer.secho(
        f"Wrote {len(chips)} chips ({size} px, {ground_km:.2f} km across) to {out_dir}",
        fg=typer.colors.GREEN,
    )


@app.command()
def ingest(
    chips_dir: Path = typer.Argument(Path("outputs/chips"), help="Directory produced by `chip`."),
    backend: str = typer.Option(DEFAULT_BACKEND, "--backend", help=_BACKEND_HELP),
    db_uri: str | None = typer.Option(None, "--db-uri", help="Defaults to a per-backend location."),
    table: str = typer.Option(DEFAULT_TABLE_NAME, "--table"),
    api_key: str | None = typer.Option(None, "--api-key", envvar="NVIDIA_API_KEY"),
    endpoint: str | None = typer.Option(None, "--endpoint", help=_ENDPOINT_HELP),
    embed_model: str | None = typer.Option(None, "--embed-model", help=_EMBED_MODEL_HELP),
    append: bool = typer.Option(False, "--append", help="Add to the table instead of replacing it."),
    limit: int | None = typer.Option(None, "--limit", help="Ingest only the first N chips."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Embed chips with the VL model and upload them to the vector store."""
    _configure_logging(verbose)
    db_uri = _resolve_backend_uri(backend, db_uri)
    try:
        result = ingest_chips(
            chips_dir,
            db_uri=db_uri,
            table_name=table,
            api_key=api_key,
            embedding_endpoint=endpoint,
            embed_model=embed_model,
            overwrite=not append,
            limit=limit,
            backend=backend,
        )
    except (MissingCredentialsError, EmbeddingEndpointError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(code=2) from exc
    typer.secho(str(result), fg=typer.colors.GREEN)


def _parse_bbox(text: str) -> tuple[float, float, float, float]:
    """Parse WEST,SOUTH,EAST,NORTH in degrees."""
    try:
        west, south, east, north = (float(part) for part in text.split(","))
    except ValueError as exc:
        raise ValueError("--bbox takes WEST,SOUTH,EAST,NORTH in degrees") from exc
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("--bbox must be ordered WGS84 bounds: WEST,SOUTH,EAST,NORTH")
    return west, south, east, north


@app.command()
def pipeline(
    product: Path = typer.Argument(..., help="L2A SAFE or configured L1B granule/archive/corpus."),
    db_uri: str = typer.Option("./cuvs_store", "--db-uri"),
    table: str = typer.Option(DEFAULT_TABLE_NAME, "--table"),
    size: int = typer.Option(128, "--size", min=1, help="Spectral chip edge length; L1B requires 128."),
    stride: int | None = typer.Option(None, "--stride", min=1),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Maximum chips per L2A product."),
    bbox: str | None = typer.Option(
        None, "--bbox", help="L2A only: embed the chips whose center is inside WEST,SOUTH,EAST,NORTH (degrees)."
    ),
    raster_backend: str = typer.Option("cugeo_raster", "--raster-backend", help="cugeo_raster"),
    clay_impl: str = typer.Option("pytorch", "--clay-impl", help="pytorch or tensorrt (BF16)"),
    clay_precision: str | None = typer.Option(
        None, "--clay-precision", help="fp16-patch32 (PyTorch CUDA default), fp32, or bf16"
    ),
    clay_batch_size: int = typer.Option(64, "--clay-batch-size", min=1),
    reference_manifest: Path | None = typer.Option(None, "--reference-manifest"),
    l1b_manifest: Path | None = typer.Option(
        None, "--l1b-manifest", help="Explicit cugeo L1B resources and band inputs."
    ),
    run_mode: str = typer.Option("batch", "--run-mode", help="batch (Ray) or inprocess"),
    ray_address: str | None = typer.Option(None, "--ray-address"),
    batch_size: int = typer.Option(1, "--batch-size", min=1),
    workers: int = typer.Option(1, "--workers", min=1),
    num_cpus: float = typer.Option(1.0, "--num-cpus", min=0),
    num_gpus: float = typer.Option(1.0, "--num-gpus", min=0),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Embed ten-band Sentinel-2 surface-reflectance chips into a compatible cuVS store."""
    from cugeo.pipeline.sentinel_ingestor import create_sentinel_ingestor

    _configure_logging(verbose)
    try:
        chip_bbox = _parse_bbox(bbox) if bbox is not None else None
        if chip_bbox and (l1b_manifest or reference_manifest):
            raise ValueError("--bbox applies to L2A products without a manifest")
        ingestor = create_sentinel_ingestor(
            run_mode=run_mode,
            chip_size=size,
            chip_stride=stride,
            chip_limit=limit,
            chip_bbox=chip_bbox,
            raster_backend=raster_backend,
            clay_impl=clay_impl,
            clay_precision=clay_precision,
            clay_batch_size=clay_batch_size,
            reference_manifest=str(reference_manifest) if reference_manifest else None,
            l1b_manifest=str(l1b_manifest) if l1b_manifest else None,
            cuvs_uri=db_uri,
            cuvs_table=table,
            ray_address=ray_address,
            batch_size=batch_size,
            workers=workers,
            num_cpus=num_cpus,
            num_gpus=num_gpus,
        ).products(product)
        result = ingestor.ingest()
    except (ValueError, OSError, ClayUnavailableError, SafeProductError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(code=2) from exc
    count = int(result["embeddings"].sum()) if "embeddings" in result else 0
    if count == 0:
        typer.secho("No Sentinel-2 embeddings were written.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=1)
    label = "Sentinel-2 surface-reflectance" if l1b_manifest else "L2A"
    typer.secho(f"Ingested {count} {label} chips into {db_uri}::{table}", fg=typer.colors.GREEN)
    typer.echo("\nIngest summary")
    typer.echo(f"Products  {len(result)}\nChips  {count}\nEmbeddings  {count}\nVector store  {db_uri}::{table}")


@app.command("nim-pipeline")
def nim_pipeline(
    product: Path = typer.Argument(..., help="SAFE product directory."),
    backend: str = typer.Option(DEFAULT_BACKEND, "--backend", help=_BACKEND_HELP),
    db_uri: str | None = typer.Option(None, "--db-uri", help="Defaults to a per-backend location."),
    table: str = typer.Option(DEFAULT_TABLE_NAME, "--table"),
    size: int = typer.Option(512, "--size", help="Chip edge length in pixels."),
    stride: int | None = typer.Option(None, "--stride"),
    max_nodata: float = typer.Option(0.10, "--max-nodata"),
    limit: int | None = typer.Option(None, "--limit", help="Ingest only the first N chips."),
    stretch: bool = typer.Option(True, "--stretch/--no-stretch"),
    api_key: str | None = typer.Option(None, "--api-key", envvar="NVIDIA_API_KEY"),
    endpoint: str | None = typer.Option(None, "--endpoint", help=_ENDPOINT_HELP),
    embed_model: str | None = typer.Option(None, "--embed-model", help=_EMBED_MODEL_HELP),
    embed_backend: str = typer.Option("nim", "--embed-backend", help=_EMBED_BACKEND_HELP),
    raster_backend: str | None = typer.Option(
        None,
        "--raster-backend",
        envvar="CUGEO_PIPELINE_RASTER_BACKEND",
        help=_RASTER_BACKEND_HELP,
    ),
    append: bool = typer.Option(False, "--append"),
    run_mode: str = typer.Option(
        "batch",
        "--run-mode",
        help="NeMo Retriever executor: 'batch' (Ray Data, default) or 'inprocess'.",
    ),
    ray_address: str | None = typer.Option(None, "--ray-address", help="Existing Ray cluster address. Default: local."),
    batch_size: int = typer.Option(1, "--batch-size", help="Ray map_batches size. 1 keeps one SAFE product per task."),
    workers: int = typer.Option(1, "--workers", help="Ray actor concurrency per stage (sheet: Worker Count)."),
    num_cpus: float = typer.Option(1.0, "--num-cpus", help="CPUs reserved per Ray worker (sheet: CPUs/worker)."),
    num_gpus: float = typer.Option(1.0, "--num-gpus", help="GPUs reserved per Ray worker for native raster decoding."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run the custom graph: SAFE straight to embeddings, no intermediate PNGs.

    Uses NeMo Retriever's Ray Data batch executor by default. Pass
    ``--run-mode inprocess`` for a single-process pandas walk.

    Unlike `chip` + `ingest`, this skips the stock image extractor and its
    unconditional page-element detection, which does nothing useful on imagery.
    """
    _configure_logging(verbose)
    if run_mode not in {"batch", "inprocess"}:
        typer.secho("run-mode must be 'batch' or 'inprocess'", fg=typer.colors.RED)
        raise typer.Exit(code=2)
    from typing import cast

    from cugeo.pipeline.geo_ingestor import GeoRunMode, create_geo_ingestor
    from cugeo.pipeline.pipeline import GeoPipelineConfig, count_embedded_rows

    db_uri = _resolve_backend_uri(backend, db_uri)
    config = GeoPipelineConfig(
        chip=ChipSpec(size=size, stride=stride, max_nodata_fraction=max_nodata, limit=limit, stretch=stretch),
        db_uri=db_uri,
        table_name=table,
        overwrite=not append,
        api_key=api_key,
        embedding_endpoint=endpoint,
        embed_model=embed_model,
        embed_backend=embed_backend,
        raster_backend=raster_backend,
        backend=backend,
    )
    ingestor = create_geo_ingestor(
        run_mode=cast(GeoRunMode, run_mode),
        config=config,
        ray_address=ray_address,
        batch_size=batch_size,
        workers=workers,
        num_cpus=num_cpus,
        num_gpus=num_gpus,
    ).products(product)
    try:
        result = ingestor.ingest()
    except (MissingCredentialsError, EmbeddingEndpointError, ClayUnavailableError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(code=2) from exc

    rows = len(result) if hasattr(result, "__len__") else None
    embedded = count_embedded_rows(result)
    if embedded == 0:
        typer.secho(
            f"Embedding produced no vectors for {rows if rows is not None else 'any'} chips, so "
            f"{db_uri}::{table} received nothing. The rows were chipped correctly; the embedding "
            "stage failed. Re-run with --verbose to see the endpoint's response.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)
    if embedded is not None and rows is not None and embedded < rows:
        typer.secho(f"Warning: only {embedded} of {rows} chips embedded successfully.", fg=typer.colors.YELLOW)
    if ingestor.last_report is not None:
        typer.echo(ingestor.last_report.format())
    else:
        count = embedded if embedded is not None else (rows if rows is not None else "?")
        typer.secho(f"Ingested {count} chips into {db_uri}::{table}", fg=typer.colors.GREEN)


@app.command()
def search(
    chip_id: str = typer.Option(..., "--chip-id", help="Find chips similar to this stored spectral chip_id."),
    top_k: int = typer.Option(5, "--top-k", "-k"),
    backend: str = typer.Option(DEFAULT_BACKEND, "--backend", help="Stored-chip search requires cuvs (CUDA 13)."),
    db_uri: str | None = typer.Option(None, "--db-uri", help="Defaults to the cuVS store location."),
    table: str = typer.Option(DEFAULT_TABLE_NAME, "--table"),
    where: str | None = typer.Option(None, "--where", help="Filter candidates with a pandas query expression."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Search ingested L2A chips using an existing chip's stored vector."""
    _configure_logging(verbose)
    from cugeo.pipeline.query import search as run_search

    db_uri = _resolve_backend_uri(backend, db_uri)
    try:
        hits = run_search(
            top_k=top_k,
            db_uri=db_uri,
            table_name=table,
            chip_id=chip_id,
            backend=backend,
            where=where,
        )
    except ValueError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(code=2) from exc

    if not hits:
        typer.secho("No matches.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=1)
    typer.secho(f'Top {len(hits)} chips for "{chip_id}":\n', fg=typer.colors.GREEN)
    for hit in hits:
        typer.echo(str(hit))


@app.command("manifest")
def show_manifest(
    chips_dir: Path = typer.Argument(Path("outputs/chips")),
    limit: int = typer.Option(5, "--limit", "-n"),
) -> None:
    """Print the first few chip manifest records."""
    records = read_manifest(chips_dir)
    typer.echo(f"{len(records)} chips in {chips_dir}\n")
    for record in records[:limit]:
        typer.echo(json.dumps(record, indent=2))


@app.command("ortho-service")
def ortho_service(
    l1b_manifest: Path = typer.Option(..., "--l1b-manifest", help="L1B index of prepared granules."),
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8080, "--port", min=1, max=65535),
) -> None:
    """Serve on-demand orthorectified L1B surface reflectance from one GPU; nothing is stored."""
    from cugeo.pipeline.ortho_service import serve

    serve(l1b_manifest, host, port)


def _load(product: Path) -> SafeProduct:
    try:
        return SafeProduct.from_dir(product)
    except (SafeProductError, OSError) as exc:
        typer.secho(f"Could not read SAFE product at {product}: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=2) from exc


def main() -> None:
    app()


if __name__ == "__main__":
    main()
