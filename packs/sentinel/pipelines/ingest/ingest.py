# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Feed georeferenced chips through the stock NeMo Retriever graph.

Chips are ordinary PNGs by the time they reach this module, so the unmodified
``image`` extraction path handles them. The geospatial context is reattached at
the vector-DB boundary using ``VdbUploadParams`` sidecar metadata, which joins
the chip manifest onto each embedded row by filename.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pandas as pd
from PIL import Image

from cugeo.pipeline.chipper import read_manifest
from cugeo.pipeline.vectorstore import DEFAULT_BACKEND, build_vdb, ingestion_run, vdb_kwargs_for

logger = logging.getLogger(__name__)

DEFAULT_TABLE_NAME = "sentinel2_chips"
DEFAULT_LANCEDB_URI = "./lancedb"
DEFAULT_CUVS_URI = "./cuvs_store"
#: Store location for :data:`DEFAULT_BACKEND` (cuVS).
DEFAULT_DB_URI = DEFAULT_CUVS_URI

#: Output width of the VL image embedding model.
DEFAULT_VECTOR_DIM = 2048

#: Hosted build.nvidia.com embedding NIM. Accepts ``nvapi-`` keys only.
DEFAULT_EMBED_ENDPOINT = "https://integrate.api.nvidia.com/v1/embeddings"

#: Model id as published by build.nvidia.com. Gateways in front of the same
#: model often publish it under a different id (see ``CUGEO_PIPELINE_EMBED_MODEL``).
DEFAULT_EMBED_MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2"

#: The ``.env`` already applied to ``os.environ``, tracked so repeated resolver
#: calls within one run log the source only once.
_loaded_dotenv: Path | None = None

#: Credentials and routing keys that must not be silently ignored when a
#: pre-exported shell value shadows the project ``.env``.
_DOTENV_SHADOW_WARN = frozenset(
    {"NVIDIA_API_KEY", "NGC_API_KEY", "CUGEO_PIPELINE_EMBED_ENDPOINT", "CUGEO_PIPELINE_EMBED_MODEL"}
)


def default_db_uri(backend: str) -> str:
    """Return the conventional store location for *backend*."""
    return DEFAULT_CUVS_URI if backend == "cuvs" else DEFAULT_LANCEDB_URI


#: Chip manifest columns carried into each vector-DB row's content metadata.
CUGEO_PIPELINE_META_FIELDS = (
    "chip_id",
    "mgrs_tile",
    "tile_id",
    "sensing_time",
    "sensing_date",
    "spacecraft",
    "epsg",
    "resolution_m",
    "pixel_row",
    "pixel_col",
    "center_lon",
    "center_lat",
    "west",
    "south",
    "east",
    "north",
    "bbox_wkt",
    "ground_width_m",
    "nodata_fraction",
    "mean_brightness",
    "cloud_cover_pct",
)


class MissingCredentialsError(RuntimeError):
    """Raised when no embedding backend is reachable."""


class EmbeddingEndpointError(RuntimeError):
    """Raised when the embedding endpoint rejects the key, the model, or the request."""


@dataclass(frozen=True)
class IngestResult:
    chips_ingested: int
    table_name: str
    db_uri: str
    rows: Any

    def __str__(self) -> str:
        return f"Ingested {self.chips_ingested} chips into {self.db_uri}::{self.table_name}"


def _project_root(start: Path) -> Path | None:
    """Return the nearest ancestor of *start* that holds a ``pyproject.toml``."""
    for directory in (start, *start.parents):
        if (directory / "pyproject.toml").is_file():
            return directory
    return None


def _dotenv_search_path(start: Path) -> list[Path]:
    """Return the directories to search for ``.env``, nearest first.

    The walk stops at the project root so a ``.env`` belonging to an unrelated
    tool higher up the filesystem can never be pulled into a run. Outside a
    project the search is confined to *start* for the same reason.
    """
    root = _project_root(start)
    chain: list[Path] = []
    for directory in (start, *start.parents):
        chain.append(directory)
        if directory == root:
            return chain
    return [start]


def load_dotenv(start: Path | None = None) -> None:
    """Load the project's ``.env``, if any, without overriding the environment."""
    global _loaded_dotenv

    current = (start or Path.cwd()).resolve()
    for directory in _dotenv_search_path(current):
        candidate = directory / ".env"
        if not candidate.is_file():
            continue
        if _loaded_dotenv != candidate:
            logger.info("Loading environment from %s", candidate)
            _loaded_dotenv = candidate
        shell_key_present = any(os.environ.get(key) for key in ("NVIDIA_API_KEY", "NGC_API_KEY"))
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            name = name.strip()
            value = value.strip().strip("\"'")
            existing = os.environ.get(name)
            if existing is not None:
                if name in _DOTENV_SHADOW_WARN and existing != value:
                    logger.warning(
                        "%s is already set in the environment and will not be taken from %s",
                        name,
                        candidate,
                    )
                continue
            if name == "CUGEO_PIPELINE_EMBED_ENDPOINT" and shell_key_present:
                logger.warning(
                    "Embedding endpoint from %s will receive credentials from the environment; "
                    "set CUGEO_PIPELINE_EMBED_ENDPOINT explicitly to confirm this route",
                    candidate,
                )
            os.environ[name] = value
        return


def resolve_api_key(explicit: str | None = None) -> str:
    """Return the NVIDIA API key, or explain how to supply one."""
    if not explicit:
        load_dotenv()
    key = explicit or os.environ.get("NVIDIA_API_KEY") or os.environ.get("NGC_API_KEY")
    if not key:
        raise MissingCredentialsError(
            "Image embedding needs the hosted NVIDIA VL embedding NIM, which requires an "
            "API key. Set NVIDIA_API_KEY (or NGC_API_KEY), write it to a .env file in the "
            "project root, or pass --api-key. Keys are available from https://build.nvidia.com/."
        )
    return key


def resolve_embedding_endpoint(explicit: str | None = None) -> str:
    """Return the embedding URL to call: *explicit*, ``CUGEO_PIPELINE_EMBED_ENDPOINT``, or the hosted NIM."""
    if not explicit:
        load_dotenv()
    endpoint = explicit or os.environ.get("CUGEO_PIPELINE_EMBED_ENDPOINT") or DEFAULT_EMBED_ENDPOINT
    _validate_embedding_endpoint(endpoint)
    return endpoint


def _validate_embedding_endpoint(endpoint: str) -> None:
    """Require encrypted credential transport except for loopback development."""
    parsed = urlsplit(endpoint)
    if parsed.username or parsed.password or not parsed.hostname:
        raise EmbeddingEndpointError("Embedding endpoint must have a host and no embedded credentials")
    if parsed.scheme == "https":
        return
    if parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}:
        return
    raise EmbeddingEndpointError("Embedding endpoint must use HTTPS; HTTP is supported only on loopback")


def resolve_embedding_model(explicit: str | None = None) -> str:
    """Return the embedding model id: *explicit*, ``CUGEO_PIPELINE_EMBED_MODEL``, or the build.nvidia.com id.

    A gateway sitting in front of the same weights may publish a different id,
    so the endpoint and the model id have to be configurable together.
    """
    if not explicit:
        load_dotenv()
    return explicit or os.environ.get("CUGEO_PIPELINE_EMBED_MODEL") or DEFAULT_EMBED_MODEL


def _rejection_hint(status: int, endpoint: str, model: str, api_key: str) -> str:
    """Explain a 401/403 in terms of the key style the endpoint actually wants."""
    hosted = "integrate.api.nvidia.com" in endpoint
    if api_key.startswith("sk-"):
        key_style = "a gateway virtual key (sk-...)"
    elif api_key.startswith("nvapi-"):
        key_style = "an NVIDIA key (nvapi-...)"
    else:
        key_style = "a key of unrecognized style"

    if hosted and api_key.startswith("sk-"):
        return (
            f"NVIDIA_API_KEY is {key_style}, but {endpoint} is the build.nvidia.com NIM, "
            "which only accepts nvapi-... keys. Either set NVIDIA_API_KEY to an nvapi-... key, "
            "or set CUGEO_PIPELINE_EMBED_ENDPOINT to your gateway's /v1/embeddings URL and CUGEO_PIPELINE_EMBED_MODEL "
            "to the id that gateway publishes."
        )
    if not hosted and api_key.startswith("nvapi-"):
        return (
            f"NVIDIA_API_KEY is {key_style}, but {endpoint} is not the build.nvidia.com NIM. "
            "Gateways generally issue their own credentials; use the key that gateway issued, "
            "or unset CUGEO_PIPELINE_EMBED_ENDPOINT to fall back to build.nvidia.com."
        )
    if not hosted and status == 403:
        return (
            f"The key reached {endpoint} but is not entitled to {model!r}. Gateways often republish "
            "a model under a prefixed id; list GET /v1/models on that gateway and set CUGEO_PIPELINE_EMBED_MODEL "
            "to the exact id it reports."
        )
    return (
        f"NVIDIA_API_KEY is {key_style} and was rejected by {endpoint} for model {model!r}. "
        "Confirm the key is valid for this endpoint and entitled to this model."
    )


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def tag_nim_embeddings(rows: Any, *, model: str, endpoint: str, vector_dim: int, preprocessing: dict) -> Any:
    """Attach a stable image recipe to NeMo records before VDB conversion.

    Endpoint identity excludes query strings and credentials. cuVS enforces
    equality of this recipe on append; other adapters retain it as metadata.
    """
    location = urlsplit(endpoint)
    identity = location._replace(query="", fragment="", netloc=location.netloc.rsplit("@", 1)[-1])
    contract = json.dumps({
        "encoder": "nim", "model": model, "endpoint": identity.geturl(),
        "vector_dim": vector_dim, "modality": "image", "granularity": "page",
        "preprocessing": preprocessing,
    }, sort_keys=True)

    def tag(metadata):
        if not isinstance(metadata, dict):
            raise ValueError("NIM embedding metadata must be a record")
        metadata = dict(metadata)
        content = metadata.get("content_metadata", {})
        if not isinstance(content, dict):
            raise ValueError("NIM content metadata must be a record")
        metadata["content_metadata"] = {**content, "embedding_contract": contract}
        return metadata

    if isinstance(rows, pd.DataFrame) and "metadata" in rows.columns:
        rows = rows.copy()
        rows["metadata"] = rows["metadata"].map(tag)
        return rows
    if isinstance(rows, list):
        def record(item):
            if isinstance(item, list):
                return [record(entry) for entry in item]
            if not isinstance(item, dict):
                raise ValueError("NIM embeddings must be NeMo records")
            return {**item, "metadata": tag(item.get("metadata"))}
        return [record(item) for item in rows]
    raise ValueError("NIM embeddings must have a metadata column or contain NeMo records")


def preflight_embedding(
    *,
    api_key: str,
    endpoint: str,
    model: str,
    timeout: float = 30.0,
) -> None:
    """Check image-request admission before reading imagery.

    Actual embedding batches still require validation before persistence.
    """
    _validate_embedding_endpoint(endpoint)
    image = io.BytesIO()
    Image.new("RGB", (1, 1)).save(image, format="PNG")
    image_b64 = base64.b64encode(image.getvalue()).decode("ascii")
    payload = json.dumps(
        {
            "input": [f"data:image/png;base64,{image_b64}"],
            "model": model,
            "encoding_format": "float",
            "input_type": "passage",
            "modality": "image",
            "truncate": "END",
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=payload,
        method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.build_opener(_NoRedirects()).open(request, timeout=timeout) as response:
            response.read(1)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        message = f"Embedding preflight failed: HTTP {exc.code} from {endpoint} for model {model!r}."
        if exc.code in (401, 403):
            message = f"{message}\n{_rejection_hint(exc.code, endpoint, model, api_key)}"
        if detail:
            message = f"{message}\nResponse: {detail}"
        raise EmbeddingEndpointError(message) from exc
    except urllib.error.URLError as exc:
        raise EmbeddingEndpointError(f"Could not reach the embedding endpoint {endpoint}: {exc.reason}") from exc
    logger.debug("Embedding preflight OK: %s model=%s", endpoint, model)


def build_sidecar(chips_dir: str | Path) -> pd.DataFrame:
    """Build the chip-manifest DataFrame joined onto embedded rows by filename."""
    records = read_manifest(chips_dir)
    if not records:
        raise ValueError(f"Chip manifest in {chips_dir} is empty; nothing to ingest.")
    frame = pd.DataFrame.from_records(records)
    missing = [field for field in CUGEO_PIPELINE_META_FIELDS if field not in frame.columns]
    if missing:
        raise ValueError(f"Chip manifest is missing expected columns: {missing}")
    return frame


def ingest_chips(
    chips_dir: str | Path,
    *,
    db_uri: str | None = None,
    table_name: str = DEFAULT_TABLE_NAME,
    api_key: str | None = None,
    embedding_endpoint: str | None = None,
    embed_model: str | None = None,
    overwrite: bool = True,
    limit: int | None = None,
    backend: str = DEFAULT_BACKEND,
    vector_dim: int = DEFAULT_VECTOR_DIM,
) -> IngestResult:
    """Embed every chip and upload with geo metadata after validating all vectors.

    Missing, non-finite or wrong-width vectors raise RuntimeError before either
    vector-store backend is constructed or overwritten.
    """
    from nemo_retriever import create_ingestor
    from nemo_retriever.operators.vdb import IngestVdbOperator

    from cugeo.pipeline.pipeline import count_embedded_rows
    from cugeo.pipeline.session_log import attach_session_log

    attach_session_log()
    db_uri = db_uri or default_db_uri(backend)
    chips_dir = Path(chips_dir).expanduser().resolve()
    sidecar = build_sidecar(chips_dir)
    if limit is not None:
        sidecar = sidecar.head(limit)

    chip_paths = [str(chips_dir / name) for name in sidecar["chip_file"]]
    missing = [path for path in chip_paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} chips listed in the manifest are missing, e.g. {missing[0]}")

    key = resolve_api_key(api_key)
    endpoint = resolve_embedding_endpoint(embedding_endpoint)
    model = resolve_embedding_model(embed_model)
    preflight_embedding(api_key=key, endpoint=endpoint, model=model)
    embed_kwargs: dict[str, Any] = {
        "embed_modality": "image",
        "api_key": key,
        "embedding_endpoint": endpoint,
        "model_name": model,
        "embed_model_name": model,
    }

    sidecar_kwargs = {
        "meta_dataframe": sidecar,
        "meta_source_field": "chip_file",
        "meta_fields": list(CUGEO_PIPELINE_META_FIELDS),
        "meta_join_key": "source_name",
    }

    logger.info("Ingesting %d chips into %s::%s via %s", len(chip_paths), db_uri, table_name, backend)
    ingestor = (
        create_ingestor(run_mode="inprocess")
        .files(chip_paths)
        # Satellite chips carry no glyphs, tables, or charts, so every detection
        # stage is disabled and the chip itself becomes the embedded page image.
        .extract_image_files(
            extract_text=False,
            extract_images=False,
            extract_tables=False,
            extract_charts=False,
            extract_infographics=False,
            extract_page_as_image=True,
            use_page_elements=False,
            use_table_structure=False,
        )
        .embed(**embed_kwargs)
    )

    rows = ingestor.ingest()
    embedded_count = count_embedded_rows(rows, vector_dim=vector_dim)
    if not embedded_count or embedded_count != len(chip_paths):
        raise RuntimeError(
            f"Embedding produced {embedded_count} usable vectors for {len(chip_paths)} chip rows; "
            "the vector store was not modified."
        )
    rows = tag_nim_embeddings(
        rows, model=model, endpoint=endpoint, vector_dim=vector_dim,
        preprocessing={"source": "png-file", "extract_page_as_image": True},
    )
    store_kwargs = vdb_kwargs_for(
        backend,
        uri=str(db_uri),
        table_name=table_name,
        vector_dim=vector_dim,
        overwrite=overwrite,
    )
    with ingestion_run(str(db_uri), table_name, overwrite=overwrite):
        upload = IngestVdbOperator(
            vdb=build_vdb(backend, **store_kwargs),
            vdb_kwargs={**store_kwargs, **sidecar_kwargs},
        )
        upload(rows)
    return IngestResult(
        chips_ingested=embedded_count,
        table_name=table_name,
        db_uri=str(db_uri),
        rows=rows,
    )
