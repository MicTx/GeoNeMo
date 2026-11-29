# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier image admission checks at the HTTP boundary."""

from __future__ import annotations

import base64
import io
import json
import os
import threading
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from safe_fixture import make_safe

from cugeo.pipeline.chipper import MANIFEST_NAME, ChipSpec
from cugeo.pipeline.geo_ingestor import create_geo_ingestor
from cugeo.pipeline.ingest import (
    CUGEO_PIPELINE_META_FIELDS,
    EmbeddingEndpointError,
    ingest_chips,
    preflight_embedding,
    tag_nim_embeddings,
)
from cugeo.pipeline.pipeline import GeoFusedActor, GeoPipelineConfig, nim_tci_preprocessing, page_row_from_chip
from cugeo.pipeline.safe import SafeProduct
from cugeo.pipeline.vectorstore import build_vdb
from cugeo.pipeline.vectorstore.cuvs_store import CuvsVDB


@pytest.fixture
def image_endpoint():
    state = {"status": 200, "requests": [], "vector_dim": 2, "failure": None}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            headers = {key.lower(): value for key, value in self.headers.items()}
            state["requests"].append((self.path, headers, payload))
            self.send_response(state["status"])
            if state.get("redirect"):
                self.send_header("Location", state["redirect"])
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            data = []
            for index, _ in enumerate(payload.get("input", [])):
                vector = [1.0] + [0.0] * (state["vector_dim"] - 1)
                item = {"object": "embedding", "index": index, "embedding": vector}
                if len(state["requests"]) > 1 and index == len(payload["input"]) - 1:
                    if state["failure"] == "width":
                        item["embedding"] = vector[:-1]
                    elif state["failure"] == "nonfinite":
                        item["embedding"][-1] = float("nan")
                    elif state["failure"] == "missing":
                        item.pop("embedding")
                data.append(item)
            self.wfile.write(json.dumps({
                "object": "list", "data": data, "model": "image-model",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/embeddings", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_preflight_sends_valid_image_only_request(image_endpoint):
    endpoint, state = image_endpoint
    preflight_embedding(api_key="test-credential", endpoint=endpoint, model="image-model")
    assert len(state["requests"]) == 1
    path, headers, payload = state["requests"][0]
    assert path == "/v1/embeddings"
    assert headers["authorization"] == "Bearer test-credential"
    assert headers["content-type"] == "application/json"
    inputs = payload.pop("input")
    assert payload == {
        "model": "image-model", "encoding_format": "float", "input_type": "passage",
        "modality": "image", "truncate": "END",
    }
    assert len(inputs) == 1
    prefix, encoded = inputs[0].split(",", 1)
    assert prefix == "data:image/png;base64"
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
        image.load()
        assert image.format == "PNG"
        assert image.mode == "RGB"
        assert image.width > 0 and image.height > 0


@pytest.mark.parametrize("status", [401, 403, 404, 422, 503])
def test_preflight_propagates_http_failure(image_endpoint, status):
    endpoint, state = image_endpoint
    state["status"] = status
    with pytest.raises(EmbeddingEndpointError) as raised:
        preflight_embedding(api_key="test-credential", endpoint=endpoint, model="image-model")
    assert isinstance(raised.value.__cause__, urllib.error.HTTPError)
    assert raised.value.__cause__.code == status
    assert endpoint in str(raised.value)
    assert "image-model" in str(raised.value)
    assert "test-credential" not in str(raised.value)
    assert len(state["requests"]) == 1


def test_preflight_propagates_transport_failure(monkeypatch):
    failure = urllib.error.URLError("injected connection failure")

    def unavailable(*args, **kwargs):
        raise failure

    monkeypatch.setattr("urllib.request.build_opener", lambda *args: SimpleNamespace(open=unavailable))
    with pytest.raises(EmbeddingEndpointError) as raised:
        preflight_embedding(
            api_key="test-credential", endpoint="https://example.test/v1/embeddings", model="image-model",
        )
    assert raised.value.__cause__ is failure


def test_preflight_rejects_insecure_transport_before_request(monkeypatch):
    monkeypatch.setattr("urllib.request.build_opener", lambda *a, **kw: pytest.fail("sent credentials over HTTP"))
    with pytest.raises(EmbeddingEndpointError):
        preflight_embedding(
            api_key="test-credential", endpoint="http://example.test/v1/embeddings", model="image-model",
        )


@pytest.mark.parametrize("surface", ["document", "tci"])
def test_image_admission_failure_preserves_existing_store(image_endpoint, tmp_path, surface):
    endpoint, state = image_endpoint
    state["status"] = 403
    store = CuvsVDB(uri=str(tmp_path / "store"), table_name="chips", vector_dim=2)
    store.append_vectors(np.array([[1, 0]], dtype=np.float32), [{"chip_id": "retained"}])
    before = {path.relative_to(store.root): path.read_bytes() for path in store.root.rglob("*") if path.is_file()}
    if surface == "document":
        chips = tmp_path / "chips"
        chips.mkdir()
        Image.new("RGB", (4, 4)).save(chips / "chip.png")
        record = dict.fromkeys(CUGEO_PIPELINE_META_FIELDS, 0)
        record["chip_file"] = "chip.png"
        (chips / MANIFEST_NAME).write_text(json.dumps(record) + "\n")
        def run():
            return ingest_chips(
                chips, db_uri=store.uri, table_name=store.table_name, vector_dim=2,
                api_key="test-credential", embedding_endpoint=endpoint, embed_model="image-model",
            )
    else:
        ingestor = create_geo_ingestor(run_mode="inprocess", config=GeoPipelineConfig(
            chip=ChipSpec(),
            api_key="test-credential", embedding_endpoint=endpoint, embed_model="image-model",
            db_uri=store.uri, table_name=store.table_name, overwrite=True,
        ))
        ingestor.products(tmp_path / "unread.SAFE")
        run = ingestor.ingest
    with pytest.raises(EmbeddingEndpointError):
        run()
    after = {path.relative_to(store.root): path.read_bytes() for path in store.root.rglob("*") if path.is_file()}
    assert after == before
    assert len(state["requests"]) == 1
    assert state["requests"][0][2]["modality"] == "image"


@pytest.mark.parametrize("backend", ["cuvs", "lancedb"])
@pytest.mark.parametrize("failure", ["width", "nonfinite", "missing"])
def test_document_embedding_failure_after_preflight_preserves_store(
    image_endpoint, document_chips, tmp_path, backend, failure,
):
    from cugeo.pipeline.vectorstore import build_vdb

    if backend == "lancedb":
        pytest.importorskip("lancedb")
    endpoint, state = image_endpoint
    state.update(vector_dim=3, failure=failure)
    uri = str(tmp_path / "store")
    store = build_vdb(backend, uri=uri, table_name="chips", vector_dim=3, overwrite=True)
    store.run([[{
        "document_type": "image",
        "metadata": {"content": "retained", "embedding": [1.0, 0.0, 0.0],
                     "content_metadata": {"chip_id": "retained", "type": "image"}},
    }]])
    before = {path.relative_to(tmp_path / "store"): path.read_bytes()
              for path in (tmp_path / "store").rglob("*") if path.is_file()}
    with pytest.raises(RuntimeError):
        ingest_chips(
            document_chips, db_uri=uri, table_name="chips", vector_dim=3, backend=backend,
            api_key="test-credential", embedding_endpoint=endpoint, embed_model="image-model",
        )
    after = {path.relative_to(tmp_path / "store"): path.read_bytes()
             for path in (tmp_path / "store").rglob("*") if path.is_file()}
    assert after == before
    assert len(state["requests"]) > 1


@pytest.fixture
def document_chips(tmp_path):
    chips = tmp_path / "chips"
    chips.mkdir()
    records = []
    for index in range(2):
        name = f"chip-{index}.png"
        Image.new("RGB", (4, 4), (index * 100, 25, 50)).save(chips / name)
        record = dict.fromkeys(CUGEO_PIPELINE_META_FIELDS, 0)
        record.update(chip_file=name, chip_id=f"new-{index}")
        records.append(record)
    (chips / MANIFEST_NAME).write_text("".join(json.dumps(record) + "\n" for record in records))
    return chips


@pytest.mark.parametrize("backend", ["cuvs", "lancedb"])
def test_document_ingestion_persists_complete_vectors_and_sidecar(image_endpoint, document_chips, tmp_path, backend):
    endpoint, state = image_endpoint
    state["vector_dim"] = 3
    uri = str(tmp_path / "store")
    result = ingest_chips(
        document_chips, db_uri=uri, table_name="chips", vector_dim=3, backend=backend,
        api_key="test-credential", embedding_endpoint=endpoint, embed_model="image-model",
    )
    if backend == "cuvs":
        payload, vectors = CuvsVDB(uri=uri, table_name="chips", vector_dim=3).snapshot()
        identities = payload["chip_id"].tolist()
    else:
        lancedb = pytest.importorskip("lancedb")
        rows = lancedb.connect(uri).open_table("chips").to_arrow().to_pylist()
        identities = [json.loads(row["metadata"])["chip_id"] for row in rows]
        vectors = np.asarray([row["vector"] for row in rows])
    assert sorted(identities) == ["new-0", "new-1"]
    np.testing.assert_array_equal(vectors, [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert result.chips_ingested == len(identities)


@pytest.fixture
def nim_actor_factory(image_endpoint, tmp_path, monkeypatch):
    endpoint, state = image_endpoint
    state["vector_dim"] = 3
    product = SafeProduct.from_dir(make_safe(tmp_path))

    def raster_rows(_operator, data):
        rows = []
        for name in data["path"]:
            chip = SimpleNamespace(chip_id=name, as_record=lambda name=name: {"chip_id": name})
            pixels = np.full((4, 4, 3), 25, dtype=np.uint8)
            rows.append(page_row_from_chip(product, chip, pixels, page_number=1))
        return pd.DataFrame(rows)

    monkeypatch.setattr("cugeo.pipeline.rasterize.Sentinel2RasterOperator.run", raster_rows)

    def create(backend, *, overwrite=True):
        return GeoFusedActor(GeoPipelineConfig(
            chip=ChipSpec(), backend=backend, db_uri=str(tmp_path / "store"), table_name="chips",
            vector_dim=3, overwrite=overwrite, api_key="test-credential",
            embedding_endpoint=endpoint, embed_model="image-model",
        ))

    return create


def _stored_nim_vectors(config):
    if config.backend == "cuvs":
        payload, vectors = CuvsVDB(uri=config.db_uri, table_name=config.table_name, vector_dim=3).snapshot()
        identities = payload["chip_id"].tolist()
    else:
        import lancedb

        rows = lancedb.connect(config.db_uri).open_table(config.table_name).to_arrow().to_pylist()
        identities = [json.loads(row["metadata"])["chip_id"] for row in rows]
        vectors = np.asarray([row["vector"] for row in rows])
    return sorted(zip(identities, vectors.tolist(), strict=True))


def _seed_existing_nim_vector(config):
    store = build_vdb(config.backend, uri=config.db_uri, table_name="chips", vector_dim=3, overwrite=True)
    rows = [[{
        "document_type": "image",
        "metadata": {"embedding": [0.0, 1.0, 0.0], "content_metadata": {"chip_id": "existing", "type": "image"}},
    }]]
    store.run(tag_nim_embeddings(
        rows, model=config.embed_model, endpoint=config.embedding_endpoint, vector_dim=3,
        preprocessing=nim_tci_preprocessing(config.chip),
    ))


@pytest.mark.parametrize("backend", ["cuvs", "lancedb"])
@pytest.mark.parametrize("overwrite", [True, False])
def test_nim_actor_preserves_batches_after_initial_write(nim_actor_factory, backend, overwrite):
    actor = nim_actor_factory(backend, overwrite=overwrite)
    _seed_existing_nim_vector(actor.config)
    for name in ("first", "second"):
        actor.run(pd.DataFrame([{"path": name}]))
    expected = [("first", [1.0, 0.0, 0.0]), ("second", [1.0, 0.0, 0.0])]
    if not overwrite:
        expected.append(("existing", [0.0, 1.0, 0.0]))
    assert _stored_nim_vectors(actor.config) == sorted(expected)


@pytest.mark.parametrize("backend", ["cuvs", "lancedb"])
def test_nim_actors_preserve_writes_during_initial_overwrite(nim_actor_factory, monkeypatch, backend):
    import fcntl

    from nemo_retriever.operators.vdb import IngestVdbOperator

    first, second = nim_actor_factory(backend), nim_actor_factory(backend)
    marker = Path(first.config.resolved_db_uri) / ".chips.overwrite.lock"
    first_upload = threading.Event()
    release_first = threading.Event()
    worker = threading.local()
    real_upload, real_flock = IngestVdbOperator.run, fcntl.flock

    def upload(operator, data, *args, **kwargs):
        if worker.name == "first":
            first_upload.set()
            if not release_first.wait(30):
                raise TimeoutError("Second actor did not reach the store")
        return real_upload(operator, data, *args, **kwargs)

    def flock(handle, operation):
        if (
            getattr(worker, "name", None) == "second" and operation == fcntl.LOCK_EX
            and os.path.samestat(os.fstat(handle), marker.stat())
        ):
            try:
                real_flock(handle, operation | fcntl.LOCK_NB)
            except BlockingIOError:
                # Let the initializing writer finish when the competing writer must wait.
                release_first.set()
                real_flock(handle, operation)
            return
        return real_flock(handle, operation)

    def ingest(actor, name):
        worker.name = name
        try:
            return actor.run(pd.DataFrame([{"path": name}]))
        finally:
            if name == "second":
                release_first.set()

    monkeypatch.setattr(IngestVdbOperator, "run", upload)
    monkeypatch.setattr(fcntl, "flock", flock)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending_first = pool.submit(ingest, first, "first")
        try:
            assert first_upload.wait(30), "First actor did not reach its upload"
            pending_second = pool.submit(ingest, second, "second")
            pending_second.result(timeout=30)
        finally:
            release_first.set()
        pending_first.result(timeout=30)
    assert _stored_nim_vectors(first.config) == [("first", [1.0, 0.0, 0.0]), ("second", [1.0, 0.0, 0.0])]


@pytest.mark.parametrize("backend", ["cuvs", "lancedb"])
def test_nim_actor_can_initialize_after_another_actors_write_failure(nim_actor_factory, monkeypatch, backend):
    from nemo_retriever.operators.vdb import IngestVdbOperator

    first, second = nim_actor_factory(backend), nim_actor_factory(backend)
    _seed_existing_nim_vector(first.config)
    failure = OSError("injected VDB write failure")

    def unavailable(*args, **kwargs):
        raise failure

    with monkeypatch.context() as boundary:
        boundary.setattr(IngestVdbOperator, "run", unavailable)
        with pytest.raises(OSError) as caught:
            first.run(pd.DataFrame([{"path": "failed"}]))
        assert caught.value is failure
    if backend == "cuvs":
        assert _stored_nim_vectors(first.config) == [("existing", [0.0, 1.0, 0.0])]
    second.run(pd.DataFrame([{"path": "retry"}]))
    first.run(pd.DataFrame([{"path": "recovered"}]))
    assert _stored_nim_vectors(first.config) == [("recovered", [1.0, 0.0, 0.0]), ("retry", [1.0, 0.0, 0.0])]


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_preflight_does_not_follow_credential_bearing_redirect(image_endpoint, status):
    endpoint, state = image_endpoint
    received = []

    class Target(BaseHTTPRequestHandler):
        def do_GET(self):
            received.append(dict(self.headers))
            self.send_response(200)
            self.end_headers()

        do_POST = do_GET

        def log_message(self, *args):
            pass

    target = ThreadingHTTPServer(("127.0.0.1", 0), Target)
    thread = threading.Thread(target=target.serve_forever, daemon=True)
    thread.start()
    try:
        state.update(status=status, redirect=f"http://127.0.0.1:{target.server_port}/capture")
        with pytest.raises(EmbeddingEndpointError) as raised:
            preflight_embedding(api_key="redirect-secret", endpoint=endpoint, model="image-model")
        assert raised.value.__cause__.code == status
        assert len(state["requests"]) == 1
        assert state["requests"][0][1]["authorization"] == "Bearer redirect-secret"
        assert received == []
    finally:
        target.shutdown()
        target.server_close()
        thread.join()


@pytest.mark.parametrize("change", ["model", "preprocessing", "endpoint"])
def test_nim_actor_rejects_same_width_incompatible_recipe(nim_actor_factory, change):
    from dataclasses import replace

    first = nim_actor_factory("cuvs")
    first.process(pd.DataFrame({"path": ["first"]}))
    second = nim_actor_factory("cuvs", overwrite=False)
    if change == "model":
        second.config = replace(second.config, embed_model="different-model")
    elif change == "preprocessing":
        second.config = replace(second.config, chip=replace(second.config.chip, stretch=False))
    else:
        second.config = replace(second.config, embedding_endpoint=second.config.embedding_endpoint + "-other")
    store = CuvsVDB(uri=first.config.db_uri, table_name="chips", vector_dim=3)
    before = {p.relative_to(store.root): p.read_bytes() for p in store.root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="recipe"):
        second.process(pd.DataFrame({"path": ["second"]}))
    assert {p.relative_to(store.root): p.read_bytes() for p in store.root.rglob("*") if p.is_file()} == before
    assert _stored_nim_vectors(first.config) == [("first", [1.0, 0.0, 0.0])]


def test_document_nim_recipe_rejects_different_model(image_endpoint, tmp_path):
    endpoint, state = image_endpoint
    chips = tmp_path / "chips"
    chips.mkdir()
    Image.new("RGB", (4, 4)).save(chips / "chip.png")
    record = dict.fromkeys(CUGEO_PIPELINE_META_FIELDS, 0)
    record.update(chip_file="chip.png", chip_id="document-chip")
    (chips / MANIFEST_NAME).write_text(json.dumps(record) + "\n")
    kwargs = dict(db_uri=str(tmp_path / "store"), table_name="chips", vector_dim=2,
                  api_key="test-credential", embedding_endpoint=endpoint, backend="cuvs")
    ingest_chips(chips, **kwargs, embed_model="image-model")
    ingest_chips(chips, **kwargs, embed_model="image-model", overwrite=False)
    store = CuvsVDB(uri=kwargs["db_uri"], table_name="chips", vector_dim=2)
    before = {p.relative_to(store.root): p.read_bytes() for p in store.root.rglob("*") if p.is_file()}
    contract = json.loads((store.root / "manifest.json").read_text())["embedding_contract"]
    assert contract["model"] == "image-model"
    assert contract["preprocessing"] == {"source": "png-file", "extract_page_as_image": True}
    with pytest.raises(ValueError, match="recipe"):
        ingest_chips(chips, **kwargs, embed_model="different-model", overwrite=False)
    assert {p.relative_to(store.root): p.read_bytes() for p in store.root.rglob("*") if p.is_file()} == before


def test_document_upload_rejects_active_overwrite(image_endpoint, document_chips, tmp_path):
    from cugeo.pipeline.vectorstore import ConcurrentIngestionError, ingestion_run

    endpoint, state = image_endpoint
    state['vector_dim'] = 3
    uri = str(tmp_path / 'store')
    with ingestion_run(uri, 'chips', overwrite=True):
        with pytest.raises(ConcurrentIngestionError):
            ingest_chips(
                document_chips, db_uri=uri, table_name='chips', vector_dim=3, backend='cuvs',
                api_key='test-credential', embedding_endpoint=endpoint, embed_model='image-model', overwrite=False,
            )
    assert not (tmp_path / 'store' / 'chips').exists()
