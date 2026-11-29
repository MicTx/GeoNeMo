# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""External dataset authority checks actual pinned bytes, never producer-local paths."""

import hashlib
import json
from dataclasses import replace

import pytest

from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.knowledge.embedding_retrieval.datasets import DatasetConfig, DatasetSources
from geonemo.knowledge.embedding_retrieval.deployment import ExternalSpaceConfig


@pytest.fixture
def dataset(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    (tmp_path / "parts").mkdir()
    fragment = tmp_path / "parts" / "part-1.parquet"
    pq.write_table(pa.table({"vector": [[1.0] * 1024]}), fragment)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"fragments": [fragment.name], "vector_dim": 1024}))
    config = DatasetConfig(
        id="example",
        root=tmp_path,
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )
    return config, DatasetSources([config]), fragment


def test_pinned_source_retains_snapshot_ancestry_and_detects_mutation(dataset):
    config, sources, path = dataset
    source = sources.source("example", path.name)
    assert source.revision == hashlib.sha256(path.read_bytes()).hexdigest()
    assert str(config.root) not in source.metadata_json + source.source_id
    assert json.loads(source.metadata_json)["dataset_revision"] == config.manifest_sha256
    assert sources.read(source, max_bytes=1024) == path.read_bytes()
    assert sources.eligible([source], historical=False) == {source.id}
    path.write_bytes(b"changed fragment")
    assert sources.eligible([source], historical=True) == set()
    with pytest.raises(RetrievalError):
        sources.source("example", path.name)


@pytest.mark.parametrize(
    "mutation", ["traversal", "unknown", "file-link", "parts-link", "manifest"]
)
def test_dataset_authority_rejects_escape_or_changed_snapshot(dataset, tmp_path, mutation):
    _, sources, path = dataset
    name = path.name
    if mutation == "traversal":
        name = "../part-1.parquet"
    elif mutation == "unknown":
        name = "part-2.parquet"
    elif mutation == "file-link":
        path.unlink()
        path.symlink_to(tmp_path / "manifest.json")
    elif mutation == "parts-link":
        path.parent.rename(tmp_path / "elsewhere")
        path.parent.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    else:
        sources.source("example", name)  # prime the pinned metadata cache
        (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(RetrievalError, match="unavailable"):
        sources.source("example", name)


def test_dataset_fragment_budgets_and_forged_ancestry_are_enforced(dataset):
    config, sources, path = dataset
    source = sources.source("example", path.name)
    assert sources.eligible([replace(source, revision="0" * 64)], historical=True) == set()
    with pytest.raises(RetrievalError):
        sources.read(source, max_bytes=1)
    small = DatasetSources([config.model_copy(update={"max_fragment_bytes": 1})])
    with pytest.raises(RetrievalError):
        small.source("example", path.name)


def test_external_space_is_distinct_and_requires_pinned_scientific_identity():
    config = ExternalSpaceConfig(
        model="clay-v1.5",
        weights_sha256="a" * 64,
        preparation_revision="b" * 40,
        preparation_json='{"chip_size":128,"normalization":"l2"}',
        dimension=1024,
        output="normalized-cls",
    )
    recipe, space = config.contracts()
    other = config.model_copy(update={"preparation_json": '{"chip_size":256}'}).contracts()[1]
    assert space.id != other.id
    assert space.preparation_id == recipe.id and space.metric == "squared_l2"
    with pytest.raises(ValueError):
        ExternalSpaceConfig.model_validate(config.model_dump() | {"weights_sha256": "latest"})


def test_precomputed_space_can_use_snapshot_identity_without_claiming_verified_weights():
    body = {
        "model": "producer-reported-clay-v1.5",
        "dataset_revision": "a" * 64,
        "preparation_revision": "b" * 40,
        "preparation_json": '{"chip_size":128,"normalization":"l2"}',
        "dimension": 1024,
        "output": "normalized-cls",
    }
    recipe, space = ExternalSpaceConfig(**body).contracts()
    assert space.weights_digest is None
    assert space.compatibility == "producer-snapshot:" + body["dataset_revision"]
    other = ExternalSpaceConfig(**(body | {"dataset_revision": "c" * 64})).contracts()[1]
    assert space.id != other.id and space.preparation_id == recipe.id
    with pytest.raises(ValueError, match="isolated dataset snapshot"):
        ExternalSpaceConfig(**(body | {"weights_sha256": "d" * 64}))
    with pytest.raises(ValueError, match="isolated dataset snapshot"):
        ExternalSpaceConfig(**(body | {"dataset_revision": None}))
    with pytest.raises(ValueError, match="isolated producer snapshot"):
        replace(space, compatibility="same-encoder")
