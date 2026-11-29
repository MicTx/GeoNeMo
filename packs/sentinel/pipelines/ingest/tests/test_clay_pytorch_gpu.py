# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CUDA parity against the upstream Clay checkpoint, without downloads.

The selective FP16 recipe must match upstream autocast with an FP32 patch
module, and retain minimum/mean cosine similarity of 0.995/0.999 to FP32.
"""

import json
import os
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def upstream():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Clay precision parity requires a CUDA device")
    model = pytest.importorskip("claymodel.model")
    from cugeo.pipeline.clay_embed import CLAY_HF_FILE, CLAY_HF_REPO, CLAY_HF_REVISION, local_clay_checkpoint

    checkpoint = local_clay_checkpoint()
    if checkpoint is None:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        try:
            checkpoint = hf_hub_download(CLAY_HF_REPO, CLAY_HF_FILE, revision=CLAY_HF_REVISION, local_files_only=True)
        except LocalEntryNotFoundError:
            pytest.skip("Clay v1.5 checkpoint is not cached locally")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    weights = {
        key.removeprefix("model.encoder."): value
        for key, value in state["state_dict"].items()
        if key.startswith("model.encoder.")
    }
    with torch.device("meta"):
        encoder = model.Encoder(
            mask_ratio=0.0, patch_size=8, shuffle=False, dim=1024,
            depth=24, heads=16, dim_head=64, mlp_ratio=4,
        )
    encoder.load_state_dict(weights, strict=True, assign=True)
    encoder.eval().to("cuda")
    del state, weights
    yield torch, encoder
    encoder.cpu()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("size", [128, 256])
def test_default_matches_upstream_selective_fp16(upstream, size):
    torch, reference = upstream
    from cugeo.pipeline.clay_embed import ClayEncoder

    accelerated = ClayEncoder(device="cuda", impl="pytorch", chip_size=size)
    generator = torch.Generator(device="cuda").manual_seed(953)
    chips = [torch.rand((size, size, 10), generator=generator, device="cuda") * 10000 for _ in range(64)]
    cube = accelerated.prepare_cuda_batch(
        chips, times=[(0.0, 1.0, 0.0, 1.0)] * 64,
        latlons=[(0.0, 1.0, 0.0, 1.0)] * 64, gsds=[10.0] * 64,
    )
    previous_precision = torch.get_float32_matmul_precision()
    previous_cudnn = torch.backends.cudnn.allow_tf32
    original_patch = reference.patch_embedding.forward
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        for count in (64, 7, 1):
            batch = {
                key: value[:count] if key in {"pixels", "time", "latlon"} else value
                for key, value in cube.items()
            }
            with torch.inference_mode(), torch.autocast("cuda", enabled=False):
                reference.patch_embedding.forward = original_patch
                encoded, *_ = reference(batch)
                fp32 = torch.nn.functional.normalize(encoded[:, 0, :].float(), dim=1)
            reference.patch_embedding.forward = torch.autocast("cuda", enabled=False)(original_patch)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                encoded, *_ = reference(batch)
                expected = torch.nn.functional.normalize(encoded[:, 0, :].float(), dim=1)
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.allow_tf32 = True
            actual = accelerated.encode_cuda_batch(batch)
            assert torch.get_float32_matmul_precision() == "high"
            assert torch.backends.cudnn.allow_tf32
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
            assert actual.dtype == torch.float32
            assert actual.shape == (count, 1024)
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            cosine = torch.nn.functional.cosine_similarity(actual, fp32)
            assert float(cosine.min()) > 0.995
            assert float(cosine.mean()) > 0.999
    finally:
        reference.patch_embedding.forward = original_patch
        torch.set_float32_matmul_precision(previous_precision)
        torch.backends.cudnn.allow_tf32 = previous_cudnn


@pytest.mark.parametrize("size,precision", [(128, None), (256, None), (128, "fp32")])
def test_cli_persists_selected_precision(upstream, tmp_path, size, precision):
    """On-demand external L2A ingestion; inspect both the manifest and Parquet rows."""
    source = os.environ.get("CUGEO_PIPELINE_SAFE_PRODUCT")
    if not source:
        pytest.skip("CUGEO_PIPELINE_SAFE_PRODUCT must name an external L2A product")
    from typer.testing import CliRunner

    from cugeo.pipeline.cli import app
    from cugeo.pipeline.vectorstore.cuvs_store import CuvsVDB

    arguments = [
        "--no-log-file", "pipeline", source, "--run-mode", "inprocess",
        "--size", str(size), "--limit", "7", "--clay-batch-size", "4", "--db-uri", str(tmp_path),
    ]
    if precision is not None:
        arguments += ["--clay-precision", precision]
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, (result.output, result.exception)
    assert "Ingested 7 L2A chips" in result.output
    store = CuvsVDB(uri=str(tmp_path), table_name="sentinel2_chips", vector_dim=1024)
    manifest = store._manifest()
    expected = precision or "fp16-patch32"
    assert manifest["rows"] == 7
    assert manifest["embedding_contract"]["precision"] == expected
    assert manifest["embedding_contract"]["chip_size"] == size
    pq = pytest.importorskip("pyarrow.parquet")
    rows = [
        row for fragment in manifest["fragments"]
        for row in pq.read_table(Path(store.parts_dir) / fragment).to_pylist()
    ]
    assert len(rows) == 7
    for row in rows:
        assert row["precision"] == expected
        assert json.loads(row["metadata_json"])["precision"] == expected
        assert json.loads(row["embedding_contract"])["precision"] == expected


@pytest.mark.parametrize("size", [128, 256])
def test_explicit_fp32_disables_enclosing_autocast(upstream, size):
    torch, reference = upstream
    from cugeo.pipeline.clay_embed import ClayEncoder

    encoder = ClayEncoder(device="cuda", impl="pytorch", chip_size=size, precision="fp32")
    generator = torch.Generator(device="cuda").manual_seed(953)
    chips = [torch.rand((size, size, 10), generator=generator, device="cuda") * 10000]
    cube = encoder.prepare_cuda_batch(
        chips, times=[(0.0, 1.0, 0.0, 1.0)], latlons=[(0.0, 1.0, 0.0, 1.0)], gsds=[10.0],
    )
    previous_precision = torch.get_float32_matmul_precision()
    previous_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            encoded, *_ = reference(cube)
            expected = torch.nn.functional.normalize(encoded[:, 0, :].float(), dim=1)
        with torch.autocast("cuda", dtype=torch.float16):
            actual = encoder.encode_cuda_batch(cube)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        torch.backends.cudnn.allow_tf32 = previous_cudnn
