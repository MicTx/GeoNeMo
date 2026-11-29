# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand GPU parity: installed Clay weights and a matching TensorRT plan are required.

Run with the clay/tensorrt extras on the target GPU. The PyTorch FP32 reference
uses the upstream checkpoint; BF16 plans must meet the documented cosine bounds.
"""

import pytest


@pytest.fixture
def torch_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT parity requires a CUDA device")
    return torch


def test_tensorrt_full_and_partial_batches_match_upstream_fp32(torch_cuda):
    torch = torch_cuda
    pytest.importorskip("tensorrt")
    pytest.importorskip("claymodel")
    from cugeo.pipeline.clay_embed import ClayEncoder, local_clay_checkpoint
    from cugeo.pipeline.clay_tensorrt import resolve_engine_path

    if local_clay_checkpoint() is None:
        pytest.skip("Clay v1.5 checkpoint is not present in CUGEO_PIPELINE_CLAY_DIR or its default cache")
    try:
        resolve_engine_path()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    reference = ClayEncoder(device="cuda", impl="pytorch", precision="fp32")
    generator = torch.Generator(device="cuda").manual_seed(953)
    chips = [torch.rand((256, 256, 10), generator=generator, device="cuda") * 10000 for _ in range(64)]
    cube = reference.prepare_cuda_batch(
        chips, times=[(0.0, 1.0, 0.0, 1.0)] * 64,
        latlons=[(0.0, 1.0, 0.0, 1.0)] * 64, gsds=[10.0] * 64,
    )
    expected = {}
    for count in (64, 7, 1):
        batch = {key: value[:count] if key in {"pixels", "time", "latlon"} else value for key, value in cube.items()}
        expected[count] = reference.encode_cuda_batch(batch).clone()
    del reference
    torch.cuda.empty_cache()
    accelerated = ClayEncoder(device="cuda", impl="tensorrt")
    for count in (64, 7, 1):
        batch = {key: value[:count] if key in {"pixels", "time", "latlon"} else value for key, value in cube.items()}
        actual = accelerated.encode_cuda_batch(batch)
        assert actual.shape == (count, 1024)
        assert torch.isfinite(actual).all()
        cosine = torch.nn.functional.cosine_similarity(actual, expected[count])
        assert float(cosine.min()) > 0.995
        assert float(cosine.mean()) > 0.999
