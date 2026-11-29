# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Required CUDA + torch.compile smoke test; no CPU fallback or CUDA skip.

Run with ``.venv/bin/python tests/smoke_sta_cuda.py``. Set CUDA_VISIBLE_DEVICES
to select an available GPU. The ordinary CPU unit tests are complementary.
"""

import itertools
from math import prod, sqrt

import torch
from torch.nn.attention.flex_attention import flex_attention

from little_engine_core.attn import build_sta_xyztw


def reference_mask(grid, window, tokens_per_tile, device, stride_tiles=(1, 1, 1, 1)):
    """Enumerate tile coordinates independently of the production index decoder."""
    nx, ny, nz, nt, nw = grid
    coords = list(itertools.product(range(nt), range(nz), range(ny), range(nx), range(nw)))
    coords = torch.tensor(coords, device=device)
    allowed = torch.ones((len(coords), len(coords)), dtype=torch.bool, device=device)
    for column, size, extent, step in zip((3, 2, 1, 0), grid[:4], window, stride_tiles):
        # Enumerate legal windows and choose the closest center to the query cell.
        # Ascending starts break ties toward lower coordinates, independently of
        # the production halo/clamping formula.
        neighborhoods = []
        for query in range(size):
            twice_center = 2 * (query // step) * step + step - 1
            start = min(
                range(size - extent + 1),
                key=lambda start: abs(2 * start + extent - 1 - twice_center),
            )
            keys = range(start, start + extent)
            neighborhoods.append([key in keys for key in range(size)])
        axis_mask = torch.tensor(neighborhoods, device=device)
        allowed &= axis_mask[coords[:, column, None], coords[None, :, column]]
    return allowed.repeat_interleave(tokens_per_tile, 0).repeat_interleave(tokens_per_tile, 1)


def check_case(
    compiled_attention, name, grid, window, tile_tokens, block_size, dtype=torch.bfloat16,
    *, stride_tiles=(1, 1, 1, 1),
):
    device = torch.device("cuda:0")
    length = prod(grid) * tile_tokens
    print(f"{name}: N={length}, tile={tile_tokens}, blocks={block_size}, {dtype}", flush=True)
    block_mask = build_sta_xyztw(
        grid, window, tile_tokens, stride_tiles=stride_tiles, device=device, block_size=block_size
    )
    assert block_mask.kv_indices.is_cuda
    assert block_mask.seq_lengths == (length, length)
    expected_mask = reference_mask(grid, window, tile_tokens, device, stride_tiles)
    q, k, v = (
        torch.randn(2, 2, length, 64, device=device, dtype=dtype, requires_grad=True)
        for _ in range(3)
    )
    reference_inputs = tuple(x.detach().float().requires_grad_() for x in (q, k, v))
    rq, rk, rv = reference_inputs
    scores = (rq @ rk.transpose(-2, -1)) / sqrt(q.shape[-1])
    reference = scores.masked_fill(~expected_mask, -torch.inf).softmax(-1) @ rv
    upstream = torch.randn_like(q)
    reference_grads = torch.autograd.grad(reference, reference_inputs, upstream.float())

    # Match compute tiles for the explicit asymmetric mask; leave defaults untuned.
    options = None
    if isinstance(block_size, tuple):
        bm, bn = block_size
        options = {"BLOCK_M": bm, "BLOCK_N": bn}

    # Exercise first execution and reuse of compiled forward/backward kernels.
    for iteration in range(2):
        actual = compiled_attention(q, k, v, block_mask=block_mask, kernel_options=options)
        grads = torch.autograd.grad(actual, (q, k, v), upstream)
        errors = []
        for label, result, expected in zip(
            ("output", "dQ", "dK", "dV"), (actual, *grads), (reference, *reference_grads)
        ):
            # BF16 intermediate rounding particularly affects near-zero gradients.
            # Bound both individual errors and aggregate relative error, and run
            # an additional FP32 control with much tighter elementwise tolerances.
            rtol, atol = (2e-2, 5e-3) if dtype == torch.bfloat16 else (2e-4, 2e-5)
            torch.testing.assert_close(
                result.float(), expected, rtol=rtol, atol=atol,
                msg=lambda msg, label=label: f"{name} {label}: {msg}",
            )
            difference = result.float() - expected
            relative_l2 = (difference.norm() / expected.norm()).item()
            limit = 5e-3 if dtype == torch.bfloat16 else 2e-5
            if not relative_l2 < limit:
                raise AssertionError(f"{name} {label}: relative L2 error {relative_l2} >= {limit}")
            errors.append(f"{label}={difference.abs().max().item():.3g} (L2={relative_l2:.3g})")
        torch.cuda.synchronize()
        print(f"  pass {iteration + 1}: max absolute errors " + ", ".join(errors), flush=True)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This smoke test requires CUDA access; run outside the sandbox if necessary.")
    print(f"PyTorch {torch.__version__}; {torch.cuda.get_device_name(0)}", flush=True)
    torch.manual_seed(20261008)
    torch.backends.cuda.matmul.allow_tf32 = False
    compiled_attention = torch.compile(flex_attention, fullgraph=True)
    # PyTorch 2.13's default H100 BF16 backward tiles for head_dim=64 require
    # 128-token mask blocks on both axes. Forward BLOCK_M/BLOCK_N overrides
    # do not change that backward candidate selection. Search for compatible
    # backward tiles when exercising the smaller asymmetric KV mask blocks.
    tuned_attention = torch.compile(
        flex_attention, fullgraph=True, options={"max_autotune": True}
    )
    cases = (
        ("five_axes_tail", (3, 3, 3, 3, 2), (2, 3, 2, 1), 3, 128),
        ("aligned_full_blocks", (3, 1, 1, 1, 2), (1, 1, 1, 1), 128, 128),
        ("mixed_full_partial", (3, 1, 1, 1, 2), (2, 1, 1, 1), 96, 128),
        ("tile_larger_than_block", (3, 1, 1, 1, 2), (2, 1, 1, 1), 192, 128),
        ("asymmetric_blocks", (3, 2, 2, 2, 2), (2, 1, 2, 1), 3, (128, 64)),
    )
    for case in cases:
        attention = tuned_attention if isinstance(case[-1], tuple) else compiled_attention
        check_case(attention, *case)
    check_case(
        tuned_attention, "asymmetric_fp32_control", *cases[-1][1:], dtype=torch.float32
    )
    check_case(
        compiled_attention, "nonoverlapping_windows", (4, 4, 2, 2, 2), (2, 2, 2, 1), 3, 128,
        stride_tiles=(2, 2, 2, 1),
    )
    check_case(
        compiled_attention, "strided_boundary_overlap", (7, 3, 1, 1, 2), (4, 3, 1, 1), 3, 128,
        stride_tiles=(2, 2, 1, 1),
    )
    print(f"Passed {len(cases) + 3} CUDA + torch.compile forward/backward cases.", flush=True)


if __name__ == "__main__":
    main()
