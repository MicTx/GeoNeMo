<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# LittleEngine Core FAQ

**What is this repo for?**

A general-purpose, low-level transformer definition library: modern layers and
construction machinery with a cohesive API, minimal boilerplate, and choices
ablated to work well together for expressive, size-efficient models across
application domains. STA dominates the source because it is complex, not because
every model should use it.

**Is this a training framework?**

No. Core provides model-definition components, optimizers, and parameter
metadata. Training loops and experiment-level configuration belong to the
consuming application. Applications range from embedding models and
super-resolution to experimental architectures.

**Why are optimizers and parameter metadata part of Core?**

They are common across domains and painful to implement correctly. Consistent
initialization, parameter roles, and optimizer hyperparameter management are
first-class features. This low-level glue matters as much as the layers.

**When should I use STA?**

Choose it for the workload. PyTorch's SDPA is often a fast, simple choice for
smaller token grids and can remain competitive as grids grow. Benchmark your
geometry and hardware.

STA also provides locality and, together with our position schemes, dynamic
inference geometries. Support for changing canvas size does not guarantee a
trained model's extrapolation quality. Long contexts are only one motivation.

**Which position embeddings should I start with?**

Clifford absolute embeddings and Golden Gate RoPE (GGRoPE) are the safe default
choices. Both are adapted for this library's dense and sparse attention layers
and preserve STA's ability to choose dynamic inference geometry. They compute
positions from coordinates without interpolating a learned position table when
the canvas changes. Clifford embeddings are normally added to input token
features; GGRoPE rotates attention queries and keys. They can be used together.

The Clifford name refers to the Clifford torus. See the
[position module docstrings](src/little_engine_core/position.py) for motivation,
usage, and reference-window scaling, and [examples/vit.py](examples/vit.py) for
an integrated example. Dynamic geometry support does not guarantee a trained
model's extrapolation quality; frequencies stay fixed as the canvas changes.

**What is the STA efficiency lemma?**

For dense STA tiles, contiguous tile token counts that are multiples of the
kernel's Q/KV compute block sizes let attention operate on whole dense or empty
blocks, avoiding partially masked compute blocks. These sizes are constrained
by device SRAM and kernel configuration; FlexAttention exposes `BLOCK_M` and
`BLOCK_N` through `kernel_options`.

Our starting heuristics are 64 tokens per tile on Ampere/Ada and 128 on later
devices. A 64-token tile is also a useful compatibility starting point on Hopper.
These are total token counts, not tile side lengths. FlexAttention's device
defaults are generally trustworthy starting guides. The mask builder's
`block_size` describes `BlockMask` blocks; it does not set `BLOCK_M`/`BLOCK_N`.
Alignment is an efficiency concern, not a correctness requirement; sparse
readout occupancy can still introduce partial blocks.

Optional reading when diagnosing efficiency problems:
[Fast Video Generation with Sliding Tile Attention, §3.1](https://arxiv.org/html/2502.04507v1#S3.SS1).

**Who owns the residual tensor's layout?**

The caller does. Before calling a layer, arrange the residual tensor into that
layer's expected working dimensions, token order, and storage format. Layers
assume their inputs already satisfy this contract; layout preparation and
transitions between layers belong outside the layers themselves. The caller
also keeps positions and masks aligned with the tokens and restores compatible
layouts before combining residual branches.

The canvas subpackage makes this practical: `pixel_grid`, `raster`, and
`conv_grid` describe common layouts, and `Rearrange` converts between them.
See the [canvas guide](src/little_engine_core/canvas/README.md) and
[ViT example](examples/vit.py).

Every layer's docstring must describe its input/output layout contract,
including relevant dimension order, token traversal, and storage assumptions.
A layer may reference an exemplar layer's documented contract instead of
repeating it, but must state any differences. Keep layout concerns outside
layers as much as possible; do not silently infer or repair the caller's
semantic layout.

**What is the canonical raster?**

Geometry arguments use `(x, y, z, t, w)`. Canonical pixel/token raster flattens
`[t, z, y, x, w]`, with `w` fastest, using unit tiles. Default tile raster flattens
`[t, z, y, x, w, it, iz, iy, ix]`: `w` is the fastest tile-grid axis and `ix`
the fastest within-tile axis. `canvas.raster(..., order="tzyxw")` controls outer tile
traversal; within-tile traversal is fixed. `raster` returns pixel-patch and
token layouts; use the latter for projected features, attention, and positions.
See the [canvas guide](src/little_engine_core/canvas/README.md). “Pixel” here means a token-grid
location, not a feature channel or necessarily an input-image pixel.

**When should I re-raster?**

When the next layer needs another token memory layout. SDPA is the most flexible,
provided positions and masks follow the tokens. Token-grid convolutions expect
native `[N_effective, C, *operating_axes]` grids, as provided by `conv_grid`,
with channels-last storage by default for 2D/3D. STA requires token traversal
consistent with its mask. Rerasterization
changes storage order only; it does not resample, pad, or combine grids.

For the exact STA layout contract, read
[block_masks.py](src/little_engine_core/attn/block_masks.py) and
[Attention](src/little_engine_core/attn/attn.py). Layout decisions belong to the
caller; attention does not secretly rearrange inputs.

For some nonsquare windows and canvas shapes, transposing the tile raster
against the fixed mask predicate can improve FlexAttention memory access. This
is an intended advanced use: the caller owns the permutation, mask interpretation,
positions, and output restoration. Only speed ablations on the actual images,
hardware, and `BLOCK_M`/`BLOCK_N` settings establish whether it helps. Usually
ignore this unless windows have high aspect ratios and tilings are poorly
matched to STA's efficient block layout.

**Why avoid simply appending CLS tokens with STA?**

Extra-spatial tokens need deliberate layout, masking, and positional treatment.
CaiT-inspired readout can be composed with STA and SDPA stacks. Local pooling
adds a sparse
readout grid along `w`, masks padding, and extracts a smaller grid; global SDPA
readout can follow. Occupancy is `k` per stride cell per sparse `w` slice,
normally with one sparse slice. Readouts attend their image window and their
own readout group.

Core provides sparse-readout masks. The consuming model owns pooling/readout
composition, including token placement, positional treatment, and extraction.

**Must inputs have five meaningful dimensions?**

No. Current geometry machinery is opinionated about `(x, y, z, t, w)`; unused
axes have extent one. `w` can distinguish co-located dense and sparse token
groups. The current geometry API supports five axes.

**What does hybrid convolution/attention mean here?**

The [conv subpackage](src/little_engine_core/conv/README.md) provides
`GatedConvUnit` on native grids prepared with `canvas.conv_grid`, including
latent token grids and pixel-space inputs. The GCU preserves spatial dimensions;
pooling, channel shuffles, and residual addition remain external. The broader
convolution work serves two purposes:

- Training efficiency. At smaller dataset sizes, stacks with more convolution
  layers and a few interleaved attention layers tend to offer a better tradeoff
  between model quality and training cost. As dataset size grows, the
  Pareto-efficient balance tends to shift toward more attention and fewer
  convolution layers.
- Grid down/up-sampling. Strided and transposed convolutions enable low-resolution,
  wide-area parallel towers and communication with the high-resolution tower.

This is guidance about whole-model training efficiency. Individual convolution
layers are not necessarily faster than attention; SDPA is often a strong choice
on small grids.

**Where are concrete usage examples?**

Start with [examples/cifar10_minimal.py](examples/cifar10_minimal.py) and
[examples/vit.py](examples/vit.py). The CIFAR-10 example demonstrates how layers
and parameter metadata interact with our shipped `MuonAdam` optimizer. Use code
docstrings and tests for precise API, ownership, and compilation contracts.
