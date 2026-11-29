<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Canvas: low-level layouts by example

Memory and tensor layout are external to model layers. `Canvas` and
`TensorLayout` describe tensors and their storage; `Rearrange` transforms tensors
between those specifications. Callers own the conversion flow and the meaning
of the values, invoking rearrangers explicitly in their model's `forward` method.

Explicit layouts can involve considerable boilerplate. Most users should start
with the [README](README.md) and the helpers in [factories.py](factories.py).
This walkthrough shows the low-level API for choosing exact tensor dimensions,
traversal, and storage order.

## Canvas

`Canvas` is the core abstraction. It records a complete einops-style
`LHS -> RHS` expression and the `axes_lengths` needed to execute it. The LHS
describes the canonical shape; the RHS describes the represented tensor.
**Conformance to the canonical shape is a hard requirement:** the five coordinate
LHS groups must resolve positionally to the declared `(T,Z,Y,X,W)` extents,
preceded by an unbound payload factor.
Construction validates this assumption, which makes conversion between canvases
possible even when their expressions use different factor names.

```python
image_axes = dict(x=64, y=48, z=1, t=1, w=1)
image = Canvas(
    expression="... c t z y x w -> ... c t z y x w",
    axes_lengths=image_axes,
)

# Carry resolved sizes without specifying an executable representation.
geometry = Canvas(expression=None, axes_lengths=image_axes)
```

`axes_lengths` must include `x`, `y`, `z`, `t`, and `w`, including explicit
ones for unused coordinates, plus every additional fixed factor in the
expression. The standalone payload factor in the LHS first non-batch position
(e.g. `c`) must remain unbound. Its extent is inferred from the input, even
when packed with fixed patch factors on the RHS. Coordinate extents are fixed.
Batch sizes may vary:
use a leading `...`, one unbound named LHS batch axis such as `b`, or both.
The ellipsis stays leading on both sides; a named batch axis may be grouped
with fixed factors on the RHS. Batch and payload cannot share one RHS group.

Factor names are your choice. For example, `(rows dy)` in the LHS's Y position
splits that coordinate into two factors whose lengths multiply to `y`.
Parentheses group factors into a tensor dimension, with the rightmost varying
fastest. `()` represents a singleton dimension that the RHS may omit.
Expressions describe reversible rearrangements. A canvas with `expression=None`
carries sizes only and cannot be passed to `Rearrange`.

## TensorLayout

`TensorLayout(working, storage=None)` separates the **working tensor** passed to
a layer from its physical **storage** order. Both are described by canvases.
Use it when a kernel's dimension order and preferred memory order differ:

```python
grid_axes = dict(x=32, y=24, z=1, t=1, w=1)
working = Canvas(expression="... c () () y x () -> ... c y x", axes_lengths=grid_axes)
storage = Canvas(expression="... c () () y x () -> ... y x c", axes_lengths=grid_axes)
conv_layout = TensorLayout(working=working, storage=storage)
```

This requests `[B,C,Y,X]` dimensions with features adjacent in memory.
`TensorLayout` checks that the working tensor can be a strided view of the
requested storage. Without a storage requirement, a working `Canvas` alone
is sufficient.

## Rearrange

Construct `Rearrange(src, dst, mode="permutation", device=None)`, then call the
module with a tensor matching the source RHS. Either endpoint can be a
`Canvas` or `TensorLayout`. Conversion preserves elements and autograd; it does
not pad, resample, or perform a learned projection.

Compatible canonical LHS shapes and batch prefixes allow `mode="einops"` to
always execute the same two-step conversion, using each canvas's own lengths:

```text
src.RHS -> src.LHS       # recover the canonical tensor
dst.LHS -> dst.RHS       # produce the destination representation
```

| Mode | Use |
| --- | --- |
| `"einops"` | The direct two-step conversion, with no permutation buffer. |
| `"permutation"` (default) | Precompute an int64 geometry permutation with unit payload width, then gather whole payload rows on each call. |

Geometry is fixed at construction. Changing coordinate extents or factor sizes
requires new specifications and rearrangers; batch sizes and payload width
vary at runtime. Assign rearrangers as model submodules so `.to(device)` moves
their permutation buffers, which are excluded from checkpoints.

### Destination storage

If the destination specifies storage, both modes finish by converting to that
representation, making it contiguous, and returning a view with the working
shape and validated strides. This gives convolution its expected dimensions
without giving up feature-fast storage. Inspect the resulting strides with
`layout.working_strides(batch_shape=(B,), c=64)`, or `batch_size=B` for a named batch.
Shape and stride inspection accept the actual payload factor name as a runtime
keyword; its default extent is one. No payload size is stored in a layout.

Source tensors may have other strides: their working indices determine the
values. Without destination storage, no particular output memory format is
promised.

## Establish the input grid and pack patches

Run the following blocks in order. The input has 64 × 48 pixels, RGB features,
and 2 × 2 patches, giving 32 × 24 = 768 sequence positions.

```python
import torch
from torch import nn
from torch.nn import functional as F
from little_engine_core.canvas import Canvas, TensorLayout, Rearrange
from little_engine_core.attn import Attention

image_axes = dict(x=64, y=48, z=1, t=1, w=1)
image = Canvas(expression="... c t z y x w -> ... c t z y x w", axes_lengths=image_axes)
patch_axes = dict(image_axes, gx=32, ix=2, gy=24, iy=2)
packed = Canvas(
    expression="... c () () (gy iy) (gx ix) () -> ... (gy gx) (iy ix c)",
    axes_lengths=patch_axes,
)

patchify = Rearrange(image, packed)
unpatchify = Rearrange(packed, image)

images = torch.randn(2, 3, 48, 64)  # External [B,C,H,W].
pixels = images.unsqueeze(2).unsqueeze(3).unsqueeze(-1)
assert pixels.shape == (2, 3, 1, 1, 48, 64, 1)  # [B,C,T,Z,Y,X,W]

# Explicit patch packing is optional. A convolution with kernel size and
# stride equal to the patch size can combine packing and projection where
# native convolution supports the required dimensionality.
patches = patchify(pixels)
assert patches.shape == (2, 768, 12)
torch.testing.assert_close(unpatchify(patches), pixels)
```

This `patchify` accepts another batch size, but a different image size requires
new specifications and rearrangers.

## Move packed features into convolution dimensions

To present the packed elements as a convolution grid, move their feature
dimension ahead of the two token axes. Different factor names are fine when
the LHS still describes the same canonical shape:

```python
packed_grid = Canvas(
    expression="... features () () (v j) (u i) () -> ... (j i features) v u",
    axes_lengths=dict(image_axes, v=24, j=2, u=32, i=2),
)
to_packed_grid = Rearrange(packed, packed_grid)
packed_features = to_packed_grid(patches)
assert packed_features.shape == (2, 12, 24, 32)
torch.testing.assert_close(
    packed_features, patches.transpose(-2, -1).reshape(2, 12, 24, 32),
)
torch.testing.assert_close(Rearrange(packed_grid, image)(packed_features), pixels)
```

The working feature dimension is 12 (`j * i * features`); its inferred payload
extent is 3. The same rearrangers also accept other payload widths.

## Project features and use dense attention

A learned projection changes the feature width to 64. Declare its output
layout over the 32 × 24 token grid:

```python
embed = nn.Linear(12, 64)
tokens = embed(patches)

token_axes = dict(x=32, y=24, z=1, t=1, w=1)
dense = Canvas(
    expression="... c () () y x () -> ... (y x) c", axes_lengths=token_axes,
)
assert tokens.shape == (2, 768, 64)

attention = Attention(d_model=64)
attended = attention(tokens, tokens, attention_op=F.scaled_dot_product_attention)
assert attended.shape == tokens.shape
```

The projection establishes the new shape; the application supplies its layout.
This walkthrough omits positional embeddings, which must follow token traversal.

## Expose a convolution grid

```python
working = Canvas(expression="... c () () y x () -> ... c y x", axes_lengths=token_axes)
storage = Canvas(expression="... c () () y x () -> ... y x c", axes_lengths=token_axes)
conv_layout = TensorLayout(working=working, storage=storage)

to_conv = Rearrange(dense, conv_layout)
from_conv = Rearrange(conv_layout, dense)
grid = to_conv(attended)
assert grid.shape == (2, 64, 24, 32)

assert grid.is_contiguous(memory_format=torch.channels_last)
assert grid.stride() == conv_layout.working_strides(batch_shape=(2,), c=64)
conv = nn.Conv2d(64, 64, kernel_size=3, padding=1)
convolved = from_conv(conv(grid))
assert convolved.shape == tokens.shape
```

Padding preserves the grid here. For a strided convolution, prepare output specifications and rearrangers for
the resulting coordinate geometry. A feature-width change requires no new layout.

## Traverse tiles for STA or dense attention

Use 8 × 8 **token** tiles, independently of the earlier 2 × 2 pixel patches:

```python
tile_axes = dict(token_axes, gx=4, ix=8, gy=3, iy=8)
sta = Canvas(
    expression="... c () () (gy iy) (gx ix) () -> ... (gy gx iy ix) c",
    axes_lengths=tile_axes,
)

to_sta = Rearrange(dense, sta)
from_sta = Rearrange(sta, dense)
tiled_tokens = to_sta(convolved)
assert tiled_tokens.shape == (2, 768, 64)
torch.testing.assert_close(from_sta(tiled_tokens), convolved)

gather = Rearrange(dense, sta, mode="permutation")
direct = Rearrange(dense, sta, mode="einops")
torch.testing.assert_close(gather(convolved), direct(convolved))
```

Each tile occupies 64 consecutive sequence positions, matching STA traversal
for this 2D grid. Dense attention also accepts the tiled sequence. Positions
and masks must match the chosen traversal; include any additional non-singleton
axes explicitly when extending this example.

An optional CUDA example configures connectivity separately:

```python
if torch.cuda.is_available():
    from torch.nn.attention.flex_attention import flex_attention
    from little_engine_core.attn import build_sta_xyztw

    cuda_to_sta = Rearrange(dense, sta).to("cuda")
    cuda_from_sta = Rearrange(sta, dense).to("cuda")
    mask = build_sta_xyztw(
        grid_tiles=(4, 3, 1, 1, 1),
        window_tiles=(3, 3, 1, 1),
        tokens_per_tile=64,
        device=torch.device("cuda:0"),
    )
    layer = Attention(d_model=64, device="cuda")
    qkv = cuda_to_sta(convolved.to("cuda"))
    output = layer(qkv, qkv, attention_op=torch.compile(flex_attention), block_mask=mask)
    restored = cuda_from_sta(output)
    assert restored.shape == convolved.shape
```

Changing resolution requires rebuilding both rearrangers and geometry-bound
attention resources. Attention helpers accept a token canvas and explicit tile geometry; their
returned rearrangers are invoked by the caller. Positions follow the actual
working sequence order independently of mask interpretation.

## Decode and return to pixels

```python
decode = nn.Linear(64, 12)
predicted_patches = decode(convolved)
predicted_pixels = unpatchify(predicted_patches)
predicted_images = predicted_pixels[:, :, 0, 0, :, :, 0]
assert predicted_images.shape == images.shape
```

The decoder emits the packed spec's 12-wide `(iy ix c)` dimension. If its input
is still tiled, restore dense order first or declare a tiled packed output
representation before unpatchifying.

## Keep conversion ownership in the model

```python
class ImageStack(nn.Module):
    def __init__(self):
        super().__init__()
        # In a real model, construct the fixed specs above here from its geometry.
        self.patchify = Rearrange(image, packed)
        self.to_conv = Rearrange(dense, conv_layout)
        self.from_conv = Rearrange(conv_layout, dense)
        self.to_sta = Rearrange(dense, sta)
        self.from_sta = Rearrange(sta, dense)
        self.unpatchify = Rearrange(packed, image)
        self.embed = nn.Linear(12, 64)
        self.conv = nn.Conv2d(64, 64, 3, padding=1)
        self.decode = nn.Linear(64, 12)
        self.attention = ...  # Stack plus mask/position resources for sta.

    def forward(self, pixels):
        x = self.embed(self.patchify(pixels))
        x = self.to_conv(x)  # Destination layout enforces feature-fast storage.
        x = self.from_conv(self.conv(x))
        x = self.from_sta(self.attention(self.to_sta(x)))
        return self.unpatchify(self.decode(x))
```

For another geometry, reconstruct the model and transfer compatible learned
parameters, or explicitly rebuild its geometry-bound resources.
