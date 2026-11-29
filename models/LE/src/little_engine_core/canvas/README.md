<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Canvas

Memory and tensor layout are external to compute layers in LittleEngine. The
`canvas` subpackage provides a declarative API for describing the layouts common
layers require, and a `Rearrange` `nn.Module` that handles conversion with
precomputed permutations or einops operations. Most code will use the
conveniences in [factories.py](factories.py), which this README walks through.
[CONTRACT.md](CONTRACT.md) explains the lower-level descriptions
these factories construct, for advanced usage patterns.

## Layout helpers

`pixel_grid` and `conv_grid` return a `TensorLayout`. `raster` returns
`(patches, tokens)`: the pixel-packing layout and the token-domain layout for
attention. Construction allocates no tensors. Pass layouts to `Rearrange` to
make a conversion.

| Helper | Intended use | Defaults |
| --- | --- | --- |
| `pixel_grid(...)` | Pixel tensors entering or leaving an image model; destination for unpatchification | Contiguous `[B, C, T, Z, Y, X, W]`, retaining singleton dimensions |
| `conv_grid(..., axes=...)` | Token grids for native 1D, 2D, or 3D convolutions | Explicit operating axes; feature-first dimensions, feature-fast storage for 2D/3D and contiguous storage for 1D |
| `raster(...)` | Feature-last sequences for attention and other sequence layers | Canonical traversal with singleton tiles; `patch_shape_pixels` packs patch factors into features, and `tile_shape_tokens` selects tiled traversal |

The canonical input grid is `[batch…, C, T, Z, Y, X, W]`: leading batch
dimensions, an unbound payload dimension, then exactly five coordinate
dimensions. Callers condition their inputs to this shape, inserting singleton
dimensions for unused coordinates. This dimension order implicitly establishes
the coordinate reference; there is no separate assignment of axes to physical
quantities. All subsequent layouts refer to those same coordinates.

Pixel and patch shapes contain only the five `(x, y, z, t, w)` extents,
excluding batch and payload extents. Patch shapes default to all ones. `pixel_grid`
always exposes all five coordinate dimensions in `tzyxw` order. The payload
factor `c` is inferred from each input tensor. With non-unit patches,
`raster` and `conv_grid` group patch factors into a feature dimension of
`c * product(patch_shape_pixels)`; unit patches leave just `c`. The same
layout and rearranger can be reused after a learned layer changes feature width.
For `conv_grid`, `axes` specifies kernel dimension order: `axes="yx"` gives
`[B_effective, C, Y, X]`. Non-operating coordinates fold into batch so their
slices are processed independently.

## Pixels → convolution → attention → pixels

This sketch preserves image resolution and uses one pixel per token. The image
is 64 pixels across and 48 down; here we choose x for width and y for height.
An XY convolution consumes a grid, then
attention consumes a raster of 8 × 8 token tiles. Learned layers and attention
resources are left as placeholders.

```python
from torch import nn
from little_engine_core.canvas import pixel_grid, conv_grid, raster, Rearrange


class HybridImageModel(nn.Module):
    def __init__(self):
        super().__init__()
        pixels = (64, 48, 1, 1, 1)

        image = pixel_grid(pixels)
        input_grid = conv_grid(pixels, axes="yx")
        _, tiled = raster(pixels, tile_shape_tokens=(8, 8, 1, 1))

        self.to_conv = Rearrange(image, input_grid)
        self.to_attention = Rearrange(input_grid, tiled)
        self.to_pixels = Rearrange(tiled, image)

        self.conv = ...       # Conv2d stack; preserves Y/X, maps feature width 3 to 64.
        self.attention = ...  # Attention stack and resources for this raster.
        self.decode = ...     # Per-token projection from width 64 to 3.

    def forward(self, images):
        # Adapt external [B, 3, H, W] images to our reference coordinates.
        x = images.unsqueeze(2).unsqueeze(3).unsqueeze(-1)
        # [B, 3, 1, 1, 48, 64, 1] = [B,C,T,Z,Y,X,W]

        # Explicit patch packing is optional. A convolution with kernel size
        # and stride equal to the patch size can embed patches where native
        # convolution supports the required dimensionality.
        x = self.to_conv(x)        # [B, 3, 48, 64], feature-fast storage
        x = self.conv(x)           # [B, 64, 48, 64]
        x = self.to_attention(x)   # [B, 3072, 64], tiled token order
        x = self.attention(x)
        x = self.decode(x)         # [B, 3072, 3], same token order
        x = self.to_pixels(x)      # [B, 3, 1, 1, 48, 64, 1], contiguous
        return x[:, :, 0, 0, :, :, 0]  # External [B, 3, H, W]
```

The tiled raster suits STA, but works with dense attention too. Positions and
any masks must follow the selected token order. Layouts describe traversal;
they do not configure attention connectivity. Attention and position helpers accept these layouts directly. The token canvas
must describe the post-projection grid, not the packed pixel domain.

`to_pixels` restores image order directly from the tiled raster. No intermediate
canonical raster is required. Feature width is inferred on each call, so
convolution and decoder outputs reuse the same layouts.

For larger patches, pass `patch_shape_pixels`, for example `(2, 2, 1, 1, 1)`,
to `raster` or `conv_grid`. Both pack factors in `pt pz py px pw c` order,
with `c` fastest. `pixel_grid` needs no patch argument: it always exposes
the full canonical grid. A decoder must emit that
packed width and ordering before `Rearrange(packed_layout, image_layout)` can
unpatchify. Packing and traversal are independent: packed patches can use tiled
or canonical order. These are dimension-factorization contracts; layouts do
not identify what the feature values represent. See the
[low-level walkthrough](CONTRACT.md) for custom layouts.

Assign rearrangers as model submodules so their permutation buffers follow
`.to(device)`. Construct new layouts and rearrangers when grid resolution
changes. A feature-width change needs no new layout. Rearrangement changes
representation; it does not pad or resample.

Permutation mode stores one index per coordinate-grid element, independent of
payload width. Pure raster conversions gather whole feature rows. Einops mode
retains no indices. Both modes enforce destination storage without a redundant
canonical round trip when working and storage representations coincide.

## Positions and attention resources

`raster(pixels, patch)` returns the packing layout and a token-domain layout
with the same traversal and an unbound feature dimension. Pass that token layout
to attention helpers after projecting patch features.

`CliffordEmbed.forward(canvas=tokens)` generates coordinates for the axes selected
at initialization, on the module's current device. Alternatively,
`CliffordEmbed.forward(coordinates=coords)` accepts caller-selected coordinate
columns in canonical axis order, including custom or differentiable positions.
Supply exactly one argument. No coordinates or manifold features are cached.

`canvas_coordinates(tokens)` materializes all five xyztw coordinate columns when
needed; its optional `axes` argument selects a subset. GGRoPE binds a layout at
construction and keeps derived rotations out of checkpoints.

```python
from little_engine_core.attn import make_sta_attention

patches, source = raster((32, 24, 1, 1, 1))
# Construct on the model's device, outside compiled forward.
# setup = make_sta_attention(
#     [(3, 3, 1, 1), (-1, -1, -1, -1)], source,
#     tile_shape_tokens=(8, 8, 1, 1), d_model=64,
#     rope={"axes": "xy"}, clifford={"axes": "xy"}, device="cuda",
# )
# x = x + setup.clifford(canvas=source)
# h = setup.to_attention[0](x)
# h = setup.forward_layer(0, h, h)
# x = x + setup.from_attention[0](h)
```

Each layer's input canvas and tile shape may be shared or supplied as a schedule.
`setup.canvases[i]` describes the actual layer sequence. Global layers keep their
input layout. Conversion modules are exposed per layer relative to its input
canvas; there is no assumed execution order. Callers may instead construct
`Rearrange(setup.canvases[i], setup.canvases[j])` for a direct transition.

`mask_canvas` may deliberately specify another mask-axis interpretation with
the same token count. Masks use fixed tzyxw tile indexing; positions follow the
actual layer canvas. `position_window` overrides reference extents in token
units without changing coordinates or connectivity. With a mask override,
reference defaults follow mask axes, so provide this override when the desired
positional scales differ.
