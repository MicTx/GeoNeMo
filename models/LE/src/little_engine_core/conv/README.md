<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Convolution layers

Convolution layers operate on caller-prepared grids. The first supported layer
is `GatedConvUnit`: a factorized convolution mixer with an independent gate arm.
It supports 1D, 2D, and 3D grids, dense/grouped/depthwise mixing, and linear or
bilinear gates. These are configurations of one unit, rather than separate
layer implementations.

## Lightweight default

```python
from little_engine_core.conv import GatedConvUnit

unit = GatedConvUnit(192)
```

This creates a 2D unit with a dense 3×3 stage-1 convolution and no extension.
The mixer and gate widths are half `d_model`, rounded **up** to a multiple of
64 and capped at `d_model`:

```text
d_mix = d_gate = min(d_model, 64 * ceil(d_model / 128))
```

Examples: 32 → 32, 128 → 64, 192 → 128, 256 → 128, 768 → 384.
`d_mid` follows `d_mix`; the tokenwise mixer adapter remains enabled. Linear
SiLU gates are elementwise (`n_heads=d_gate`), so gating directly multiplies
native grid tensors without introducing or merging a head dimension.
Built-in `InstanceNorm2d` follows gating. Output projection is disabled and
zero channels are appended to restore `d_model`. The result is a branch tensor;
the caller still owns residual addition. Only the leading `d_gate` channels
receive a nonzero branch update by default.

Choose `kernel_stage_1_shape=(3,)` or `(3,3,3)` for 1D or 3D; the default norm
becomes `InstanceNorm1d` or `InstanceNorm3d`. InstanceNorm uses `affine=False`,
`track_running_stats=False`, and `eps=1e-5`: each call uses that instance's full
spatial grid, in both training and evaluation. Consequently it needs more than
one spatial element. Pass `norm=None` to disable it or supply another module.

## Layout and token grids

Use [`conv_grid`](../canvas/README.md) from the canvas subpackage to describe the
working layout, and `Rearrange` to convert the residual tensor before calling a
layer. The working dimensions are `[N_effective, C, *operating_axes]`.
`conv_grid` defaults to channels-last storage for 2D/3D and contiguous storage
for 1D. Non-operating coordinates fold into batch. Layers assume the caller has
prepared the right tensor; the GCU does not accept a canvas or rerasterize it.
Its class docstring is the detailed input/output contract.

Convolution can operate on **latent token grids**, not just image pixels.
For tokens covering 16×16 image patches, a 7×7 token kernel spans a 112×112
pixel footprint instead of 7×7 pixels. Patch sizes 8 and 16 multiply linear
receptive-field reach by 8 and 16 respectively (and area by 64 and 256 in 2D).
This can provide order-of-magnitude improvements in practically achievable
pixel-space receptive fields without increasing the kernel's token dimensions.
Actual cost still depends on channel widths, grouping, and token count; this
is not a claim of equal compute or preserved fine-scale information. It also
is not a guarantee of generalization to larger input canvases.

All GCU stages preserve spatial dimensions. Pooling, resolution changes,
residual additions, channel shuffles, and layout transitions remain external.

## Gated convolutional unit

```mermaid
flowchart TD
    X["x · d_model"] --> S["Optional input channel slice"]
    S --> I["Fused tokenwise in_proj"]
    I --> M["Mixer · d_mix"]
    M --> C1["Stage 1 conv · d_mix → d_mid<br/>dense / grouped / depthwise"]
    C1 --> C2["Optional stage 2 depthwise conv<br/>d_mid → d_mid · Dirac initialization"]
    C2 --> A["Tokenwise adapter · d_mid → d_gate<br/>optional identity when widths match"]
    A --> MA["Optional mixer activation"]
    MA --> H["View as heads only if n_heads != d_gate"]
    I --> G["Gate payload"]
    G --> L["Linear: n_heads scalars"]
    G --> B["Bilinear: Q and K<br/>each n_heads × head_dim"]
    B --> D["Unscaled headwise dot products"]
    L --> GA["Gate activation · default SiLU"]
    D --> GA
    H --> P["Multiply each head by its gate scalar"]
    GA --> P
    P --> F["Merge heads · d_gate"]
    F --> N["Norm · default InstanceNorm"]
    N --> O["Tokenwise output · d_gate → d_out<br/>default identity; projection opt-in"]
    O --> Z["Optional trailing zero channels → d_model"]
    Z --> Y["Return branch tensor"]
```

The fused projection emits `d_mix + n_heads` features in linear mode, or
`d_mix + 2*n_heads*head_dim` in bilinear mode. Mixer features come first; the
bilinear gate payload contains all Q channels followed by all K channels.
Gates are independent of the mixer's convolution groups. Each gate multiplies
one contiguous group of `d_gate/n_heads` mixer channels at the same token.

| Choice | Configuration |
|---|---|
| Dense stage 1 | `groups=1` (default) |
| Grouped stage 1 | `groups` divides both `d_mix` and `d_mid` |
| Depthwise stage 1 | `groups=d_mix`; `d_mid` may be an integer multiple of `d_mix` |
| Extension | `kernel_stage_2_shape=None` omits it; a tuple enables a trainable depthwise stage initialized to identity |
| Mixer adapter | `project_adapter=False` requires `d_mid == d_gate` |
| Linear gate | `gate_mode="linear"`; one scalar per head |
| Bilinear gate | `gate_mode="bilinear", head_dim=...`; unscaled Q·K per head |
| Gate activation | Fresh `nn.SiLU()` by default; pass an `nn.Module` or `None` for identity |
| Mixer activation | Identity by default; pass an `nn.Module` to enable |
| Norm | Built-in InstanceNorm by default; pass a module to replace it or `None` for identity |
| Output projection | Disabled by default; `project_out=True` enables it. Identity requires `d_gate == d_out` |
| Channel padding | `pad_out=True` (default) appends zeros to `d_model`; requires `d_out <= d_model` |

`d_mix` and `d_gate` independently use the rounded half-width default above;
`d_mid` defaults to `d_mix`, and `n_heads` defaults to the resolved `d_gate`.
An explicit `n_heads` must divide `d_gate`. Bilinear `head_dim` is required and
independent of mixer channels per head. `d_out` defaults to `d_gate` with an
identity output, or to `d_model` when `project_out=True`. Set `pad_out=False`
to return `d_out` channels directly, including when `d_out > d_model`.

Stage 1 and stage 2 use their respective kernel shapes, stride 1, and zero
padding to preserve spatial size. Even kernels put the extra padding element
on the high side; the extension's identity initialization uses the matching
anchor. Two sequential stride-1 kernels have a maximum support extent of
`k1 + k2 - 1` per axis. The Dirac extension initially leaves stage 1's support
unchanged, then can learn to extend it.

Mixer activation and norm receive `[N, d_gate, *spatial]`; gate activation
receives `[N, n_heads, *spatial]`. Supplied modules must preserve shape. For
example, `nn.GroupNorm` operates directly on this contract; a norm that reduces
the last feature axis needs an adapter. Children are registered as supplied,
including their parameters and buffers. Constructor `device`/`dtype` apply to
owned weights; use `.to(...)` on the whole unit to move supplied children too.

All owned weights are bias-free and carry LittleEngine parameter-role metadata.
The input projection, adapter, and stage 1 use Kaiming uniform initialization;
the extension starts as Dirac. Output projection uses Xavier uniform scaled by
`out_init_scale=0.1`, following the FFN residual convention. Use 0 for a zero
initial branch or 1 for unscaled Xavier. This scale does not apply to an
identity output. `reset_parameters()` leaves supplied modules' state intact.

## Example: token sequence → GCU → token sequence

```python
import torch
from torch import nn
from little_engine_core.canvas import raster, conv_grid, Rearrange
from little_engine_core.conv import GatedConvUnit

# A 512×512 image represented by projected 16×16 patches: 32×32 tokens.
_, tokens = raster((512, 512, 1, 1, 1), (16, 16, 1, 1, 1))
grid = conv_grid((32, 32, 1, 1, 1), axes="yx")
to_grid = Rearrange(tokens, grid)
to_tokens = Rearrange(grid, tokens)

unit = GatedConvUnit(
    d_model=192,
    kernel_stage_1_shape=(3, 3),
    d_mix=192,
    d_mid=384,
    groups=192,                    # depthwise with channel multiplier 2
    kernel_stage_2_shape=(7, 7),
    d_gate=192,
    n_heads=12,                     # 16 mixer channels share each gate
    mixer_activation=nn.GELU(),
    norm=nn.GroupNorm(12, 192),
    project_out=True,               # opt into a learned output projection
)
x = torch.randn(2, 32 * 32, 192)
branch = to_tokens(unit(to_grid(x)))
y = x + branch
```

Construct and register the unit and rearrangers in the owning model's
`__init__`; invoke them in `forward`. For 3D, choose three axes in `conv_grid`
and three-element kernel tuples. For channel-partial branches,
`in_slice=slice(0, 96), d_gate=96, pad_out=True` projects only the selected input
channels and appends zeros to the result. It does not copy unselected input
channels, scatter the result into the slice, or shuffle channels; those choices
belong to the enclosing residual block.
