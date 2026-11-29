# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ViT-style image backbone assembled from canvas, attention, positions, and MLPs.

Returns the full token grid; pooling and task-specific readout belong to the caller.
"""

import torch
from torch import nn

from little_engine_core.attn import make_dense_attention
from little_engine_core.canvas import Rearrange, pixel_grid, raster
from little_engine_core.ffn import MLP
from little_engine_core.norm import UnitRMSNorm


__all__ = ['ViTBackbone', 'vit_small_patch16']


class ViTBackbone(nn.Module):
    """Patchify images, embed tokens, and run a pre-norm transformer stack.

    Inputs are [B, in_channels, H, W], with H/W fixed by ``img_size`` and
    divisible by ``patch_size``. ``patchify`` packs each patch in pixel_y,
    pixel_x, input-feature order; ``patch_embed`` projects it to ``d_model``.
    The raster factory supplies the token canvas; Clifford generates coordinates
    from it for its configured axes. Output is [B, (H/p)*(W/p), d_model] in
    row-major order, with no class token. Restore the grid with ``tokens.unflatten(1, (H/p, W/p))``.

    ``attention`` owns the layers, shared GGRoPE, and absolute CliffordEmbed.
    Clifford positions are added at input; GGRoPE rotates queries and keys in
    each attention layer. Both use token coordinates and fixed reference-scale
    frequencies. For another resolution, construct a new model and load its
    state_dict to retain the trained positional scale without interpolation.

    Blocks share a parameter-free UnitRMSNorm and use residual attention and
    MLP branches. Q/K are RMS-normalized unless ``use_qk_norm=False``. Attention
    and MLP projections are bias-free, and their output projections start at
    zero. The patch projection retains PyTorch's defaults and inferred roles.

    ``n_heads`` splits ``d_model`` evenly; the inferred head width must be a
    multiple of 64, at most 256. ``d_head`` explicitly selects another width.
    ``device`` and ``dtype`` place all parameters and buffers; GGRoPE frequency
    and rotation buffers stay at least FP32.
    """

    def __init__(
        self,
        d_model: int,
        depth: int,
        n_heads: int,
        *,
        d_head: int | None = None,
        patch_size: int = 16,
        in_channels: int = 3,
        mlp_ratio: float = 4.0,
        img_size: int | tuple[int, int] = 224,
        abs_pos_embed: bool = True,
        rope: bool = True,
        use_qk_norm: bool = True,
        norm_eps: float = 1e-6,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        img_height, img_width = (img_size, img_size) if isinstance(img_size, int) else img_size

        self.img_size = (img_height, img_width)
        self.d_model = d_model
        self.patch_size = patch_size
        factory_kwargs = {'device': device, 'dtype': dtype}
        pixels = (img_width, img_height, 1, 1, 1)
        patch = (patch_size, patch_size, 1, 1, 1)
        # For 224x224 pixels and 16x16 patches, these are equivalent canvases
        # (singleton factors omitted for readability):
        #
        # patches: b c t z (gy py) (gx px) w -> b (t z gy gx w) (py px c)
        #   axes_lengths: x=y=224, gx=gy=14, px=py=16, z=t=w=1.
        #   Rearrange consumes this pixel-domain layout to pack RGB patches
        #   into [B, 196, 768]. patch_embed projects those 768 features to d_model.
        #
        # tokens: b c t z y x w -> b (t z y x w) c
        #   axes_lengths: x=y=14, z=t=w=1; b and c remain unbound.
        #   Attention helpers consume this token-domain layout for residuals
        #   [B, 196, d_model], including GGRoPE positions and, for STA, masks.
        #   Both layouts follow the same token traversal; only patches retains
        #   the reversible pixel-patch factorization.
        #
        # Clifford also consumes tokens via canvas=, generating patch-grid
        # coordinates for its configured xy axes on the module's current device.
        # For custom positions, pass preselected columns via coordinates= instead.
        patches, tokens = raster(pixels, patch)
        self.canvas = tokens
        self.patchify = Rearrange(pixel_grid(pixels), patches, mode='einops')
        self.patch_embed = nn.Linear(in_channels * patch_size**2, d_model, **factory_kwargs)
        self.attention = make_dense_attention(
            depth, canvas=tokens, d_model=d_model,
            n_heads=n_heads, d_head=d_head, use_qk_norm=use_qk_norm,
            rope={'axes': 'xy', 'per_head': True} if rope else None,
            clifford={'axes': 'xy', 'diagonals': 'pairwise'} if abs_pos_embed else None,
            **factory_kwargs,
        )
        self.mlps = nn.ModuleList(
            MLP(d_model, d_model, expansion=mlp_ratio, proj_down_init_scale=0.0,
                activation=nn.GELU, **factory_kwargs)
            for _ in range(depth)
        )
        self.norm = UnitRMSNorm(eps=norm_eps)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        pixels = images.unsqueeze(2).unsqueeze(3).unsqueeze(-1)
        tokens = self.patch_embed(self.patchify(pixels))
        if self.attention.clifford is not None:
            tokens = tokens + self.attention.clifford(canvas=self.canvas)
        for i, mlp in enumerate(self.mlps):
            h = self.norm(tokens)
            tokens = tokens + self.attention.forward_layer(i, h, h)
            tokens = tokens + mlp(self.norm(tokens))
        return self.norm(tokens)


def vit_small_patch16(**kwargs) -> ViTBackbone:
    """ViT-S/16 dimensions: width 384, 12 blocks, 6 heads of 64, MLP width 1536.

    Keyword arguments are passed to :class:`ViTBackbone`; patch size and
    reference resolution default to 16 and 224.
    """
    return ViTBackbone(384, 12, 6, **kwargs)
