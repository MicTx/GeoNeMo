# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Registered attention collections; raster scheduling remains the caller's job."""

from collections.abc import Mapping, Sequence
from math import prod
from typing import Literal, Required, TypedDict

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import flex_attention

from ..position import Axis, CliffordEmbed, GGRoPE, clifford_for_window, ggrope_for_window
from ..canvas import Canvas, TensorLayout, Rearrange, raster
from ..canvas.rearrange import _working
from .attn import Attention
from .block_masks import _validate_sta_args, _sta_geometry, build_sta_mask
from .mask import BlockMaskModule


_compiled_flex_attention = torch.compile(flex_attention)
_GLOBAL_WINDOW = (-1, -1, -1, -1)


class RoPEOptions(TypedDict, total=False):
    """GGRoPE recipe, with optional frequency sets per KV head."""

    axes: Required[str]
    per_head: bool
    min_freq: float
    max_freq: float
    p_zero_freqs: float
    axis_frequency_multipliers: Mapping[Axis, float]


class CliffordOptions(TypedDict, total=False):
    """CliffordEmbed recipe; axes are required."""

    axes: Required[str]
    phase_span: float
    axis_frequency_multipliers: Mapping[Axis, float]
    diagonals: Literal['none', 'pairwise', 'full']
    init_variance: float


class AttentionLayers(nn.Module):
    """Register layers and unique resources with one assignment on the owner.

    Layer associations are indices, not captured modules or masks. This collection
    imposes no sequential execution, normalization, residual, or raster policy.
    ``attention_args(i)`` returns fresh forward kwargs using the current BlockMask
    after any device move. ``forward_layer(i, q, k, v=None)`` uses that lookup.
    To override positions or backend options, edit the returned dictionary and
    call ``layers[i]`` directly. Stateful callables remain registered here.

    Geometry and associations are construction metadata, excluded from state_dict.
    Reconstruct for a new canvas, then load weights/frequencies to preserve the
    trained positional scheme. Masks are deduplicated within a factory call;
    forward involves no runtime caches, partials, or preparation lookups.
    Factory results expose input_canvases, layer canvases, and registered
    to_attention/from_attention transitions per layer. Only the caller invokes
    transitions; execution order, reuse and interleaving are unrestricted.
    """

    def __init__(
        self, layers: Sequence[Attention], ropes: Sequence[nn.Module],
        masks: Sequence[BlockMaskModule], rope_indices: Sequence[int | None],
        mask_indices: Sequence[int | None], canvases: Sequence[Canvas | TensorLayout],
        clifford: CliffordEmbed | None = None,
        kernel_options: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.ropes = nn.ModuleList(ropes)
        self.masks = nn.ModuleList(masks)
        self.rope_indices = tuple(rope_indices)
        # Multiple layers might share a block mask, so track which layers want which masks here
        self.mask_indices = tuple(mask_indices)
        self.canvases = tuple(canvases)
        self.clifford = clifford
        self.kernel_options = None if kernel_options is None else dict(kernel_options)
        if not (len(self.layers) == len(self.rope_indices)
                == len(self.mask_indices) == len(self.canvases)):
            raise ValueError('one resource association and canvas is required per layer')

    def attention_args(self, i: int) -> dict[str, object]:
        """Resolve the current resources for layer i without retaining bindings."""
        mask_index = self.mask_indices[i]
        args: dict[str, object] = {
            'attention_op': F.scaled_dot_product_attention, 'enable_gqa': True,
        }
        if mask_index is not None:
            args.update(attention_op=_compiled_flex_attention,
                        block_mask=self.masks[mask_index].block_mask)
            if self.kernel_options is not None:
                args['kernel_options'] = dict(self.kernel_options)
        rope_index = self.rope_indices[i]
        if rope_index is not None:
            args['rope'] = self.ropes[rope_index]
        return args

    def forward_layer(self, i: int, query: torch.Tensor, context: torch.Tensor,
                      value: torch.Tensor | None = None) -> torch.Tensor:
        return self.layers[i](query, context, value, **self.attention_args(i))


def _check_rope(module: nn.Module, layer: Attention, canvas: Canvas | TensorLayout) -> None:
    if isinstance(module, GGRoPE):
        if module.d_head != layer.d_head_qk:
            raise ValueError('GGRoPE d_head must match Attention d_head_qk')
        if layer.n_kv_heads % module.n_sets:
            raise ValueError('GGRoPE n_sets must divide Attention n_kv_heads')
        if module.canvas != _working(canvas):
            raise ValueError('GGRoPE canvas must match the layer canvas')


def _recipe(name: str, options: Mapping[str, object], schema: type) -> dict[str, object]:
    keys = set(options)
    missing = sorted(schema.__required_keys__ - keys)
    unknown = sorted(keys - schema.__required_keys__ - schema.__optional_keys__)
    if missing or unknown:
        raise TypeError(f'{name} options: missing {missing}, unknown {unknown}; '
                        f'accepted keys are {sorted(schema.__annotations__)}')
    return dict(options)


def make_sta_attention(
    windows: Sequence[tuple[int, int, int, int]],
    canvas: Canvas | TensorLayout | Sequence[Canvas | TensorLayout],
    *, d_model: int | None = None, n_heads: int | None = None, d_head: int | None = None,
    layers: Sequence[Attention] | None = None,
    tile_shape_tokens: tuple[int, int, int, int] | Sequence[tuple[int, int, int, int]] = (1, 1, 1, 1),
    mask_canvas: Canvas | TensorLayout | Sequence[Canvas | TensorLayout] | None = None,
    stride_tiles: tuple[int, int, int, int] = (1, 1, 1, 1),
    readout_w_start: int | None = None, readout_tokens_per_window: int | None = None,
    block_size: int | tuple[int, int] = 128,
    kernel_options: Mapping[str, object] | None = None,
    rope: RoPEOptions | nn.Module | None = None,
    clifford: CliffordOptions | CliffordEmbed | None = None,
    position_window: Mapping[Axis, int] | None = None,
    device: torch.device | str | None = None, dtype: torch.dtype | None = None,
    **attention_options,
) -> AttentionLayers:
    """Construct layers and registered resources for fixed geometry.

    Pass d_model and Attention options to create one layer per window, or supply
    independently configured ``layers``. Supplied layers are registered as-is;
    Attention constructor options, device, and dtype must then be omitted.
    Resources use each layer's parameter placement (factory defaults if none).

    ``n_heads`` and ``d_head`` are self-attention shortcuts: n_heads sets equal
    query and KV head counts, and d_head sets d_head_qk. Omitted values follow
    resolve_attention_dims, so n_heads alone splits d_model into heads whose
    width must be a multiple of 64, at most 256. Neither combines with n_q_heads,
    n_kv_heads, d_head_qk, or d_context; use those for GQA or cross-attention.

    Windows are xyzt TILE extents; -1 spans an axis. All -1 selects dense SDPA,
    except sparse readouts always use FlexAttention. Masked layers derive a tzyxw
    tiled layout from each input canvas and explicit
    tile_shape_tokens. Global layers retain the supplied layout. Matching Q/KV
    grids are required. to_attention/from_attention are caller-invoked modules;
    forward_layer never rearranges inputs. mask_canvas optionally provides an
    independent mask interpretation with the same token count. It does not
    change positions or actual layouts. Coordinate identities need not agree.
    block_size controls mask blocks independently of kernel_options.

    RoPE/clifford accept a recipe, a module, or None. Generated RoPE uses at least
    FP32 frequencies. It shares only compatible heads, canvases, reference windows,
    and placement. Reference windows are window_tiles * tile_shape_tokens with full w;
    global windows use the canvas. position_window overrides frequency scaling,
    never the runtime canvas. With mask_canvas overrides, defaults follow mask axes;
    use position_window to explicitly choose actual-coordinate reference extents.
    Clifford uses the largest reference extent per axis
    and the first query input width; the caller adds it at model input.

    canvas, mask_canvas and tile_shape_tokens may each be shared or scheduled
    per layer. Stride, readout and kernel settings are shared across this call.

    Assign the result once and use forward_layer or attention_args. Identical
    masks share one BlockMaskModule within this call. Construction must occur
    outside compiled forward; no cache warmup or partial binding is required.
    """
    windows = tuple(tuple(window) for window in windows)
    if not windows:
        raise ValueError('windows must contain at least one window')
    for window in windows:
        if len(window) != 4 or any(type(n) is not int or (n != -1 and n <= 0) for n in window):
            raise ValueError('windows must contain four positive tile extents or -1')
    if (readout_w_start is None) != (readout_tokens_per_window is None):
        raise ValueError('readout_w_start and readout_tokens_per_window must be supplied together')
    def schedule(value):
        return (value,) * len(windows) if isinstance(value, (Canvas, TensorLayout)) else tuple(value)

    inputs = schedule(canvas)
    masks_geometry = inputs if mask_canvas is None else schedule(mask_canvas)
    tiles = ((tuple(tile_shape_tokens),) * len(windows)
             if len(tile_shape_tokens) == 4 and all(isinstance(n, int) for n in tile_shape_tokens)
             else tuple(tuple(t) for t in tile_shape_tokens))
    if not len(inputs) == len(masks_geometry) == len(tiles) == len(windows):
        raise ValueError('canvas and tile schedules must have one entry per window')
    canvases = []
    for source, geometry, tile, window in zip(inputs, masks_geometry, tiles, windows):
        work = _working(source)
        if prod(work.canonical_shape) != prod(_working(geometry).canonical_shape):
            raise ValueError('mask canvas must have the same token count as the input canvas')
        if window == _GLOBAL_WINDOW and readout_w_start is None:
            canvases.append(source)
        else:
            prefix = ('... ' if work.has_ellipsis else '') + ('b' if work.batch_name else '')
            # Factory rasters support the standard named and/or ellipsis batch
            # prefixes. A batch-free custom canvas uses an empty ellipsis.
            prefix = prefix.strip() or '...'
            shape, _, _ = _sta_geometry(source, tile)
            _, target = raster(shape, tile_shape_tokens=tile, batch=prefix)
            if not work.has_ellipsis and not work.batch_name:
                target = Canvas(target.working.expression.replace('... ', ''), target.working.axes_lengths)
            canvases.append(target)
    if n_heads is not None or d_head is not None:
        for name, value in (('n_heads', n_heads), ('d_head', d_head)):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f'{name} must be a positive integer; got {value!r}')
        conflicts = [name for name in ('n_q_heads', 'n_kv_heads', 'd_head_qk', 'd_context')
                     if attention_options.get(name) is not None]
        if conflicts:
            raise TypeError('n_heads and d_head configure self-attention and cannot be '
                            f'combined with {", ".join(conflicts)}')
        if n_heads is not None:
            attention_options.update(n_q_heads=n_heads, n_kv_heads=n_heads)
        if d_head is not None:
            attention_options['d_head_qk'] = d_head
    if layers is None:
        if d_model is None:
            raise TypeError('provide d_model or layers')
        layers = [Attention(d_model, device=device, dtype=dtype, **attention_options)
                  for _ in windows]
    else:
        if d_model is not None or attention_options or device is not None or dtype is not None:
            raise TypeError('supplied layers cannot be combined with Attention constructor options')
        layers = list(layers)
        if len(layers) != len(windows) or not all(isinstance(layer, Attention) for layer in layers):
            raise ValueError('layers must contain one Attention per window')
    rope_recipe = clifford_recipe = None
    if isinstance(rope, Mapping):
        rope_recipe = _recipe('rope', rope, RoPEOptions)
        per_head = rope_recipe.pop('per_head', False)
        if type(per_head) is not bool:
            raise TypeError('rope per_head must be a bool')
    elif rope is not None and not isinstance(rope, nn.Module):
        raise TypeError('rope must be RoPEOptions, a module, or None')
    if isinstance(clifford, Mapping):
        clifford_recipe = _recipe('clifford', clifford, CliffordOptions)
    elif clifford is not None and not isinstance(clifford, CliffordEmbed):
        raise TypeError('clifford must be CliffordOptions, a CliffordEmbed, or None')
    if position_window is not None and not isinstance(position_window, Mapping):
        raise TypeError('position_window must be a mapping from axes to token counts')

    references, resolved_windows, geometries = [], [], []
    for window, geometry, tile in zip(windows, masks_geometry, tiles):
        extents, grid, count = _sta_geometry(geometry, tile)
        geometries.append((grid, count))
        resolved = None
        if window != _GLOBAL_WINDOW or readout_w_start is not None:
            resolved = tuple(size if extent == -1 else extent for extent, size in zip(window, grid))
            _validate_sta_args(grid, resolved, count, stride_tiles,
                               block_size, readout_w_start, readout_tokens_per_window)
        resolved_windows.append(resolved)
        # Defaults use mask-axis window extents. An intentional axis mismatch
        # can supply position_window in actual coordinate units instead.
        reference = dict(zip('xyztw', extents if resolved is None else (
            *(n * t for n, t in zip(resolved, tile)), extents[4],
        )))
        references.append(dict(position_window) if position_window is not None else reference)

    masks, ropes, mask_indices, rope_indices = [], [], [], []
    shared_masks, shared_ropes = {}, {}
    placements = [next(layer.parameters(), None) for layer in layers]
    placements = [p if p is not None else torch.empty(0, device=device, dtype=dtype) for p in placements]
    for layer, placement, window, spec, reference, geometry, tile, (grid, count) in zip(
        layers, placements, resolved_windows, canvases, references, masks_geometry, tiles, geometries,
    ):
        mask_index = None
        if window is not None:
            # Other mask options are constant within this construction call.
            key = (grid, count, window, placement.device)
            if key not in shared_masks:
                shared_masks[key] = len(masks)
                masks.append(BlockMaskModule(build_sta_mask(
                    geometry, tile, window, stride_tiles=stride_tiles,
                    device=placement.device, block_size=block_size,
                    readout_w_start=readout_w_start,
                    readout_tokens_per_window=readout_tokens_per_window,
                )))
            mask_index = shared_masks[key]
        mask_indices.append(mask_index)
        rope_index = None
        if isinstance(rope, nn.Module):
            _check_rope(rope, layer, spec)
            if not ropes:
                ropes.append(rope)
            rope_index = 0
        elif rope_recipe is not None:
            n_sets = layer.n_kv_heads if per_head else 1
            rope_dtype = torch.float64 if placement.dtype == torch.float64 else torch.float32
            key = (_working(spec), tuple(sorted(reference.items())), n_sets, layer.d_head_qk,
                   placement.device, rope_dtype)
            if key not in shared_ropes:
                shared_ropes[key] = len(ropes)
                ropes.append(ggrope_for_window(
                    n_sets, layer.d_head_qk, reference, canvas=spec,
                    device=placement.device, dtype=rope_dtype, **rope_recipe,
                ))
            rope_index = shared_ropes[key]
        rope_indices.append(rope_index)

    input_width = layers[0].d_model if layers[0].W_q is not None else layers[0].d_q
    embedding = clifford
    if isinstance(clifford, CliffordEmbed):
        if clifford.W.shape[0] != input_width:
            raise ValueError('CliffordEmbed output width must match the first query input')
    elif clifford_recipe is not None:
        window = {axis: max(reference[axis] for reference in references) for axis in references[0]}
        embedding = clifford_for_window(input_width, window, device=placements[0].device,
                                        dtype=placements[0].dtype, **clifford_recipe)
    result = AttentionLayers(layers, ropes, masks, rope_indices, mask_indices, canvases,
                             embedding, kernel_options)
    result.input_canvases = tuple(inputs)
    result.to_attention, result.from_attention = nn.ModuleList(), nn.ModuleList()
    transforms = {}
    for source, target, placement in zip(inputs, canvases, placements):
        for src, dst, modules in ((source, target, result.to_attention),
                                  (target, source, result.from_attention)):
            key = (src, dst, placement.device)
            if key not in transforms:
                transforms[key] = (nn.Identity() if key[0] == key[1] else
                                   Rearrange(src, dst, device=placement.device))
            modules.append(transforms[key])
    return result


def make_dense_attention(
    n_layers: int | None = None, canvas: Canvas | TensorLayout | Sequence[Canvas | TensorLayout] | None = None,
    *, canvas_shape_tokens: tuple[int, int, int, int, int] | None = None,
    layers: Sequence[Attention] | None = None, **options,
) -> AttentionLayers:
    """Dense attention, optionally constructing a canonical token raster.

    Supply exactly one of canvas_shape_tokens (xyztw) and canvas. Supply n_layers
    plus Attention options, or explicit layers (n_layers may then be omitted).
    Other ownership, positional, and n_heads/d_head rules follow make_sta_attention.
    """
    if (canvas_shape_tokens is None) == (canvas is None):
        raise ValueError('provide exactly one of canvas_shape_tokens and canvas')
    if canvas_shape_tokens is not None:
        _, canvas = raster(canvas_shape_tokens)
    if n_layers is None and layers is not None:
        n_layers = len(layers)
    if type(n_layers) is not int or n_layers <= 0:
        raise ValueError('n_layers must be a positive integer')
    if any(options.get(name) is not None for name in ('readout_w_start', 'readout_tokens_per_window')):
        raise ValueError('Sparse readouts require make_sta_attention')
    return make_sta_attention((_GLOBAL_WINDOW,) * n_layers, canvas, layers=layers, **options)
