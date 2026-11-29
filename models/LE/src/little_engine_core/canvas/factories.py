# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Common fixed-geometry layouts, expressed through the low-level canvas API.

Coordinate and patch tuples use xyztw identity order. Pixel tensors use canonical
C,T,Z,Y,X,W dimension order. The payload factor c is inferred at runtime and is excluded from geometry.
"""

from .canvas import Canvas, TensorLayout, _expression


__all__ = ['pixel_grid', 'raster', 'conv_grid']

_AXES = 'xyztw'
_ORDER = 'tzyxw'
_UNIT = (1, 1, 1, 1, 1)


def _extents(value, name, rank, *, whole_axis=False):
    value = tuple(value)
    if len(value) != rank or any(type(n) is not int or (n <= 0 and not (whole_axis and n == -1))
                                 for n in value):
        raise ValueError(f'{name} must contain {rank} positive integers' +
                         (' or -1 for whole-axis patches' if whole_axis else ''))
    return value


def _axes(value, name, maximum=5):
    if (not isinstance(value, str) or not 1 <= len(value) <= maximum
            or len(set(value)) != len(value) or not set(value) <= set(_AXES)):
        raise ValueError(f'{name} must contain one to {maximum} distinct xyztw axes')
    return value


def _prefix(batch):
    if batch not in ('b', '...', '... b'):
        raise ValueError("batch must be 'b', '...', or '... b'")
    return [(a,) for a in batch.split()]


def _geometry(domain_shape_pixels, patch_shape_pixels):
    pixels = _extents(domain_shape_pixels, 'domain_shape_pixels', 5)
    patches = _extents(patch_shape_pixels, 'patch_shape_pixels', 5, whole_axis=True)
    patches = tuple(n if p == -1 else p for n, p in zip(pixels, patches))
    if any(n % p for n, p in zip(pixels, patches)):
        raise ValueError('patch_shape_pixels must exactly divide domain_shape_pixels')
    return dict(zip(_AXES, pixels)), patches


def _layout(lhs, working, storage, lengths):
    left = _expression(lhs)
    work = Canvas(f'{left} -> {_expression(working)}', lengths)
    store = work if working == storage else Canvas(f'{left} -> {_expression(storage)}', lengths)
    return TensorLayout(working=work, storage=store)


def pixel_grid(
    domain_shape_pixels: tuple[int, int, int, int, int],
    *, batch: str = 'b',
) -> TensorLayout:
    """Contiguous canonical [batch...,C,T,Z,Y,X,W] pixels for input or output.

    All five coordinate dimensions are retained, including singletons. Geometry
    arguments are xyztw extents; they exclude payload and batch extents. Patch
    sizes belong to the other representation and are unnecessary here.
    batch may be 'b', '...', or '... b'.
    """
    lengths, _ = _geometry(domain_shape_pixels, _UNIT)
    groups = _prefix(batch) + [(a,) for a in 'ctzyxw']
    return _layout(groups, groups, groups, lengths)


def raster(
    domain_shape_pixels: tuple[int, int, int, int, int],
    patch_shape_pixels: tuple[int, int, int, int, int] = _UNIT,
    *, tile_shape_tokens: tuple[int, int, int, int] = (1, 1, 1, 1),
    order: str = 'tzyxw', batch: str = 'b',
) -> tuple[TensorLayout, TensorLayout]:
    """Return (patches, tokens) layouts for an optionally tiled patch sequence.

    domain_shape_pixels and patch_shape_pixels use xyztw order. Each sequence
    position covers one patch. Its feature dimension groups pt,pz,py,px,pw,c,
    with c fastest and inferred from the runtime tensor. Thus the represented
    feature width is prod(patch_shape_pixels) * c, not an independently unbound
    width. Unit patches leave the entire feature dimension unbound.

    tile_shape_tokens gives four xyzt extents in patch-grid units; tiles never
    span w slices. Outer tile traversal follows order and inner traversal is
    it,iz,iy,ix. Patches must divide the domain and tiles must divide the patch
    grid exactly. A patch extent of -1 spans its entire domain axis.

    patches retains the reversible pixel-domain factorization for Rearrange.
    tokens describes the patch grid with an entirely unbound feature dimension,
    for make_dense_attention/make_sta_attention and residual-stream layouts. It
    preserves batch conventions, tiling, and traversal, with identical working
    and storage canvases. canvas_coordinates(tokens) materializes coordinates
    when needed; CliffordEmbed can accept tokens directly via canvas=.
    Construction belongs outside forward; this helper creates no attention masks.
    """
    if len(_axes(order, 'order')) != 5:
        raise ValueError('order must be a permutation of xyztw')
    prefix = _prefix(batch)
    lengths, patches = _geometry(domain_shape_pixels, patch_shape_pixels)
    tile = _extents(tile_shape_tokens, 'tile_shape_tokens', 4)
    coordinates = {}
    for a, p, size in zip(_AXES, patches, (*tile, 1)):
        tokens = lengths[a] // p
        if tokens % size:
            raise ValueError('tile_shape_tokens must exactly divide the token grid')
        lengths['g' + a], lengths['p' + a] = tokens // size, p
        coordinates[a] = ('g' + a, 'p' + a)
        if a != 'w':
            lengths['i' + a] = size
            coordinates[a] = ('g' + a, 'i' + a, 'p' + a)
    lhs = prefix + [('c',)] + [coordinates[a] for a in _ORDER]
    sequence = tuple('g' + a for a in order) + tuple('i' + a for a in 'tzyx')
    features = tuple('p' + a for a in _ORDER) + ('c',)
    working = prefix + [sequence, features]
    layout = _layout(lhs, working, working, lengths)
    token_sizes = {a: lengths[a] // p for a, p in zip(_AXES, patches)}
    token_lengths = token_sizes | {
        name: size for name, size in lengths.items() if name.startswith(('g', 'i'))
    }
    token_lhs = prefix + [('c',)] + [
        ('gw',) if a == 'w' else ('g' + a, 'i' + a) for a in _ORDER
    ]
    token_working = prefix + [sequence, ('c',)]
    token_layout = _layout(token_lhs, token_working, token_working, token_lengths)
    return layout, token_layout


def conv_grid(
    domain_shape_pixels: tuple[int, int, int, int, int],
    patch_shape_pixels: tuple[int, int, int, int, int] = _UNIT,
    *, axes: str, memory_format: str = 'auto',
) -> TensorLayout:
    """Native convolution dimensions [B_effective,patch_features,*token_axes].

    axes specifies one to three working dimensions, including singleton axes.
    Other token coordinates fold into batch in tzyxw order. Patch factors group
    into features in the same pt,pz,py,px,pw,c order as raster. A layer receives
    a packed feature width of c * prod(patch_shape_pixels).

    auto storage is contiguous for 1D and feature-fast for 2D/3D. Explicit
    'contiguous' and 'channels_last' override it. Rearrange enforces this storage
    while returning native feature-first dimensions. Geometry changes
    require separate output specs; payload width may vary freely. No layer or learned operation is constructed.
    """
    axes = _axes(axes, 'axes', 3)
    if memory_format not in ('auto', 'contiguous', 'channels_last'):
        raise ValueError("memory_format must be 'auto', 'contiguous', or 'channels_last'")
    lengths, patches = _geometry(domain_shape_pixels, patch_shape_pixels)
    for a, p in zip(_AXES, patches):
        lengths['q' + a], lengths['p' + a] = lengths[a] // p, p
    lhs = [('b',), ('c',)] + [('q' + a, 'p' + a) for a in _ORDER]
    folded = ('b',) + tuple('q' + a for a in _ORDER if a not in axes)
    features = tuple('p' + a for a in _ORDER) + ('c',)
    spatial = [('q' + a,) for a in axes]
    working = [folded, features] + spatial
    channel_fast = memory_format == 'channels_last' or (memory_format == 'auto' and len(axes) > 1)
    storage = [folded] + spatial + [features] if channel_fast else working
    return _layout(lhs, working, storage, lengths)
