# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FlexAttention block masks for tile-rastered token grids."""

from collections.abc import Callable
from math import prod

import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask

from ..canvas import Canvas, TensorLayout
from ..canvas.rearrange import _working


_compiled_create_block_mask = torch.compile(create_block_mask)


def _validate_dims(name: str, dims: tuple[int, ...], rank: int) -> None:
    if len(dims) != rank or any(type(dim) is not int or dim <= 0 for dim in dims):
        raise ValueError(f"{name} must contain {rank} positive integers; got {dims!r}")


def _validate_sta_args(
    grid_tiles: tuple[int, int, int, int, int],
    window_tiles: tuple[int, int, int, int],
    tokens_per_tile: int,
    stride_tiles: tuple[int, int, int, int],
    block_size: int | tuple[int, int],
    readout_w_start: int | None = None,
    readout_tokens_per_window: int | None = None,
) -> tuple[int, int]:
    _validate_dims("grid_tiles", grid_tiles, 5)
    _validate_dims("window_tiles", window_tiles, 4)
    _validate_dims("stride_tiles", stride_tiles, 4)
    _validate_dims("tokens_per_tile", (tokens_per_tile,), 1)
    blocks = (block_size, block_size) if isinstance(block_size, int) else tuple(block_size)
    _validate_dims("block_size", blocks, 2)
    if any(window > size for window, size in zip(window_tiles, grid_tiles)):
        raise ValueError("window_tiles must not exceed the corresponding xyzt grid extents")
    if any(step > window for step, window in zip(stride_tiles, window_tiles)):
        raise ValueError("stride_tiles must not exceed the corresponding window extents")
    if (readout_w_start is None) != (readout_tokens_per_window is None):
        raise ValueError("readout_w_start and readout_tokens_per_window must be supplied together")
    if readout_w_start is not None:
        if type(readout_w_start) is not int or not 0 <= readout_w_start < grid_tiles[4]:
            raise ValueError("readout_w_start must be an integer in [0, grid_tiles[4])")
        _validate_dims("readout_tokens_per_window", (readout_tokens_per_window,), 1)
        # A trailing stride cell can be smaller; every cell must fit all k tokens.
        capacity = tokens_per_tile
        for size, step in zip(grid_tiles, stride_tiles):
            capacity *= size % step or step
        if readout_tokens_per_window > capacity:
            raise ValueError("readout_tokens_per_window exceeds the smallest stride cell capacity per w slice")
    return blocks


def _sta_xyztw_mask_mod(
    grid_tiles: tuple[int, int, int, int, int],
    window_tiles: tuple[int, int, int, int],
    tokens_per_tile: int,
    stride_tiles: tuple[int, int, int, int] = (1, 1, 1, 1),
    *,
    readout_w_start: int | None = None,
    readout_tokens_per_window: int | None = None,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    nx, ny, nz, nt, nw = grid_tiles
    raster_strides = (nw, nw * nx, nw * nx * ny, nw * nx * ny * nz)
    spatial_temporal_grid = (nx, ny, nz, nt)
    seq_len = prod(grid_tiles) * tokens_per_tile

    def mask_mod(
        b: torch.Tensor,
        h: torch.Tensor,
        q_idx: torch.Tensor,
        kv_idx: torch.Tensor,
    ) -> torch.Tensor:
        q_tile = q_idx // tokens_per_tile
        kv_tile = kv_idx // tokens_per_tile
        allowed = (q_idx >= 0) & (q_idx < seq_len) & (kv_idx >= 0) & (kv_idx < seq_len)
        if readout_w_start is not None:
            same_owner = q_idx.new_ones((), dtype=torch.bool)
            readout_slot = kv_idx % tokens_per_tile
            cell_stride = tokens_per_tile
        for size, extent, step, raster_stride in zip(
            spatial_temporal_grid, window_tiles, stride_tiles, raster_strides
        ):
            q_coord = (q_tile // raster_stride) % size
            kv_coord = (kv_tile // raster_stride) % size
            group_start = (q_coord // step) * step
            left_halo = (extent - step + 1) // 2
            start = (group_start - left_halo).clamp(0, size - extent)
            allowed = allowed & (kv_coord >= start) & (kv_coord < start + extent)
            if readout_w_start is not None:
                kv_group_start = (kv_coord // step) * step
                same_owner = same_owner & (group_start == kv_group_start)
                readout_slot = readout_slot + (kv_coord % step) * cell_stride
                cell_stride = cell_stride * (size - kv_group_start).clamp(max=step)
        if readout_w_start is not None:
            q_readout = q_tile % nw >= readout_w_start
            kv_readout = kv_tile % nw >= readout_w_start
            allowed = allowed & (~kv_readout | (readout_slot < readout_tokens_per_window))
            allowed = allowed & (~(q_readout & kv_readout) | same_owner)
        return allowed

    return mask_mod


def build_sta_xyztw(
    grid_tiles: tuple[int, int, int, int, int],
    window_tiles: tuple[int, int, int, int],
    tokens_per_tile: int,
    *,
    stride_tiles: tuple[int, int, int, int] = (1, 1, 1, 1),
    readout_w_start: int | None = None,
    readout_tokens_per_window: int | None = None,
    device: torch.device | str,
    block_size: int | tuple[int, int] = 128,
) -> BlockMask:
    """Build a sliding-tile mask, optionally with sparse readout w slices.

    RASTER ORDER CONTRACT
    ---------------------
    Geometry arguments are in ``(x, y, z, t, w)`` order, but **w is the
    fastest-varying tile-grid axis**, followed by x, y, z, then t. Q, K,
    and V must already use this sequence order. In outer-to-inner tensor
    notation the token layout is::

        [t, z, y, x, w, token_within_tile]

    For tile-grid extents ``(Nx, Ny, Nz, Nt, Nw)``, the sequence index is::

        tile_id = ((((t * Nz + z) * Ny + y) * Nx + x) * Nw + w)
        token_index = tile_id * tokens_per_tile + token_within_tile

    Each STA tile occupies exactly ``tokens_per_tile`` consecutive sequence
    positions and belongs to one w group. The order of tokens *within* a
    tile is opaque to this mask. This function does not rearrange tokens;
    supplying a different tile raster silently changes which tokens attend.

    All w groups share the same rectangular xyzt tile grid. By default, each
    query attends to all tokens in all w groups within its local xyzt tile window.
    Queries are grouped into origin-aligned cells of ``stride_tiles`` tiles;
    every query in a cell shares one window. Each window contains that cell,
    with the extra tiles split evenly around it, placing any odd extra tile
    on the lower-coordinate side. Along each xyzt axis, its start is::

        group_start = (query_tile // stride) * stride
        left_halo = (window - stride + 1) // 2
        start = clamp(group_start - left_halo, 0, grid - window)

    Windows shift inward at boundaries to retain their full extent, without
    wrapping. Unit stride preserves ordinary sliding-tile attention, including
    the lower-coordinate bias of even windows. ``stride_tiles == window_tiles``
    produces non-overlapping windows when each grid extent is divisible by its
    window extent. Otherwise the final window shifts inward and overlaps its
    predecessor. Time is bidirectional. Connectivity is shared across all
    batches and attention heads.

    SPARSE READOUT CONTRACT
    -----------------------
    Supply both readout options to divide w into dense slices below
    ``readout_w_start`` and sparse slices at or above it. The usual layout
    appends ONE sparse slice, so readout_w_start = grid_tiles[4] - 1.
    Each origin-aligned stride cell owns one readout group, even when boundary
    clamping gives multiple cells the same image window. In EACH sparse w
    slice, the first ``readout_tokens_per_window`` (k) slots of each cell are
    occupied. Enumerate a cell's slots in [local_t, local_z, local_y, local_x,
    token_within_tile] order, using actual cell extents at trailing edges.
    Equivalently, filter the full raster to that cell and a single w slice,
    then take its first k indices. k must fit even the smallest trailing cell.

    All queries exclude padding keys. Readout queries attend dense keys in
    their STA window and occupied readout keys only in their OWN stride cell,
    across all sparse w slices. Dense queries retain ordinary STA connectivity
    to occupied keys. Padding query rows are computed; callers discard their
    outputs. This avoids introducing fully masked rows. No token construction,
    compaction, or output zeroing is performed here. To keep image context fixed
    over multiple pooling passes, callers retain only readout updates.

    Args:
        grid_tiles: Positive tile counts in ``(x, y, z, t, w)`` order.
        window_tiles: Positive window extents in ``(x, y, z, t)`` tile units,
            each no larger than its corresponding grid extent.
        tokens_per_tile: Positive token count shared by every STA tile. No
            alignment with FlexAttention block sizes is required. Partial
            STA tiles are not supported; sparse-readout padding follows the
            explicit occupancy contract above.
        stride_tiles: Positive window strides in ``(x, y, z, t)`` tile units,
            each no larger than its window extent, so every query tile is
            included in its own window. Defaults to ``(1, 1, 1, 1)``. This
            groups queries; it does not subsample queries or key/value tiles.
        readout_w_start: First sparse w slice, an integer in [0, Nw), or None
            for a dense grid. Must be supplied together with the occupancy.
        readout_tokens_per_window: Positive occupied token count PER sparse w
            slice PER stride cell; None disables sparse readouts.
        device: Device on which to construct the mask's index tensors.
        block_size: FlexAttention mask block sizes in token units, either
            one positive integer or a ``(query, key/value)`` pair. This is
            independent of the STA tile size; downstream attention execution
            is responsible for device/kernel compatibility and tuning.

    Returns:
        A BlockMask for equal query and key/value sequence lengths of
        ``prod(grid_tiles) * tokens_per_tile``. Construction uses compiled
        PyTorch mask creation. Callers own caching and reuse of the result.

    Raises:
        ValueError: Dimensions or token/block sizes are nonpositive or not
            integers, dimension counts are wrong, a window exceeds its grid,
            a stride exceeds its window, or the readout configuration is invalid.
    """
    blocks = _validate_sta_args(
        grid_tiles, window_tiles, tokens_per_tile, stride_tiles, block_size,
        readout_w_start, readout_tokens_per_window,
    )

    seq_len = prod(grid_tiles) * tokens_per_tile
    return _compiled_create_block_mask(
        _sta_xyztw_mask_mod(grid_tiles, window_tiles, tokens_per_tile, stride_tiles,
                            readout_w_start=readout_w_start,
                            readout_tokens_per_window=readout_tokens_per_window),
        B=None,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        device=device,
        BLOCK_SIZE=blocks,
    )


def _sta_geometry(canvas: Canvas | TensorLayout, tile_shape_tokens):
    work = _working(canvas)
    extents = tuple(dict(work.axes_lengths)[a] for a in 'xyztw')
    tile = tuple(tile_shape_tokens)
    _validate_dims('tile_shape_tokens', tile, 4)
    if any(n % t for n, t in zip(extents, tile)):
        raise ValueError('tile_shape_tokens must exactly divide the token canvas')
    grid = tuple(n // t for n, t in zip(extents, tile)) + (extents[4],)
    return extents, grid, prod(tile)


def build_sta_mask(
    canvas: Canvas | TensorLayout, tile_shape_tokens: tuple[int, int, int, int],
    window_tiles: tuple[int, int, int, int], *,
    stride_tiles: tuple[int, int, int, int] = (1, 1, 1, 1),
    readout_w_start: int | None = None, readout_tokens_per_window: int | None = None,
    device: torch.device | str, block_size: int | tuple[int, int] = 128,
) -> BlockMask:
    """Build STA connectivity from token-domain extents and explicit tiling.

    canvas may be a Canvas or TensorLayout. Its coordinate extents define MASK
    geometry; its expression and storage traversal do not change the predicate's
    fixed tzyxw tile indexing. Callers may deliberately use a different physical
    axis interpretation. Windows and strides are in tile units; -1 windows span
    the corresponding grid axis. No rearrangement or positional policy is applied.
    """
    _, grid, count = _sta_geometry(canvas, tile_shape_tokens)
    window = tuple(n if w == -1 else w for n, w in zip(grid, window_tiles))
    if len(window_tiles) != 4:
        raise ValueError('window_tiles must have four extents')
    return build_sta_xyztw(grid, window, count, stride_tiles=stride_tiles,
                          readout_w_start=readout_w_start,
                          readout_tokens_per_window=readout_tokens_per_window,
                          device=device, block_size=block_size)
