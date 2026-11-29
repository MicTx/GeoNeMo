# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Absolute Clifford embeddings and raster-aware Golden Gate rotary embeddings.

Modules take angular frequencies in radians per token grid cell. The
``*_for_window`` helpers express their recipes in radians per reference window,
measured from a window's first token to its last, and hold every default.
"""

from collections.abc import Mapping
from contextlib import nullcontext
from itertools import combinations, product
import math
from numbers import Real
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from .params import Projection
from .canvas import Canvas, TensorLayout, canvas_coordinates
from .canvas.rearrange import _working


Axis = Literal['x', 'y', 'z', 't', 'w']

__all__ = ['Axis', 'CliffordEmbed', 'GGRoPE', 'clifford_for_window', 'ggrope_for_window']


def _check_axes(axes: str) -> tuple[Axis, ...]:
    if (not isinstance(axes, str) or not axes or len(set(axes)) != len(axes)
            or any(axis not in 'xyztw' for axis in axes)):
        raise ValueError('axes must be a nonempty string of distinct xyztw axes')
    if sorted(axes, key='xyztw'.index) != list(axes):
        raise ValueError(f'axes must be in canonical xyztw order; got {axes!r}')
    return tuple(axes)


def _check_frequency_vectors(
    frequency_vectors: torch.Tensor, ndim: int, axes: tuple[Axis, ...], layout: str,
) -> None:
    if not isinstance(frequency_vectors, torch.Tensor):
        raise TypeError('frequency_vectors must be a tensor')
    if (frequency_vectors.ndim != ndim or 0 in frequency_vectors.shape
            or frequency_vectors.shape[-1] != len(axes)):
        raise ValueError(f'frequency_vectors must have nonempty shape {layout}')
    if not frequency_vectors.is_floating_point():
        raise ValueError('frequency_vectors must have a real floating dtype')
    if frequency_vectors.device.type != 'meta' and not torch.isfinite(frequency_vectors).all():
        raise ValueError('frequency_vectors must be finite')


class CliffordEmbed(nn.Module):
    """Smooth absolute positions for dense and sparse attention on dynamic grids.

    This library's absolute embedding gives tokens a learnable sense of
    location while preserving STA's ability to change inference geometry.
    Positions are computed from coordinates, so larger or differently shaped
    canvases require neither extra learned parameters nor interpolation of a
    position table. It also works with dense SDPA and mixed dense/local stacks.

    Think of a hand rotating around a circle as you move along each selected
    direction. Its cosine and sine encode position smoothly without growing
    in magnitude as coordinates increase. The name refers to the Clifford
    torus: the equal-radius product of these circles. Optional diagonal
    directions supply joint-axis patterns; a learned, bias-free projection
    mixes the circle features into the model's channels.

    Typically construct one module with ``clifford_for_window`` and add
    ``embedding(coordinates=coords)`` to input token features before the transformer
    blocks. For images, select xy and use patch-grid coordinates. The helper
    defaults to a half-turn across each reference-window axis; for an input
    embedding, use the largest attention-window extent per axis in the stack.
    Frequencies stay fixed when the runtime canvas changes, extending the
    same pattern. This supports new geometries but does not guarantee learned
    extrapolation or globally unique positional codes. GGRoPE can be used
    alongside it to encode position through attention's query/key rotations.

    ``frequency_vectors`` has shape ``[n_directions, len(axes)]``, in radians
    per token grid cell; columns follow ``axes`` in canonical xyztw order.
    Inputs have shape ``[..., len(axes)]``; outputs have shape ``[..., d_model]``.
    Coordinates must follow the tokens' raster order;
    ``canvas_coordinates(canvas, module.axes)`` produces them for a token canvas.
    Alternatively, pass canvas= with a token-domain Canvas or TensorLayout:
    coordinates are generated in its traversal for this module's configured axes,
    on the frequency buffer's device. Supply exactly one of coordinates= and
    canvas=. Explicit coordinates are already selected and ordered by the
    caller; they support gradients and custom positions. Coordinates and manifold
    features are computed on each forward, so no derived buffers need rebuilding.

    With M directions, features are interleaved cos/sin pairs divided by
    sqrt(M), giving exact unit norm before projection (up to rounding). Each
    output channel has variance ``init_variance`` over random initialization,
    independently of the position and direction count. The learned projection
    does not in general preserve norms or distances.

    ``W`` is the only trainable parameter, declared as a Projection; ``device``
    and ``dtype`` apply to it. Frequency vectors are a persistent buffer in
    float32 (float64 for a float64 ``W``) and follow normal module device/dtype
    conversion. Phase and trigonometric arithmetic use at least float32, with
    autocast disabled; features are then cast to W's dtype for projection.
    Coordinates may be integer or real floating tensors on the module's device.
    Gradients through floating coordinates are supported.
    """

    def __init__(
        self,
        d_model: int,
        frequency_vectors: torch.Tensor,
        *,
        axes: str,
        init_variance: float,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if type(d_model) is not int or d_model <= 0:
            raise ValueError('d_model must be a positive integer')
        self.axes = _check_axes(axes)
        _check_frequency_vectors(frequency_vectors, 2, self.axes, '[n_directions, len(axes)]')
        if (isinstance(init_variance, bool) or not isinstance(init_variance, Real)
                or not math.isfinite(init_variance) or init_variance < 0):
            raise ValueError('init_variance must be nonnegative and finite')
        if dtype is not None and not dtype.is_floating_point:
            raise ValueError('dtype must be a real floating dtype')

        self.d_model = d_model
        self.init_variance = float(init_variance)
        self.n_directions = frequency_vectors.shape[0]
        self.W = Projection(torch.empty(d_model, 2 * self.n_directions, device=device, dtype=dtype))
        # Avoid low precision at construction even when projection weights use
        # half precision. Explicit module dtype conversion still applies.
        frequency_dtype = torch.float64 if self.W.dtype == torch.float64 else torch.float32
        self.register_buffer('frequency_vectors', frequency_vectors.detach().to(
            device=self.W.device, dtype=frequency_dtype, copy=True,
        ))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = math.sqrt(3 * self.init_variance)
        nn.init.uniform_(self.W, -bound, bound)

    def forward(
        self, *, coordinates: torch.Tensor | None = None,
        canvas: Canvas | TensorLayout | None = None,
    ) -> torch.Tensor:
        if (coordinates is None) == (canvas is None):
            raise ValueError('provide exactly one of coordinates and canvas')
        coords = coordinates if canvas is None else canvas_coordinates(
            canvas, self.axes, device=self.frequency_vectors.device,
        )
        if coords.ndim < 1 or coords.shape[-1] != len(self.axes):
            raise ValueError(f'coords must have shape [..., {len(self.axes)}] for axes {self.axes}')
        if coords.is_complex() or coords.dtype == torch.bool:
            raise TypeError('coords must contain real floating or integer coordinates')
        phase_dtype = (
            torch.float64
            if coords.dtype == torch.float64 or self.frequency_vectors.dtype == torch.float64
            else torch.float32
        )
        with torch.autocast(device_type=coords.device.type, enabled=False):
            phase = coords.to(phase_dtype) @ self.frequency_vectors.to(phase_dtype).T
            features = torch.stack((phase.cos(), phase.sin()), dim=-1).flatten(-2)
            features = features / math.sqrt(self.n_directions)
        return F.linear(features.to(self.W.dtype), self.W)


def _golden_directions(count: int, dimensions: int) -> torch.Tensor:
    """Reference ND sequence, constructed deterministically in CPU float64."""
    ratio = 2.0
    # Retain the reference's ten fixed-point steps for reproducibility.
    for _ in range(10):
        ratio = (1.0 + ratio) ** (1.0 / (dimensions + 1))
    powers = torch.arange(1, dimensions + 1, dtype=torch.float64, device='cpu')
    samples = torch.arange(1, count + 1, dtype=torch.float64, device='cpu')[:, None]
    uniform = (samples * ratio ** -powers).remainder(1.0)
    # Avoid infinite inverse-CDF values at floating-point endpoints.
    eps = torch.finfo(torch.float64).eps
    gaussian = torch.erfinv(2 * uniform.clamp(eps, 1 - eps) - 1)
    return gaussian / gaussian.norm(dim=-1, keepdim=True)


class GGRoPE(nn.Module):
    """Golden Gate RoPE for selected axes of a token canvas.

    Our default rotary position scheme is adapted for both dense SDPA and
    sparse STA, preserving dynamic inference geometry. It rotates queries
    and keys using token coordinates, so changing canvas shape needs no
    position-table interpolation. Frequencies are fixed relative to a
    reference window, independent of runtime canvas shape or storage order.
    Typically request it through an attention construction helper's ``rope``
    option; it can accompany Clifford absolute embeddings added at model input.

    Adapted from Jerry Xiong's ND reference implementation, with credit to
    Kevin Yin for the golden-ratio direction construction idea:
    https://jerryxio.ng/posts/nd-rope/

    Author-supplied BibTeX::

        @misc{xiong2025ndrope,
            author = {Jerry Xiong},
            title = {On n-dimensional rotary positional embeddings},
            year = {2025},
            url = {https://jerryxio.ng/posts/nd-rope/}
        }

    ``frequency_vectors`` has shape ``[n_sets, d_head/2, len(axes)]``: one
    angular frequency vector per channel pair and frequency set, in radians per
    token grid cell. Columns follow ``axes``, which must be in canonical xyztw
    order. Zero vectors leave their channel pairs unrotated. ggrope_for_window
    builds the Golden Gate vectors (golden-ratio directions with log-spaced
    magnitudes) from reference-window extents. The buffer equals the
    constructor argument, so checkpoints fully determine the rotations; this
    module has no trainable parameters.

    Coordinates are zero-based token indices along the selected axes. Omitted
    axes contribute no phase, and singleton axes have coordinate zero.
    Frequencies never change with runtime canvas extent. Tile dimensions
    affect storage only.

    ``forward(input)`` accepts ``[..., heads, seq_len, d_head]``,
    matching Attention's projected Q/K layout, and preserves shape and dtype.
    Heads must be a positive multiple of ``n_sets``; head ``h`` uses set
    ``h // (heads // n_sets)``. Under Attention's contiguous GQA grouping, any
    ``n_sets`` dividing ``n_kv_heads`` gives every query head the same
    frequencies as its key/value head: ``n_sets=1`` shares one set across all
    heads, and ``n_sets=n_kv_heads`` gives each key/value head its own set.
    Apply the same module to Q and K sharing a raster, or separate instances
    for different query/key rasters.
    As in the reference, channel i pairs with channel i+d_head/2 (split halves,
    not adjacent channels). Norms and same-position dot products are preserved.

    ``canvas`` fixes runtime geometry and sequence order. Rotations are generated
    once in that order and registered as nonpersistent buffers. Only frequencies
    enter checkpoints; rotations are rebuilt after loading and device/dtype moves.
    New geometry requires a new instance, into which trained frequencies may be
    loaded. Frequency and rotation buffers stay at least FP32 under half/bfloat16
    conversion; use .double() for double-precision phase generation. Forward
    arithmetic runs outside autocast in at least FP32, then restores input dtype.
    """

    def __init__(
        self,
        frequency_vectors: torch.Tensor,
        *,
        canvas: Canvas | TensorLayout,
        axes: str,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.axes = _check_axes(axes)
        _check_frequency_vectors(frequency_vectors, 3, self.axes, '[n_sets, d_head/2, len(axes)]')
        if dtype is not None and not dtype.is_floating_point:
            raise ValueError('dtype must be a real floating dtype')

        self.n_sets, n_pairs = frequency_vectors.shape[:2]
        self.d_head = 2 * n_pairs
        self.canvas = _working(canvas)
        buffer_dtype = dtype or frequency_vectors.dtype
        if buffer_dtype in (torch.float16, torch.bfloat16):
            buffer_dtype = torch.float32
        self.register_buffer('frequency_vectors', frequency_vectors.detach().to(
            device=device, dtype=buffer_dtype, copy=True,
        ))
        self.register_buffer('cosine', None, persistent=False)
        self.register_buffer('sine', None, persistent=False)
        self._rebuild_rotations()
        self.register_load_state_dict_post_hook(self._loaded)

    def _loaded(self, module, incompatible_keys):
        self._rebuild_rotations()

    @torch.no_grad()
    def _rebuild_rotations(self):
        if self.frequency_vectors.dtype in (torch.float16, torch.bfloat16):
            self.frequency_vectors = self.frequency_vectors.float()
        dtype = torch.float64 if self.frequency_vectors.dtype == torch.float64 else torch.float32
        with (nullcontext() if self.frequency_vectors.device.type == 'meta' else
              torch.autocast(device_type=self.frequency_vectors.device.type, enabled=False)):
            positions = canvas_coordinates(self.canvas, self.axes,
                                           device=self.frequency_vectors.device, dtype=dtype)
            phase = positions @ self.frequency_vectors.to(dtype).transpose(-1, -2)
            self.cosine, self.sine = phase.cos()[:, None], phase.sin()[:, None]
        self.seq_len = positions.shape[0]

    def _apply(self, fn, recurse=True):
        # Apply placement changes to the authoritative frequencies, retaining at
        # least FP32 precision through half/bfloat16 conversions. Recompute the
        # derived tensors rather than converting already-rounded rotations.
        original = self.frequency_vectors
        super()._apply(fn, recurse=recurse)
        if self.frequency_vectors.dtype in (torch.float16, torch.bfloat16):
            self.frequency_vectors = original.to(device=self.frequency_vectors.device,
                                                 dtype=torch.float32)
        self._rebuild_rotations()
        return self

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if (input.ndim < 3 or input.shape[-1] != self.d_head
                or input.shape[-2] != self.seq_len or input.shape[-3] <= 0
                or input.shape[-3] % self.n_sets):
            raise ValueError('input must have shape [..., heads, seq_len, d_head] '
                             'with heads a positive multiple of n_sets')
        if not input.is_floating_point():
            raise TypeError('input must have a real floating dtype')
        if input.device != self.frequency_vectors.device:
            raise ValueError('input and GGRoPE buffers must be on the same device')
        compute_dtype = (
            torch.float64
            if input.dtype == torch.float64 or self.frequency_vectors.dtype == torch.float64
            else torch.float32
        )
        with torch.autocast(device_type=input.device.type, enabled=False):
            # Cached rotations use the module frequency precision. Convert the
            # module to float64 when double-precision phase generation is needed.
            cosine, sine = self.cosine.to(compute_dtype), self.sine.to(compute_dtype)
            grouped = input.to(compute_dtype).unflatten(-3, (self.n_sets, -1))
            first, second = grouped.chunk(2, dim=-1)
            rotated = torch.cat((first * cosine - second * sine,
                                 first * sine + second * cosine), dim=-1)
        return rotated.flatten(-4, -3).to(input.dtype)


def _window_frequency_scales(
    window_tokens: Mapping[Axis, int],
    axes: str,
    multipliers: Mapping[Axis, float] | None,
) -> dict[Axis, float]:
    """Validate window geometry; return per-axis radians per token per radian per window."""
    if (not isinstance(axes, str) or not axes or len(set(axes)) != len(axes)
            or any(axis not in 'xyztw' for axis in axes)):
        raise ValueError('axes must be a nonempty string of distinct xyztw axes')
    if not isinstance(window_tokens, Mapping):
        raise TypeError('window_tokens must be a mapping from axes to token counts')
    if any(axis not in tuple('xyztw') for axis in window_tokens):
        raise ValueError('window_tokens keys must be xyztw axes')
    if any(type(extent) is not int or extent <= 0 for extent in window_tokens.values()):
        raise ValueError('window_tokens values must be positive integers')
    if any(axis not in window_tokens for axis in axes):
        raise ValueError('window_tokens must provide an extent for every selected axis')
    if multipliers is None:
        multipliers = {}
    if not isinstance(multipliers, Mapping):
        raise TypeError('axis_frequency_multipliers must be a mapping')
    if any(axis not in tuple(axes) for axis in multipliers):
        raise ValueError('axis_frequency_multipliers keys must refer to selected axes')
    for multiplier in multipliers.values():
        if (isinstance(multiplier, bool) or not isinstance(multiplier, Real)
                or not math.isfinite(multiplier) or multiplier <= 0):
            raise ValueError('axis_frequency_multipliers values must be positive and finite')
    return {
        axis: float(multipliers.get(axis, 1.0)) / max(window_tokens[axis] - 1, 1)
        for axis in 'xyztw' if axis in axes
    }


def clifford_for_window(
    d_model: int,
    window_tokens: Mapping[Axis, int],
    *,
    axes: str,
    phase_span: float = math.pi,
    axis_frequency_multipliers: Mapping[Axis, float] | None = None,
    diagonals: Literal['none', 'pairwise', 'full'] = 'none',
    init_variance: float = 0.01,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> CliffordEmbed:
    """Construct a CliffordEmbed with phases specified per reference window.

    Each selected axis circle advances ``phase_span * multiplier[i]`` radians
    from a window's first token to its last, so its module frequency is::

        angular_frequency[i] = (
            phase_span * multiplier[i] / max(window_tokens[i] - 1, 1)
        )

    radians per token. ``phase_span`` defaults to pi radians: a half-turn
    across each reference window axis, before its multiplier.

    ``diagonals='none'`` uses only the coordinate axes. ``'pairwise'`` adds both
    signed diagonals for every axis pair. ``'full'`` adds signed diagonals for
    every subset of axes. Directions have entries +/-1/sqrt(k) for k selected
    axes, retaining only the representative whose first nonzero entry is
    positive. Directions are normalized BEFORE applying per-axis frequencies:
    an xy diagonal has phase ``(omega_x*x +/- omega_y*y) / sqrt(2)``. These are
    diagonals in frequency-scaled coordinates; their frequency magnitudes are
    the RMS of the participating frequencies. They generally do not preserve
    the individual-axis periods of the axis-only embedding.

    ``window_tokens`` gives real window extents in TOKEN units. Convert xyzt
    tile counts with window_tiles[i] * tile_dims[i]; fully mixed w uses the
    full canvas w extent. For an embedding injected at model input, supply
    the largest token-window extent per axis across the model. Input
    coordinates must use the same token units.

    ``axes`` explicitly selects participating dimensions in any order; the
    module stores them canonically. window_tokens may include unselected
    dimensions. A selected singleton axis stays enabled, using a one-step
    denominator. Multipliers default to 1; 2 means twice the angular frequency
    (half the wavelength). Exclude axes with ``axes``, not zero multipliers.
    Derived frequencies remain fixed after construction.
    """
    if (isinstance(phase_span, bool) or not isinstance(phase_span, Real)
            or not math.isfinite(phase_span) or phase_span <= 0):
        raise ValueError('phase_span must be positive and finite')
    if diagonals not in ('none', 'pairwise', 'full'):
        raise ValueError("diagonals must be 'none', 'pairwise', or 'full'")
    scales = _window_frequency_scales(window_tokens, axes, axis_frequency_multipliers)
    frequencies = [float(phase_span) * scale for scale in scales.values()]
    n_axes = len(frequencies)
    max_order = {'none': 1, 'pairwise': min(2, n_axes), 'full': n_axes}[diagonals]
    vectors = []
    # Axis directions first, followed by increasing subset size and
    # lexicographic axis subsets; positive signs precede negative signs.
    for order in range(1, max_order + 1):
        for subset in combinations(range(n_axes), order):
            for tail in product((1, -1), repeat=order - 1):
                vector = [0.0] * n_axes
                for index, sign in zip(subset, (1, *tail)):
                    vector[index] = sign * frequencies[index] / math.sqrt(order)
                vectors.append(vector)
    return CliffordEmbed(
        d_model, torch.tensor(vectors, dtype=torch.float64), axes=''.join(scales),
        init_variance=init_variance, device=device, dtype=dtype,
    )


def ggrope_for_window(
    n_sets: int,
    d_head: int,
    window_tokens: Mapping[Axis, int],
    *,
    canvas: Canvas | TensorLayout,
    axes: str,
    min_freq: float = 0.4,
    max_freq: float = 40.0,
    p_zero_freqs: float = 0.25,
    axis_frequency_multipliers: Mapping[Axis, float] | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> GGRoPE:
    """Construct Golden Gate GGRoPE with frequencies specified per reference window.

    Each of the ``n_sets`` frequency sets has d_head/2 directions, drawn
    consecutively from the generalized golden-ratio sequence in the selected
    axes' dimensionality, mapped through a Gaussian inverse CDF, and
    normalized; set boundaries do not restart the sequence. Omitted axes
    neither affect phase nor consume direction components. In every set, the
    first round(p_zero_freqs*d_head/2) channel pairs (a quarter by default)
    have zero frequency; remaining magnitudes are log-spaced from ``min_freq``
    to ``max_freq`` radians per reference window. With one nonzero pair, its
    magnitude is min_freq.

    A magnitude ``m`` along unit direction ``u`` advances
    ``m * u[i] * multiplier[i]`` radians from a window's first token to its
    last along axis i, so its module frequency component is::

        m * u[i] * multiplier[i] / max(window_tokens[i] - 1, 1)

    radians per token. The default 0.4--40 band equals 0.2--20 radians per
    unit over window coordinates normalized to [-1, 1], the lower end of
    Xiong's suggested ranges (see GGRoPE's citation). Each axis is normalized
    independently, introducing anisotropy for unequal extents; smaller windows
    therefore produce faster phase changes per token. Global token coordinates
    are retained: no per-window recentering or wrapping is needed. Frequencies
    stay fixed after construction, even if the runtime canvas changes. This is
    a scaling recipe, not an aliasing guarantee.

    ``window_tokens`` gives this layer's real window extents in TOKEN units.
    Convert xyzt tile counts with window_tiles[i] * tile_dims[i]; fully mixed
    w uses the full canvas w extent. ``axes`` explicitly selects positional
    dimensions in any order; the module stores them canonically.
    window_tokens may include unselected dimensions. A selected singleton axis
    stays enabled, using a one-step denominator. Multipliers default to 1; 2
    means twice the angular frequency (half the wavelength). Exclude axes with
    ``axes``, not zero multipliers. ``dtype`` defaults to PyTorch's default
    dtype. ``canvas`` fixes the runtime geometry and traversal independently of
    the reference window, exactly as in GGRoPE.
    """
    if type(n_sets) is not int or n_sets <= 0:
        raise ValueError('n_sets must be a positive integer')
    if type(d_head) is not int or d_head <= 0 or d_head % 2:
        raise ValueError('d_head must be a positive even integer')
    for name, value in (('min_freq', min_freq), ('max_freq', max_freq)):
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f'{name} must be positive and finite')
    if max_freq < min_freq:
        raise ValueError('max_freq must be at least min_freq')
    if (isinstance(p_zero_freqs, bool) or not isinstance(p_zero_freqs, Real)
            or not math.isfinite(p_zero_freqs) or not 0 <= p_zero_freqs <= 1):
        raise ValueError('p_zero_freqs must be finite and between 0 and 1')
    scales = _window_frequency_scales(window_tokens, axes, axis_frequency_multipliers)
    n_pairs = d_head // 2
    n_zero_freqs = round(p_zero_freqs * n_pairs)
    magnitudes = torch.cat((
        torch.zeros(n_zero_freqs, dtype=torch.float64, device='cpu'),
        torch.linspace(math.log(min_freq), math.log(max_freq),
                       n_pairs - n_zero_freqs, dtype=torch.float64, device='cpu').exp(),
    ))
    directions = _golden_directions(n_sets * n_pairs, len(scales))
    per_token = torch.tensor(list(scales.values()), dtype=torch.float64)
    vectors = directions.reshape(n_sets, n_pairs, len(scales)) * magnitudes[None, :, None] * per_token
    return GGRoPE(
        vectors, axes=''.join(scales), canvas=canvas, device=device,
        dtype=torch.get_default_dtype() if dtype is None else dtype,
    )
