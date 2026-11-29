# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Programmatic README illustrations of LittleEngine's building blocks.

Figures are self-contained SVG strings with CSS animation and light/dark
themes, generated from the library's own mask predicates where possible.
Regenerate the committed assets with::

    python -m little_engine_core.illustrations

SVG generation needs only Core's dependencies. PNG previews and frames need the
``illustrations`` extra (``pip install -e ".[illustrations]"``).
"""

from .backbones import hybrid_backbone, sta_backbone
from .figures import receptive_field_growth, window_sweep
from .multiscale import multiscale_sta
from .readout import cait_readout
from .vit import vit_cls


__all__ = ['FIGURES', 'cait_readout', 'hybrid_backbone', 'multiscale_sta', 'receptive_field_growth',
           'sta_backbone', 'vit_cls', 'window_sweep']

# Asset name -> figure function accepting ``dark`` (and ``t`` when animated).
FIGURES = {
    'window_sweep': window_sweep,
    'receptive_field_growth': receptive_field_growth,
    'vit_cls': vit_cls,
    'sta_backbone': sta_backbone,
    'hybrid_backbone': hybrid_backbone,
    'cait_readout': cait_readout,
    'multiscale_sta': multiscale_sta,
}
