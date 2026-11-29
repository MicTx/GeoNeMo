# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convolution layers on caller-prepared grids; see README.md for contracts."""

from .gcu import GatedConvUnit

__all__ = ['GatedConvUnit']
