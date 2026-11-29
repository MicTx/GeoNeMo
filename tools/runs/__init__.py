# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The generic asynchronous tool-run engine (restructure module map, ``tools/runs/``).

A tool family supplies its run store, product resolver, GPU jobs client and result checks;
the engine leases runs and drives their GPU jobs to a terminal state.
"""
