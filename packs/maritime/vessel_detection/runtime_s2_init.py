# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed, process-local initialization for the reviewed S2 worker."""

from __future__ import annotations

import importlib
import os
from functools import lru_cache

# The worker has an eight-CPU limit. Host-wide defaults otherwise create 128
# PyTorch threads inside that quota, especially during checkpoint restoration.
S2_CPU_THREADS = 4


@lru_cache(maxsize=1)
def configured_torch():
    # Lightning otherwise resets the intra-op budget to the host CPU count.
    os.environ["OMP_NUM_THREADS"] = str(S2_CPU_THREADS)
    torch = importlib.import_module("torch")
    torch.set_num_threads(S2_CPU_THREADS)
    torch.set_num_interop_threads(1)
    return torch
