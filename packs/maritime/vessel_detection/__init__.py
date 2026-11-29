# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Services-owned asynchronous vessel detection domain.

Keep these public exports lazy: the independently built inference workers import
runtime modules from this package without installing the server dependency set.
"""

from __future__ import annotations

from importlib import import_module

__all__ = [
    "DeterministicVesselWorker",
    "ManifestCollectionResolver",
    "MemoryVesselDetectionStore",
    "StaticCollectionResolver",
    "VesselDetectionController",
]

_EXPORTS = {
    "DeterministicVesselWorker": (".worker", "DeterministicVesselWorker"),
    "ManifestCollectionResolver": (".resolver", "ManifestCollectionResolver"),
    "MemoryVesselDetectionStore": (".memory", "MemoryVesselDetectionStore"),
    "StaticCollectionResolver": (".resolver", "StaticCollectionResolver"),
    "VesselDetectionController": (".controller", "VesselDetectionController"),
}


def __getattr__(name: str) -> object:
    """Load server-facing exports only when a caller requests one."""
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *__all__))
