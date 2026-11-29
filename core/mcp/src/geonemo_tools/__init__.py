# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The old import name of :mod:`geonemo.mcp`, kept for one release.

The GeoNeMo Toolkit restructure renamed this package (design decisions L15 and P3). Every
``geonemo_tools`` module is the same module object as its ``geonemo.mcp`` counterpart.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys

import geonemo.mcp as _new
from geonemo.mcp import *  # noqa: F403

__all__ = list(getattr(_new, "__all__", ()))


class _OldName(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve each old submodule name to the module object under the new name."""

    def __init__(self, old: str, new: str) -> None:
        self.old, self.new, self.specs = old, new, {}

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(f"{self.old}."):
            return None
        if importlib.util.find_spec(self.new + fullname[len(self.old) :]) is None:
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec):
        module = importlib.import_module(self.new + spec.name[len(self.old) :])
        self.specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module):
        # The import system replaced __spec__ with the old name's; put the real one back.
        original = self.specs.pop(module.__spec__.name, None)
        if original is not None:
            module.__spec__ = original


if not any(isinstance(f, _OldName) and f.old == __name__ for f in sys.meta_path):
    sys.meta_path.insert(0, _OldName(__name__, _new.__name__))


def __getattr__(name: str):
    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ModuleNotFoundError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
