# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The old import name of the GeoNeMo server, kept for one release (phase 5, #88).

The server's modules moved from ``geonemo_services`` into ``geonemo.core``,
``geonemo.knowledge``, ``geonemo.tools``, the packs (``geonemo.packs.*``) and the reference
parts (``geonemo.reference.*``), as listed in ``_names.py``. Every old module name resolves
to the same module object under its new name, so old imports, string patch targets and
``python -m geonemo_services...`` commands keep working. A module whose part is not
installed is missing under both names.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys

from geonemo.core.version import __version__

from ._names import NAMES

__all__ = ["__version__"]


class _OldNames(importlib.abc.MetaPathFinder, importlib.abc.InspectLoader):
    """Resolve each old module name to the module object under its new name."""

    def __init__(self) -> None:
        self.specs: dict[str, importlib.machinery.ModuleSpec] = {}

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in NAMES:
            return None
        new = NAMES[fullname]
        if new is None:
            # An old package whose modules all moved: an empty package to hold them.
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        real = importlib.util.find_spec(new)
        if real is None:
            return None
        return importlib.util.spec_from_loader(
            fullname, self, is_package=real.submodule_search_locations is not None
        )

    def create_module(self, spec):
        new = NAMES[spec.name]
        if new is None:
            return None
        module = importlib.import_module(new)
        self.specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module):
        # The import system replaced __spec__ with the old name's; put the real one back.
        original = self.specs.pop(module.__spec__.name, None)
        if original is not None:
            module.__spec__ = original

    def get_code(self, fullname):
        # For `python -m geonemo_services...`: run the moved module's code.
        new = NAMES.get(fullname)
        real = importlib.util.find_spec(new) if new else None
        if real is None or real.loader is None:
            raise ImportError(f"no code for {fullname}", name=fullname)
        return real.loader.get_code(new)

    def get_source(self, fullname):
        new = NAMES.get(fullname)
        real = importlib.util.find_spec(new) if new else None
        return real.loader.get_source(new) if real and real.loader else None

    def is_package(self, fullname):
        new = NAMES.get(fullname)
        if new is None:
            return fullname in NAMES
        real = importlib.util.find_spec(new)
        return real is not None and real.submodule_search_locations is not None


if not any(isinstance(finder, _OldNames) for finder in sys.meta_path):
    sys.meta_path.insert(0, _OldNames())


def __getattr__(name: str):
    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ModuleNotFoundError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
