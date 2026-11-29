# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The old geonemo_services names resolve to the moved modules (phase 5, #88)."""

from __future__ import annotations

import importlib
import importlib.util
import sys

import pytest

import geonemo_services
from geonemo_services._names import NAMES

# Worker-only modules that need torch or rslearn, which the server environment lacks.
WORKER_ONLY = ("runtime_s2_data", "runtime_s2_seam", "predict_pipeline")


def _part_missing(new):
    """Whether a package that holds ``new`` is not installed, as when its part is deleted.

    A part's own package in a namespace that other parts still provide (``geonemo.packs``)
    has no spec; a deeper module raises. A stale row is ci/compat_names.py's to catch.
    """
    try:
        return importlib.util.find_spec(new) is None
    except ModuleNotFoundError:
        return True


@pytest.mark.parametrize("old", sorted(NAMES))
def test_each_old_name_is_the_moved_module(old):
    new = NAMES[old]
    if any(part in old for part in WORKER_ONLY):
        pytest.skip("worker image module")
    if new is not None and _part_missing(new):
        pytest.skip("the optional part that holds the moved module is not installed")
    module = importlib.import_module(old)
    if new is None:
        assert module.__path__ is not None  # an old package whose modules all moved
    else:
        assert module is importlib.import_module(new)
        # The real spec, not the old name's (mcp_server shims stand for geonemo.mcp modules).
        assert module.__spec__.name == module.__name__


def test_a_module_that_moved_to_the_client_keeps_its_old_name():
    """The agent records moved from core to the client (P103); their old name follows."""
    from geonemo.client import agent_records
    from geonemo_services.agent_records import RunStatus

    assert NAMES["geonemo_services.agent_records"] == "geonemo.client.agent_records"
    assert RunStatus is agent_records.RunStatus


def test_the_old_package_keeps_its_version():
    from geonemo.core.version import __version__

    assert geonemo_services.__version__ == __version__
    assert geonemo_services.config is importlib.import_module("geonemo.core.config")


def test_a_missing_part_is_missing_under_both_names(monkeypatch):
    real = importlib.util.find_spec

    def without_clay(name, *args):
        return None if name.startswith("geonemo.packs.clay") else real(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", without_clay)
    for name in [n for n in sys.modules if n.startswith("geonemo_services.models.clay")]:
        monkeypatch.delitem(sys.modules, name)
    assert importlib.util.find_spec.__name__ == "without_clay"
    finder = next(f for f in sys.meta_path if type(f).__name__ == "_OldNames")
    assert finder.find_spec("geonemo_services.models.clay.encoder") is None
