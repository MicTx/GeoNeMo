# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The optional parts' area clients under their old names, for one release (#99).

The optional areas moved from this package to the parts that own them, such as
``geonemo.client.vessel_detection`` to ``geonemo.packs.maritime.client.vessel_detection``.
Each old name resolves to the same module object under its new name when that part's
client is installed, and is missing when it is not, as the part itself is (decision P63).
The compatibility package ``geonemo_services_client`` reaches the areas through these
names too. The toolkit client names the parts' modules only here, as data.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys

MOVED = {
    "ship": "geonemo.packs.maritime.client.ship",
    "vessel_detection": "geonemo.packs.maritime.client.vessel_detection",
    "sentinel": "geonemo.packs.sentinel.client.sentinel",
    "telemetry": "geonemo.reference.application.monitoring.client.telemetry",
    "telemetry_fakes": "geonemo.reference.application.monitoring.client.telemetry_fakes",
    "agent_traces": "geonemo.reference.application.monitoring.client.agent_traces",
    "agent_execution": "geonemo.reference.orchestration.agent_service.client.agent_execution",
    "agent_scope": "geonemo.reference.orchestration.agent_service.client.agent_scope",
    "inference": "geonemo.reference.orchestration.agent_service.client.inference",
    "event_wakes": "geonemo.reference.orchestration.agent_service.client.event_wakes",
}
_PACKAGE = __name__.rpartition(".")[0]


def _installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError as exc:
        # A package above the new name is missing: the part is not installed. Any other
        # missing module is a real failure of the part's import.
        if exc.name is not None and name.startswith(exc.name + "."):
            return False
        raise


class MovedAreas(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve ``geonemo.client.<area>`` to the moved module object."""

    def __init__(self) -> None:
        self.specs: dict = {}

    def find_spec(self, fullname, path=None, target=None):
        package, _, area = fullname.rpartition(".")
        new = MOVED.get(area) if package == _PACKAGE else None
        if new is None or not _installed(new):
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec):
        module = importlib.import_module(MOVED[spec.name.rpartition(".")[2]])
        self.specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module):
        # The import system replaced __spec__ with the old name's; put the real one back.
        original = self.specs.pop(module.__spec__.name, None)
        if original is not None:
            module.__spec__ = original


def install() -> None:
    if not any(isinstance(finder, MovedAreas) for finder in sys.meta_path):
        sys.meta_path.insert(0, MovedAreas())


__all__ = ["MOVED", "MovedAreas", "install"]
