# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The old import name of :mod:`geonemo.client`, kept for one release.

The GeoNeMo Toolkit restructure renamed this package (design decisions L9, L16 and P3).
Every ``geonemo_services_client`` module is the same module object as its
``geonemo.client`` counterpart, so classes and models are identical under both names.

The optional areas' names are resolved on first use, so importing this package, or one of
its submodules, imports no optional area that the caller does not use.
"""

from __future__ import annotations

import functools
import importlib
import importlib.abc
import importlib.util
import sys
import types

import geonemo.client as _new
from geonemo.client import *  # noqa: F403
from geonemo.client.client import GeoNeMoClient as _ToolkitClient
from geonemo.client.fakes import FakeGeoNeMoClient as _ToolkitFake
from geonemo.client.gkb import GkbClient as _GkbClient

# The optional areas' names that the old root exported, and the module of each. They are
# imported by name on first use, and a missing area is skipped, so this package keeps
# working when an optional part is removed (decision P36).
_OLD_ROOT_NAMES = {
    "AGENT_SCOPE_SCHEMA_VERSION": "agent_scope",
    "AgentScopeV1": "agent_scope",
    "AgentScopeV2": "agent_scope",
    "AgentScopeV3": "agent_scope",
    "AgentTrace": "agent_traces",
    "AgentTraceContext": "agent_traces",
    "AgentTracePage": "agent_traces",
    "AgentTraceRelation": "agent_traces",
    "AgentTraceRelations": "agent_traces",
    "AgentTracesClient": "agent_traces",
    "CollectionRecordRef": "vessel_detection",
    "ErrorBatch": "telemetry",
    "ErrorPage": "telemetry",
    "ErrorQuery": "telemetry",
    "ErrorRecord": "telemetry",
    "EventBatch": "telemetry",
    "EventPage": "telemetry",
    "EventQuery": "telemetry",
    "FakeTelemetryClient": "telemetry_fakes",
    "OperationalEvent": "telemetry",
    "PointGeometry": "vessel_detection",
    "TelemetryBatchReceipt": "telemetry",
    "TelemetryClient": "telemetry",
    "TelemetryItemReceipt": "telemetry",
    "TelemetryQuery": "telemetry",
    "VESSEL_DETECTION_CONTRACT_VERSION": "vessel_detection",
    "VesselCandidate": "vessel_detection",
    "VesselDetectionClient": "vessel_detection",
    "VesselDetectionResult": "vessel_detection",
    "VesselDetectionRun": "vessel_detection",
    "VesselDetectionStartRequest": "vessel_detection",
    "VesselDetectionVisualReport": "vessel_detection",
    "VesselRunError": "vessel_detection",
    "VesselRunPhase": "vessel_detection",
    "VesselRunStatus": "vessel_detection",
    "VesselRuntimeProvenance": "vessel_detection",
    "VesselSensor": "vessel_detection",
    "VesselSourceProvenance": "vessel_detection",
    "VesselVisualReportResource": "vessel_detection",
    "WakeDeliveryPage": "event_wakes",
    "WakeHistoryPage": "event_wakes",
    "WakePolicy": "event_wakes",
    "WakeRecord": "event_wakes",
    "parse_agent_scope": "agent_scope",
}
# Area clients that GeoNemoServicesClient attached before the toolkit split.
_AREAS = (
    ("inference", "inference", "InferenceClient"),
    ("agents", "inference", "AgentsClient"),
    ("agent_traces", "agent_traces", "AgentTracesClient"),
    ("telemetry", "telemetry", "TelemetryClient"),
    ("vessel_detection", "vessel_detection", "VesselDetectionClient"),
    ("execution", "agent_execution", "AgentExecutionClient"),
)


def _optional(module: str, name: str):
    """``geonemo.client.<module>.<name>``, or None when that optional area is absent."""
    try:
        return getattr(importlib.import_module(f"geonemo.client.{module}"), name)
    except ModuleNotFoundError as exc:
        if exc.name != f"geonemo.client.{module}":
            raise
        return None


# The toolkit's names; ``__all__`` adds the installed optional areas' names on first use.
_TOOLKIT_ALL = [*_new.__all__, "FakeGeoNemoServicesClient", "GeoNemoServicesClient"]


class GeoNemoServicesClient(_ToolkitClient):
    """The toolkit client plus every installed optional area, as before the split."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gkb = _compat_gkb_client()(transport=self.transport)
        for attribute, module, name in _AREAS:
            area = _optional(module, name)
            if area is not None:
                setattr(self, attribute, area(transport=self.transport))


class FakeGeoNemoServicesClient(_ToolkitFake):
    """The toolkit fake plus the monitoring telemetry fake, as before the split."""

    def __init__(self, *, telemetry=None, **kwargs) -> None:
        super().__init__(**kwargs)
        fake = _optional("telemetry_fakes", "FakeTelemetryClient")
        if telemetry is not None or fake is not None:
            self.telemetry = telemetry or fake(project_id=self.project_id)

    def close(self) -> None:
        super().close()
        telemetry = getattr(self, "telemetry", None)
        if telemetry is not None:
            telemetry.close()


ServicesClient = GeoNemoServicesClient
FakeServicesClient = FakeGeoNemoServicesClient

_TELEMETRY_MODELS = (
    "ErrorBatch",
    "ErrorPage",
    "ErrorQuery",
    "ErrorRecord",
    "EventBatch",
    "EventPage",
    "EventQuery",
    "OperationalEvent",
    "TelemetryBatchReceipt",
    "TelemetryItemReceipt",
    "TelemetryQuery",
)
# Names that old submodules exported before they moved to an optional area's module. The
# old submodule names of these modules get a module of their own that adds them back.
_MOVED = {
    "gkb": {
        "ShipVisualizationError": "ship",
        "GkbShipTileSource": "ship",
        "GkbShipVisualizationResource": "ship",
        "GkbShipVisualization": "ship",
        "VesselVisualReportResource": "vessel_detection",
    },
    "fakes": {"FakeTelemetryClient": "telemetry_fakes"}
    | {name: "telemetry" for name in _TELEMETRY_MODELS},
    "models": {name: "telemetry" for name in _TELEMETRY_MODELS},
    "client": {
        "AgentTracesClient": "agent_traces",
        "AgentsClient": "inference",
        "InferenceClient": "inference",
        "TelemetryClient": "telemetry",
        "VesselDetectionClient": "vessel_detection",
    },
}
# The old client module's aggregate client attached every area.
# The old submodules' aggregate classes, under every old name (P3, P36). The new modules
# keep these names only as toolkit-only aliases, so the copies must replace them.
_MOVED_HERE = {
    "client": {
        "ServicesClient": GeoNemoServicesClient,
        "GeoNemoServicesClient": GeoNemoServicesClient,
    },
    "fakes": {
        "FakeServicesClient": FakeGeoNemoServicesClient,
        "FakeGeoNemoServicesClient": FakeGeoNemoServicesClient,
    },
}


def _installed(module: str) -> bool:
    """Whether the optional area ``geonemo.client.<module>`` is installed (in its part)."""
    return importlib.util.find_spec(f"geonemo.client.{module}") is not None


def _with_moved_names(name: str, module: types.ModuleType) -> types.ModuleType:
    """A copy of ``module`` under its old name, plus the names that moved out of it.

    The names that moved to optional areas are resolved on first use, like the root's.
    """
    key = name.rpartition(".")[2]
    copy = types.ModuleType(name, module.__doc__)
    copy.__dict__.update(
        (attr, value)
        for attr, value in vars(module).items()
        if not attr.startswith("__") or attr == "__all__"
    )
    exported = list(getattr(module, "__all__", ()))
    for attr, value in _MOVED_HERE.get(key, {}).items():
        setattr(copy, attr, value)
        if attr not in exported:
            exported.append(attr)
    moved = _MOVED.get(key, {})
    exported += [attr for attr, area in moved.items() if attr not in exported and _installed(area)]
    copy.__all__ = exported
    copy.__getattr__ = functools.partial(_moved_name, copy, moved)
    return copy


def _moved_name(module: types.ModuleType, moved: dict[str, str], attr: str):
    """Resolve ``attr`` of an old submodule from the optional area it moved to."""
    value = _optional(moved[attr], attr) if attr in moved else None
    if value is None:
        raise AttributeError(f"module {module.__name__!r} has no attribute {attr!r}")
    setattr(module, attr, value)
    return value


class _OldName(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve each old submodule name to the module object under the new name.

    The submodules that lost names to optional areas (``_MOVED``) resolve to a copy with
    those names added back, so their classes are still the same objects.
    """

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
        if spec.name.rpartition(".")[2] in _MOVED and spec.name.count(".") == 1:
            # Some names moved to optional areas; keep them importable under the old name.
            return _with_moved_names(spec.name, module)
        self.specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module):
        # The import system replaced __spec__ with the old name's; put the real one back.
        original = self.specs.pop(module.__spec__.name, None)
        if original is not None:
            module.__spec__ = original


if not any(isinstance(f, _OldName) and f.old == __name__ for f in sys.meta_path):
    sys.meta_path.insert(0, _OldName(__name__, _new.__name__))


@functools.cache
def _compat_gkb_client() -> type:
    """The GKB area with the Ship visualization calls it kept before they moved (#99)."""
    ship_calls = _optional("ship", "ShipVisualizationCalls")
    return type("GkbClient", (ship_calls, _GkbClient), {}) if ship_calls else _GkbClient


def __getattr__(name: str):
    # The optional areas live in their parts (#99) and resolve on first use. Importing this
    # package therefore never imports a part's package: core imports this package while its
    # own modules are still loading, and a part's package may import those modules.
    if name == "__all__":
        exported = [*_TOOLKIT_ALL]
        for optional, area in _OLD_ROOT_NAMES.items():
            if optional not in exported and _optional(area, optional) is not None:
                exported.append(optional)
        globals()["__all__"] = exported
        return exported
    module = _OLD_ROOT_NAMES.get(name)
    if module is not None:
        value = _optional(module, name)
        if value is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        globals()[name] = value
        return value
    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ModuleNotFoundError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def __dir__() -> list[str]:
    return sorted({*globals(), *_OLD_ROOT_NAMES})
