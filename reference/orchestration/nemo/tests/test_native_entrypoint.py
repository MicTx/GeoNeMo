# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The native python -m boundary retains hooks and preserves other entrypoints."""

import runpy
import sys
from types import ModuleType

from geonemo_agents.native_entrypoint import MODULE, install


def test_native_entrypoint_calls_the_hooked_module_and_preserves_other_launches(monkeypatch):
    calls = []
    adapter = ModuleType(MODULE)
    adapter.__file__ = "/pinned/adapter.py"
    adapter.main = lambda: calls.append("native-main")
    package = ModuleType("nemo_fabric_adapters.deepagents")
    package.adapter = adapter
    monkeypatch.setitem(sys.modules, "nemo_fabric_adapters", ModuleType("nemo_fabric_adapters"))
    monkeypatch.setitem(sys.modules, "nemo_fabric_adapters.deepagents", package)
    monkeypatch.setattr(runpy, "_geonemo_native_entrypoint", False, raising=False)
    monkeypatch.setattr(runpy, "_run_module_as_main", lambda *args: calls.append(args) or {})
    monkeypatch.setattr(sys, "argv", ["-m", "--lifecycle"])
    install()
    install()
    assert runpy._run_module_as_main(MODULE)["main"] is adapter.main
    assert calls == ["native-main"]
    assert sys.argv == ["/pinned/adapter.py", "--lifecycle"]
    runpy._run_module_as_main("other.module", False)
    assert calls[-1] == ("other.module", False)


def test_serving_entrypoint_retains_uuid_hook_and_unmodified_native_lifecycle(monkeypatch):
    from geonemo_agents.native_entrypoint import SERVING_MODULE

    calls = []
    server = ModuleType(SERVING_MODULE)
    server.__file__ = "/pinned/server.py"
    server.main = lambda: calls.append("serving-main")
    server._geonemo_invocation_uuid = True
    package = ModuleType("nemo_agents_plugin.fabric")
    package.server = server
    monkeypatch.setitem(sys.modules, "nemo_agents_plugin", ModuleType("nemo_agents_plugin"))
    monkeypatch.setitem(sys.modules, "nemo_agents_plugin.fabric", package)
    monkeypatch.setattr(runpy, "_geonemo_native_entrypoint", False, raising=False)
    monkeypatch.setattr(runpy, "_run_module_as_main", lambda *args: calls.append(args) or {})
    monkeypatch.setattr(sys, "argv", ["-m", "--port", "8765"])
    install()
    install()
    assert runpy._run_module_as_main(SERVING_MODULE)["main"] is server.main
    assert calls == ["serving-main"]
    assert sys.argv == ["/pinned/server.py", "--port", "8765"]
    server._geonemo_invocation_uuid = False
    runpy._run_module_as_main(SERVING_MODULE, False)
    assert calls[-1] == (SERVING_MODULE, False)
