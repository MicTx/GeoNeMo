# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Credential inheritance at the real stdio connection construction boundary."""

import sys
from types import ModuleType, SimpleNamespace

from geonemo_agents.mcp_credentials import install


def test_only_packaged_bridge_receives_injected_credentials_without_mutating_config(
    monkeypatch,
):
    adapter = SimpleNamespace(
        _mcp_connection=lambda name, spec: {
            "transport": spec.transport,
            "command": spec.url,
            "env": spec.env,
        }
    )
    package = ModuleType("nemo_fabric_adapters.deepagents")
    package.adapter = adapter
    monkeypatch.setitem(sys.modules, "nemo_fabric_adapters", ModuleType("nemo_fabric_adapters"))
    monkeypatch.setitem(sys.modules, "nemo_fabric_adapters.deepagents", package)
    monkeypatch.setenv("GEONEMO_SERVICES_TOKEN", "private-workload")
    monkeypatch.setenv("NVIDIA_API_KEY", "private-provider")
    monkeypatch.setenv("UNRELATED_SECRET", "must-not-inherit")
    spec = SimpleNamespace(transport="stdio", url="geonemo-tools", env={"SETTING": "120"})
    install()
    install()
    result = adapter._mcp_connection("geonemo", spec)
    assert result["env"] == {
        "SETTING": "120",
        "GEONEMO_SERVICES_TOKEN": "private-workload",
        "NVIDIA_API_KEY": "private-provider",
    }
    assert spec.env == {"SETTING": "120"}
    other = SimpleNamespace(transport="stdio", url="other-tools", env={})
    assert adapter._mcp_connection("other", other)["env"] == {}
    http = SimpleNamespace(transport="streamable_http", url="geonemo-tools", env={})
    assert adapter._mcp_connection("http", http)["env"] == {}
