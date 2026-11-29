# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep compatibility hooks when Fabric launches the pinned adapter with python -m."""

from __future__ import annotations

import runpy
import sys
from typing import Any

MODULE = "nemo_fabric_adapters.deepagents.adapter"
SERVING_MODULE = "nemo_agents_plugin.fabric.server"


def install() -> None:
    if getattr(runpy, "_geonemo_native_entrypoint", False):
        return
    original = runpy._run_module_as_main

    def run_module(name: str, alter_argv: bool = True) -> dict[str, Any]:
        if name not in {MODULE, SERVING_MODULE}:
            return original(name, alter_argv)
        if name == SERVING_MODULE:
            from nemo_agents_plugin.fabric import server as target

            if not getattr(target, "_geonemo_invocation_uuid", False):
                return original(name, alter_argv)
        else:
            from nemo_fabric_adapters.deepagents import adapter as target

        # Python -m normally executes this module again as __main__, discarding
        # the reviewed serving/chat/MCP hooks installed on the imported module. Call its
        # unchanged lifecycle entrypoint on that same module instead.
        if alter_argv:
            sys.argv[0] = target.__file__
        target.main()
        return vars(target)

    runpy._run_module_as_main = run_module
    runpy._geonemo_native_entrypoint = True
