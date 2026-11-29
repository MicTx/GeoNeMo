# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Knowledge registers with core like a part (decision P131).

Core loads this module by name before the optional parts (``parts.TOOLKIT_PARTS``), so no
core module imports knowledge. It adds knowledge's settings, its runtime services at
core's stages, its API routers at their fixed positions, the retrieval timing middleware
and its admin commands. Like a part module, it imports nothing else while it registers.
"""

from __future__ import annotations

import importlib


def _settings():
    from .settings import KnowledgeSettings

    return KnowledgeSettings


def _hook(name):
    def run(runtime) -> None:
        getattr(importlib.import_module(".runtime", __package__), name)(runtime)

    run.__name__ = name
    return run


def _router(module, name="router"):
    def factory():
        return getattr(importlib.import_module(module, __package__), name)

    return factory


def _retrieval_timing():
    from .embedding_retrieval.timing import RetrievalTimingMiddleware

    return RetrievalTimingMiddleware


def _cli(name):
    def register_cli(cli) -> None:
        getattr(importlib.import_module(".commands", __package__), name)(cli)

    return register_cli


def _workload_tools(request, runtime, principal, body):
    from .workload_routes import workload_tools

    return workload_tools(request, runtime, principal, body)


def register(registry) -> None:
    registry.add_settings(_settings)
    # The tools that let an agent workload call knowledge's routes (decision P212).
    registry.add_workload_routes(_workload_tools)
    registry.on_runtime("gkb", _hook("attach_gkb"))
    registry.on_runtime("access", _hook("attach_inference_gateways"))
    registry.on_runtime("embeddings", _hook("attach_embeddings"))
    registry.on_runtime("retrieval", _hook("attach_retrieval"))
    registry.on_runtime("layers", _hook("attach_collection_layers"))
    registry.on_runtime("layers", _hook("attach_orchestration_connections"))
    registry.on_runtime("layers", _hook("attach_inventory"))
    # Positions among core's routers and the parts' (see core/api/app.py).
    registry.add_router(41, _router(".api.gkb"))
    registry.add_router(42, _router(".api.embeddings"))
    registry.add_router(43, _router(".api.retrieval"))
    registry.add_router(44, _router(".api.layers"))
    registry.add_router(45, _router(".api.catalog", "catalog_router"))
    registry.add_router(60, _router(".api.media"))
    registry.add_middleware(_retrieval_timing)
    registry.add_cli(_cli("register_gkb_cli"))
    registry.add_cli(_cli("register_database_cli"))
    registry.add_cli(_cli("register_retrieval_cli"))
    registry.add_runtime_slots("toolkit_inventory", close=("artifact_catalog", "embedding_service"))
