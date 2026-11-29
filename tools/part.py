# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tools registers with core like a part (decision P131).

Core loads this module by name before the optional parts (``parts.TOOLKIT_PARTS``), so no
core module imports tools. It adds tools' settings, GPU control for embedding hosting,
the GPU status router and the tools database's backup.
"""

from __future__ import annotations


def _settings():
    from .settings import ToolsSettings

    return ToolsSettings


def attach_gpu_control(runtime) -> None:
    """GPU control for the server's own GPUs, which embedding hosting admits work through."""
    if runtime.settings.gpu_pool_uuids:
        from .gpu_control import GpuControlClient

        runtime.gpu_control = GpuControlClient(runtime.settings.agent_platform_endpoint)
        if runtime.embedding_service is not None:
            runtime.embedding_service.gpu_control = runtime.gpu_control


def _gpu_router():
    from .api.gpu import router

    return router


def _register_cli(cli) -> None:
    cli.add_recovery_target(
        50, "tools", lambda settings: settings.resolve_tools_migration_database_url()
    )


def register(registry) -> None:
    registry.add_settings(_settings)
    registry.on_runtime("embeddings", attach_gpu_control)
    # After core's health router (see core/api/app.py).
    registry.add_router(82, _gpu_router)
    registry.add_cli(_register_cli)
