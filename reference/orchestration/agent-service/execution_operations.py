# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed resource adapters; execution scheduling sees only terminal operation state.

The service knows the toolkit's operations: catalog pages and GKB publications. A pack
reports the state of the operations its APIs record (core's ``add_operation_states``),
such as the maritime pack's detection runs, so the service names none of them.
"""

from geonemo.core.parts import runtime_parts

from .store import AgentConflictError


class ExecutionOperations:
    def __init__(self, runtime):
        self.runtime = runtime

    def state(self, operation):
        instance = self.runtime.agent_store.get_instance(operation["instance_id"])
        kind = operation["kind"]
        if kind == "catalog-page":
            return "complete"
        if kind == "publication":
            receipt = operation.get("receipt")
            if not receipt:
                return "waiting"
            artifact = self.runtime.repository.get(receipt["artifact_id"])
            return "complete" if artifact is not None else "waiting"
        state = runtime_parts(self.runtime).operation_states.get(kind)
        if state is None:
            raise AgentConflictError("unsupported operation resource")
        try:
            return state(self.runtime, operation, instance.project_id, instance.collections)
        except PermissionError as exc:
            raise AgentConflictError(str(exc)) from exc
