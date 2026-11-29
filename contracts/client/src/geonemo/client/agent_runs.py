# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run identities shared by the agent service and its observers.

These are part of the agent service API contract (restructure design section 6.2): the
reference orchestration writes them and the reference application reads them, so both
import them from here rather than from each other.
"""

import uuid
from typing import Annotated, Literal
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field, model_validator


def request_uuid(run_id: str) -> uuid.UUID:
    """The trace identity of a run: its root request ID, derived from the run ID."""
    try:
        value = uuid.UUID(run_id)
    except ValueError:
        value = uuid.uuid5(uuid.NAMESPACE_URL, f"geonemo:run:{run_id}")
    # Relay uses the low 64 bits as its virtual parent, which must also be nonzero.
    if value.int == 0 or value.int & ((1 << 64) - 1) == 0:
        value = uuid.uuid5(uuid.NAMESPACE_URL, f"geonemo:run:{run_id}")
    return value


class AgentTraceContext(BaseModel):
    """Identity of one agent run for tracing: environment, project, agent, release, deployment,
    conversation and run IDs, plus the workflow executions the run serves.

    When ``workflow_execution_ids`` is given without a count, the count is set to their number.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    environment: str = Field(min_length=1, max_length=128)
    phoenix_project: str = Field(min_length=1, max_length=256)
    project_id: str = Field(min_length=1, max_length=128)
    agent_id: str = Field(min_length=1, max_length=128)
    agent_instance_id: str | None = Field(default=None, min_length=1, max_length=128)
    release_id: str = Field(min_length=1, max_length=128)
    deployment_id: str = Field(min_length=1, max_length=128)
    conversation_id: str = Field(min_length=1, max_length=128)
    run_id: str = Field(min_length=1, max_length=128)
    workflow_execution_ids: (
        tuple[Annotated[str, Field(min_length=1, max_length=128)], ...] | None
    ) = Field(default=None, min_length=1, max_length=128)
    workflow_execution_count: int | None = Field(default=None, ge=1, le=2**31 - 1)

    @model_validator(mode="after")
    def membership_summary(self):
        """Reject duplicate workflow execution IDs and a count that is smaller than the ID list or
        given without IDs.
        """
        if self.workflow_execution_ids is None:
            if self.workflow_execution_count is not None:
                raise ValueError("membership count requires identities")
        else:
            if len(set(self.workflow_execution_ids)) != len(self.workflow_execution_ids):
                raise ValueError("duplicate membership identities")
            if self.workflow_execution_count is None:
                object.__setattr__(
                    self, "workflow_execution_count", len(self.workflow_execution_ids)
                )
            elif self.workflow_execution_count < len(self.workflow_execution_ids):
                raise ValueError("membership count is smaller than the identity summary")
        return self

    @property
    def session_id(self) -> str:
        """Return the trace session ID, ``geonemo:{environment}:{project_id}:{conversation_id}``,
        with
        each part URL-quoted.
        """
        return "geonemo:" + ":".join(
            quote(value, safe="")
            for value in (self.environment, self.project_id, self.conversation_id)
        )

    def invocation_context(self) -> dict:
        """Per-turn identity; deployment configuration supplies immutable scope."""
        return {
            **(
                {
                    "workflow_execution_ids": list(self.workflow_execution_ids),
                    "workflow_execution_count": self.workflow_execution_count,
                }
                if self.workflow_execution_ids
                else {}
            ),
            "schema_version": self.schema_version,
            "conversation_id": self.conversation_id,
            "run_id": self.run_id,
        }


class AgentTraceRelation(BaseModel):
    """Link from a run to the workflow execution, work item, wake or run that caused it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    workflow_execution_id: str | None = Field(default=None, min_length=1, max_length=128)
    workflow_id: str | None = Field(default=None, min_length=1, max_length=128)
    work_item_id: str | None = Field(default=None, min_length=1, max_length=128)
    wake_id: str | None = Field(default=None, min_length=1, max_length=128)
    source_event_id: str | None = Field(default=None, min_length=1, max_length=128)
    predecessor_run_id: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def association_identity(self):
        """Require a workflow execution ID or a predecessor run ID."""
        if not self.workflow_execution_id and not self.predecessor_run_id:
            raise ValueError("association requires an execution or predecessor identity")
        return self
