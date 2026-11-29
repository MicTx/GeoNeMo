# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Descriptions for path parameters that a route leaves undescribed.

Many routes share a path parameter name, such as ``collection`` or ``run_id``. The OpenAPI
document takes the description from here when the route gives none; a route's own
description always wins. Only the document changes, never request handling.
"""

from __future__ import annotations

from typing import Any

PATH_PARAMETERS = {
    "action": "The action to take: `pause`, `resume` or `retry`.",
    "agent_id": "The agent ID.",
    "artifact": "The report file name.",
    "artifact_id": "The artifact ID.",
    "asset_id": "The asset ID within the record.",
    "collection": "The catalog collection name.",
    "collection_id": "The catalog collection name.",
    "connection_id": "The inference connection ID.",
    "conversation_id": "The conversation ID.",
    "corpus_id": "The retrieval corpus ID.",
    "deployment_id": "The deployment ID.",
    "error_id": "The error ID.",
    "event_id": "The event ID.",
    "import_id": "The agent import ID.",
    "instance_id": "The agent instance ID.",
    "job_id": "The retrieval job ID.",
    "layer_id": "The collection layer ID.",
    "name": "The visualization resource name.",
    "output_id": "The derived output ID.",
    "project": "The GKB project ID.",
    "project_id": "The GKB project ID.",
    "record_id": "The catalog record ID within the collection.",
    "release_id": "The agent release ID.",
    "revision": "The visualization revision.",
    "run_id": "The run ID.",
    "service_id": "The monitored service ID.",
    "setup_id": "The embedding setup ID.",
    "snapshot_id": "The layer snapshot ID.",
    "task_id": "The execution task ID.",
    "token_id": "The personal token ID.",
    "uuid": "The GPU UUID.",
    "version_id": "The ontology version ID.",
    "x": "The tile column.",
    "y": "The tile row.",
    "z": "The tile zoom level.",
}


def describe_path_parameters(document: dict[str, Any]) -> dict[str, Any]:
    """Fill each undescribed path parameter's description from ``PATH_PARAMETERS``."""
    for operations in document.get("paths", {}).values():
        for operation in operations.values():
            if not isinstance(operation, dict):
                continue
            for parameter in operation.get("parameters", []):
                if parameter.get("in") != "path" or parameter.get("description"):
                    continue
                description = PATH_PARAMETERS.get(parameter.get("name"))
                if description:
                    parameter["description"] = description
    return document
