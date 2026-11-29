# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Process heartbeats as operational events, beside core's status store (decision P226).

Core records each heartbeat in its status store. This part also records it as an
operational event, as before #92: the deployment tooling reads these events through the
telemetry API (``/v1/telemetry/events``) to see that a named process instance is running,
and a process from a release before #92 writes nothing else, so core's heartbeat probe
also reads the newest one.
"""

from __future__ import annotations

import socket
from datetime import datetime
from typing import Any

HEARTBEAT_EVENT_TYPE = "service-heartbeat"


def record_heartbeat_event(runtime: Any, service_id: str, observed_at: datetime) -> bool:
    """Append the heartbeat event; False without a telemetry store."""
    store = getattr(runtime, "telemetry_store", None)
    if store is None:
        return False
    from geonemo.client.operational_records import OperationalEvent

    store.append_event(
        OperationalEvent.create(
            event_type=HEARTBEAT_EVENT_TYPE,
            severity="info",
            service_id=service_id,
            component=service_id,
            operation="heartbeat",
            outcome="ready",
            message="process heartbeat",
            timestamp=observed_at,
            attributes={"process_instance": socket.gethostname()},
        )
    )
    return True


def latest_heartbeat_event(runtime: Any, service_id: str) -> datetime | None:
    """The time of the newest heartbeat event of ``service_id``, or None."""
    store = getattr(runtime, "telemetry_store", None)
    if store is None:
        return None
    from geonemo.client.operational_records import parse_utc

    page = store.list_events(
        service_id=service_id,
        event_type=HEARTBEAT_EVENT_TYPE,
        limit=1,
        offset=0,
    )
    return parse_utc(page.items[0].timestamp) if page.items else None
