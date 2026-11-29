# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent-controller's credential for the toolkit's event feeds (decisions P93, P94).

The controller shares the toolkit's access store, so it issues itself a short-lived,
read-only service credential instead of needing a secret the deployment distributes.
Each process uses its own name (its host name), so two generations' controllers never
replace each other's token. The credential is renewed at half its life, and once more
when the API refuses it, for example after an operator revoked it. Issuing deletes the
names of earlier containers once their credential has expired (decision P200).
"""

from __future__ import annotations

import re
import socket
import threading
import time
from collections.abc import Callable
from typing import Any

from geonemo.client.errors import ServicesClientError

LIFETIME_SECONDS = 86_400


def process_credential_name(hostname: str | None = None) -> str:
    """``wakes.<host>``, within the service-name rules (1 to 64 of ``[A-Za-z0-9._-]``)."""
    host = re.sub(r"[^A-Za-z0-9._-]", "-", hostname or socket.gethostname()) or "host"
    return ("wakes." + host)[:64]


def _events_client(endpoint: str, token: str) -> Any:
    from geonemo.client.events import EventsClient

    return EventsClient(endpoint, token=token)


class SelfIssuedFeed:
    """Reads the event feeds with a credential this process issues itself."""

    def __init__(
        self,
        access: Callable[[], Any],
        endpoint: str,
        *,
        name: str | None = None,
        clock: Callable[[], float] = time.time,
        client_factory: Callable[[str, str], Any] = _events_client,
    ) -> None:
        self._access = access
        self._endpoint = endpoint
        self.name = name or process_credential_name()
        self._clock = clock
        self._factory = client_factory
        self._client: Any = None
        self._retired: Any = None
        self._renew_at = 0.0
        # One issue at a time: a second would replace the first one's token.
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        """Whether this process shares the toolkit's access store."""
        return self._access() is not None

    def catalog(self, collection: str, **kwargs: Any) -> Any:
        return self._read("catalog", collection, **kwargs)

    def gkb(self, project_id: str, **kwargs: Any) -> Any:
        return self._read("gkb", project_id, **kwargs)

    def _read(self, method: str, key: str, **kwargs: Any) -> Any:
        client = self._current()
        try:
            return getattr(client, method)(key, **kwargs)
        except ServicesClientError as exc:
            if exc.status_code != 401:
                raise
            return getattr(self._current(refused=client), method)(key, **kwargs)

    def _current(self, refused: Any = None) -> Any:
        with self._lock:
            return self._renewed(refused)

    def _renewed(self, refused: Any) -> Any:
        now = self._clock()
        # A refused client is replaced unless another read already replaced it.
        if self._client is None or now >= self._renew_at or self._client is refused:
            access = self._access()
            if access is None:
                raise RuntimeError("the toolkit's access store is unavailable")
            issued = access.issue_service_token(self.name, lifetime=LIFETIME_SECONDS)
            # A read in progress may still use the replaced client, so it closes at the
            # next renewal, half a credential's life later.
            if self._retired is not None and hasattr(self._retired, "close"):
                self._retired.close()
            self._retired = self._client
            self._client = self._factory(self._endpoint, issued["token"])
            self._renew_at = now + LIFETIME_SECONDS / 2
        return self._client


__all__ = ["LIFETIME_SECONDS", "SelfIssuedFeed", "process_credential_name"]
