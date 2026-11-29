# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aggregate entry point for the toolkit's API areas.

Optional parts ship their own area clients on the same transport. The compatibility
package (``geonemo_services_client``) rebuilds ``GeoNemoServicesClient`` with every area.
"""

from __future__ import annotations

from collections.abc import Mapping

import httpx

from .catalog import CatalogClient
from .discovery import ConsoleDiscoveryDocument, DiscoveryDocument
from .embedding import EmbeddingsClient
from .events import EventsClient
from .gkb import GkbClient
from .layers import LayersClient
from .media import MediaClient
from .retrieval import RetrievalClient
from .status import StatusClient
from .transport import HttpTransport


class GeoNeMoClient:
    """One transport and credential set shared across the toolkit's API area clients."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        transport: HttpTransport | None = None,
        project_id: str | None = None,
        token: str | None = None,
        timeout: float | httpx.Timeout = 10.0,
        client: httpx.Client | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        if transport is not None:
            if (
                base_url is not None
                or project_id is not None
                or token is not None
                or client is not None
                or headers
            ):
                raise ValueError(
                    "transport cannot be combined with base_url, project_id, "
                    "token, client, or headers"
                )
            self._transport = transport
            self._owns_transport = False
        else:
            if base_url is None:
                raise ValueError("base_url or transport is required")
            self._transport = HttpTransport(
                base_url,
                project_id=project_id or "default",
                token=token,
                timeout=timeout,
                client=client,
                headers=headers,
            )
            self._owns_transport = True
        self.gkb = GkbClient(transport=self._transport)
        self.embeddings = EmbeddingsClient(self.transport)
        self.retrieval = RetrievalClient(self.transport)
        self.layers = LayersClient(self.transport)
        self.catalog = CatalogClient(transport=self._transport)
        self.media = MediaClient(transport=self._transport)
        self.status = StatusClient(transport=self._transport)
        self.events = EventsClient(transport=self._transport)
        from .gpu import GpuClient

        self.gpus = GpuClient(transport=self._transport)

    @property
    def transport(self) -> HttpTransport:
        """The shared ``HttpTransport``."""
        return self._transport

    @property
    def base_url(self) -> str:
        """The normalized service base URL, without credentials."""
        return self._transport.base_url

    @property
    def project_id(self) -> str:
        """The project identifier sent with every request."""
        return self._transport.project_id

    def discover(self) -> DiscoveryDocument:
        """Fetch the service discovery document (``GET /v1/discovery``).

        Returns:
            The advertised service endpoints and capabilities.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        result = self._transport.request_json(
            "GET",
            "/v1/discovery",
            DiscoveryDocument,
            operation="service discovery",
        )
        assert isinstance(result, DiscoveryDocument)
        return result

    def discover_console(self) -> ConsoleDiscoveryDocument:
        """Fetch the console discovery document (``GET /v1/console/discovery``).

        Returns:
            The endpoints and capabilities advertised to the console.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        result = self._transport.request_json(
            "GET",
            "/v1/console/discovery",
            ConsoleDiscoveryDocument,
            operation="console discovery",
        )
        assert isinstance(result, ConsoleDiscoveryDocument)
        return result

    def close(self) -> None:
        """Close the transport if this client created it; a shared transport stays open."""
        if self._owns_transport:
            self._transport.close()

    def __enter__(self) -> GeoNeMoClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


ServicesClient = GeoNeMoClient
# The old class name, kept for one release (decision P3). Under the old module path,
# `geonemo_services_client.client`, the compatibility package gives the full class (P36).
GeoNemoServicesClient = GeoNeMoClient


__all__ = ["GeoNeMoClient", "ServicesClient"]
