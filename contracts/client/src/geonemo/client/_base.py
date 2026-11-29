# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Construction and ownership behavior shared by service-area clients."""

from __future__ import annotations

from collections.abc import Mapping

import httpx

from .transport import HttpTransport


class ServiceAreaClient:
    """Base class for the area clients: builds or borrows one shared HTTP transport.

    Args:
        base_url: Service origin, optionally with a deployment path, such as
            ``https://geonemo.example.com``. Required unless ``transport`` is given.
        transport: An existing transport to share. Cannot be combined with the
            connection arguments below, and is not closed by this client.
        project_id: Project identifier sent as ``X-GeoNemo-Project-ID``.
            Defaults to ``default``.
        token: Bearer token for the ``Authorization`` header.
        timeout: Request timeout in seconds, or an ``httpx.Timeout``.
        client: Optional ``httpx.Client`` to send requests with.
        headers: Extra single-line request headers.

    Raises:
        ValueError: If neither ``base_url`` nor ``transport`` is given, or both kinds
            of argument are mixed.
    """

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

    @property
    def base_url(self) -> str:
        """The normalized service base URL, without credentials."""
        return self._transport.base_url

    @property
    def project_id(self) -> str:
        """The project identifier sent with every request."""
        return self._transport.project_id

    def close(self) -> None:
        """Close the transport if this client created it; a shared transport stays open."""
        if self._owns_transport:
            self._transport.close()

    def __enter__(self):
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


__all__ = ["ServiceAreaClient"]
