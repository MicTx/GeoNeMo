# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed private embedding selection and bounded imagery indexing contracts."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from ._models import WireModel

EmbeddingSetupId = Annotated[
    str, Field(pattern=r"^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$")
]


class EmbeddingSelection(WireModel):
    """An embedding profile, optionally with the connection that serves it."""

    profile_id: str = Field(min_length=1, max_length=128)
    connection_id: str | None = Field(default=None, min_length=1, max_length=128)


class EmbeddingDefault(WireModel):
    """The deployment's default embedding selection, or ``None`` when unset."""

    embedding: EmbeddingSelection | None = None


class EmbeddingModel(WireModel):
    """An embedding model the service offers, with its dimension, input types and availability."""

    id: str
    name: str
    model_id: str
    model_revision: str
    preprocessing_revision: str
    dimension: int
    input_types: list[str]
    adapter: str
    embedding_space_id: str
    gateway_id: str | None = None
    requires_connection: bool = True
    available: bool = True
    unavailable_reason: str | None = None


class EmbeddingModelList(WireModel):
    """Embedding models returned by ``GET /v1/embedding-models``."""

    items: list[EmbeddingModel]


class EmbeddingSource(WireModel):
    """What to embed: a record's text, or the preview of one of its assets.

    Raises:
        ValueError: If ``kind`` is ``record_text`` and ``asset_id`` is set.
    """

    record_id: str = Field(min_length=1, max_length=4096)
    asset_id: str | None = Field(default=None, min_length=1, max_length=256)
    kind: Literal["record_text", "asset_preview"] = "record_text"

    @model_validator(mode="after")
    def asset_contract(self):
        """Reject an asset ID on a ``record_text`` source."""
        if self.kind == "record_text" and self.asset_id is not None:
            raise ValueError("record text does not accept an asset ID")
        return self


class CatalogEmbeddingItem(WireModel):
    """Embedding of one catalog record or asset, with its source hash and whether it was indexed or
    reused.
    """

    embedding_id: str
    record_id: str
    asset_id: str | None = None
    source_sha256: str
    indexed: bool
    reused: bool
    vector: list[float] | None = None


class EmbeddingsClient:
    """Embedding models, the default embedding, and saved embedding setups.

    Args:
        transport: Shared ``HttpTransport``.
    """

    def __init__(self, transport):
        self.transport = transport

    def models(self):
        """List available embedding models (``GET /v1/embedding-models``).

        Returns:
            The ``EmbeddingModel`` items.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self.transport.request_json(
            "GET", "/v1/embedding-models", EmbeddingModelList, operation="embedding models"
        ).items

    def default(self):
        """Get the default embedding selection (``GET /v1/embedding-default``).

        Returns:
            The ``EmbeddingSelection``, or ``None`` if no default is set.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self.transport.request_json(
            "GET", "/v1/embedding-default", EmbeddingDefault, operation="embedding default"
        ).embedding

    def set_default(self, embedding):
        """Set or clear the default embedding (``PUT /v1/embedding-default``).

        Args:
            embedding: The ``EmbeddingSelection`` (or equivalent mapping) to use, or ``None`` to
                clear it.

        Returns:
            The stored default selection.

        Raises:
            ServicesValidationError: If the service rejects the selection.
            ServicesClientError: On other transport or HTTP failures.
        """
        body = EmbeddingDefault(embedding=embedding)
        return self.transport.request_json(
            "PUT",
            "/v1/embedding-default",
            EmbeddingDefault,
            operation="embedding default",
            json=body.model_dump(mode="json"),
        ).embedding

    def setups(self):
        """List saved embedding setups (``GET /v1/embedding-setups``).

        Returns:
            An ``EmbeddingSetupList`` including the default setup ID.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self.transport.request_json(
            "GET", "/v1/embedding-setups", EmbeddingSetupList, operation="embedding setups"
        )

    def save_setup(self, request, *, setup_id=None):
        """Create or replace an embedding setup.

        Sends ``POST /v1/embedding-setups``, or ``PUT /v1/embedding-setups/{setup_id}`` when
        ``setup_id`` is given.

        Args:
            request: An ``EmbeddingSetupWrite`` or equivalent mapping.
            setup_id: ID of an existing setup to replace; omit to create one.

        Returns:
            The saved ``EmbeddingSetup``.

        Raises:
            ValueError: If ``request`` or ``setup_id`` is invalid.
            ServicesNotFoundError: If ``setup_id`` does not exist.
            ServicesClientError: On other transport or HTTP failures.
        """
        from ._models import path_identifier

        body = EmbeddingSetupWrite.model_validate(request)
        path = "/v1/embedding-setups"
        if setup_id is not None:
            path += "/" + path_identifier(setup_id, field_name="setup_id")
        return self.transport.request_json(
            "PUT" if setup_id else "POST",
            path,
            EmbeddingSetup,
            operation="save embedding setup",
            json=body.model_dump(mode="json"),
        )

    def delete_setup(self, setup_id):
        """Delete an embedding setup (``DELETE /v1/embedding-setups/{setup_id}``).

        Args:
            setup_id: ID of the setup.

        Returns:
            The remaining setups.

        Raises:
            ServicesNotFoundError: If the setup does not exist.
            ServicesClientError: On other transport or HTTP failures.
        """
        from ._models import path_identifier

        return self.transport.request_json(
            "DELETE",
            "/v1/embedding-setups/" + path_identifier(setup_id, field_name="setup_id"),
            EmbeddingSetupList,
            operation="delete embedding setup",
        )

    def use_setup_as_default(self, setup_id):
        """Make a setup the default (``POST /v1/embedding-setups/{setup_id}/default``).

        Args:
            setup_id: ID of the setup.

        Returns:
            All setups, with the new ``default_setup_id``.

        Raises:
            ServicesNotFoundError: If the setup does not exist.
            ServicesClientError: On other transport or HTTP failures.
        """
        from ._models import path_identifier

        return self.transport.request_json(
            "POST",
            "/v1/embedding-setups/" + path_identifier(setup_id, field_name="setup_id") + "/default",
            EmbeddingSetupList,
            operation="embedding setup default",
            json={},
        )


class EmbeddingSetupWrite(WireModel):
    """Request body to create or replace an embedding setup: a non-blank name and a selection."""

    name: str = Field(min_length=1, max_length=128)
    embedding: EmbeddingSelection

    @model_validator(mode="after")
    def named(self):
        """Reject a blank setup name."""
        if not self.name.strip():
            raise ValueError("embedding setup name is required")
        return self


class EmbeddingSetup(WireModel):
    """A saved embedding setup with its profile, dimension, input types and availability."""

    id: str
    name: str
    embedding: EmbeddingSelection
    embedding_space_id: str | None = None
    profile_name: str
    dimension: int | None = None
    input_types: list[str]
    connection_name: str | None = None
    gateway_name: str | None = None
    available: bool
    unavailable_reason: str | None = None
    editable: bool = True


class EmbeddingSetupList(WireModel):
    """Saved embedding setups and the ID of the default one."""

    items: list[EmbeddingSetup]
    default_setup_id: str | None = None
