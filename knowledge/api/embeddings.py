# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private embedding defaults and bounded catalog-source indexing."""

from uuid import UUID

from fastapi import APIRouter, HTTPException, Request

from geonemo.client.embedding import (
    EmbeddingDefault,
    EmbeddingModelList,
    EmbeddingSetup,
    EmbeddingSetupList,
    EmbeddingSetupWrite,
)

from ..embedding_setups import EmbeddingSetups

router = APIRouter(tags=["embeddings"])


def service(request):
    value = getattr(request.app.state.runtime, "embedding_service", None)
    if value is None:
        raise HTTPException(503, "embedding configuration unavailable")
    return value


@router.get(
    "/v1/embedding-models",
    response_model=EmbeddingModelList,
    response_model_exclude_unset=True,
    summary="List embedding models",
)
def models(request: Request, include_availability: bool = False):
    """Lists the embedding models this deployment offers. With `include_availability=true` each
    model also reports whether it can be used now and, if not, why.
    """
    s = service(request)
    result = []
    for profile in s.profiles.values():
        local = profile.service_credential_env or (
            profile.gateway_id
            and profile.gateway_id in s.inference.gateways
            and s.inference.gateways[profile.gateway_id].authentication == "none"
        )
        available, reason = True, None
        unavailable = s.unavailable_reason(profile)
        if unavailable is not None:
            available, reason = False, unavailable + "."
        elif profile.service_credential_env:
            try:
                s.snapshot(request.state.principal, {"profile_id": profile.id})
            except HTTPException as exc:
                available, reason = False, str(exc.detail)
        row = profile.public() | {"requires_connection": not bool(local)}
        if include_availability:
            row |= {"available": available, "unavailable_reason": reason}
        result.append(row)
    return {"items": result}


@router.get(
    "/v1/embedding-default", response_model=EmbeddingDefault, summary="Get default embedding"
)
def default(request: Request):
    """Returns the caller's default embedding selection, or null when none is set."""
    return {"embedding": service(request).default(request.state.principal)}


@router.put(
    "/v1/embedding-default", response_model=EmbeddingDefault, summary="Set default embedding"
)
def set_default(body: EmbeddingDefault, request: Request):
    """Sets the caller's default embedding selection, or clears it when `embedding` is null. The
    selection is checked against the available models.
    """
    return service(request).set_default(request.state.principal, body.embedding)


@router.get(
    "/v1/embedding-setups", response_model=EmbeddingSetupList, summary="List embedding setups"
)
def list_setups(request: Request):
    """Lists the caller's saved embedding setups."""
    return EmbeddingSetups(service(request)).list(request.state.principal)


@router.post(
    "/v1/embedding-setups",
    response_model=EmbeddingSetup,
    status_code=201,
    summary="Create embedding setup",
)
def create_setup(body: EmbeddingSetupWrite, request: Request):
    """Saves a new embedding setup for the caller. Returns 409 when the name already exists or the
    per-user limit is reached.
    """
    return EmbeddingSetups(service(request)).save(request.state.principal, body)


@router.put(
    "/v1/embedding-setups/{setup_id}",
    response_model=EmbeddingSetup,
    summary="Update embedding setup",
)
def update_setup(setup_id: UUID, body: EmbeddingSetupWrite, request: Request):
    """Replaces one of the caller's setups. Returns 404 when it is not theirs and 409 on a name
    clash or when the model contract changed.
    """
    return EmbeddingSetups(service(request)).save(request.state.principal, body, str(setup_id))


@router.delete(
    "/v1/embedding-setups/{setup_id}",
    response_model=EmbeddingSetupList,
    summary="Delete embedding setup",
)
def delete_setup(setup_id: UUID, request: Request):
    """Deletes one of the caller's setups and returns the remaining list."""
    return EmbeddingSetups(service(request)).delete(request.state.principal, str(setup_id))


@router.post(
    "/v1/embedding-setups/{setup_id}/default",
    response_model=EmbeddingSetupList,
    summary="Set default embedding setup",
)
def default_setup(setup_id: UUID, request: Request):
    """Makes one of the caller's setups their default and returns the updated list. Returns 409 when
    the setup is unavailable.
    """
    return EmbeddingSetups(service(request)).set_default(request.state.principal, str(setup_id))
