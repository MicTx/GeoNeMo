#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reject common backward-incompatible changes between two OpenAPI documents."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

HTTP_METHODS = {"get", "put", "post", "delete", "options", "head", "patch", "trace"}
MEDIA_CONTRACT_EXTENSION = "x-geonemo-media-contract-version"
INTENTIONAL_REQUEST_MAXIMUM_CORRECTIONS = {
    # Definitions admission has always capped128; UI mistakenly advertised256.
    "PUT /v1/agent-definitions/{agent_id} request.max_turns",
    "POST /v1/agent-definitions/{agent_id}/copy request.specialization.max_turns",
    "POST /v1/agent-definitions/{agent_id}/download request.max_turns",
    "POST /v1/agent-instances request.specialization.max_turns",
}
INTENTIONAL_RESPONSE_SCHEMA_CORRECTIONS = {
    # Saved GKB resources previously advertised vessel-report:// even though the
    # saved viewer has always served these through its versioned artifact route.
    "GET /v1/gkb/artifacts/{artifact_id}/ship-visualization response 200.resources[]",
    "POST /v1/gkb/artifacts/{artifact_id}/ship-visualization response 202.resources[]",
}
INTENTIONAL_RESPONSE_PROPERTY_ADDITIONS = {
    # availability is returned only for include_availability=true.
    # The default model-list wire shape remains compatible with strict v0.2.5 clients.
    "GET /v1/embedding-models response 200.items[]": {"available", "unavailable_reason"},
    # Reviewed sleeping lifecycle additions; ordinary v1 instance clients use dicts.
    # Default-valued mode/intent are omitted for interactive v1 instances.
    **{
        path: {
            "work_mode",
            "publication_requested",
            "event_wakes_available",
            "wake_policy",
            "sleep_reason",
            "sleeping_since",
            "pending_wake_deadline",
            "last_wake_outcome",
        }
        for path in (
            "GET /v1/agent-instances response 200.items[]",
            "POST /v1/agent-instances response 202.instance",
            "GET /v1/agent-instances/{instance_id} response 200.instance",
            "PATCH /v1/agent-instances/{instance_id} response 200",
            "POST /v1/agent-instances/{instance_id}/stop response 202",
        )
    },
    # next_after is returned only when the request pages (after or limit). A request
    # with neither keeps the strict clients' wire shape (decision P232).
    "GET /v1/catalog/collections response 200": {"next_after"},
    # read only by the console, which is built with the service; no published
    # client has a model of this response (decision P234).
    "GET /v1/agent-definitions/{agent_id}/launch-requirements response 200": {
        "image_input_required_tools"
    },
    "GET /v1/discovery response 200.endpoints": {"mcp"},
    "GET /v1/console/discovery response 200.endpoints": {"mcp"},
    # Reviewed Agent UI profile extensions. They are optional/defaulted and
    # preserve the existing fields while enabling lifecycle-aware clients.
    "GET /v1/agents response 200.items[]": {
        "interaction_modes",
        "lifecycle",
        "source_revision",
        "source_synchronized_at",
    },
    "GET /v1/agents/{agent_id} response 200": {
        "interaction_modes",
        "lifecycle",
        "source_revision",
        "source_synchronized_at",
    },
    "POST /v1/agents/{agent_id}/releases/{release_id}/promote response 200": {
        "interaction_modes",
        "lifecycle",
        "source_revision",
        "source_synchronized_at",
    },
    # References are optional; text-only transcripts retain their prior shape.
    "GET /v1/conversations/{conversation_id} response 200.messages[]": {"references"},
}


def _load(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _parameters(item: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (parameter.get("in", ""), parameter.get("name", "")): parameter
        for parameter in item.get("parameters", [])
        if isinstance(parameter, dict) and "$ref" not in parameter
    }


def _media_contract_version(
    operation: dict[str, Any], *, legacy_default: bool
) -> tuple[int, int] | None:
    value = operation.get(MEDIA_CONTRACT_EXTENSION)
    if value is None:
        return (1, 0) if legacy_default else None
    match = re.fullmatch(r"(\d+)\.(\d+)", value) if isinstance(value, str) else None
    return (int(match.group(1)), int(match.group(2))) if match is not None else None


def _schema_compatibility(
    old: dict[str, Any] | None,
    new: dict[str, Any] | None,
    location: str,
    errors: list[str],
    *,
    direction: str,
    old_document: dict[str, Any],
    new_document: dict[str, Any],
    seen: set[tuple[str, str, str]] | None = None,
    allow_additive_response_properties: bool = False,
) -> None:
    if old is None or new is None:
        if old is not None and new is None:
            errors.append(f"{location}: response/request schema was removed")
        return
    old_ref = old.get("$ref")
    new_ref = new.get("$ref")
    if (
        old_ref != new_ref
        and (old_ref or new_ref)
        and location in INTENTIONAL_RESPONSE_SCHEMA_CORRECTIONS
        and old_ref == "#/components/schemas/VesselVisualReportResource"
        and new_ref == "#/components/schemas/GkbShipVisualizationResource"
    ):
        old = _resolve_reference(old_document, old_ref)
        new = _resolve_reference(new_document, new_ref)
        old_ref = new_ref = None
    if old_ref != new_ref and (old_ref or new_ref):
        errors.append(f"{location}: schema reference changed")
        return
    if old_ref and new_ref:
        marker = (old_ref, new_ref, direction)
        seen = seen or set()
        if marker in seen:
            return
        seen.add(marker)
        old = _resolve_reference(old_document, old_ref)
        new = _resolve_reference(new_document, new_ref)
    old_type = old.get("type")
    new_type = new.get("type")
    if (direction == "request" and new_type is not None and old_type != new_type) or (
        direction == "response" and old_type is not None and old_type != new_type
    ):
        errors.append(f"{location}: schema type changed")
    old_enum = set(old.get("enum", []))
    new_enum = set(new.get("enum", []))
    if direction == "request" and new_enum and (not old_enum or not old_enum.issubset(new_enum)):
        errors.append(f"{location}: enum no longer accepts {sorted(old_enum - new_enum)!r}")
    if direction == "response" and old_enum and (not new_enum or not new_enum.issubset(old_enum)):
        expansion = sorted(new_enum - old_enum) if new_enum else ["unconstrained values"]
        errors.append(f"{location}: enum may now return {expansion!r}")
    old_required = set(old.get("required", []))
    new_required = set(new.get("required", []))
    if direction == "request" and new_required - old_required:
        errors.append(f"{location}: new required fields {sorted(new_required - old_required)!r}")
    if direction == "response" and old_required - new_required:
        errors.append(
            f"{location}: response fields are no longer guaranteed "
            f"{sorted(old_required - new_required)!r}"
        )
    old_properties = old.get("properties", {})
    new_properties = new.get("properties", {})
    additions = set(new_properties) - set(old_properties)
    additions -= INTENTIONAL_RESPONSE_PROPERTY_ADDITIONS.get(location, set())
    if direction == "response" and not allow_additive_response_properties and additions:
        errors.append(
            f"{location}: strict clients cannot accept new response properties "
            f"{sorted(additions)!r}"
        )
    for name, old_property in old_properties.items():
        if name not in new_properties:
            errors.append(f"{location}: property {name!r} was removed")
            continue
        _schema_compatibility(
            old_property,
            new_properties[name],
            f"{location}.{name}",
            errors,
            direction=direction,
            old_document=old_document,
            new_document=new_document,
            seen=seen,
            allow_additive_response_properties=allow_additive_response_properties,
        )
    if "items" in old:
        _schema_compatibility(
            old.get("items"),
            new.get("items"),
            f"{location}[]",
            errors,
            direction=direction,
            old_document=old_document,
            new_document=new_document,
            seen=seen,
            allow_additive_response_properties=allow_additive_response_properties,
        )
    for keyword in ("oneOf", "anyOf", "allOf"):
        old_variants = old.get(keyword, [])
        new_variants = new.get(keyword, [])
        if direction == "request" and len(new_variants) < len(old_variants):
            errors.append(f"{location}: {keyword} no longer accepts every variant")
        if direction == "response" and len(new_variants) > len(old_variants):
            errors.append(f"{location}: {keyword} may now return new variants")
        for index, old_variant in enumerate(old_variants):
            if index >= len(new_variants):
                break
            _schema_compatibility(
                old_variant,
                new_variants[index],
                f"{location}.{keyword}[{index}]",
                errors,
                direction=direction,
                old_document=old_document,
                new_document=new_document,
                seen=seen,
                allow_additive_response_properties=allow_additive_response_properties,
            )

    old_additional = old.get("additionalProperties", True)
    new_additional = new.get("additionalProperties", True)
    if direction == "request" and old_additional is not False and new_additional is False:
        errors.append(f"{location}: additional request properties are no longer accepted")
    if direction == "response" and old_additional is False and new_additional is not False:
        errors.append(f"{location}: response may now contain unconstrained properties")

    lower_bounds = ("minimum", "exclusiveMinimum", "minLength", "minItems")
    upper_bounds = ("maximum", "exclusiveMaximum", "maxLength", "maxItems")
    for keyword in lower_bounds:
        old_value = old.get(keyword)
        new_value = new.get(keyword)
        if (
            direction == "request"
            and new_value is not None
            and (old_value is None or new_value > old_value)
        ):
            errors.append(f"{location}: request {keyword} was narrowed")
        if (
            direction == "response"
            and old_value is not None
            and (new_value is None or new_value < old_value)
        ):
            errors.append(f"{location}: response {keyword} was broadened")
    for keyword in upper_bounds:
        old_value = old.get(keyword)
        new_value = new.get(keyword)
        if (
            direction == "request"
            and new_value is not None
            and (old_value is None or new_value < old_value)
        ):
            if not (
                location in INTENTIONAL_REQUEST_MAXIMUM_CORRECTIONS
                and keyword == "maximum"
                and old_value == 256
                and new_value == 128
            ):
                errors.append(f"{location}: request {keyword} was narrowed")
        if (
            direction == "response"
            and old_value is not None
            and (new_value is None or new_value > old_value)
        ):
            errors.append(f"{location}: response {keyword} was broadened")
    old_pattern = old.get("pattern")
    new_pattern = new.get("pattern")
    if direction == "request" and new_pattern != old_pattern and new_pattern is not None:
        errors.append(f"{location}: request pattern changed")
    if direction == "response" and old_pattern is not None and old_pattern != new_pattern:
        corrected = (
            location in {path + ".resource_uri" for path in INTENTIONAL_RESPONSE_SCHEMA_CORRECTIONS}
            and old_pattern
            == r"^vessel-report://[A-Za-z0-9][A-Za-z0-9._-]{0,127}/[A-Za-z0-9][A-Za-z0-9._-]{0,255}$"
            and new_pattern
            == (
                r"^/v1/gkb/artifacts/[A-Za-z0-9][A-Za-z0-9._-]{0,127}/"
                r"ship-visualization/artifacts/[A-Za-z0-9][A-Za-z0-9._-]{0,255}$"
            )
        )
        if not corrected:
            errors.append(f"{location}: response pattern changed")


def _resolve_reference(document: dict[str, Any], reference: str) -> dict[str, Any]:
    if not reference.startswith("#/"):
        raise ValueError(f"only local OpenAPI references are supported: {reference}")
    value: Any = document
    for raw_part in reference[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"unresolved OpenAPI reference: {reference}")
        value = value[part]
    if not isinstance(value, dict):
        raise ValueError(f"OpenAPI reference is not a schema object: {reference}")
    return value


def check_compatibility(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    old_paths = old.get("paths", {})
    new_paths = new.get("paths", {})
    for path, old_path_item in old_paths.items():
        new_path_item = new_paths.get(path)
        if new_path_item is None:
            errors.append(f"{path}: path was removed")
            continue
        old_path_parameters = _parameters(old_path_item)
        new_path_parameters = _parameters(new_path_item)
        for key in old_path_parameters:
            if key not in new_path_parameters:
                errors.append(f"{path}: path parameter {key!r} was removed")
        for method in HTTP_METHODS.intersection(old_path_item):
            operation = f"{method.upper()} {path}"
            if method not in new_path_item:
                errors.append(f"{operation}: operation was removed")
                continue
            old_operation = old_path_item[method]
            new_operation = new_path_item[method]
            old_media_version = _media_contract_version(old_operation, legacy_default=True)
            new_media_version = _media_contract_version(new_operation, legacy_default=False)
            if (
                new_media_version is not None
                and old_media_version is not None
                and new_media_version[0] != old_media_version[0]
            ):
                # Media operations carry their own explicit major contract. A
                # declared major transition intentionally permits a new typed
                # response while the enclosing service API remains at /v1.
                continue
            allow_media_additions = (
                old_operation.get(MEDIA_CONTRACT_EXTENSION) is not None
                and new_media_version is not None
                and old_media_version is not None
                and new_media_version[0] == old_media_version[0]
                and new_media_version[1] >= old_media_version[1]
            )
            old_parameters = {**old_path_parameters, **_parameters(old_operation)}
            new_parameters = {**new_path_parameters, **_parameters(new_operation)}
            for key in old_parameters:
                if key not in new_parameters:
                    errors.append(f"{operation}: parameter {key!r} was removed")
                    continue
                _schema_compatibility(
                    old_parameters[key].get("schema"),
                    new_parameters[key].get("schema"),
                    f"{operation} parameter {key!r}",
                    errors,
                    direction="request",
                    old_document=old,
                    new_document=new,
                )
            for key, parameter in new_parameters.items():
                if parameter.get("required") and not old_parameters.get(key, {}).get("required"):
                    errors.append(f"{operation}: parameter {key!r} became required")

            old_body = old_operation.get("requestBody", {})
            new_body = new_operation.get("requestBody", {})
            if new_body.get("required") and not old_body.get("required"):
                errors.append(f"{operation}: request body became required")
            for media_type, old_media in old_body.get("content", {}).items():
                new_media = new_body.get("content", {}).get(media_type)
                if new_media is None:
                    errors.append(f"{operation}: request media type {media_type!r} was removed")
                else:
                    _schema_compatibility(
                        old_media.get("schema"),
                        new_media.get("schema"),
                        f"{operation} request",
                        errors,
                        direction="request",
                        old_document=old,
                        new_document=new,
                    )

            old_responses = old_operation.get("responses", {})
            new_responses = new_operation.get("responses", {})
            for status, old_response in old_responses.items():
                if not str(status).startswith("2"):
                    continue
                new_response = new_responses.get(status)
                if new_response is None:
                    errors.append(f"{operation}: success response {status} was removed")
                    continue
                for media_type, old_media in old_response.get("content", {}).items():
                    new_media = new_response.get("content", {}).get(media_type)
                    if new_media is None:
                        errors.append(
                            f"{operation}: response {status} media type {media_type!r} was removed"
                        )
                    else:
                        _schema_compatibility(
                            old_media.get("schema"),
                            new_media.get("schema"),
                            f"{operation} response {status}",
                            errors,
                            direction="response",
                            old_document=old,
                            new_document=new,
                            allow_additive_response_properties=allow_media_additions,
                        )
    return errors


def main() -> int:
    if len(sys.argv) not in {3, 4}:
        print(
            "usage: check-openapi-compatibility.py OLD.json NEW.json [APPROVED_TRANSITION.json]",
            file=sys.stderr,
        )
        return 2
    errors = check_compatibility(_load(sys.argv[1]), _load(sys.argv[2]))
    if len(sys.argv) == 4:
        approved = set(_load(sys.argv[3])["approved_findings"])
        errors = [error for error in errors if error not in approved]
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print("OpenAPI change satisfies the compatibility policy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
