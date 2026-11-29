# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded keyset continuation bound to layer revision and source membership."""

import base64
import json

from geonemo.client.layers import content_id

from .contracts import LayerError


def scope(layer):
    return content_id("layer-page", [layer.collection_id, layer.id, layer.version_id])


def encode(layer, after, watermark):
    raw = json.dumps(
        {"scope": scope(layer), "after": after, "watermark": watermark},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode(layer, token, watermark):
    if not token:
        return ""
    if len(token) > 1024:
        raise LayerError("INVALID_CURSOR", "source continuation exceeds bounds")
    try:
        value = json.loads(
            base64.b64decode(token + "=" * (-len(token) % 4), altchars=b"-_", validate=True)
        )
        if set(value) != {"scope", "after", "watermark"} or value["scope"] != scope(layer):
            raise ValueError()
        if not isinstance(value["after"], str) or not 1 <= len(value["after"]) <= 128:
            raise ValueError()
    except (ValueError, TypeError, KeyError):
        raise LayerError(
            "INVALID_CURSOR", "continuation does not belong to this layer revision"
        ) from None
    if value["watermark"] != watermark:
        raise LayerError("CONFLICT", "source membership changed; restart pagination")
    return value["after"]
