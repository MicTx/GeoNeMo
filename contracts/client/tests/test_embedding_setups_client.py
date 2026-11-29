# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Saved setup wire contracts for remote clients without provider secrets."""

import httpx

from geonemo.client import HttpTransport
from geonemo.client.embedding import EmbeddingsClient

SETUP_ID = "11111111-1111-4111-8111-111111111111"
SELECTION = {"profile_id": "nemotron", "connection_id": "existing-private-connection"}
SETUP = {
    "id": SETUP_ID,
    "name": "My Nemotron",
    "embedding": SELECTION,
    "profile_name": "Nemotron",
    "embedding_space_id": "space-1",
    "dimension": 3,
    "input_types": ["text"],
    "available": True,
}


def test_saved_setup_crud_use_services_identity_only():
    seen = []

    def handler(request):
        seen.append(request)
        if request.method in ("PUT", "POST") and not request.url.path.endswith("/default"):
            return httpx.Response(200, json=SETUP)
        return httpx.Response(200, json={"items": [SETUP], "default_setup_id": SETUP_ID})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = EmbeddingsClient(
            HttpTransport("https://services.test", token="services-user-token", client=http)
        )
        assert client.setups().items[0].embedding.connection_id == SELECTION["connection_id"]
        body = {"name": SETUP["name"], "embedding": SELECTION}
        assert client.save_setup(body).id == SETUP_ID
        assert client.save_setup(body, setup_id=SETUP_ID).id == SETUP_ID
        assert client.use_setup_as_default(SETUP_ID).default_setup_id == SETUP_ID
        client.delete_setup(SETUP_ID)
        assert [request.method for request in seen] == ["GET", "POST", "PUT", "POST", "DELETE"]
        assert all(
            request.headers["authorization"] == "Bearer services-user-token" for request in seen
        )
