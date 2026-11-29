<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Choose an embedding setup

An embedding setup selects the model profile, and optionally the connection, that retrieval
uses to encode text and images. Pick one default per deployment.

## Prerequisites

- A connected client ({doc}`python-client`). Listing needs `services:read`; changing a
  setup or the default needs `tools:execute`.

## Steps

1. List the models the server offers and check which are available:

   ```python
   for model in client.embeddings.models():
       print(model.id, model.dimension, model.available)
   ```

   REST: `GET /v1/embedding-models`.

2. Save a setup that names a profile:

   ```python
   setup = client.embeddings.save_setup(
       {"name": "Default", "embedding": {"profile_id": "clay-s2"}}
   )
   ```

   REST: `POST /v1/embedding-setups`; replace one with `PUT /v1/embedding-setups/{setup_id}`.

3. Make it the default:

   ```python
   client.embeddings.use_setup_as_default(setup.id)
   print(client.embeddings.default())
   ```

   REST: `POST /v1/embedding-setups/{setup_id}/default`; read the default with
   `GET /v1/embedding-default`.

## Result

Retrieval jobs and searches use the selected setup. `setups()` lists the saved ones and
`delete_setup(setup_id)` removes one (`DELETE /v1/embedding-setups/{setup_id}`). See
{doc}`/_generated/reference/rest/embeddings` and {doc}`retrieval`.
