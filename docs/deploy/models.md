<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Models and gateways

Embeddings and inference calls go through two registries that each deployment names. The
toolkit has no profiles by default, because a profile's adapter can come from a pack.

| File | Registry | Selected by |
|---|---|---|
| `deploy/configs/embedding-models.yaml` | Embedding profiles | `GEONEMO_EMBEDDING_MODELS_FILE` |
| `deploy/configs/inference-gateways.yaml` | Model gateways | `GEONEMO_INFERENCE_GATEWAYS_FILE` |

Both are listed under `providers` in the {doc}`parts list <parts>`, and the Compose templates
set the variables to `/app/configs/<file>`.

## Embedding profiles

A profile pins the model and the space it produces.

| Field | Meaning |
|---|---|
| `id`, `name` | The identifier users select and a label |
| `model_id` | The exact identifier sent to the provider |
| `model_identity`, `model_revision` | The semantic model; change them when the underlying model changes |
| `preprocessing_revision` | The input preparation; a change makes a new space |
| `dimension`, `input_types` | Vector size and accepted inputs, such as `text`, `image`, `sentinel2` |
| `adapter` | The registered codec: `clay-triton`, `nemotron-vl` or `openai-text` |
| `gateway_id` | The suggested gateway |
| `service_credential_env` | Optional environment variable that holds the gateway credential |
| `max_batch_size` | Optional request batch limit |

Changing a provider URL or alias does not change the embedding space; changing the model or
preprocessing revision does.

## Gateways

A gateway has an `id`, `base_url`, `protocol` (`openai-compatible` or `triton-v2`),
`authentication` (`bearer` or `none`), an optional `models_path`, and `capabilities`. The
server never falls back to another gateway or substitutes a model.

Users select a profile and a private connection they own. There is no environment-key
fallback: a profile may omit a connection only when its gateway declares
`authentication: none`.

## Packs

| Pack | Adds |
|---|---|
| Clay | The `clay-triton` adapter for native Triton tensors from verified Sentinel-2 L2A chips, and the `clay-s2` profile. Enable with `GEONEMO_CLAY_ENABLED` and a GPU in `GEONEMO_CLAY_GPU_UUID` |
| Nemotron | The `nemotron-vl` adapter and the `nemotron-vl` profile for text and image inputs |

A part registers an adapter with `registry.add_embedding_adapter(name, factory)`; only listed
parts contribute adapters.

## Local gateway

`deploy/gateway-poc.yml` is an opt-in overlay that runs a loopback gateway, and
`deploy/embedding-fixture.yml` adds a synthetic embedding fixture (profile `local-fixture`,
no model, demo only). Never combine them with the production overlay.
