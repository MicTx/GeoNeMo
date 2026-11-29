<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contracts

The versioned contracts of the GeoNeMo Toolkit (see
[Contracts](../docs/contribute/contracts.md)). Every other
part of the repository, and every consumer, may depend on these.

| Path | Contract |
| --- | --- |
| `openapi/v1.json` | The `/v1` REST API, generated from the server; the document it serves |
| `openapi/core-v1.json` | The toolkit APIs, cut from `v1.json` by `ci/split_openapi.py` |
| `openapi/agent-service-v1.json` | The agent service API, with the shared run models, cut from `v1.json` the same way |
| `openapi/direct-inference-api-transition.json` | The compatibility check's findings that reviewed API transitions approved; `contracts/tools/check-openapi-compatibility.py` accepts them |
| `mcp/tools-v1.json` | The toolkit MCP server's scoped tool catalog: tools, resources and resource templates |
| `schemas/` | JSON schemas the toolkit owns: the GKB review decision (`gkb/gkb.review-v1.schema.json`), the agent scope, versions 1 to 3 (`agent-scope/agent-scope-v*.schema.json`), the deployment parts list with its provider bindings (`configuration/parts-v1.schema.json`), the workflow recipe (`recipe/recipe-v1.schema.json`), the grant policy (`policy/policy-v1.schema.json`) and a use case's tool requirements (`tool-requirements/tool-requirements-v1.schema.json`) |
| `client/` | The typed Python client, `geonemo-client` (phase 3) |

Pack contracts stay in their pack, and the reference orchestration's agent bridge pins its
own tool catalog (`reference/orchestration/nemo/contracts/bridge-tools-v1.json`). The API
operations of the other parts are cut from `v1.json` into their folders, as
`<part folder>/openapi/<part name>-v1.json`: monitoring's, the maritime pack's and the
Sentinel pack's. Every operation in `v1.json` is in exactly one of these files or the two
here.

## Changing a contract

The file here is the only copy, and readers use it here: the CI OpenAPI byte check and
compatibility baseline, and the MCP contract test. The server image copies
`gkb.review-v1.schema.json` into `/app/extensions`, beside the toolkit's GKB extension
manifest from `knowledge/gkb/extensions/` that pins it. Each pack pins its own GKB extension
schemas in a manifest in the pack, such as the maritime pack's `packs/maritime/schemas/`.

1. Change the file here. For the OpenAPI document, regenerate it from the server:
   `geonemo-services openapi --output contracts/openapi/v1.json`, run from the repository root.
   Then cut the API documents from it, here and in the parts' folders:
   `python ci/split_openapi.py --write`.
2. Changes to `openapi/v1.json` keep passing the existing compatibility check.
3. List a new contract in [`copies.toml`](copies.toml). It lists no copies; readers use the
   file here.

The agent scope schemas are generated from the client's scope models. After an intended model
change, rerun `contracts/client/tests/test_contract_schemas.py` with
`GEONEMO_UPDATE_CONTRACT_SCHEMAS=1` and review the diff.

The skills keep their own list of the tools they rely on
(`skills/contracts/geonemo-services-tools.json`, decision P18). `tests/test_skills_tool_catalog.py`
fails when a tool on that list leaves `mcp/tools-v1.json` or changes its fields.

`tests/test_contracts.py` fails on an unlisted or missing contract, or on a copy.
