<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Use the Toolkit

Guides for integrators. Pick the interface that fits your client, then use the capability
guides for what to call. Each capability guide shows the typed Python client and the REST route.

| Interface | Use it when | Guide | Reference |
|---|---|---|---|
| Typed Python client | You write Python and want models, typed errors and offline fakes | {doc}`python-client` | {doc}`/_generated/reference/python-client` |
| REST | Your client is not Python, or you want the contract directly | {doc}`rest` | {doc}`/_generated/reference/rest/index` |
| MCP | An agent harness (Codex, Cursor, Claude Code) calls governed tools | {doc}`mcp` | {doc}`/_generated/reference/mcp-tools` |
| Skills | An agent needs reviewed procedures for those tools | {doc}`skills` | {doc}`/_parts/skills/index` |

The examples use the local stack's seed data ({doc}`/deploy/local-stack`): the collection
`preview-imagery` and its record `preview-coast-001`. Use your own names elsewhere.

To load your own imagery, see {doc}`load-data`; for Sentinel L1B products, see
{doc}`/_parts/sentinel/serve-your-l1b-data`.

Install the client first ({doc}`python-client`), then set up sign-in ({doc}`credentials`). The development stack runs without sign-in, so skip credentials there. To try sign-in, start the stack with `--sign-in` and run `geonemo --url http://127.0.0.1:8101 login`.

```{toctree}
:maxdepth: 1
:caption: Connect

python-client
credentials
rest
mcp
skills
own-agent-framework
```

```{toctree}
:maxdepth: 1
:caption: Capabilities

load-data
catalog
media
gkb
layers
retrieval
embeddings
events
vessel-detection
```
