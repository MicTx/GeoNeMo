<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo MCP server (`geonemo-mcp`)

Install `geonemo-mcp` separately from the server. It was named `geonemo-tools`; for one
release the `geonemo-tools` command and the `geonemo_tools` import name still work. It depends on the lightweight
client and MCP SDK, without databases, Platform or raster-processing dependencies.
Published wheels include the pinned reviewed skills catalog, so stdio needs no
separate Services container or local skills checkout. Source developers can use
`GEONEMO_MCP_SKILLS_ROOT` to select the matching catalog explicitly.

For stdio, run `geonemo login` from `geonemo-client`, set
`GEONEMO_SERVICES_API_ENDPOINT`, then start `geonemo-mcp`. The bridge shares the CLI's
private local API credential store and renewal. `GEONEMO_SERVICES_TOKEN` overrides it.

For HTTP, operators run `geonemo-services-mcp` with its private delegation key and
public MCP audience. Each request resolves its own authenticated caller and an internal
Services delegation credential. External clients use OAuth or an MCP personal token.
See `docs/use/mcp.md` and `docs/use/credentials.md` in the repository for Codex, Cursor, REST and
Python configuration examples. Python 3.12 or later is required.
