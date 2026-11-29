<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Use your own agent framework

Any framework that can act as an MCP client can use GeoNeMo. You do not need the reference
agent service or NeMo Platform. The framework connects to the GeoNeMo MCP server, lists its
tools and calls them. The toolkit depends on no orchestration code
({doc}`/architecture/orchestration`).

This page covers what you decide when you wire an agent to the server. The connection
steps for each harness are in {doc}`mcp`.

## Prerequisites

- An MCP-capable framework. It needs an MCP client that supports either streamable HTTP or
  stdio.
- A GeoNeMo server, or the local stack ({doc}`/deploy/local-stack`).

## Choose a transport

| | Streamable HTTP | stdio bridge |
|---|---|---|
| Endpoint | `/mcp`, for example `https://geonemo.example.com/mcp` | The `geonemo-mcp` command, started by your process |
| Credential | MCP personal token or MCP OAuth | API sign-in, or `GEONEMO_SERVICES_TOKEN` |
| Tool limits | Set by the server operator | Your scope file |
| Choose it when | The agent runs on a different host from your credentials, or an operator controls the scope | You want to limit the agent yourself, or the framework starts local tool processes |

Configure one connection. It serves both the tools and the skills.

## Credentials

| Case | What to provide |
|---|---|
| Local stack | Any bearer token, such as `local`, at `http://127.0.0.1:8201/mcp` |
| HTTP, with a token | An MCP personal token, sent as a bearer token. Keep it in `GEONEMO_MCP_TOKEN` in the agent's environment |
| HTTP, with OAuth | The login flow of your MCP client |
| stdio | `geonemo login`, or `GEONEMO_SERVICES_TOKEN`; the server URL from the scope file |

MCP and API credentials have different audiences and cannot be swapped. Create tokens and
read the scopes in {doc}`credentials`. The `services:read` scope is required for MCP.
Authentication does not create tenant isolation.

## Limit the agent with a scope file

The stdio bridge refuses any call outside its scope file. `tools/list` still shows every
installed tool, so tell the model which tools it may use. A call to a tool outside
`allowed_tools` fails with `tool is outside the deployment scope`, and a collection outside
`allowed_collections` with `collection is outside the deployment scope`.

```json
{
  "services_endpoint": "https://geonemo.example.com",
  "project_id": "default",
  "allowed_collections": ["preview-imagery"],
  "allowed_tools": [
    "catalog_list_collections",
    "catalog_search",
    "catalog_get_record"
  ],
  "allowed_gkb_projects": [],
  "capabilities": []
}
```

Start it with `geonemo-mcp --scope-file /path/to/geonemo-scope.json`. The keys are in the
table in {doc}`mcp`. The file must be a regular file under 64 KiB, unknown keys are
rejected, and `allowed_tools` holds at most 32 names. Tool names are in
{doc}`/_generated/reference/mcp-tools`.

Grant only what the task needs. Add `gkb.write` to `capabilities` only for an agent that
must publish knowledge.

## Load the skills

Skills tell the agent when and how to use the tools. Two ways to supply them:

| Way | How |
|---|---|
| MCP resources | Read `skill://<skill>/SKILL.md` and supporting files at `skill://<skill>/<path>` through your MCP client, and give the text to the model |
| Install | Install from a checkout with the Skills CLI, for a harness that reads skills from the file system |

Both are described in {doc}`skills`. The skills in the catalog are listed in
{doc}`/_parts/skills/index`. A skill carries no tools; the connection supplies them.

## Call tools that start work

Some tools start work instead of returning data. Handle them as follows.

1. Pass an `idempotency_key`. Make it unique for the request. Use the same key on every
   retry, so a retry does not start a second run. The key is 1 to 256 characters.
2. Treat the first response as a receipt, not a result.
3. Poll with the status tool until the status is terminal. Do not assume success.
4. Read the result with the result tool after success.
5. Treat a failed or cancelled run as an unknown outcome, not as an empty result.

Vessel detection is the example: `sentinel_2_vessel_detection_start`, then
`vessel_detection_get_status`, then `vessel_detection_get_result`. See
{doc}`vessel-detection`. Check discovery before you rely on an optional pack.

## Example in Python

The end-to-end version over HTTP is `docs/examples/mcp_tour.py` ({doc}`/get-started/tutorial`).

The `mcp` package opens a stdio session to the bridge. This follows the client code in
`reference/orchestration/nemo/ci/smoke_retrieval_tools.py`.

```python
import asyncio
import os

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

params = StdioServerParameters(
    command="geonemo-mcp",
    args=["--scope-file", "geonemo-scope.json"],
    env=dict(os.environ),
)


async def main():
    async with (
        stdio_client(params) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        tools = await session.list_tools()
        print([tool.name for tool in tools.tools])
        result = await session.call_tool(
            "catalog_list_collections", {}
        )
        print(result.structured_content)


asyncio.run(main())
```

Check `result.is_error` before you use the result. Pass the tools from `list_tools` to your
framework in its own tool format; that step depends on the framework and is not shown here.

## What the reference orchestration adds

The reference agent service ({doc}`/architecture/orchestration`) provides parts that you
build yourself when you use your own framework.

| Part | What it does | What you provide instead |
|---|---|---|
| Agent definitions and releases | Versioned agents that are imported, checked and released | Your own packaging |
| Deployments and instances | Hosted agents on NeMo Platform, each with its own scope and lifetime | Your own hosting and per-agent scope files |
| Conversations and runs | Stored runs with events that you can follow or cancel | Your own run records |
| Durable tasks | Work that continues across runs | Your own queue and retry logic |
| Event wakes | An agent sleeps and wakes when catalog or knowledge content changes, through `/v1/events/catalog/{collection}` and `/v1/events/gkb/{project}` | Your own poller on those feeds |
| Model connections | Connections from agents to inference gateways | Your own model access |

Your agent reaches the toolkit the same way in either case: MCP tools and skill resources,
or REST `/v1` with scoped credentials ({doc}`rest`, {doc}`python-client`).

## Result

Your framework lists the server's tools, calls the ones your scope allows, and polls long runs to a
terminal state.
