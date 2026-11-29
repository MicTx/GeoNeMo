<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Clay encoder verification through shared retrieval

An optional native agent outside the release catalog. It uses six named shared-retrieval
tools to resolve an approved catalog source, capture a fixed corpus, submit an embedding job
and read a verified original artifact. Clay stays an encoder selected through the
deployment's captured embedding setup. The definition holds no endpoint, credential or
provider binding.

## Validate and package

Set up the toolchain, skills checkout and client wheel as in
[direct local invocation](../../../nemo/docs/direct-local-invocation.md), then from
`reference/orchestration/nemo/`:

```bash
./scripts/geonemo-dev agent-validate ../templates/examples/clay-embedding-demo
./scripts/geonemo-dev agent-package ../templates/examples/clay-embedding-demo \
  --registry <registry> --revision demo
./scripts/geonemo-dev agent-export .build/releases/clay-embedding-demo \
  --output clay-demo.tar.gz
```

Deploy the archive and immutable image through the agent service with an owner-approved
project and collection grant and a compatible embedding setup.

## Use

Discover enabled spaces and recipes with `retrieval_contracts` and use the exact identities
returned. Submit the exact source descriptor from `retrieval_resolve_source`, and keep the
corpus, source, request, job and artifact IDs. A pending job is incomplete work. Reading an
original artifact does not establish index readiness or searchable coverage. Use
`retrieval_artifact` to verify an existing original without running an encoder, and keep
full vectors out of the model's context unless asked. The example does not do fire
classification or temporal tracking.

## Smoke check

`ci/smoke_retrieval_tools.py` in the NeMo folder checks the same six tools with an already
injected scope and ordinary runtime credentials, selecting no endpoint or model. Write a
request file:

```json
{
  "corpus_id": "encoder-smoke-unique-run",
  "source": {
    "authority": "catalog",
    "collection": "approved-collection",
    "source_id": "exact-record-id"
  },
  "space_id": "exact-enabled-space-id",
  "request_id": "one-intended-submission"
}
```

```bash
python ci/smoke_retrieval_tools.py --request request.json --output result.json
```

Use a new corpus ID for the first submission. The command exits with status 3 while no
original is available: that is incomplete acceptance, not a pass. To check the job later, add
its `job_id` to the request and run again; resuming creates no new corpus or job. Status 0
verifies the original vector's source revision, space, preparation, dimension, dtype,
checksum and exact reread. It does not certify search readiness or relevance, and its output
holds identities and checksums, never vector components.
