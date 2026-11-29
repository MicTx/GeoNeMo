<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Search with corpora

A corpus is a set of sources made searchable through embeddings. Create one, submit jobs that
prepare and index its sources, then search it.

For a worked example on real imagery, from embedding scenes of a port to finding the chips that show ships, see
{doc}`/get-started/similar-chips`.

## Prerequisites

- A connected client ({doc}`python-client`) with `services:read` to search and
  `tools:execute` to create corpora and jobs.
- An embedding setup ({doc}`embeddings`).
- MCP tools: `retrieval_list_corpora`, `retrieval_create_corpus`, `retrieval_submit`,
  `retrieval_job`, `retrieval_search` and related.

## Steps

1. Resolve a catalog or GKB source to a source key:

   ```python
   from geonemo.client.retrieval import SourceResolve

   source = client.retrieval.resolve_source(
       SourceResolve(
           authority="catalog",
           source_id="preview-coast-001",
           collection="preview-imagery",
       )
   )
   ```

   REST: `POST /v1/retrieval/sources/resolve`.

2. Create a corpus. A fixed corpus needs sources; a maintained one tracks its sources:

   ```python
   from geonemo.client.retrieval import CorpusCreate

   client.retrieval.create_corpus(
       CorpusCreate(id="harbors", maintained=True)
   )
   ```

   REST: `POST /v1/retrieval/corpora`.

3. Submit a job to index a source in a space, and follow it. The spaces and profiles come
   from `contracts()`; `"deployment"` uses the deployment's default embedding setup, or pass
   the ID of a setup from `client.embeddings.setups()` ({doc}`embeddings`):

   ```python
   from geonemo.client.retrieval import RetrievalJobCreate

   contracts = client.retrieval.contracts()
   space_id = contracts.spaces[0]["id"]
   profile_id = contracts.profiles[0]["id"]

   job = client.retrieval.submit(
       "harbors",
       RetrievalJobCreate(
           source_key=source.source_key,
           space_id=space_id,
           execution_setup_id="deployment",
           idempotency_key="index-preview-coast-001",
       ),
   )
   print(client.retrieval.job("harbors", job.id).state)
   ```

   REST: `GET /v1/retrieval/contracts`, `POST /v1/retrieval/corpora/{corpus_id}/jobs`, then
   `GET .../jobs/{job_id}`.

4. Search:

   ```python
   from geonemo.client.retrieval import RetrievalSearch, TextQuery

   result = client.retrieval.search(
       RetrievalSearch(
           corpus_id="harbors",
           profile_id=profile_id,
           queries={"q": TextQuery(text="vessels at anchor")},
           limit=10,
       )
   )
   ```

   REST: `POST /v1/retrieval/search`. A query is `text`, `vector` or `artifact` (the vector of
   an artifact the corpus already holds).

## Result

Search fuses the named queries into one ranked result from a consistent snapshot. Corpus
listings page with `after` and `limit`. See {doc}`/_generated/reference/rest/retrieval`.
