<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Host capability contracts

## `gkb_search`

Accept bounded text and a result limit within the request's host-owned project scope. Return stable
artifact IDs and bounded discovery metadata. Preserve any completeness, warning, or ranking fields
the service returns. Hits and snippets are not canonical artifact content.

## `gkb_read`

Accept one safe stable artifact ID. Return the exact canonical artifact or structured equivalent,
its content hash, metadata, and namespace-preserving extensions. Consequential claims require a
successful exact read; unknown extension namespaces remain opaque.

The host fixes service origins, rejects redirects and embedded credentials, enforces response and
time bounds, and redacts backend bodies and secrets from errors. A missing service or exact-read
capability is a hard boundary; no skill-local fallback exists.

## Shared similarity retrieval

`gkb_search` is lexical discovery and does not invoke a model. When the host advertises
shared retrieval, discover the exact corpus, profile and space with
`retrieval_contracts` and `retrieval_list_corpora`, then call `retrieval_search`.
Use an explicit text query only in a compatible executable space; retained-artifact
queries keep vector arrays inside GeoNeMo server. Preserve full/partial coverage and
currentness. Read every cited GKB artifact with `gkb_read`; rank is never authority.
