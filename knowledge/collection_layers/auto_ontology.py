# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private, proposal-only adapter for NVIDIA Auto Ontology glossary exports.

Pinned upstream contract: eb8dd0621d07db3033fe3fddc68f62ff72614610,
GET /api/terms/{term_id}, response.data TermDetail. Upstream table/SQL links
are discovery hints, never executable GeoNeMo mappings or source permissions.
"""

from urllib.parse import quote

from geonemo.client.layers import OntologyConcept, OntologyDocument, content_id

from .contracts import LayerError

UPSTREAM_COMMIT = "eb8dd0621d07db3033fe3fddc68f62ff72614610"


class AutoOntologyImporter:
    def __init__(self, client):
        # Operator supplies a private configured client with authentication,
        # timeout and origin. No caller-supplied origin or secret enters wire data.
        self.client = client

    def propose(self, service, principal, *, term_ids, mappings, name):
        if not 1 <= len(term_ids) <= 128 or len(set(term_ids)) != len(term_ids):
            raise LayerError("INVALID_MAPPING", "glossary import requires unique bounded terms")
        terms = []
        for term_id in term_ids:
            if not isinstance(term_id, str) or not 1 <= len(term_id) <= 256:
                raise LayerError("INVALID_MAPPING", "glossary term identity is invalid")
            with self.client.stream("GET", "/api/terms/" + quote(term_id, safe="")) as response:
                response.raise_for_status()
                body = bytearray()
                for chunk in response.iter_bytes(chunk_size=16384):
                    body.extend(chunk)
                    if len(body) > 256 * 1024:
                        raise LayerError("BUDGET_EXHAUSTED", "glossary term exceeds byte bounds")
            import json

            raw = json.loads(body)
            term = raw.get("data") if isinstance(raw, dict) else None
            if not isinstance(term, dict) or term.get("id") != term_id:
                raise LayerError(
                    "INVALID_MAPPING", "glossary term does not match requested identity"
                )
            terms.append(term)
        return service.propose(principal, document_from_terms(terms, mappings=mappings, name=name))


def document_from_terms(terms, *, mappings, name):
    if not 1 <= len(terms) <= 128:
        raise LayerError("INVALID_MAPPING", "glossary proposal exceeds concept bounds")
    concepts, provenance = [], []
    for term in terms:
        key, label = term.get("id"), term.get("name")
        if not isinstance(key, str) or not key or not isinstance(label, str) or not label.strip():
            raise LayerError(
                "INVALID_MAPPING", "glossary concept needs an explicit identity and name"
            )
        concept_id = content_id("auto-term", key)
        concepts.append(
            OntologyConcept(
                id=concept_id,
                name=label,
                description=term.get("description") or "",
                synonyms=term.get("synonyms") or [],
            )
        )
        # Keep only bounded glossary provenance. SQL, table locations, owners,
        # provider setup and upstream credentials are deliberately not imported.
        provenance.append(
            {
                "id": key,
                "concept_id": concept_id,
                "digest": content_id(
                    "auto-term-export",
                    {
                        "id": key,
                        "name": label,
                        "description": term.get("description"),
                        "synonyms": term.get("synonyms"),
                        "certification": term.get("certification"),
                    },
                ),
            }
        )
    if not mappings:
        raise LayerError("INVALID_MAPPING", "glossary import requires explicit GeoNeMo mappings")
    return OntologyDocument(
        name=name,
        concepts=concepts,
        mappings=mappings,
        provenance={
            "adapter": "nvidia-auto-ontology/terms-v1",
            "upstream_commit": UPSTREAM_COMMIT,
            "terms": provenance,
            "limitations": ["Glossary metadata only; requires GeoNeMo review"],
        },
    )
