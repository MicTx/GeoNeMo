# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find Sentinel-2 chips that look like a chosen chip, then record the result in the GKB.

Uses only GeoNeMo Services' public APIs through ``geonemo-client``:
similarity search over imported Clay vectors, then the GeoNeMo knowledge base (GKB).
"""

from __future__ import annotations

import argparse
import os

from geonemo.client import (
    ArtifactDraft,
    ArtifactQuery,
    EvidenceRef,
    GeoNeMoClient,
    Source,
)
from geonemo.client.retrieval import RetainedArtifactQuery, RetrievalSearch

# A dataset corpus returns at most 240 results; one slot may be the query chip itself.
MAX_MATCHES = 239


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--api",
        default=os.environ.get("GEONEMO_SERVICES_API_ENDPOINT", "http://127.0.0.1:8101"),
        help="GeoNeMo Services URL",
    )
    parser.add_argument("--corpus", required=True, help="corpus that holds the imported chips")
    parser.add_argument("--chip-row", type=int, help="pixel row of the query chip (default: first)")
    parser.add_argument("--chip-col", type=int, help="pixel column of the query chip")
    parser.add_argument(
        "--product",
        help="granule (product_name) of the query chip; required when the corpus holds "
        "several granules with a chip at the same position",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help=f"number of similar chips to show, 1 to {MAX_MATCHES}",
    )
    parser.add_argument("--project", default="l1b-similarity", help="GKB project for the finding")
    args = parser.parse_args()
    if (args.chip_row is None) != (args.chip_col is None):
        parser.error("--chip-row and --chip-col must be given together")
    if args.product and args.chip_row is None:
        parser.error("--product needs --chip-row and --chip-col")
    if not 1 <= args.limit <= MAX_MATCHES:
        parser.error(f"--limit must be between 1 and {MAX_MATCHES}")
    return args


def describe(locator: dict) -> str:
    """One line naming a chip: granule, pixel position, centre and sensing time."""
    return (
        f"{locator.get('product_name', '?')} r{locator.get('chip_row')} c{locator.get('chip_col')}"
        f" ({locator.get('center_lat', 0):.4f}, {locator.get('center_lon', 0):.4f})"
        f" {locator.get('sensing_time', '')}"
    ).strip()


def find_query_chip(gn, corpus, space_id, row, col, product=None):
    """Return the stored chip at (row, col) in one granule, or the first chip without a position.

    Pixel positions are local to a granule, so a position found in several granules is
    rejected unless ``product`` names one.
    """
    found = []
    after = None
    while True:
        page = gn.retrieval.artifacts(corpus, space_id=space_id, after=after, limit=100)
        for chip in page.items:
            if row is None:
                return chip
            loc = chip.locator
            if (loc.get("chip_row"), loc.get("chip_col")) == (row, col) and product in (
                None,
                loc.get("product_name"),
            ):
                found.append(chip)
        if not page.next_after:
            break
        after = page.next_after
    if not found:
        raise SystemExit(f"no chip at row {row}, column {col} in corpus {corpus}")
    products = sorted({str(c.locator.get("product_name")) for c in found})
    if len(found) > 1:
        raise SystemExit(
            f"row {row}, column {col} exists in {len(found)} chips ({', '.join(products)}); "
            "pass --product to choose one"
        )
    return found[0]


def main() -> None:
    args = parse_args()
    with GeoNeMoClient(
        args.api, project_id=args.project, token=os.environ.get("GEONEMO_SERVICES_TOKEN")
    ) as gn:
        # 1. The corpus reports its embedding space and the search profile to use
        summary = gn.retrieval.summary(args.corpus)
        space = next(s for s in summary.spaces if s.profile_id and "artifact" in s.query_types)
        print(
            f"{summary.id}: {space.retained_vectors} chips, {space.searchable_vectors} "
            f"searchable, model {space.model}"
        )

        # 2. Pick a stored chip as the query
        query = find_query_chip(
            gn, args.corpus, space.id, args.chip_row, args.chip_col, args.product
        )
        print(f"Query chip: {describe(query.locator)}")

        # 3. Search with the stored vector; no encoder runs
        result = gn.retrieval.search(
            RetrievalSearch(
                corpus_id=args.corpus,
                profile_id=space.profile_id,
                queries={space.id: RetainedArtifactQuery(artifact_id=query.artifact_id)},
                limit=args.limit + 1,
            )
        )
        matches = [
            match
            for item in result.items
            for match in item.matches
            if match.artifact_id != query.artifact_id
        ][: args.limit]
        print(f"Most similar chips (score is {space.score_kind}; higher is closer):")
        for match in matches:
            print(f"  {match.rank:>2}  {match.score:9.5f}  {describe(match.locator)}")
        if result.partial:
            raise SystemExit(
                "Results are partial: not every chip in the corpus is searchable yet. "
                "Nothing was recorded; rerun once the index build finishes."
            )

        # 4. Record the finding, citing the query chip and its matches
        receipt = gn.gkb.contribute(
            ArtifactDraft(
                kind="observation",
                title=f"Chips similar to {query.locator.get('product_name', 'query chip')}",
                summary=f"The {len(matches)} chips closest to {describe(query.locator)} in Clay "
                f"embedding space.",
                source=Source(name="sentinel-l1b-similarity-sample", version="1"),
                confidence=0.5,
                finding="Closest chips: " + "; ".join(describe(m.locator) for m in matches) + ".",
                evidence=[
                    EvidenceRef(uri=f"retrieval://{args.corpus}/{chip_id}", role=role)
                    for chip_id, role in [(query.artifact_id, "query")]
                    + [(m.artifact_id, "match") for m in matches]
                ],
                limitations=[
                    "Embedding similarity, not a validated classification.",
                    "L1B surface reflectance from the experimental cuGeo workflow; "
                    "not equivalent to ESA L2A.",
                ],
                project_id=args.project,
                geometry={
                    "type": "Point",
                    "coordinates": [query.locator["center_lon"], query.locator["center_lat"]],
                },
            )
        )
        print(f"Recorded finding {receipt.artifact_id} ({receipt.durability})")

        # 5. Read the finding back, then find every finding about this granule
        finding = gn.gkb.get(receipt.artifact_id)
        print(f"Read back: {finding.metadata['title']}")
        granule = query.locator.get("product_name", "")
        for hit in gn.gkb.search(ArtifactQuery(text=granule, project_id=args.project)):
            print(f"GKB search for {granule}: {hit.artifact_id} {hit.metadata['title']}")


if __name__ == "__main__":
    main()
