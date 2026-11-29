# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Make the MCP calls an agent makes to find image chips like one example, and print them.

Run it from the repository root, against the local stack that
packs/sentinel/examples/similar-chips/serve-table.sh started:

    .venv/bin/python docs/examples/similar_chips_tour.py SCOPE_FILE

SCOPE_FILE is the geonemo-scope.json that serve-table.sh wrote. The script starts the MCP
stdio bridge with it, the way an agent harness does. The question: here is one chip that
shows a ship; which chips of these Sentinel-2 scenes look most like it? Record the answer
as a finding. --near and --date choose the example chip. The script also writes
matches.json beside the scope file, for show-matches.sh. The tutorial page
(docs/get-started/similar-chips.md) shows the output.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import AsyncExitStack
import json
import sys
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from geonemo.client import ArtifactDraft, EvidenceRef, Source

MAX_PRINTED = 1200  # characters of each result shown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scope_file", type=Path, help="geonemo-scope.json from serve-table.sh")
    parser.add_argument("--near", help="LAT,LON: query with the stored chip closest to here")
    parser.add_argument("--date", help="YYYY-MM-DD: take the query chip from this day's scene")
    parser.add_argument("--limit", type=int, default=14, help="matches to return (1 to 49)")
    args = parser.parse_args()
    if not 1 <= args.limit <= 49:
        parser.error("--limit must be between 1 and 49")
    if args.near:
        try:
            args.near = tuple(float(part) for part in args.near.split(","))
            if len(args.near) != 2:
                raise ValueError
        except ValueError:
            parser.error("--near takes LAT,LON in degrees")
    return args


def describe(locator: dict) -> str:
    """One line naming a chip: product, pixel position, center and sensing time."""
    return (
        f"{locator.get('product_name', '?')} r{locator.get('chip_row')} c{locator.get('chip_col')}"
        f" ({locator.get('center_lat', 0):.4f}, {locator.get('center_lon', 0):.4f})"
        f" {locator.get('sensing_time', '')}"
    ).strip()


async def call(session: ClientSession, name: str, arguments: dict, *, show: bool = True) -> dict:
    print(f"\n> {name} {json.dumps(arguments)}")
    result = await session.call_tool(name, arguments)
    if result.is_error:
        raise SystemExit(f"{name} failed: {result.content}")
    text = json.dumps(result.structured_content, indent=2, default=str)
    if show:
        print(text if len(text) <= MAX_PRINTED else text[:MAX_PRINTED] + "\n  ...")
    return result.structured_content


def choose(chips: list[dict], near: tuple[float, float] | None, date: str | None) -> dict:
    """The agent's own step: pick the example chip from the listed ones."""
    if date:
        chips = [c for c in chips if c["locator"].get("sensing_time", "").startswith(date)]
        if not chips:
            raise SystemExit(f"no stored chip was sensed on {date}")
    if near is None:
        return chips[0]
    lat, lon = near
    return min(
        chips,
        key=lambda c: (
            (c["locator"]["center_lat"] - lat) ** 2 + (c["locator"]["center_lon"] - lon) ** 2
        ),
    )


async def main() -> None:
    args = parse_args()
    scope = json.loads(args.scope_file.read_text(encoding="utf-8"))
    corpus = scope["allowed_datasets"][0]
    bridge = StdioServerParameters(
        command=str(Path(sys.executable).with_name("geonemo-mcp")),
        args=["--scope-file", str(args.scope_file)],
    )
    # The bridge logs each HTTP request; keep that out of the terminal.
    log_file = args.scope_file.with_name("tour.log")
    print(f"The MCP bridge's log goes to {log_file}")
    async with (
        AsyncExitStack() as stack,
        stdio_client(bridge, errlog=stack.enter_context(log_file.open("w", encoding="utf-8"))) as (
            read,
            write,
        ),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        skills = [str(r.uri) for r in (await session.list_resources()).resources]
        print(f"{len((await session.list_tools()).tools)} tools, {len(skills)} skill resources")

        # 1. What can be searched, and what does it hold?
        await call(session, "retrieval_list_corpora", {})
        chips, after = [], None
        while True:
            arguments = {"corpus_id": corpus, "limit": 100} | ({"after": after} if after else {})
            page = await call(session, "retrieval_list_artifacts", arguments, show=not chips)
            chips += page["items"]
            after = page.get("next_after")
            if not after:
                break
        days = sorted({c["locator"].get("sensing_time", "")[:10] for c in chips})
        print(f"\n{len(chips)} chips from {len(days)} days: {', '.join(days)}")
        query = choose(chips, args.near, args.date)

        # 2. The profile that searches this chip's embedding space.
        contracts = await call(session, "retrieval_contracts", {})
        profile = next(
            p["id"] for p in contracts["profiles"] if list(p["spaces"]) == [query["space_id"]]
        )

        # 3. Search with the stored chip's own vector. No encoder runs.
        result = await call(
            session,
            "retrieval_search",
            {
                "request": {
                    "corpus_id": corpus,
                    "profile_id": profile,
                    "queries": {
                        query["space_id"]: {"kind": "artifact", "artifact_id": query["artifact_id"]}
                    },
                    "limit": args.limit + 1,
                }
            },
        )
        # The agent's own step: drop the query chip from its own matches.
        matches = [
            match
            for item in result["items"]
            for match in item["matches"]
            if match["artifact_id"] != query["artifact_id"]
        ][: args.limit]
        print(f"\nQuery chip: {describe(query['locator'])}")
        for place, match in enumerate(matches, start=1):
            print(f"  {place:>2}  {match['score']:9.5f}  {describe(match['locator'])}")
        if result["partial"]:
            raise SystemExit("Results are partial; nothing was recorded. Rerun when indexing ends.")
        by_day: dict[str, int] = {}
        for match in matches:
            day = match["locator"].get("sensing_time", "")[:10]
            by_day[day] = by_day.get(day, 0) + 1
        per_day = ", ".join(f"{day}: {count}" for day, count in sorted(by_day.items()))
        print(f"Matches per day: {per_day}")
        picture = args.scope_file.with_name("matches.json")
        picture.write_text(
            json.dumps(
                {"query": query["locator"], "matches": [m["locator"] for m in matches]}, indent=1
            ),
            encoding="utf-8",
        )
        print(f"Wrote {picture}")

        # 4. Record the finding, citing the query chip and its matches.
        draft = ArtifactDraft(
            kind="observation",
            title=f"Chips similar to {describe(query['locator'])}",
            summary=(
                f"The {len(matches)} chips closest to the example chip in Clay embedding space,"
                f" over {len(days)} days. Matches per day: {per_day}."
            ),
            source=Source(name="similar-chips-tour", version="1"),
            confidence=0.5,
            finding="Closest chips: " + "; ".join(describe(m["locator"]) for m in matches) + ".",
            evidence=[
                EvidenceRef(uri=f"retrieval://{corpus}/{chip_id}", role=role)
                for chip_id, role in [(query["artifact_id"], "query")]
                + [(m["artifact_id"], "match") for m in matches]
            ],
            limitations=["Embedding similarity, not a validated classification."],
            project_id=scope.get("project_id", "default"),
            geometry={
                "type": "Point",
                "coordinates": [query["locator"]["center_lon"], query["locator"]["center_lat"]],
            },
        )
        published = await call(
            session,
            "gkb_publish",
            {
                "markdown": draft.render(),
                "idempotency_key": f"similar-chips-tour-{draft.artifact_id}",
                "publication_requested": True,
            },
        )
        await call(
            session, "gkb_get_artifact", {"artifact_id": published["receipt"]["artifact_id"]}
        )
        print(f"\nOpen the finding: http://127.0.0.1:3101{published['viewer_link']}")


if __name__ == "__main__":
    asyncio.run(main())
