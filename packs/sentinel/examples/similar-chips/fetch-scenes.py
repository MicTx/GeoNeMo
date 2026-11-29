#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download clear Sentinel-2 L2A scenes of one tile over a range of days.

    fetch-scenes.py OUT_DIR [--tile 11SLT] [--start 2026-10-04] [--end 2026-10-24]
                            [--max-cloud 1] [--max-nodata 10] [--list]

The defaults fetch five scenes of the ports of Los Angeles and Long Beach, five days
apart. The scenes come from the public Sentinel-2 archive on Google Cloud Storage, which
needs no account. Only the files the pipeline reads are fetched: the metadata and the ten
Clay bands, about 600 MB per scene. A file that is already complete is not fetched again.

Python's standard library is enough to run it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "gcp-public-data-sentinel-2"
LIST_URL = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
FILE_URL = f"https://storage.googleapis.com/{BUCKET}/"
BANDS_10M = ("B02", "B03", "B04", "B08")
BANDS_20M = ("B05", "B06", "B07", "B8A", "B11", "B12")
SKIPPED = ("/QI_DATA/", "/HTML/", "/rep_info/", "/R60m/")


def get(url: str, **query: str) -> bytes:
    if query:
        url += "?" + urllib.parse.urlencode(query)
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - fixed https host
        return response.read()


def listing(prefix: str, delimiter: str | None = None) -> tuple[list[dict], list[str]]:
    """All objects and sub-prefixes under a prefix."""
    items, prefixes, token = [], [], ""
    while True:
        query = {"prefix": prefix, "maxResults": "1000", "pageToken": token}
        if delimiter:
            query["delimiter"] = delimiter
        page = json.loads(get(LIST_URL, **query))
        items += page.get("items", [])
        prefixes += page.get("prefixes", [])
        token = page.get("nextPageToken", "")
        if not token:
            return items, prefixes


def wanted(name: str) -> bool:
    """True for the metadata and the ten bands the pipeline reads."""
    if any(part in name for part in SKIPPED):
        return False
    if not name.endswith(".jp2"):
        return True
    band, resolution = name[:-4].rsplit("_", 2)[-2:]
    return (resolution == "10m" and band in BANDS_10M) or (
        resolution == "20m" and band in BANDS_20M
    )


def metadata_value(xml: str, tag: str) -> float:
    found = re.search(rf"<{tag}>([^<]+)<", xml)
    return float(found.group(1)) if found else 100.0


def scenes(tile: str, start: dt.date, end: dt.date) -> list[str]:
    """Product prefixes of the tile sensed in the range, newest processing of each."""
    zone, band, square = tile[:2], tile[2], tile[3:]
    root = f"L2/tiles/{int(zone)}/{band}/{square}/"
    months = {
        (start + dt.timedelta(days=n)).strftime("%Y%m") for n in range((end - start).days + 1)
    }
    latest: dict[str, str] = {}
    for month in sorted(months):
        for satellite in ("S2A", "S2B", "S2C", "S2D"):
            _, prefixes = listing(f"{root}{satellite}_MSIL2A_{month}", "/")
            for prefix in prefixes:
                name = prefix.rstrip("/").rsplit("/", 1)[-1]
                sensed = dt.datetime.strptime(name.split("_")[2][:8], "%Y%m%d").date()
                if start <= sensed <= end:
                    key = "_".join(name.split("_")[:6])  # without the processing time
                    latest[key] = max(latest.get(key, ""), prefix)
    return sorted(latest.values(), key=lambda prefix: prefix.split("_MSIL2A_")[1])


def download(item: dict, target: Path) -> int:
    size = int(item["size"])
    if target.is_file() and target.stat().st_size == size:
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(get(FILE_URL + urllib.parse.quote(item["name"])))
    if partial.stat().st_size != size:
        raise SystemExit(f"incomplete download: {item['name']}")
    partial.replace(target)
    return size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out_dir", type=Path, help="folder that receives the .SAFE products")
    parser.add_argument("--tile", default="11SLT", help="Sentinel-2 tile (default: 11SLT)")
    parser.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2026, 10, 4))
    parser.add_argument("--end", type=dt.date.fromisoformat, default=dt.date(2026, 10, 24))
    parser.add_argument("--max-cloud", type=float, default=1.0, help="percent of cloud allowed")
    parser.add_argument(
        "--max-nodata", type=float, default=10.0, help="percent of the tile uncovered"
    )
    parser.add_argument("--list", action="store_true", help="list the scenes without downloading")
    args = parser.parse_args()
    if not re.fullmatch(r"\d{2}[C-X][A-Z]{2}", args.tile) or args.end < args.start:
        parser.error("give a tile such as 11SLT and a start date not after the end date")

    chosen = []
    for prefix in scenes(args.tile, args.start, args.end):
        name = prefix.rstrip("/").rsplit("/", 1)[-1]
        xml = get(FILE_URL + prefix + "MTD_MSIL2A.xml").decode()
        cloud = metadata_value(xml, "Cloud_Coverage_Assessment")
        nodata = metadata_value(xml, "NODATA_PIXEL_PERCENTAGE")
        keep = cloud <= args.max_cloud and nodata <= args.max_nodata
        why = (
            ""
            if keep
            else "  over the limit:"
            + "".join(
                f" {label} {limit:g}%"
                for label, value, limit in (
                    ("cloud", cloud, args.max_cloud),
                    ("uncovered", nodata, args.max_nodata),
                )
                if value > limit
            )
        )
        print(
            f"{'fetch' if keep else 'skip '}  {name}  cloud {cloud:.1f}%"
            f"  uncovered {nodata:.1f}%{why}"
        )
        if keep:
            chosen.append(prefix)
    if not chosen:
        raise SystemExit("no scene passes; widen the dates or raise --max-cloud")
    if args.list:
        return

    for prefix in chosen:
        name = prefix.rstrip("/").rsplit("/", 1)[-1]
        items = [item for item in listing(prefix)[0] if wanted(item["name"])]
        targets = [args.out_dir / name / item["name"][len(prefix) :] for item in items]
        with ThreadPoolExecutor(max_workers=8) as pool:
            fetched = sum(pool.map(download, items, targets))
        print(f"{name}: {len(items)} files, {fetched / 1e6:.0f} MB fetched", file=sys.stderr)
    print(f"{len(chosen)} scenes in {args.out_dir}")


if __name__ == "__main__":
    main()
