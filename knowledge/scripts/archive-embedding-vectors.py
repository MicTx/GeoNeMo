#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate a private neutral export; --run writes a new pinned Parquet archive.

One archive captures one historical owner/project/space. No backend adapter,
network call, model or GPU is used; this does not provision or build an index.
"""

import argparse
import json
from pathlib import Path

from geonemo.knowledge.embedding_retrieval.archive import convert_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument(
        "--index-type",
        choices=["FLAT"],
        help="Explicit CPU exact serving for 1024..250000 2048D originals; defaults unchanged.",
    )
    parser.add_argument(
        "--shared",
        action="store_true",
        help=(
            "Operator attests this unowned historical group was already shared. "
            "Missing owners never imply public visibility without this explicit option."
        ),
    )
    args = parser.parse_args()
    print(
        json.dumps(
            convert_archive(
                args.source,
                args.output,
                run=args.run,
                shared=args.shared,
                index_type=args.index_type,
            )
        )
    )


if __name__ == "__main__":
    main()
