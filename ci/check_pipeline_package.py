# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check that Clay metadata distributions retain their source notices."""

import tarfile
import tomllib
import zipfile
from pathlib import Path

DATA = Path("data")
FILES = ("clay_metadata.yaml", "CLAY-LICENSE", "CLAY-NOTICE.md")


def check_files(names, read):
    for name in FILES:
        suffix = f"/data/{name}"
        matches = [path for path in names if path.endswith(suffix)]
        if len(matches) != 1 or read(matches[0]) != (DATA / name).read_bytes():
            raise ValueError(f"Missing, duplicated, or mismatched package data: {name}")


def main():
    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    stem = f"{project['name'].replace('-', '_')}-{project['version']}"
    wheels = list(Path("dist").glob(f"{stem}-*.whl"))
    sdists = list(Path("dist").glob(f"{stem}.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise ValueError("Expected one current pipeline wheel and source distribution")
    with zipfile.ZipFile(wheels[0]) as wheel:
        check_files(wheel.namelist(), wheel.read)
    with tarfile.open(sdists[0], "r:gz") as sdist:
        members = [member for member in sdist.getmembers() if member.isfile()]
        files = {member.name: member for member in members}

        def read(name):
            with sdist.extractfile(files[name]) as stream:
                return stream.read()

        check_files([member.name for member in members], read)


if __name__ == "__main__":
    main()
