#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify supplemental licenses against their installed and locked packages."""

import hashlib
import importlib.metadata
import sys
import tomllib
from pathlib import Path

PACKAGES = {
    "opentelemetry-util-http": {
        "version": "0.65b0",
        "wheel_sha256": "7553b606f963097cb190536dc30556cce85090692e471a422fff30ca29b04348",
        "license_sha256": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    },
    "ngcsdk": {
        "version": "4.36.6",
        "wheel_sha256": "8cf4ce3bd071b3d2e24d40f2c66abc2c2b49022b53d400a2eb9fe6018fe3f343",
        "license_sha256": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    },
    "nvidia-ml-py": {
        "version": "13.610.43",
        "wheel_sha256": "f13c72698edef492f985cc225f14faafe68ae065a2e407f45bdf6f4b9b43fde8",
        "notices": {
            "PYNVML-NOTICE": "4301ef224f42c6de47aa65fbf172f4006891c7ddc333c824dd9ee254453cd38a",
            "EXAMPLE-NOTICE": "0eefa00ae8d0594914aa05f17eca2e20270b986d93e4751d858ea5dee3598085",
            "README.md": "5a1a2a78bc823e8ad8577eba2fc70a5f4851a649d43d86a2eb19ce6ccecd23b1",
        },
        "members": {
            "pynvml.py": "d3233c78cd3f17bda97850346eba30fa88f1d6b295cee90fa7ec1c6cbf291e5b",
            "example.py": "7b07bd97cafda3172c81fb009f4d2939a1b45cc608133c6d75d2ad57fd135308",
        },
    },
}


def verify(lock_path: Path, notice_root: Path) -> None:
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    for name, expected in PACKAGES.items():
        packages = [package for package in lock["package"] if package["name"] == name]
        if len(packages) != 1 or packages[0]["version"] != expected["version"]:
            raise ValueError(f"{name} lock version differs from reviewed notice")
        wheels = packages[0].get("wheels", [])
        if len(wheels) != 1 or wheels[0].get("hash") != f"sha256:{expected['wheel_sha256']}":
            raise ValueError(f"{name} wheel differs from reviewed notice")
        if importlib.metadata.version(name) != expected["version"]:
            raise ValueError(f"installed {name} version differs from reviewed notice")
        notice_dir = notice_root / name
        if "notices" in expected:
            for filename, digest in expected["notices"].items():
                if hashlib.sha256((notice_dir / filename).read_bytes()).hexdigest() != digest:
                    raise ValueError(f"{name} notice or provenance differs: {filename}")
            distribution = importlib.metadata.distribution(name)
            for filename, digest in expected["members"].items():
                installed_digest = hashlib.sha256(distribution.locate_file(filename).read_bytes())
                if installed_digest.hexdigest() != digest:
                    raise ValueError(f"{name} installed member differs: {filename}")
            continue
        license_digest = hashlib.sha256((notice_dir / "LICENSE").read_bytes()).hexdigest()
        if license_digest != expected["license_sha256"]:
            raise ValueError(f"{name} source license differs from reviewed notice")
        if not (notice_dir / "README.md").is_file():
            raise ValueError(f"{name} license provenance is missing")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: verify_dependency_notices.py LOCK NOTICE_ROOT")
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
