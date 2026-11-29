# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""L1B discovery and isolated archive materialization; unverified geometry is refused."""

from __future__ import annotations

import re
import tarfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from cugeo.pipeline.chipper import ChipSpec
from cugeo.pipeline.safe import ProductCapabilityError, SafeProductError, read_xml, required_text, sensing_timestamp

_GR_TAR = re.compile(r"_L1B_GR_.*\.tar$")


class L1bProductError(SafeProductError):
    """Invalid L1B archive or identity metadata."""

    code = "invalid_l1b_product"


class L1bGeometryError(ProductCapabilityError):
    """L1B sensor pixels lack a verified mapping to georeferenced, registered chips."""

    code = "unverified_l1b_geometry"


@dataclass(frozen=True)
class L1bGranule:
    """L1B identity with ownership of an isolated temporary extraction, if needed."""

    root: Path
    granule_id: str
    sensing_time: str
    _workspace: TemporaryDirectory | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_path(cls, path: str | Path) -> L1bGranule:
        source = Path(path).expanduser().resolve()
        workspace = None
        try:
            if is_l1b_granule_dir(source):
                root = source
            elif is_l1b_granule_tar(source):
                workspace = TemporaryDirectory(prefix="cugeo-pipeline-l1b-")
                root = _extract(source, Path(workspace.name))
            else:
                raise L1bProductError(f"Not an L1B granule: {source}")
            metadata = sorted(root.glob("*MTD_L1B_GR*.xml"))
            if len(metadata) != 1:
                raise L1bProductError(f"Expected one MTD_L1B_GR XML in {root}")
            document = read_xml(metadata[0])
            identity = required_text(document, "GRANULE_ID")
            sensing_time = required_text(document, "SENSING_TIME")
            sensing_timestamp(sensing_time)
            return cls(root, identity, sensing_time, workspace)
        except (SafeProductError, OSError, tarfile.TarError) as exc:
            if workspace is not None:
                workspace.cleanup()
            if isinstance(exc, L1bProductError):
                raise
            raise L1bProductError(f"Cannot materialize {source}: {exc}") from exc


def is_l1b_metadata(path: str | Path) -> bool:
    return Path(path).match("*MTD_L1B_GR*.xml")


def is_l1b_granule_tar(path: str | Path) -> bool:
    candidate = Path(path)
    return candidate.is_file() and bool(_GR_TAR.search(candidate.name))


def is_l1b_granule_dir(path: str | Path) -> bool:
    candidate = Path(path)
    return candidate.is_dir() and any(candidate.glob("*MTD_L1B_GR*.xml"))


def resolve_input_paths(path: str | Path) -> list[Path]:
    """Expand a corpus at most one UUID directory deep to L1B granule archives."""
    candidate = Path(path).expanduser().resolve()
    if is_l1b_granule_tar(candidate) or is_l1b_granule_dir(candidate) or not candidate.is_dir():
        return [candidate]
    try:
        archives = sorted(p for p in candidate.glob("*.tar") if is_l1b_granule_tar(p))
        archives += sorted(p for p in candidate.glob("*/*.tar") if is_l1b_granule_tar(p))
        return archives or [candidate]
    except OSError as exc:
        raise L1bProductError(f"Cannot list {candidate}: {exc}") from exc


def _extract(source: Path, workspace: Path) -> Path:
    root_name = source.stem
    with tarfile.open(source) as archive:
        members = archive.getmembers()
        seen = set()
        for member in members:
            name = PurePosixPath(member.name)
            if (
                name.is_absolute()
                or ".." in name.parts
                or not name.parts
                or name.parts[0] != root_name
                or not (member.isdir() or member.isfile())
                or name in seen
            ):
                raise L1bProductError(f"Invalid archive member {member.name!r} in {source}")
            seen.add(name)
        if not members:
            raise L1bProductError(f"Empty granule archive {source}")
        archive.extractall(workspace, members=members, filter="data")
    return workspace / root_name


def page_rows_for_l1b(path: str | Path, spec: ChipSpec | None = None) -> list[dict[str, object]] | None:
    """Return None for other inputs; refuse L1B before decode or vector-store writes."""
    if not (is_l1b_granule_tar(path) or is_l1b_granule_dir(path)):
        return None
    raise L1bGeometryError(f"L1B input {path} has no verified pixel-to-ground and inter-band registration model")
