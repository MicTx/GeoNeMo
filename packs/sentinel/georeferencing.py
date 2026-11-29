# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict Sentinel-1 SAFE measurement-to-annotation association.

The SAFE manifest is the authority for associations.  Filenames are useful only
for consistency checks and must never be used to guess an annotation.
"""

from __future__ import annotations

import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from .annotation import MAX_ANNOTATION_BYTES, parse_s1_annotation_gcps
from .state import safe_relative_path

_MAX_MANIFEST_BYTES = 32 * 1024 * 1024
_MAX_XML_ELEMENTS = 500_000
_MAX_XML_DEPTH = 64
_S1_NAME = re.compile(
    r"^s1[a-z0-9]+-(?P<swath>[a-z0-9]+)-[^-]+-(?P<polarization>vv|vh|hh|hv)-",
    re.IGNORECASE,
)


class Sentinel1GeoreferencingError(ValueError):
    """Raised when SAFE georeferencing metadata is absent, unsafe, or inconsistent."""


@dataclass(frozen=True, slots=True)
class Sentinel1AnnotationAssociation:
    """An authoritative manifest association and its validated image metadata."""

    measurement_path: str
    annotation_path: str
    measurement_data_object_id: str
    annotation_data_object_id: str
    width: int | None
    height: int | None
    polarization: str | None
    swath: str | None
    mode: str | None


def _local_name(value: str) -> str:
    return value.rsplit("}", 1)[-1]


def _attribute(element: ElementTree.Element, name: str) -> str | None:
    for key, value in element.attrib.items():
        if _local_name(key) == name:
            return value
    return None


def _safe_href(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
        raise Sentinel1GeoreferencingError(f"SAFE manifest contains unsafe href: {value!r}")
    decoded = unquote(parsed.path)
    if decoded.startswith("./"):
        decoded = decoded[2:]
    if not decoded or "\\" in decoded:
        raise Sentinel1GeoreferencingError(f"SAFE manifest contains unsafe href: {value!r}")
    try:
        return safe_relative_path(decoded).as_posix()
    except Exception as exc:
        raise Sentinel1GeoreferencingError(
            f"SAFE manifest contains unsafe href: {value!r}"
        ) from exc


def _safe_root(product_root: str | Path, *, require_safe_suffix: bool = True) -> Path:
    requested = Path(product_root)
    if requested.is_symlink():
        raise Sentinel1GeoreferencingError("Sentinel SAFE root may not be a symbolic link")
    try:
        root = requested.resolve(strict=True)
    except OSError as exc:
        raise Sentinel1GeoreferencingError("Sentinel SAFE root is missing") from exc
    if not root.is_dir() or (require_safe_suffix and not root.name.casefold().endswith(".safe")):
        raise Sentinel1GeoreferencingError("Sentinel SAFE root must be a .SAFE directory")
    return root


def _safe_file(root: Path, relative_path: str) -> Path:
    try:
        relative = safe_relative_path(relative_path)
    except Exception as exc:
        raise Sentinel1GeoreferencingError(
            f"unsafe Sentinel SAFE relative path: {relative_path!r}"
        ) from exc
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        try:
            mode = cursor.lstat().st_mode
        except OSError as exc:
            raise Sentinel1GeoreferencingError(
                f"Sentinel SAFE file is missing: {relative.as_posix()}"
            ) from exc
        if stat.S_ISLNK(mode):
            raise Sentinel1GeoreferencingError(
                f"Sentinel SAFE path may not contain symbolic links: {relative.as_posix()}"
            )
    if not stat.S_ISREG(cursor.stat().st_mode):
        raise Sentinel1GeoreferencingError(
            f"Sentinel SAFE path must be a regular file: {relative.as_posix()}"
        )
    try:
        cursor.resolve(strict=True).relative_to(root)
    except (OSError, ValueError) as exc:
        raise Sentinel1GeoreferencingError(
            f"Sentinel SAFE path escapes the product root: {relative.as_posix()}"
        ) from exc
    return cursor


def _parse_xml(path: Path, *, root: Path, maximum_bytes: int) -> ElementTree.Element:
    relative = path.relative_to(root).as_posix()
    size = path.stat().st_size
    if size > maximum_bytes:
        raise Sentinel1GeoreferencingError(f"Sentinel XML exceeds the size limit: {relative}")
    payload = path.read_bytes()
    folded = payload.upper()
    if b"<!DOCTYPE" in folded or b"<!ENTITY" in folded:
        raise Sentinel1GeoreferencingError(f"Sentinel XML may not contain DTDs: {relative}")
    try:
        parsed = ElementTree.fromstring(payload)
    except ElementTree.ParseError as exc:
        raise Sentinel1GeoreferencingError(f"invalid Sentinel XML: {relative}") from exc
    count = 0
    stack: list[tuple[ElementTree.Element, int]] = [(parsed, 1)]
    while stack:
        element, depth = stack.pop()
        count += 1
        if count > _MAX_XML_ELEMENTS or depth > _MAX_XML_DEPTH:
            raise Sentinel1GeoreferencingError(f"Sentinel XML is too complex: {relative}")
        stack.extend((child, depth + 1) for child in element)
    return parsed


def _data_objects(manifest: ElementTree.Element) -> dict[str, str]:
    objects: dict[str, str] = {}
    paths: dict[str, str] = {}
    for element in manifest.iter():
        if _local_name(element.tag) != "dataObject":
            continue
        object_id = _attribute(element, "ID")
        locations = [
            descendant
            for descendant in element.iter()
            if _local_name(descendant.tag) == "fileLocation"
        ]
        if not object_id or len(locations) != 1:
            raise Sentinel1GeoreferencingError(
                "every SAFE dataObject must have an ID and exactly one fileLocation"
            )
        href = _attribute(locations[0], "href")
        if href is None:
            raise Sentinel1GeoreferencingError("SAFE fileLocation is missing href")
        path = _safe_href(href)
        if object_id in objects:
            raise Sentinel1GeoreferencingError(f"duplicate SAFE dataObject ID: {object_id}")
        if path in paths:
            raise Sentinel1GeoreferencingError(f"duplicate SAFE dataObject path: {path}")
        objects[object_id] = path
        paths[path] = object_id
    return objects


def _metadata_pointers(manifest: ElementTree.Element) -> dict[str, tuple[str, ...]]:
    pointers: dict[str, tuple[str, ...]] = {}
    for element in manifest.iter():
        if _local_name(element.tag) != "metadataObject":
            continue
        metadata_id = _attribute(element, "ID")
        if not metadata_id:
            raise Sentinel1GeoreferencingError("SAFE metadataObject is missing ID")
        if metadata_id in pointers:
            raise Sentinel1GeoreferencingError(f"duplicate SAFE metadataObject ID: {metadata_id}")
        references = tuple(
            reference
            for descendant in element.iter()
            if _local_name(descendant.tag) == "dataObjectPointer"
            and (reference := _attribute(descendant, "dataObjectID")) is not None
        )
        pointers[metadata_id] = references
    return pointers


def _content_links(manifest: ElementTree.Element) -> dict[str, set[str]]:
    links: dict[str, set[str]] = {}
    for unit in manifest.iter():
        if _local_name(unit.tag) != "contentUnit":
            continue
        data_ids = {
            reference
            for child in unit
            if _local_name(child.tag) == "dataObjectPointer"
            and (reference := _attribute(child, "dataObjectID")) is not None
        }
        metadata_ids = (_attribute(unit, "dmdID") or "").split()
        for data_id in data_ids:
            links.setdefault(data_id, set()).update(metadata_ids)
    return links


def _annotation_metadata(
    root: Path, annotation_path: str
) -> tuple[int | None, int | None, str | None, str | None, str | None]:
    path = _safe_file(root, annotation_path)
    xml = _parse_xml(path, root=root, maximum_bytes=MAX_ANNOTATION_BYTES)

    def text_below(parent_name: str, child_name: str) -> str | None:
        for parent in xml.iter():
            if _local_name(parent.tag) != parent_name:
                continue
            for child in parent.iter():
                if _local_name(child.tag) == child_name and child.text and child.text.strip():
                    return child.text.strip()
        return None

    def positive_integer(name: str) -> int | None:
        value = text_below("imageInformation", name)
        if value is None:
            return None
        try:
            parsed = int(value)
        except ValueError as exc:
            raise Sentinel1GeoreferencingError(
                f"invalid {name} in Sentinel annotation: {annotation_path}"
            ) from exc
        if parsed <= 0:
            raise Sentinel1GeoreferencingError(
                f"invalid {name} in Sentinel annotation: {annotation_path}"
            )
        return parsed

    return (
        positive_integer("numberOfSamples"),
        positive_integer("numberOfLines"),
        text_below("adsHeader", "polarisation"),
        text_below("adsHeader", "swath"),
        text_below("adsHeader", "mode"),
    )


def _validate_filename_metadata(
    measurement_path: str,
    *,
    polarization: str | None,
    swath: str | None,
) -> None:
    match = _S1_NAME.match(PurePosixPath(measurement_path).name)
    if match is None:
        return
    filename_polarization = match.group("polarization").upper()
    filename_swath = match.group("swath").upper()
    if polarization is not None and polarization.upper() != filename_polarization:
        raise Sentinel1GeoreferencingError(
            f"measurement and annotation polarization mismatch: {measurement_path}"
        )
    if swath is not None and swath.upper() != filename_swath:
        raise Sentinel1GeoreferencingError(
            f"measurement and annotation swath mismatch: {measurement_path}"
        )


def _validate_raster_dimensions(
    root: Path,
    measurement_path: str,
    *,
    width: int | None,
    height: int | None,
) -> tuple[int | None, int | None]:
    if width is None and height is None:
        return None, None
    path = _safe_file(root, measurement_path)
    try:
        import rasterio

        with rasterio.open(path) as dataset:
            actual_width = dataset.width
            actual_height = dataset.height
    except Exception as exc:
        raise Sentinel1GeoreferencingError(
            f"could not validate Sentinel measurement dimensions: {measurement_path}"
        ) from exc
    if width is not None and width != actual_width:
        raise Sentinel1GeoreferencingError(
            f"measurement and annotation width mismatch: {measurement_path}"
        )
    if height is not None and height != actual_height:
        raise Sentinel1GeoreferencingError(
            f"measurement and annotation height mismatch: {measurement_path}"
        )
    return actual_width, actual_height


def associate_s1_measurements(
    product_root: str | Path,
    measurement_paths: Iterable[str] | None = None,
    *,
    validate_raster_dimensions: bool = True,
    require_safe_suffix: bool = True,
) -> tuple[Sentinel1AnnotationAssociation, ...]:
    """Resolve measurements to exactly one annotation using ``manifest.safe``.

    When ``measurement_paths`` is omitted, every measurement TIFF declared by
    the manifest is resolved.  All returned paths are POSIX paths relative to
    the SAFE root.  Missing, ambiguous, mismatched, or unsafe inputs fail closed.
    """

    root = _safe_root(product_root, require_safe_suffix=require_safe_suffix)
    manifest_path = _safe_file(root, "manifest.safe")
    manifest = _parse_xml(manifest_path, root=root, maximum_bytes=_MAX_MANIFEST_BYTES)
    objects = _data_objects(manifest)
    object_ids_by_path = {path: object_id for object_id, path in objects.items()}
    metadata = _metadata_pointers(manifest)
    links = _content_links(manifest)

    if measurement_paths is None:
        requested = sorted(
            path
            for path in object_ids_by_path
            if path.casefold().startswith("measurement/")
            and path.casefold().endswith((".tif", ".tiff"))
        )
    else:
        requested = []
        seen: set[str] = set()
        for value in measurement_paths:
            try:
                path = safe_relative_path(value).as_posix()
            except Exception as exc:
                raise Sentinel1GeoreferencingError(
                    f"unsafe Sentinel measurement path: {value!r}"
                ) from exc
            if path in seen:
                raise Sentinel1GeoreferencingError(f"duplicate Sentinel measurement: {path}")
            seen.add(path)
            requested.append(path)
        requested.sort()
    if not requested:
        raise Sentinel1GeoreferencingError("Sentinel SAFE contains no requested measurements")

    associations: list[Sentinel1AnnotationAssociation] = []
    for measurement_path in requested:
        measurement_id = object_ids_by_path.get(measurement_path)
        if measurement_id is None:
            raise Sentinel1GeoreferencingError(
                f"measurement is not declared by manifest.safe: {measurement_path}"
            )
        _safe_file(root, measurement_path)
        annotation_ids: set[str] = set()
        for metadata_id in links.get(measurement_id, set()):
            if metadata_id not in metadata:
                raise Sentinel1GeoreferencingError(
                    f"contentUnit references unknown metadataObject: {metadata_id}"
                )
            for data_id in metadata[metadata_id]:
                path = objects.get(data_id)
                if path is None:
                    raise Sentinel1GeoreferencingError(
                        f"metadataObject references unknown dataObject: {data_id}"
                    )
                lowered = path.casefold()
                if (
                    lowered.startswith("annotation/")
                    and lowered.endswith(".xml")
                    and len(PurePosixPath(path).parts) == 2
                ):
                    annotation_ids.add(data_id)
        if len(annotation_ids) != 1:
            qualifier = "no" if not annotation_ids else "multiple"
            raise Sentinel1GeoreferencingError(
                f"measurement has {qualifier} manifest-linked annotations: {measurement_path}"
            )
        annotation_id = next(iter(annotation_ids))
        annotation_path = objects[annotation_id]
        width, height, polarization, swath, mode = _annotation_metadata(root, annotation_path)
        _validate_filename_metadata(
            measurement_path,
            polarization=polarization,
            swath=swath,
        )
        raster_width: int | None = width
        raster_height: int | None = height
        if validate_raster_dimensions:
            raster_width, raster_height = _validate_raster_dimensions(
                root,
                measurement_path,
                width=width,
                height=height,
            )
        try:
            parse_s1_annotation_gcps(
                _safe_file(root, annotation_path),
                raster_width=raster_width,
                raster_height=raster_height,
            )
        except (OSError, ValueError) as exc:
            raise Sentinel1GeoreferencingError(
                f"Sentinel annotation has no usable geolocation grid: {annotation_path}"
            ) from exc
        associations.append(
            Sentinel1AnnotationAssociation(
                measurement_path=measurement_path,
                annotation_path=annotation_path,
                measurement_data_object_id=measurement_id,
                annotation_data_object_id=annotation_id,
                width=width,
                height=height,
                polarization=polarization.upper() if polarization else None,
                swath=swath.upper() if swath else None,
                mode=mode.upper() if mode else None,
            )
        )
    return tuple(associations)
