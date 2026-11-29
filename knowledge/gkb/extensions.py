# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned, versioned JSON Schema registry for namespaced GKB extensions.

The service loads data files only.  It never imports Skills packages or their
tool code, which keeps the GKB contribution boundary deterministic and makes a
schema promotion an explicit service deployment decision.

Each part pins its own schemas in a ``manifest.yaml`` beside them (decision P68): the
toolkit's in ``knowledge/gkb/extensions/``, a pack's in the pack, which registers the
folder with ``PartRegistry.add_gkb_extensions``. The runtime loads the deployment's registry
folder (``extension_registry_root``) and then every loaded part's manifest. The server image
assembles its registry folder from the toolkit's and the parts' (``assemble``), so it keeps
one manifest that lists them all.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator

from geonemo.core.parts import environment_parts, load_parts

MANIFEST = "manifest.yaml"
REGISTRY_VERSION = "1.0"


def _digest(document: dict[str, Any]) -> str:
    """The SHA-256 of a schema's canonical compact JSON, which manifests pin."""
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_manifest(directory: str | Path) -> list[dict[str, Any]]:
    """The entries of the extension manifest in ``directory``."""
    path = Path(directory) / MANIFEST
    manifest = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if str(manifest.get("schema_registry")) != REGISTRY_VERSION:
        raise ValueError("extension manifest requires schema_registry: '1.0'")
    entries = manifest.get("extensions") or []
    if not isinstance(entries, list):
        raise ValueError("extension manifest extensions must be a list")
    if not all(isinstance(entry, dict) for entry in entries):
        raise ValueError("each extension manifest entry must be a mapping")
    return entries


def _schema_path(directory: Path, entry: dict[str, Any]) -> Path:
    """The entry's schema file, which must be inside the manifest's folder."""
    path = (directory / str(entry.get("schema") or "")).resolve()
    try:
        path.relative_to(directory.resolve())
    except ValueError as exc:
        raise ValueError("extension schema path escapes registry root") from exc
    return path


@dataclass(frozen=True)
class ExtensionValidation:
    namespace: str
    status: str
    version: str | None = None
    message: str = ""

    def to_dict(self) -> dict[str, str | None]:
        return {
            "namespace": self.namespace,
            "status": self.status,
            "version": self.version,
            "message": self.message,
        }


@dataclass(frozen=True)
class ExtensionSchema:
    namespace: str
    version: str
    document: dict[str, Any]
    sha256: str


@dataclass
class ExtensionSchemaRegistry:
    """Validate known extensions against service-pinned JSON Schemas."""

    _schemas: dict[str, ExtensionSchema] = field(default_factory=dict)
    # The loaded parts' semantic validators. The runtime sets them from its own part
    # registry; otherwise they come from the parts list in the environment.
    part_validators: tuple[tuple[frozenset[str], Any], ...] | None = None

    def register_schema(
        self,
        *,
        namespace: str,
        version: str,
        document: dict[str, Any],
        expected_sha256: str | None = None,
    ) -> None:
        if not namespace or "/" not in namespace:
            raise ValueError("extension schema requires a namespaced identifier")
        if not version.strip():
            raise ValueError("extension schema version is required")
        if namespace in self._schemas:
            raise ValueError(f"duplicate extension schema: {namespace}")
        Draft202012Validator.check_schema(document)
        digest = _digest(document)
        if expected_sha256 and digest != expected_sha256:
            raise ValueError(
                f"extension schema digest mismatch for {namespace}: "
                f"expected {expected_sha256}, got {digest}"
            )
        self._schemas[namespace] = ExtensionSchema(
            namespace=namespace,
            version=version,
            document=document,
            sha256=digest,
        )

    def namespaces(self) -> tuple[str, ...]:
        return tuple(sorted(self._schemas))

    def describe(self) -> list[dict[str, str]]:
        return [
            {
                "namespace": item.namespace,
                "version": item.version,
                "sha256": item.sha256,
            }
            for item in sorted(self._schemas.values(), key=lambda item: item.namespace)
        ]

    def inspect(self, extensions: dict[str, Any] | None) -> list[ExtensionValidation]:
        results: list[ExtensionValidation] = []
        for namespace, value in sorted((extensions or {}).items()):
            registered = self._schemas.get(namespace)
            if registered is None:
                results.append(ExtensionValidation(namespace, "unverified"))
                continue
            errors = sorted(
                Draft202012Validator(registered.document).iter_errors(value),
                key=lambda error: tuple(str(part) for part in error.absolute_path),
            )
            if errors:
                error = errors[0]
                location = ".".join(str(part) for part in error.absolute_path)
                message = f"{location}: {error.message}" if location else error.message
                results.append(
                    ExtensionValidation(
                        namespace,
                        "invalid",
                        registered.version,
                        message,
                    )
                )
            else:
                results.append(ExtensionValidation(namespace, "valid", registered.version))
        # Parts check their own extensions beyond the JSON schemas (the maritime pack's
        # Ship extensions, for example).
        validators = self.part_validators
        if validators is None:
            validators = tuple(environment_parts().extension_validators)
        for namespaces, validate in validators:
            try:
                validate(extensions or {})
            except (ValueError, TypeError, KeyError) as exc:
                results = [
                    ExtensionValidation(item.namespace, "invalid", item.version, str(exc))
                    if item.namespace in namespaces
                    else item
                    for item in results
                ]
        return results

    def validate(self, extensions: dict[str, Any] | None) -> None:
        invalid = [item for item in self.inspect(extensions) if item.status == "invalid"]
        if invalid:
            details = "; ".join(f"{item.namespace}: {item.message}" for item in invalid)
            raise ValueError(f"invalid recognized extension: {details}")

    def load_manifest(self, directory: str | Path) -> None:
        """Register every schema the manifest in ``directory`` pins.

        The server image's registry folder repeats its parts' entries (``assemble``), so an
        entry another manifest already registered with the same version and digest counts
        once. Any other repeat is refused.
        """
        path = Path(directory)
        seen: set[str] = set()
        for entry in read_manifest(path):
            namespace = str(entry.get("namespace") or "")
            version = str(entry.get("version") or "")
            document = json.loads(_schema_path(path, entry).read_text(encoding="utf-8"))
            expected = str(entry.get("sha256") or "") or None
            if expected is None:
                raise ValueError(f"GKB extension manifest entry {namespace!r} pins no sha256")
            registered = self._schemas.get(namespace)
            if (
                namespace not in seen
                and registered is not None
                and registered.version == version
                and registered.sha256 == _digest(document)
                and expected in (None, registered.sha256)
            ):
                seen.add(namespace)
                continue
            seen.add(namespace)
            self.register_schema(
                namespace=namespace,
                version=version,
                document=document,
                expected_sha256=expected,
            )

    def load_manifests(self, directories: Iterable[str | Path]) -> None:
        """Register the schemas of each part's manifest folder, in order."""
        for directory in directories:
            self.load_manifest(directory)

    @classmethod
    def from_directory(
        cls, root: str | Path | None, *, parts: Iterable[str | Path] = ()
    ) -> ExtensionSchemaRegistry:
        """The registry folder ``root``, then each part's manifest folder in ``parts``.

        A missing ``root``, or one without a manifest, adds nothing. A part's folder must
        have a manifest.
        """
        registry = cls()
        if root is not None and (Path(root) / MANIFEST).is_file():
            registry.load_manifest(root)
        registry.load_manifests(parts)
        return registry


def assemble(target: str | Path, directories: Iterable[str | Path]) -> None:
    """Add the schemas and entries of each manifest folder in ``directories`` to ``target``.

    ``target`` already holds a manifest, such as the toolkit's. The result is one folder with
    one manifest that lists every entry, as the server image's ``/app/extensions`` has
    always been (P68). Schema files keep their bytes, each part's schemas must sit beside its
    manifest, and a namespace may appear only once.
    """
    target = Path(target)
    entries = read_manifest(target)
    namespaces = {str(entry.get("namespace") or "") for entry in entries}
    for directory in map(Path, directories):
        for entry in read_manifest(directory):
            name = str(entry.get("schema") or "")
            namespace = str(entry.get("namespace") or "")
            if not name or Path(name).name != name:
                raise ValueError(f"extension schema {name!r} must sit beside its manifest")
            if namespace in namespaces:
                raise ValueError(f"duplicate extension schema: {namespace}")
            source = _schema_path(directory, entry)
            destination = target / name
            if destination.exists() and destination.read_bytes() != source.read_bytes():
                raise ValueError(f"two extension schemas are named {name}")
            shutil.copyfile(source, destination)
            entries.append(entry)
            namespaces.add(namespace)
    document = {"schema_registry": REGISTRY_VERSION, "extensions": entries}
    (target / MANIFEST).write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    # Check every digest and schema of the result before an image ships it.
    ExtensionSchemaRegistry.from_directory(target)


def assemble_parts(target: str | Path) -> None:
    """Add every loaded part's schemas to ``target``, as the server image does (P68)."""
    assemble(target, load_parts().gkb_extensions)


# Kept as a source-compatible type alias for the migrated sink implementation.
ExtensionValidatorRegistry = ExtensionSchemaRegistry
