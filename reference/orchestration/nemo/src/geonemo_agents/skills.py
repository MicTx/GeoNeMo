# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Progressive skill loading and fixed-allowlist script execution."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

EXPECTED_SKILLS = (
    "geonemo-agent-execution",
    "geonemo-imagery-discovery",
    "geonemo-change-analysis",
    "geonemo-gkb-research",
    "geonemo-gkb-publish",
    "geonemo-report-generation",
    "geonemo-ship-analysis",
    "geonemo-sentinel-1-vessel-detection",
    "geonemo-sentinel-2-vessel-detection",
    "geonemo-ship-knowledge",
)

_PROVIDER_REFERENCES = {
    "comparison": "references/vision-comparison-provider.md",
    "ship-detection": "references/ship-detector-provider.md",
}

_SCRIPT_GUARD = r'''"""Installed before an allowed one-shot script starts."""
import json
import os
import sys

_staging = os.path.realpath(os.environ["GEONEMO_SCRIPT_STAGING_ROOT"])
_read_roots = tuple(
    os.path.realpath(item)
    for item in json.loads(os.environ["GEONEMO_SCRIPT_READ_ROOTS"])
)


def _beneath(raw, roots):
    if isinstance(raw, int):
        return True
    try:
        path = os.path.realpath(os.fsdecode(raw))
    except (TypeError, ValueError, OSError):
        return False
    if path == "/dev/null":
        return True
    for root in roots:
        try:
            if os.path.commonpath((path, root)) == root:
                return True
        except ValueError:
            continue
    return False


def _audit(event, args):
    if event == "socket.__new__" or event.startswith("socket.connect"):
        raise PermissionError("network access is disabled for skill scripts")
    if event.startswith("subprocess.") or event in {"os.system", "os.posix_spawn"}:
        raise PermissionError("child processes are disabled for skill scripts")
    if event == "open":
        path = args[0]
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        writing = (
            isinstance(mode, str) and any(marker in mode for marker in "wax+")
        ) or (
            isinstance(flags, int)
            and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        )
        roots = (_staging,) if writing else (_staging, *_read_roots)
        if not _beneath(path, roots):
            raise PermissionError("filesystem access escaped the skill sandbox")


sys.addaudithook(_audit)
'''


@dataclass(frozen=True, slots=True)
class ScriptSpec:
    file_name: str
    subcommands: tuple[str, ...] = ()
    staging_subcommands: tuple[str, ...] = ()
    output_subcommands: tuple[str, ...] = ()


SCRIPT_ALLOWLIST: dict[str, dict[str, ScriptSpec]] = {
    "geonemo-sentinel-1-vessel-detection": {},
    "geonemo-sentinel-2-vessel-detection": {},
    "geonemo-ship-knowledge": {
        "build_regional_ship_report": ScriptSpec(
            "build_regional_ship_report.py", ("summarize", "build")
        ),
        "build_ship_observation": ScriptSpec(
            "build_ship_observation.py", ("build", "build-finding")
        ),
        "validate_ship_artifact": ScriptSpec(
            "validate_ship_artifact.py",
            ("validate", "validate-exact-read", "validate-commit-plan"),
        ),
        "build_ship_report": ScriptSpec("build_ship_report.py", ("build",)),
    },
    "geonemo-imagery-discovery": {
        "select_region_footprints": ScriptSpec(
            "select_region_footprints.py", ("bounds", "select")
        ),
        "analyze_bbox_overlap": ScriptSpec(
            "analyze_bbox_overlap.py", ("extent", "hotspots", "aligned-sets")
        ),
        "verify_raster_overlap": ScriptSpec(
            "verify_raster_overlap.py", ("verify",), ("verify",)
        ),
    },
    "geonemo-change-analysis": {
        "analyze_change": ScriptSpec(
            "analyze_change.py", ("analyze",), ("analyze",), ("analyze",)
        ),
    },
    "geonemo-gkb-research": {},
    "geonemo-gkb-publish": {
        "assess_measurements": ScriptSpec("assess_measurements.py", ("assess",)),
    },
    "geonemo-report-generation": {
        "render_report": ScriptSpec("render_report.py", ("render",), ("render",), ("render",)),
    },
    "geonemo-ship-analysis": {
        "ship_detection_pipeline": ScriptSpec(
            "ship_detection_pipeline.py",
            ("prepare", "finalize", "build-observation"),
            ("prepare",),
            ("prepare",),
        ),
        "validate_ship_artifact": ScriptSpec("validate_ship_artifact.py", ("validate",)),
        "build_ship_report": ScriptSpec("build_ship_report.py", ("build",)),
    },
}


class SkillError(RuntimeError):
    """A skill package or its deterministic script violated the runtime contract."""


@dataclass(frozen=True, slots=True)
class SkillDescriptor:
    name: str
    description: str


@dataclass(frozen=True, slots=True)
class ProviderProtocol:
    revision: str
    system_prompt: str
    response_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class SkillDefinition:
    descriptor: SkillDescriptor
    root: Path
    instructions: str
    references: dict[str, str]
    digest: str

    def provider_protocol(self, purpose: str) -> ProviderProtocol:
        """Parse the exact prompt and revision from a reviewed skill reference."""

        reference = _PROVIDER_REFERENCES.get(purpose)
        if reference is None:
            raise SkillError("unknown host-provider instruction purpose")
        try:
            text = self.references[reference]
        except KeyError as exc:
            raise SkillError(
                f"activated skill is missing required provider contract {reference}"
            ) from exc
        revision_match = re.search(r"Protocol revision: `([^`]+)`", text)
        prompt_match = re.search(
            r"## System prompt \(verbatim\)\s+```text\n(.+?)\n```",
            text,
            flags=re.DOTALL,
        )
        schema_match = re.search(r"```jsonschema\n(.+?)\n```", text, flags=re.DOTALL)
        if revision_match is None or prompt_match is None or schema_match is None:
            raise SkillError(
                "provider contract lacks a revision, verbatim prompt, or response schema"
            )
        revision = revision_match.group(1)
        prompt = prompt_match.group(1)
        if not revision or len(revision) > 256 or not prompt or len(prompt) > 16_384:
            raise SkillError("provider contract revision or prompt is outside its bound")
        if len(schema_match.group(1).encode("utf-8")) > 32_768:
            raise SkillError("provider response schema is outside its bound")
        try:
            schema = json.loads(schema_match.group(1))
            if not isinstance(schema, dict):
                raise TypeError
            Draft202012Validator.check_schema(schema)
        except (json.JSONDecodeError, TypeError, SchemaError) as exc:
            raise SkillError("provider response schema is invalid") from exc
        if _contains_schema_reference(schema):
            raise SkillError("provider response schema cannot contain external references")
        return ProviderProtocol(revision, prompt, schema)


class SkillCatalog:
    """Read only names/descriptions until one reviewed skill is activated."""

    def __init__(
        self,
        root: Path,
        expected_commit: str,
        expected_skills: tuple[str, ...] = EXPECTED_SKILLS,
    ) -> None:
        self._root = root.resolve()
        self._expected_commit = expected_commit
        if not expected_skills or any(name not in EXPECTED_SKILLS for name in expected_skills):
            raise SkillError("expected skill set is empty or contains an unknown skill")
        self._expected_skills = expected_skills
        self._descriptors: dict[str, SkillDescriptor] | None = None

    @property
    def descriptors(self) -> tuple[SkillDescriptor, ...]:
        if self._descriptors is None:
            self._descriptors = self._discover()
        return tuple(self._descriptors[name] for name in self._expected_skills)

    def _discover(self) -> dict[str, SkillDescriptor]:
        if not self._root.is_dir():
            raise SkillError("the pinned skills directory is unavailable")
        revision = self._root.parent / "REVISION"
        try:
            actual_commit = revision.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise SkillError("the installed skills revision marker is unavailable") from exc
        if actual_commit != self._expected_commit:
            raise SkillError("the installed skills revision does not match configuration")

        discovered: dict[str, SkillDescriptor] = {}
        for expected in self._expected_skills:
            path = self._root / expected / "SKILL.md"
            metadata, _ = _read_skill_markdown(path)
            if metadata.get("name") != expected:
                raise SkillError(f"{path} declares an unexpected skill name")
            description = metadata.get("description")
            if not isinstance(description, str) or not description.strip():
                raise SkillError(f"{path} has no description")
            discovered[expected] = SkillDescriptor(expected, description.strip())

        extras = {
            path.parent.name
            for path in self._root.glob("*/SKILL.md")
            if path.parent.name not in EXPECTED_SKILLS
        }
        if extras:
            raise SkillError("the installed bundle contains unreviewed skills")
        return discovered

    def activate(self, name: str) -> SkillDefinition:
        descriptors = {item.name: item for item in self.descriptors}
        descriptor = descriptors.get(name)
        if descriptor is None:
            raise SkillError("the requested skill is not installed")
        root = (self._root / name).resolve()
        if root.parent != self._root:
            raise SkillError("skill path escaped the installed root")
        _, instructions = _read_skill_markdown(root / "SKILL.md")
        references: dict[str, str] = {}
        references_root = root / "references"
        if references_root.is_dir():
            for path in sorted(references_root.rglob("*.md")):
                resolved = path.resolve()
                if root not in resolved.parents:
                    raise SkillError("skill reference escaped the installed root")
                relative = path.relative_to(root).as_posix()
                references[relative] = _bounded_text(path, 262_144)
        digest_input = instructions + "".join(
            f"\n--{name}--\n{text}" for name, text in sorted(references.items())
        )
        if len(digest_input.encode("utf-8")) > 1_048_576:
            raise SkillError("activated skill content exceeds the runtime limit")
        digest = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()
        return SkillDefinition(descriptor, root, instructions, references, digest)


@dataclass(frozen=True, slots=True)
class ScriptArtifact:
    name: str
    media_type: str
    sha256: str
    content: bytes

    def public(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "media_type": self.media_type,
            "sha256": self.sha256,
            "byte_size": len(self.content),
        }


@dataclass(frozen=True, slots=True)
class ScriptResult:
    data: dict[str, Any]
    status: str = "complete"
    warnings: tuple[str, ...] = ()
    truncated: bool = False
    provenance: dict[str, Any] | None = None
    artifacts: tuple[ScriptArtifact, ...] = ()


class ScriptRunner:
    """Execute reviewed one-shot scripts with bounded local staging and no secrets."""

    def __init__(
        self,
        *,
        timeout_seconds: int,
        memory_bytes: int,
        stdin_bytes: int,
        stdout_bytes: int,
        stderr_bytes: int,
        staged_file_bytes: int,
        staged_total_bytes: int,
        artifact_bytes: int,
        artifact_count: int,
        work_root: Path = Path("/tmp"),
    ) -> None:
        self._timeout = timeout_seconds
        self._memory = memory_bytes
        self._stdin = stdin_bytes
        self._stdout = stdout_bytes
        self._stderr = stderr_bytes
        self._staged_file = staged_file_bytes
        self._staged_total = staged_total_bytes
        self._artifacts = artifact_bytes
        self._artifact_count = artifact_count
        self._work_root = work_root

    def run(
        self,
        skill: SkillDefinition,
        script_name: str,
        payload: dict[str, Any],
        *,
        subcommand: str | None = None,
        staged_files: dict[str, bytes] | None = None,
    ) -> ScriptResult:
        spec = SCRIPT_ALLOWLIST.get(skill.descriptor.name, {}).get(script_name)
        if spec is None:
            raise SkillError("script is not allowed for the activated skill")
        if spec.subcommands:
            if subcommand not in spec.subcommands:
                raise SkillError("script subcommand is not allowed")
        elif subcommand is not None:
            raise SkillError("this script does not accept a subcommand")
        if not isinstance(payload, dict):
            raise SkillError("script input must be a JSON object")
        script = (skill.root / "scripts" / spec.file_name).resolve()
        if skill.root not in script.parents or not script.is_file():
            raise SkillError("allowed script is missing from the installed skill")

        with tempfile.TemporaryDirectory(prefix="geonemo-script-", dir=self._work_root) as raw:
            staging = Path(raw)
            input_dir = staging / "input"
            output_dir = staging / "output"
            home_dir = staging / "home"
            temporary_dir = staging / "tmp"
            for directory in (input_dir, output_dir, home_dir, temporary_dir):
                directory.mkdir(mode=0o700)
            guard_dir = staging / "guard"
            guard_dir.mkdir(mode=0o700)
            guard = guard_dir / "sitecustomize.py"
            guard.write_text(_SCRIPT_GUARD, encoding="utf-8")
            guard.chmod(0o400)
            guard_dir.chmod(0o500)
            staged_total = 0
            for name, content in (staged_files or {}).items():
                safe = _safe_staged_name(name)
                if not isinstance(content, bytes):
                    raise SkillError("staged input must contain bytes")
                if len(content) > self._staged_file:
                    raise SkillError("one staged input exceeds the configured file bound")
                staged_total += len(content)
                if staged_total > self._staged_total:
                    raise SkillError("staged inputs exceed the configured aggregate bound")
                (input_dir / safe).write_bytes(content)

            encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
            if len(encoded) > self._stdin:
                raise SkillError("script input exceeds the configured bound")

            command = self._command(
                script,
                subcommand,
                staging=staging if subcommand in spec.staging_subcommands else None,
                output="output" if subcommand in spec.output_subcommands else None,
            )
            stdout_path = staging / "stdout.json"
            stderr_path = staging / "stderr.txt"
            environment = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": str(home_dir),
                "TMPDIR": str(temporary_dir),
                "PYTHONIOENCODING": "utf-8",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
                "PYTHONPATH": os.pathsep.join((str(guard_dir), str(skill.root / "scripts"))),
                "PYTHONSAFEPATH": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "GDAL_NUM_THREADS": "1",
                "GEONEMO_SCRIPT_STAGING_ROOT": str(staging),
                "GEONEMO_SCRIPT_READ_ROOTS": json.dumps(
                    [
                        str(skill.root),
                        sys.prefix,
                        sys.base_prefix,
                    ],
                    separators=(",", ":"),
                ),
            }
            with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                process = subprocess.Popen(
                    command,
                    cwd=staging,
                    env=environment,
                    stdin=subprocess.PIPE,
                    stdout=stdout,
                    stderr=stderr,
                    start_new_session=True,
                    preexec_fn=self._limits,
                )
                try:
                    process.communicate(encoded, timeout=self._timeout)
                except subprocess.TimeoutExpired as exc:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    raise SkillError("skill script exceeded its time limit") from exc
            if stdout_path.stat().st_size > self._stdout:
                raise SkillError("skill script stdout exceeded its configured bound")
            if stderr_path.stat().st_size > self._stderr:
                raise SkillError("skill script stderr exceeded its configured bound")
            stdout_data = stdout_path.read_bytes()
            stderr_data = stderr_path.read_bytes()
            if process.returncode != 0:
                diagnostic = stderr_data.decode("utf-8", errors="replace").strip()[:512]
                raise SkillError(
                    f"skill script failed with exit code {process.returncode}"
                    + (f": {diagnostic}" if diagnostic else "")
                )
            try:
                result = json.loads(stdout_data)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise SkillError("skill script did not return one JSON value") from exc
            if not isinstance(result, dict):
                raise SkillError("skill script result must be a JSON object")
            required = {"ok", "status", "data", "warnings", "truncated", "provenance"}
            if not required <= set(result):
                raise SkillError("skill script result does not match the envelope contract")
            if result["ok"] is not True or not isinstance(result["data"], dict):
                raise SkillError("skill script returned an unsuccessful result")
            if not isinstance(result["status"], str) or not result["status"]:
                raise SkillError("skill script returned an invalid status")
            if not isinstance(result["warnings"], list) or any(
                not isinstance(item, str) for item in result["warnings"]
            ):
                raise SkillError("skill script returned invalid warnings")
            if not isinstance(result["truncated"], bool):
                raise SkillError("skill script returned an invalid truncation flag")
            if not isinstance(result["provenance"], dict):
                raise SkillError("skill script returned invalid provenance")
            artifacts = self._collect_artifacts(output_dir)
            return ScriptResult(
                data=result["data"],
                status=result["status"],
                warnings=tuple(result["warnings"]),
                truncated=result["truncated"],
                provenance=result["provenance"],
                artifacts=artifacts,
            )

    def _command(
        self,
        script: Path,
        subcommand: str | None,
        *,
        staging: Path | None,
        output: str | None,
    ) -> list[str]:
        command: list[str]
        # Platform installs the exact dependencies declared by the pinned PEP 723
        # scripts into this image. Never let a runtime script resolve or download
        # packages dynamically.
        command = [sys.executable, "-s", str(script)]
        if subcommand:
            command.append(subcommand)
        if staging is not None:
            command.extend(("--staging-dir", str(staging)))
        if output is not None:
            command.extend(("--output-dir", output))
        return command

    def _limits(self) -> None:
        os.umask(0o077)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
        file_limit = max(self._stdout, self._stderr, self._artifacts)
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))
        resource.setrlimit(resource.RLIMIT_AS, (self._memory, self._memory))
        cpu_seconds = max(1, self._timeout)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))

    def _collect_artifacts(self, output_dir: Path) -> tuple[ScriptArtifact, ...]:
        artifacts: list[ScriptArtifact] = []
        total = 0
        for path in sorted(output_dir.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(output_dir).as_posix()
            if len(artifacts) >= self._artifact_count:
                raise SkillError("skill script produced too many artifacts")
            size = path.stat().st_size
            total += size
            if total > self._artifacts:
                raise SkillError("skill script artifacts exceeded the configured bound")
            content = path.read_bytes()
            artifacts.append(
                ScriptArtifact(
                    relative,
                    mimetypes.guess_type(relative)[0] or "application/octet-stream",
                    hashlib.sha256(content).hexdigest(),
                    content,
                )
            )
        return tuple(artifacts)


def _read_skill_markdown(path: Path) -> tuple[dict[str, Any], str]:
    text = _bounded_text(path, 524_288)
    if not text.startswith("---\n") or "\n---\n" not in text[4:]:
        raise SkillError(f"{path} has invalid frontmatter")
    frontmatter, body = text[4:].split("\n---\n", 1)
    try:
        metadata = yaml.safe_load(frontmatter)
    except yaml.YAMLError as exc:
        raise SkillError(f"{path} has invalid frontmatter") from exc
    if not isinstance(metadata, dict):
        raise SkillError(f"{path} frontmatter must be a mapping")
    return metadata, body.strip()


def _bounded_text(path: Path, maximum: int) -> str:
    try:
        content = path.read_bytes()
    except OSError as exc:
        raise SkillError(f"could not read {path}") from exc
    if len(content) > maximum:
        raise SkillError(f"{path} exceeds the runtime size limit")
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SkillError(f"{path} is not UTF-8") from exc


def _safe_staged_name(name: str) -> str:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or len(path.parts) != 1:
        raise SkillError("staged file names must be simple relative names")
    if len(name.encode("utf-8")) > 128 or "\x00" in name:
        raise SkillError("staged file name is unsafe")
    return name


def _contains_schema_reference(value: Any) -> bool:
    if isinstance(value, dict):
        if "$ref" in value or "$dynamicRef" in value:
            return True
        return any(_contains_schema_reference(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_schema_reference(item) for item in value)
    return False
