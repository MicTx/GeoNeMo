# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The tools the agent service admits, and what an agent definition needs to be granted them.

The agent service is domain-neutral (design section 2.4). On its own it admits the
toolkit's tools. A use case of the reference orchestration adds its own tools, and what
they need, in a ``tool-requirements.yaml`` file in its folder (for example
``reference/orchestration/maritime/``). The service loads that file from each use-case
root it is configured with (``agents.use_case_roots`` in the configuration file, or
``GEONEMO_AGENT_USE_CASE_ROOTS``), so a deployment without a use case admits none of the
use case's tools and still admits every other role.

A requirement applies when an agent definition grants any of its tools. It needs one
skill (``skill``), one of several skills (``any_skill``) or another granted tool
(``tool``). Admission checks the use cases' requirements in the order of their roots and
files, then the service's own, and the first one a definition misses refuses it with
that requirement's message.

The file also says which of its tools need a collection (``collection_tools``), which send
images to the deployment's model themselves (``vision_tools``), which only retired roles
use (``retired_tools``), which of the toolkit's routes each tool calls
(``route_grants``), and which GKB extensions its agents publish whose evidence a part must
check (``evidence_extensions``, decision P213). The contract is
``contracts/schemas/tool-requirements/tool-requirements-v1.schema.json``;
``ci/check_tool_requirements.py`` checks every file.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .scope import COLLECTION_TOOLS

FILE_NAME = "tool-requirements.yaml"
SKILL_PATH = "./workspace/skills/"

_Tool = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,127}$")]
# A GKB extension namespace without its version, such as "example.finding/".
_Extension = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9.-]{0,127}/$")]
_Skill = Annotated[str, Field(pattern=r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")]


class ToolRequirementsError(ValueError):
    """A use-case root's tool requirements are missing or invalid."""


class Requirement(BaseModel):
    """What an agent definition needs when it grants any of ``tools``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tools: tuple[_Tool, ...] = Field(min_length=1)
    skill: _Skill | None = None
    any_skill: tuple[_Skill, ...] = ()
    tool: _Tool | None = None
    message: str | None = Field(default=None, min_length=1, max_length=512)

    @model_validator(mode="after")
    def one_need(self) -> Requirement:
        if [self.skill is not None, bool(self.any_skill), self.tool is not None].count(True) != 1:
            raise ValueError("a requirement needs exactly one of skill, any_skill or tool")
        return self

    def refusal(self, tools: set[str], skills: set[str]) -> str | None:
        """Why a definition with these tools and skills misses this requirement, if it does."""
        granted = next((tool for tool in self.tools if tool in tools), None)
        if granted is None:
            return None
        if self.skill is not None and self.skill not in skills:
            return self.message or f"{granted} requires the {self.skill} skill"
        if self.any_skill and not skills.intersection(self.any_skill):
            return self.message or (
                f"{granted} requires one of the skills {', '.join(self.any_skill)}"
            )
        if self.tool is not None and self.tool not in tools:
            return self.message or f"{granted} requires the {self.tool} authority"
        return None


class RouteGrant(BaseModel):
    """A workload granted any of ``tools`` may call the routes the service grants ``routes_of``.

    ``routes_of`` is one of the agent service's own tools; its routes are the toolkit's.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    tools: tuple[_Tool, ...] = Field(min_length=1)
    routes_of: _Tool


class _UseCaseFile(BaseModel):
    """One use case's ``tool-requirements.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_: Literal["geonemo.tool-requirements/v1"] = Field(alias="schema")
    tools: tuple[_Tool, ...] = Field(min_length=1)
    collection_tools: tuple[_Tool, ...] = ()
    vision_tools: tuple[_Tool, ...] = ()
    retired_tools: tuple[_Tool, ...] = ()
    requirements: tuple[Requirement, ...] = ()
    route_grants: tuple[RouteGrant, ...] = ()
    evidence_extensions: tuple[_Extension, ...] = ()

    @model_validator(mode="after")
    def own_tools(self) -> _UseCaseFile:
        own = set(self.tools)
        if len(own) != len(self.tools):
            raise ValueError("tools must not repeat")
        named = {
            *self.collection_tools,
            *self.vision_tools,
            *self.retired_tools,
            *(tool for requirement in self.requirements for tool in requirement.tools),
            *(tool for grant in self.route_grants for tool in grant.tools),
        }
        if named - own:
            raise ValueError(f"names tools that it does not add: {sorted(named - own)}")
        return self


@dataclass(frozen=True)
class ToolRequirements:
    """The tools an agent service admits, with their requirements."""

    tools: frozenset[str]
    collection_tools: frozenset[str]
    requirements: tuple[Requirement, ...] = ()
    vision_tools: frozenset[str] = frozenset()
    retired_tools: frozenset[str] = frozenset()
    route_grants: tuple[RouteGrant, ...] = ()
    # GKB extensions whose durable publications a loaded part must check (P213).
    evidence_extensions: frozenset[str] = frozenset()

    def unsupported(self, tools: Iterable[str]) -> list[str]:
        return sorted(set(tools) - self.tools)

    def uses_vision(self, tools: Iterable[str]) -> bool:
        """Whether a tool sends images to the deployment's model itself.

        The model must accept images, and the tool gets the model's endpoint, ID and key.
        """
        return bool(self.vision_tools.intersection(tools))

    def retired(self, tools: Iterable[str]) -> list[str]:
        """The tools that only retired roles use: no agent instance launches with them."""
        return sorted(self.retired_tools.intersection(tools))

    def route_tools(self, allowed: Iterable[str]) -> set[str]:
        """The tools that may call a route the service grants to ``allowed``."""
        tools = set(allowed)
        for grant in self.route_grants:
            if grant.routes_of in tools:
                tools.update(grant.tools)
        return tools

    def refusal(self, tools: Iterable[str], skills: Iterable[str]) -> str | None:
        """The first requirement that the granted tools miss, as its refusal message."""
        granted, packaged = set(tools), set(skills)
        for requirement in self.requirements:
            message = requirement.refusal(granted, packaged)
            if message is not None:
                return message
        return None

    def requires_collections(self, tools: Iterable[str]) -> bool:
        return bool(self.collection_tools.intersection(tools))

    def skill_paths(self) -> dict[str, str | None]:
        """Each admitted tool and the packaged skill it requires, if it requires one."""
        required: dict[str, str] = {}
        for requirement in self.requirements:
            if requirement.skill is not None:
                for tool in requirement.tools:
                    required.setdefault(tool, SKILL_PATH + requirement.skill)
        return {tool: required.get(tool) for tool in sorted(self.tools)}

    def editor_tools(self, packaged: set[str]) -> dict[str, str | None]:
        """The tools an editor offers for a package's skills, with the skill each requires.

        A tool that needs one of several skills is offered when the package has any of
        them, and requires that skill when the package has exactly one.
        """
        alternatives: dict[str, set[str]] = {}
        for requirement in self.requirements:
            if requirement.any_skill:
                choices = {SKILL_PATH + skill for skill in requirement.any_skill} & packaged
                for tool in requirement.tools:
                    alternatives.setdefault(tool, choices)
        offered: dict[str, str | None] = {}
        for tool, skill in self.skill_paths().items():
            choices = alternatives.get(tool)
            if choices is not None:
                if not choices:
                    continue
                if len(choices) == 1:
                    skill = next(iter(choices))
            if skill is None or skill in packaged:
                offered[tool] = skill
        return offered


# The toolkit's retrieval tools (knowledge's workload routes). Named here, since a reference
# part does not import knowledge (rule R1); a test checks they are knowledge's.
RETRIEVAL_TOOLS = frozenset(
    {
        "retrieval_artifact",
        "retrieval_contracts",
        "retrieval_corpus",
        "retrieval_create_corpus",
        "retrieval_job",
        "retrieval_job_action",
        "retrieval_list_artifacts",
        "retrieval_list_corpora",
        "retrieval_list_jobs",
        "retrieval_list_sources",
        "retrieval_resolve_source",
        "retrieval_search",
        "retrieval_snapshot",
        "retrieval_submit",
    }
)

# The agent service's own tools: the toolkit's, which name no use case.
AGENT_SERVICE = ToolRequirements(
    tools=RETRIEVAL_TOOLS
    | frozenset(
        {
            "agent_task_get",
            "agent_task_commit",
            "catalog_search",
            "catalog_scan",
            "catalog_summary",
            "catalog_extent",
            "catalog_overlap",
            "catalog_record",
            "collection_layers_list",
            "collection_layer_read",
            "ontology_get",
            "ontology_search",
            "media_inspect",
            "gkb_search",
            "gkb_read",
            "render_report",
            "gkb_publish",
        }
    ),
    collection_tools=COLLECTION_TOOLS,
    requirements=(Requirement(tools=("render_report",), skill="geonemo-report-generation"),),
)


def _use_case(root: Path) -> _UseCaseFile:
    path = root / FILE_NAME
    try:
        document: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ToolRequirementsError(f"use-case root {root} has no readable {FILE_NAME}") from exc
    try:
        return _UseCaseFile.model_validate(document)
    except ValidationError as exc:
        raise ToolRequirementsError(f"{path} is invalid: {exc}") from exc


@lru_cache(maxsize=16)
def load_tool_requirements(roots: tuple[Path, ...] = ()) -> ToolRequirements:
    """The agent service's tools, with those of each configured use-case root."""
    tools = set(AGENT_SERVICE.tools)
    collection_tools = set(AGENT_SERVICE.collection_tools)
    vision_tools: set[str] = set()
    retired_tools: set[str] = set()
    requirements: list[Requirement] = []
    route_grants: list[RouteGrant] = []
    evidence_extensions: set[str] = set()
    for root in roots:
        use_case = _use_case(Path(root))
        repeated = sorted(tools.intersection(use_case.tools))
        if repeated:
            raise ToolRequirementsError(f"use-case root {root} adds admitted tools: {repeated}")
        tools.update(use_case.tools)
        collection_tools.update(use_case.collection_tools)
        vision_tools.update(use_case.vision_tools)
        retired_tools.update(use_case.retired_tools)
        requirements.extend(use_case.requirements)
        route_grants.extend(use_case.route_grants)
        evidence_extensions.update(use_case.evidence_extensions)
    requirements.extend(AGENT_SERVICE.requirements)
    unknown = sorted({item.tool for item in requirements if item.tool} - tools)
    if unknown:
        raise ToolRequirementsError(f"requirements name tools that are not admitted: {unknown}")
    foreign = sorted({grant.routes_of for grant in route_grants} - AGENT_SERVICE.tools)
    if foreign:
        raise ToolRequirementsError(
            f"route grants name tools that are not the agent service's own: {foreign}"
        )
    return ToolRequirements(
        tools=frozenset(tools),
        collection_tools=frozenset(collection_tools),
        requirements=tuple(requirements),
        vision_tools=frozenset(vision_tools),
        retired_tools=frozenset(retired_tools),
        route_grants=tuple(route_grants),
        evidence_extensions=frozenset(evidence_extensions),
    )


def configured(settings: Any) -> ToolRequirements:
    """The tool requirements of the use-case roots that ``settings`` names."""
    roots = getattr(settings, "agent_use_case_roots", None)
    if not isinstance(roots, list | tuple):
        roots = ()
    return load_tool_requirements(tuple(Path(root) for root in roots))


def for_runtime(runtime: Any) -> ToolRequirements:
    """The requirements the agent part attached, or those its settings configure."""
    attached = getattr(runtime, "agent_tool_requirements", None)
    if isinstance(attached, ToolRequirements):
        return attached
    return configured(getattr(runtime, "settings", None))
