# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The toolkit's tiers and the optional parts plug into core here (design rule R4).

A part is an optional pack or reference implementation. Its ``part`` module has a
``register(registry)`` function that adds runtime hooks, API routers and admin CLI
commands. Core imports part modules by name from the parts list, so core never imports
an optional part directly, and a deployment without a part never loads it.

The toolkit's own tiers, knowledge and tools, register the same way (decision P131):
core loads their ``part`` modules by name before the optional parts, so no core module
imports knowledge or tools.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import Any

# An explicit list of part modules (comma-separated) that overrides the parts list, for
# tests and one-off commands. Deployments never set it (decision P135).
PARTS_ENV = "GEONEMO_PARTS"
# The deployment's parts list, deploy/<environment>/parts.yaml. The server image sets it
# to the list it was built with (decision P135).
PARTS_FILE_ENV = "GEONEMO_PARTS_FILE"
# A source checkout's development parts list: what tests and local commands load when the
# environment names no list. A listed part that is missing is skipped there, as before.
SOURCE_PARTS_FILE = Path(__file__).resolve().parents[1] / "deploy" / "development" / "parts.yaml"
PARTS_SCHEMA = "geonemo.parts/v1"
# The provider bindings (rule R3) and the values core implements (decision P136).
PROVIDERS = {
    "agent_orchestration": frozenset({"nemo", "none"}),
    "gpu_job_backend": frozenset({"nemo-platform-jobs"}),
    "detector_runtime": frozenset({"nemo-platform-jobs", "none"}),
    "model_gateways": None,
    "embedding_profiles": None,
}
_PART_KEYS = {"name", "module", "services", "skills"}

# The toolkit's tiers that register like parts (decision P131). They are required: core
# loads them first in every process, and a missing one is an error.
TOOLKIT_PARTS = (
    "geonemo.knowledge.part",
    "geonemo.tools.part",
)

# The API services a router can belong to (phase 7, #94). The toolkit's API serves its
# own routes and the packs'; the reference orchestration's agent service and the reference
# application's monitoring each serve their own. One process can serve all three ("all").
API_SERVICES = ("toolkit", "agent-service", "monitoring")

# Points in ServiceRuntime.from_environment where the toolkit's tiers and the parts attach
# their services, in order (decision P131). Optional parts use "knowledge" (after the GKB
# is set up), "services" (before access and embeddings) and "tools" (after retrieval).
# The toolkit's tiers set up the GKB and catalogs at "gkb", the inference gateways at
# "access" (after core's access service), embedding hosting and its GPU control at
# "embeddings", configured retrieval at "retrieval" and collection layers at "layers".
RUNTIME_STAGES = (
    "gkb",
    "knowledge",
    "services",
    "access",
    "embeddings",
    "retrieval",
    "tools",
    "layers",
)

RuntimeHook = Callable[[Any], None]
RouterFactory = Callable[[], Any]
CliHook = Callable[[Any], None]
ExtensionValidator = Callable[[Mapping[str, Any]], None]
# check(request, runtime, principal, body) raises fastapi.HTTPException to refuse a request.
RequestCheck = Callable[[Any, Any, Any, dict[str, Any]], None]
# tools(request, runtime, principal, body) returns the tools that let a workload credential
# call the request's route, or None when the route is not the part's. It raises
# fastapi.HTTPException to refuse a request outside the credential's grant.
WorkloadRoutes = Callable[[Any, Any, Any, dict[str, Any]], frozenset[str] | None]
# state(runtime, operation, project_id, collections) returns "complete", "waiting" or
# "failed" for an operation that a durable task waits on. It raises PermissionError when
# the operation is outside the project and collections of the task's agent instance.
OperationState = Callable[[Any, Mapping[str, Any], str, Sequence[str]], str]
# check(runtime, workload, artifact) returns the artifact a durable task's publication
# commits, which may be the same one, or raises conflicts.ConflictError to refuse it.
# ``workload`` is the orchestration's admission (geonemo.client.orchestration).
PublicationCheck = Callable[[Any, Any, Any], Any]


class CheckedTools(frozenset):
    """Workload route tools whose rule checked the request's records against the grant.

    Core's generic check of the collections a request names then does not apply, as for
    retrieval, whose rule checks its sources itself (decision P212).
    """

    records_checked = True


# factory(settings) returns the durable store of agent runs.
RunStoreFactory = Callable[[Any], Any]
# factory(runtime) returns an object whose resolve(collection, record_id) returns a
# record's complete, verified product, or raises the retrieval error that explains why not.
ProductResolverFactory = Callable[[Any], Any]
# factory(runtime) returns the part's ServiceCapability for API discovery.
CapabilityFactory = Callable[[Any], Any]
# provider(runtime) returns the part's ServiceProbes for readiness and status, without I/O.
ProbeProvider = Callable[[Any], Sequence[Any]]
# A part's own record of process heartbeats: record(runtime, service_id, observed_at),
# true when it recorded the heartbeat, and
# latest(runtime, service_id), the newest heartbeat time the part knows of or None.
HeartbeatRecorder = Callable[[Any, str, datetime], bool]
HeartbeatReader = Callable[[Any, str], datetime | None]
# provide(selected) returns the headers a part adds to a catalog media response, from the
# media service's SelectedMedia.
MediaHeaderProvider = Callable[[Any], Mapping[str, str]]


@dataclass(frozen=True)
class GkbOperations:
    """A directory a part owns under the GKB root's ``.operations/``.

    Backup and restore call ``verify(gkb_root)``, which raises when the directory's
    contents are not intact, and leave out each file for which ``skip(parts)`` is true.
    ``parts`` is the file's path below the directory.
    """

    directory: str
    verify: Callable[[Path], None]
    skip: Callable[[tuple[str, ...]], bool]


@dataclass
class PartRegistry:
    """What the loaded parts contribute. Core reads it; parts only add to it."""

    names: list[str] = field(default_factory=list)
    runtime_hooks: dict[str, list[RuntimeHook]] = field(
        default_factory=lambda: {stage: [] for stage in RUNTIME_STAGES}
    )
    routers: list[tuple[int, RouterFactory]] = field(default_factory=list)
    router_services: dict[RouterFactory, str] = field(default_factory=dict)
    cli_hooks: list[CliHook] = field(default_factory=list)
    extension_validators: list[tuple[frozenset[str], ExtensionValidator]] = field(
        default_factory=list
    )
    gkb_extensions: list[Path] = field(default_factory=list)
    gkb_operations: list[GkbOperations] = field(default_factory=list)
    workload_checks: list[RequestCheck] = field(default_factory=list)
    workload_routes: list[WorkloadRoutes] = field(default_factory=list)
    operation_states: dict[str, OperationState] = field(default_factory=dict)
    publication_checks: list[PublicationCheck] = field(default_factory=list)
    # The GKB extension namespaces the publication checks examine (decision P213).
    checked_extensions: list[str] = field(default_factory=list)
    control_checks: list[RequestCheck] = field(default_factory=list)
    run_stores: list[RunStoreFactory] = field(default_factory=list)
    product_resolvers: list[ProductResolverFactory] = field(default_factory=list)
    embedding_adapters: dict[str, Callable[[], Any]] = field(default_factory=dict)
    retrieval_models: dict[str, str] = field(default_factory=dict)
    retrieval_settings: dict[str, Callable[[], type]] = field(default_factory=dict)
    input_types: dict[str, Callable[[], Any]] = field(default_factory=dict)
    route_scopes: list[tuple[tuple[str, ...], str]] = field(default_factory=list)
    capabilities: list[tuple[int, CapabilityFactory]] = field(default_factory=list)
    service_probes: list[tuple[int, ProbeProvider]] = field(default_factory=list)
    annotation_readers: list[Callable[..., Any]] = field(default_factory=list)
    media_headers: list[MediaHeaderProvider] = field(default_factory=list)
    exposed_headers: list[str] = field(default_factory=list)
    settings: list[Callable[[], type]] = field(default_factory=list)
    heartbeat_events: list[tuple[HeartbeatRecorder, HeartbeatReader]] = field(default_factory=list)
    middleware: list[tuple[Callable[[], type], dict[str, Any]]] = field(default_factory=list)
    # Runtime attributes the loaded parts own, and which of them the runtime closes.
    runtime_slots: list[str] = field(default_factory=list)
    closed_slots: list[str] = field(default_factory=list)

    def on_runtime(self, stage: str, hook: RuntimeHook) -> None:
        """Run ``hook(runtime)`` at one of the RUNTIME_STAGES."""
        if stage not in self.runtime_hooks:
            raise ValueError(f"unknown runtime stage: {stage}")
        self.runtime_hooks[stage].append(hook)

    def add_router(self, order: int, factory: RouterFactory, *, service: str = "toolkit") -> None:
        """Mount the router ``factory()`` returns, at ``order`` among the API's routers.

        ``service`` is the API service that serves it (``API_SERVICES``): the toolkit's API
        by default, or a reference part's own service.
        """
        if service not in API_SERVICES:
            raise ValueError(f"unknown API service: {service}")
        self.routers.append((order, factory))
        self.router_services[factory] = service

    def routers_for(self, service: str | None) -> list[tuple[int, RouterFactory]]:
        """The routers ``service`` serves, or every router for ``None``, in order."""
        return sorted(
            (
                item
                for item in self.routers
                if service is None or self.router_services.get(item[1], "toolkit") == service
            ),
            key=lambda item: item[0],
        )

    def add_cli(self, hook: CliHook) -> None:
        """Call ``hook(cli)`` with the admin CLI's command registry."""
        self.cli_hooks.append(hook)

    def add_extension_validator(
        self, namespaces: Iterable[str], validate: ExtensionValidator
    ) -> None:
        """Check GKB extensions in ``namespaces`` beyond their JSON schemas.

        ``validate(extensions)`` raises ValueError, TypeError or KeyError for an invalid set.
        """
        self.extension_validators.append((frozenset(namespaces), validate))

    def add_gkb_extensions(self, directory: Path) -> None:
        """Pin the GKB extension schemas that ``directory/manifest.yaml`` lists beside it.

        The runtime adds them to the deployment's extension registry, and the server image
        lists them in its registry folder (decision P68).
        """
        self.gkb_extensions.append(Path(directory))

    def add_gkb_operations(
        self,
        directory: str,
        *,
        verify: Callable[[Path], None],
        skip: Callable[[tuple[str, ...]], bool],
    ) -> None:
        """Back up and restore ``.operations/<directory>`` with checks (see GkbOperations)."""
        self.gkb_operations.append(GkbOperations(directory, verify, skip))

    def add_workload_check(self, check: RequestCheck) -> None:
        """Authorize requests made with a workload credential (a principal's deployment ID).

        Every check must pass. Core refuses workload credentials when no part checks them.
        """
        self.workload_checks.append(check)

    def add_workload_routes(self, tools: WorkloadRoutes) -> None:
        """Name the tools that let a workload credential call the part's own routes.

        Core's workload check on the toolkit's routes (``api/workloads.py``, decision
        P212) asks each registration, in order: knowledge's for the toolkit's routes, then
        the packs'. The first that returns tools decides the route: the request needs a
        credential that grants one of them, or a tool whose route grants name one. A
        registration checks what the route needs beyond its tool, such as the project of
        the artifact it names; core then checks the collections the request names, unless
        the registration returned ``CheckedTools``. The tool names are the part's: the
        orchestration names none of them. During the check, ``orchestration.current_workload``
        holds the orchestration's admission of the request.
        """
        self.workload_routes.append(tools)

    def add_publication_check(
        self, check: PublicationCheck, *, extensions: Iterable[str] = ()
    ) -> None:
        """Check what a durable task publishes, before its first attempt is frozen.

        ``durable_calls.freeze_publication`` runs every check in order, each on the artifact
        the one before returned, then the GKB's own validation (decision P213). A check
        that has nothing to say about the artifact returns it unchanged. ``extensions`` are
        the GKB extension namespaces, without their version (``"example.finding/"``),
        whose evidence the check examines: a durable publication carrying one that the
        orchestration says needs a check is refused unless some part claims it.
        """
        self.publication_checks.append(check)
        self.checked_extensions.extend(extensions)

    def add_operation_states(self, kinds: Iterable[str], state: OperationState) -> None:
        """Report the state of the operations of ``kinds`` that the part's APIs record.

        A durable task waits on the work it started, such as a detection run, which the
        part's API records with ``durable_calls.record_call(runtime, principal, kind, ID)``.
        The orchestration part asks ``state`` whether that work is complete.
        """
        for kind in kinds:
            if kind in self.operation_states:
                raise ValueError(f"duplicate operation kind: {kind}")
            self.operation_states[kind] = state

    def add_control_check(self, check: RequestCheck) -> None:
        """Check a user's changing requests after their scope, such as record ownership."""
        self.control_checks.append(check)

    def add_run_store(self, factory: RunStoreFactory) -> None:
        """Provide the durable store of agent runs to host-local trace administration."""
        self.run_stores.append(factory)

    def add_product_resolver(self, factory: ProductResolverFactory) -> None:
        """Let retrieval resolve catalog records to complete products, such as SAFE products."""
        self.product_resolvers.append(factory)

    def add_embedding_adapter(self, name: str, factory: Callable[[], Any]) -> None:
        """Serve embedding profiles whose ``adapter`` is ``name`` with ``factory()``."""
        if name in self.embedding_adapters:
            raise ValueError(f"duplicate embedding adapter: {name}")
        self.embedding_adapters[name] = factory

    def add_retrieval_model(
        self, name: str, module: str, *, settings: Callable[[], type] | None = None
    ) -> None:
        """Add a model to shared retrieval: ``module`` is imported when retrieval uses it.

        The module has ``contribute(runtime, products, **settings)``, which returns the
        model's (profile, recipe, preparer, encoder type, output) tuples, and
        ``CONTENT_QUERY_SCHEMAS``, the recipe output schemas that accept content queries.
        It may have ``check_arguments(**settings)``, which raises ValueError for arguments
        it cannot use. ``settings()`` returns the pydantic model of the model's keys in the
        retrieval configuration file, each named ``<name>_<setting>``, with a
        ``retrieval_arguments()`` method (decision P133).
        """
        if name in self.retrieval_models:
            raise ValueError(f"duplicate retrieval model: {name}")
        self.retrieval_models[name] = module
        if settings is not None:
            self.retrieval_settings[name] = settings

    def add_input_type(self, name: str, factory: Callable[[], Any]) -> None:
        """Provide the encoder input type ``name``, such as ``sentinel2`` chips."""
        if name in self.input_types:
            raise ValueError(f"duplicate input type: {name}")
        self.input_types[name] = factory

    def add_route_scope(self, prefixes: Iterable[str], scope: str) -> None:
        """Require ``scope`` for changing requests to paths that start with ``prefixes``."""
        self.route_scopes.append((tuple(prefixes), scope))

    def add_capability(self, order: int, factory: CapabilityFactory) -> None:
        """List ``factory(runtime)`` in API discovery, at ``order`` among the capabilities."""
        self.capabilities.append((order, factory))

    def add_service_probes(self, order: int, provider: ProbeProvider) -> None:
        """Probe ``provider(runtime)``'s services for readiness, at ``order`` among them."""
        self.service_probes.append((order, provider))

    def add_annotation_reader(self, read: Callable[..., Any]) -> None:
        """Georeference rasters by their annotation files (an AnnotationReader).

        See ``media_georeferencing.AnnotationReader``. The first reader registered is used.
        """
        self.annotation_readers.append(read)

    def add_media_headers(self, names: Iterable[str], provide: MediaHeaderProvider) -> None:
        """Add ``provide(selected)``'s headers to catalog media responses.

        ``selected`` is the media service's ``SelectedMedia``. ``names`` are the headers
        ``provide`` may set; the API lets browsers read them (CORS exposes them).
        """
        self.exposed_headers.extend(names)
        self.media_headers.append(provide)

    def add_heartbeat_events(self, record: HeartbeatRecorder, latest: HeartbeatReader) -> None:
        """Keep a part's own record of process heartbeats beside core's status store.

        ``record(runtime, service_id, observed_at)`` runs after core recorded a heartbeat
        and returns whether the part recorded it.
        ``latest(runtime, service_id)`` returns the newest time the part knows of, or None;
        the heartbeat probe uses the newer of core's and the parts' (decision P226).
        """
        self.heartbeat_events.append((record, latest))

    def add_settings(self, factory: Callable[[], type]) -> None:
        """Add the fields of the pydantic model ``factory()`` returns to core's Settings.

        The model may name its configuration file keys in a ``YAML_KEYS`` class variable.
        Core composes Settings when it is first imported, from the parts list in the
        environment.
        """
        self.settings.append(factory)

    def add_middleware(self, factory: Callable[[], type], **options: Any) -> None:
        """Add the ASGI middleware class ``factory()`` returns to the API app.

        It runs inside core's correlation, CORS and body-limit middleware, as the
        retrieval timing middleware did when core added it.
        """
        self.middleware.append((factory, options))

    def add_runtime_slots(self, *names: str, close: Iterable[str] = ()) -> None:
        """Own the runtime attributes ``names``: each starts as None in every runtime.

        The runtime closes the slots named in ``close`` when it shuts down, in the order
        the parts registered them (decision P132).
        """
        close = tuple(close)
        for name in (*names, *close):
            if not name.isidentifier() or name.startswith("__"):
                raise ValueError(f"invalid runtime slot: {name}")
            if name not in self.runtime_slots:
                self.runtime_slots.append(name)
        for name in close:
            if name not in self.closed_slots:
                self.closed_slots.append(name)

    def attach(self, runtime: Any, stage: str) -> None:
        for hook in self.runtime_hooks[stage]:
            hook(runtime)


@dataclass(frozen=True)
class ListedPart:
    """One entry of a parts list (contracts/schemas/configuration/parts-v1.schema.json)."""

    name: str
    module: str
    # The API services whose processes load the part; None for every process.
    services: tuple[str, ...] | None = None
    skills: str | None = None

    def loads_in(self, role: str | None) -> bool:
        """Whether a process serving API ``role`` loads the part (every other process does)."""
        return role in (None, "all") or self.services is None or role in self.services


@dataclass(frozen=True)
class PartsList:
    parts: tuple[ListedPart, ...]
    providers: Mapping[str, str]


def parse_parts_list(document: Any) -> PartsList:
    """Check a parts list's shape and core's provider bindings (decision P136)."""
    if not isinstance(document, dict) or document.get("schema") != PARTS_SCHEMA:
        raise ValueError(f"a parts list starts with schema: {PARTS_SCHEMA}")
    if set(document) != {"schema", "parts", "providers"}:
        raise ValueError("a parts list has exactly schema, parts and providers")
    entries, names, modules = [], set(), set()
    for raw in document["parts"] or ():
        if not isinstance(raw, dict) or not {"name", "module"} <= set(raw) <= _PART_KEYS:
            raise ValueError(f"invalid part entry: {raw!r}")
        services = raw.get("services")
        if services is not None and (
            not isinstance(services, list)
            or not services
            or len(set(services)) != len(services)
            or not set(services) <= set(API_SERVICES)
        ):
            # As parts-v1.schema.json: an empty list would load the part in no API process.
            raise ValueError(
                f"part {raw['name']!r}: services is a non-empty list of distinct names from "
                f"{API_SERVICES}"
            )
        if raw["name"] in names or raw["module"] in modules:
            raise ValueError(f"part {raw['name']!r} is listed twice")
        names.add(raw["name"])
        modules.add(raw["module"])
        entries.append(
            ListedPart(
                raw["name"],
                raw["module"],
                None if services is None else tuple(services),
                raw.get("skills"),
            )
        )
    providers = document["providers"]
    if not isinstance(providers, dict) or set(providers) != set(PROVIDERS):
        raise ValueError(f"a parts list binds exactly the providers {sorted(PROVIDERS)}")
    for key, supported in PROVIDERS.items():
        value = providers[key]
        if not isinstance(value, str) or (supported is not None and value not in supported):
            raise ValueError(f"core does not support providers.{key}: {value!r}")
    return PartsList(tuple(entries), dict(providers))


@cache
def _read_parts_file(path: str, _stamp: tuple[int, int]) -> PartsList:
    import yaml

    return parse_parts_list(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def read_parts_list(path: str | Path) -> PartsList:
    """The parts list in ``path``, read once per version of the file."""
    path = Path(path)
    stat = path.stat()
    return _read_parts_file(str(path), (stat.st_mtime_ns, stat.st_size))


def parts_list_file(environ: Mapping[str, str] = os.environ) -> Path | None:
    """The parts list this process reads: the environment's, or a source checkout's."""
    raw = environ.get(PARTS_FILE_ENV)
    if raw:
        return Path(raw)
    return SOURCE_PARTS_FILE if SOURCE_PARTS_FILE.is_file() else None


def part_names(
    environ: Mapping[str, str] = os.environ, *, role: str | None = None
) -> tuple[tuple[str, ...], bool]:
    """The optional parts this process loads, in order, and whether each must exist.

    ``GEONEMO_PARTS`` overrides the parts list; ``GEONEMO_PARTS_FILE`` names it. Without
    either, a source checkout loads its development list and skips a missing part, and an
    installed server loads no optional part. A process serving one API ``role`` loads only
    the parts the list gives to it (decision P135).
    """
    raw = environ.get(PARTS_ENV)
    if raw is not None:
        return tuple(name.strip() for name in raw.split(",") if name.strip()), True
    path = parts_list_file(environ)
    if path is None:
        return (), True
    listed = read_parts_list(path).parts
    strict = bool(environ.get(PARTS_FILE_ENV))
    return tuple(part.module for part in listed if part.loads_in(role)), strict


@cache
def _loaded(names: tuple[str, ...], strict: bool) -> PartRegistry:
    return load_parts(names, strict=strict)


def environment_parts() -> PartRegistry:
    """The parts of the parts list in the environment, loaded once per list.

    For code that runs without a runtime at hand; a runtime has its own ``parts``.
    """
    return _loaded(*part_names())


def runtime_parts(runtime: Any) -> PartRegistry:
    """The runtime's parts, or the parts list in the environment."""
    return getattr(runtime, "parts", None) or environment_parts()


def retrieval_model(parts: PartRegistry, name: str) -> Any:
    """The retrieval model module registered as ``name``."""
    if name not in parts.retrieval_models:
        raise ValueError(f"the {name} retrieval model needs its pack")
    return importlib.import_module(parts.retrieval_models[name])


def command_settings() -> Any:
    """The settings a part's admin command reads, as the admin CLI's own commands read them.

    A router gets the runtime from ``api.deps``; a command a part registers with
    ``add_cli`` calls this, or ``command_runtime``, when it runs. So a reference part's
    commands import no core module outside the router extension (rule R1).
    """
    from .config import get_settings

    return get_settings()


def command_runtime() -> Any:
    """A runtime for a part's admin command, built like the admin CLI's; the command closes it."""
    from .runtime import ServiceRuntime

    return ServiceRuntime.from_environment()


def _missing(error: ModuleNotFoundError, name: str) -> bool:
    """True when the part module itself, or a package containing it, is absent."""
    return error.name is not None and (name == error.name or name.startswith(error.name + "."))


def load_parts(
    names: Iterable[str] | None = None, *, strict: bool = True, role: str | None = None
) -> PartRegistry:
    """Import each part module and let it register.

    The toolkit's tiers (``TOOLKIT_PARTS``) register first, in every registry; ``names``
    lists only the optional parts. Without ``names``, the environment's parts list for
    API ``role`` decides (``part_names``). A listed part must exist, unless ``strict`` is
    false, as for a source checkout's development list.
    """
    if names is None:
        names, strict = part_names(role=role)
    registry = PartRegistry()
    for name in TOOLKIT_PARTS:
        importlib.import_module(name).register(registry)
    for name in dict.fromkeys(names):  # once each
        if name in TOOLKIT_PARTS:
            continue
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if not strict and _missing(exc, name):
                continue
            raise
        module.register(registry)
        registry.names.append(name)
    return registry
