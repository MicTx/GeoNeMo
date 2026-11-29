# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Concrete Services model/source composition over an explicitly admitted backend."""

from __future__ import annotations

from geonemo.core.parts import retrieval_model, runtime_parts

from .catalog import CatalogProducts
from .contracts import EmbeddingSpace
from .host import RetrievalHost
from .pipeline import Budget
from .providers import ProviderBindings
from .retrieval import RetrievalProfile
from .sources import GkbSources


def _retrieval_model(runtime, name):
    """The retrieval model module a pack registered (``PartRegistry.add_retrieval_model``)."""
    return retrieval_model(runtime_parts(runtime), name)


def _model_arguments(runtime, arguments):
    """Each retrieval model's arguments, by model name, in name order (decision P133).

    A model's arguments start with its name: ``<model>_profile_id`` is the model's
    ``profile_id``. A model is enabled by its ``profile_id``, and an enabled model needs
    its pack.
    """
    registered = runtime_parts(runtime).retrieval_models
    models: dict[str, dict] = {}
    for key, value in arguments.items():
        name = next((n for n in registered if key.startswith(n + "_")), None)
        if name is None:
            if key.endswith("_profile_id"):
                if value:
                    model = key.removesuffix("_profile_id")
                    raise ValueError(f"the {model} retrieval model needs its pack")
                continue
            raise TypeError(f"create_model_host() got an unexpected keyword argument {key!r}")
        models.setdefault(name, {})[key.removeprefix(name + "_")] = value
    return dict(sorted(models.items()))


def create_model_host(
    runtime,
    registry,
    artifacts,
    index,
    *,
    authorize,
    catalog_allowed,
    gkb_allowed,
    budget=Budget(),
    allow_vector_imports=False,
    allow_prepared_inputs=False,
    external_contracts=(),
    dataset_sources=None,
    catalog_scopes=(),
    gkb_scopes=(),
    **model_arguments,
):
    """Share sources, grants, artifacts and index across the two supported codecs.

    The embedding profiles and private gateway connections come from the existing
    runtime. Caller-supplied policies govern source/corpus access, and the supplied
    index owns build admission and evidence. This function neither provisions state
    nor grants resources. Use the same arguments in API and worker processes.

    Each model pack's arguments, ``<model>_profile_id`` and the rest, start with the name
    its pack registered the model under.
    """
    models = _model_arguments(runtime, model_arguments)
    for name, arguments in models.items():
        check = getattr(_retrieval_model(runtime, name), "check_arguments", None)
        if check is not None:
            check(**arguments)
    enabled = {name: arguments for name, arguments in models.items() if arguments.get("profile_id")}
    if not enabled and not external_contracts:
        raise ValueError("enable at least one retrieval model profile")
    products = CatalogProducts(runtime, allowed=catalog_allowed, scopes=catalog_scopes)
    sources = {
        "catalog": products,
        "gkb": GkbSources(
            runtime.repository,
            allowed=gkb_allowed,
            catalog=getattr(runtime, "artifact_catalog", None),
            scopes=gkb_scopes,
        ),
    }
    if dataset_sources is not None:
        sources["dataset"] = dataset_sources
    recipes, spaces, profiles_by_space, preparers, encoder_types = [], [], {}, {}, {}

    def add(profile, recipe, preparer, encoder, *, output="pooled"):
        space = EmbeddingSpace(
            profile.model_identity,
            profile.model_revision,
            recipe.id,
            profile.dimension,
            metric="squared_l2",
            output=output,
        )
        recipes.append(recipe)
        spaces.append(space)
        profiles_by_space[space.id] = profile.id
        preparers[recipe.preparer] = preparer
        encoder_types[space.id] = encoder

    # Each enabled model's recipes and encoder come from its pack, in model name order.
    for name, arguments in enabled.items():
        model = _retrieval_model(runtime, name)
        for profile, recipe, preparer, encoder, output in model.contribute(
            runtime, products, **arguments, budget=budget
        ):
            add(profile, recipe, preparer, encoder, output=output)

    external_space_ids = set()
    for recipe, space in external_contracts:
        recipes.append(recipe)
        spaces.append(space)
        external_space_ids.add(space.id)

    bindings = ProviderBindings(runtime.embedding_service, profiles_by_space)

    profiles = [
        RetrievalProfile(
            (space.id,),
            group_by="representation" if space.id in external_space_ids else "source",
        )
        for space in spaces
    ]
    if 1 < len(spaces) <= 8:
        # Fusion keeps each scientific space separate and requires an explicit
        # query for every channel; only source ranks are combined.
        profiles.append(RetrievalProfile(tuple(space.id for space in spaces), group_by="source"))
    # Larger deployments retain isolated per-space profiles. Enabling another
    # archived space must never expand a request's eight-channel query budget.
    host = RetrievalHost(
        registry,
        artifacts,
        index,
        sources,
        recipes,
        spaces,
        profiles,
        preparers,
        {space_id: encoder(bindings) for space_id, encoder in encoder_types.items()},
        authorize=authorize,
        execution_grant=bindings.grant,
        admit=bindings.job_admit,
        query_admit=bindings.query_admit,
        maintenance_admit=bindings.maintenance_admit,
        budget=budget,
        allow_vector_imports=allow_vector_imports,
        allow_prepared_inputs=allow_prepared_inputs,
        external_space_ids=external_space_ids,
        execution_profiles=profiles_by_space,
    )
    bindings.validate_job = host.validate_job
    return host
