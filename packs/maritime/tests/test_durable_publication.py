# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A durable task's Ship publications match their evidence, and retries reuse frozen bytes.

The maritime pack's publication check (``vessel_detection/publication.py``) runs before
core's durable calls freeze a durable task's first publication attempt (decision P213).
"""

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from geonemo.client import CatalogMediaAssetDraft, CatalogMediaManifestDraft
from geonemo.client.artifacts import ArtifactDraft, Source, stable_artifact_id
from geonemo.client.artifacts import KnowledgeArtifact as ClientArtifact
from geonemo.client.orchestration import (
    FrozenPublication,
    WorkloadAdmission,
    WorkloadInstance,
)
from geonemo.core import durable_calls, parts
from geonemo.core.access.context import current_principal
from geonemo.core.conflicts import ConflictError
from geonemo.core.orchestration import current_workload
from geonemo.knowledge.gkb.artifacts import KnowledgeArtifact, draft_from_dict
from geonemo.knowledge.gkb.repository import FilesystemKnowledgeRepository
from geonemo.knowledge.gkb.sink import RepositoryKnowledgeSink
from geonemo.packs.maritime.client.ship import DETECTION, digest
from geonemo.packs.maritime.client.vessel_detection import (
    CollectionRecordRef,
    VesselDetectionResult,
    VesselRunPhase,
    VesselSensor,
)
from geonemo.packs.maritime.vessel_detection import publication
from geonemo.packs.maritime.vessel_detection.memory import MemoryVesselDetectionStore
from geonemo.packs.maritime.vessel_detection.regional_evidence import (
    NAMESPACE,
    finding_row,
    validate_assessment,
)
from geonemo.packs.maritime.vessel_detection.runtime_profiles import S1, S2

PROJECT = "coast-project"
COLLECTION = "coast-most-recent"


def _source(sensor):
    """A complete SAFE manifest for one Sentinel-1 or Sentinel-2 product."""

    def asset(name, role, *, polarization=None, band=None, resolution=None):
        measurement = role == "measurement"
        return CatalogMediaAssetDraft(
            id=name.replace("/", "-"),
            label=name,
            roles=("inspection", "download") if measurement else ("download",),
            relative_path=name,
            media_type="image/tiff" if measurement else "application/xml",
            byte_size=10,
            sha256="3" * 64,
            semantic_role=role,
            polarization=polarization,
            spectral_band=band,
            resolution_m=resolution,
        )

    assets = [asset("manifest.safe", "manifest")]
    if sensor == VesselSensor.SENTINEL_1:
        for polarization in ("VV", "VH"):
            for role in ("measurement", "annotation", "calibration", "noise"):
                name = f"{role}-{polarization}." + ("tif" if role == "measurement" else "xml")
                assets.append(asset(name, role, polarization=polarization))
    else:
        for band in ("B04", "B03", "B02", "B05", "B06", "B07", "B08", "B11", "B12"):
            resolution = 10 if band in {"B04", "B03", "B02", "B08"} else 20
            assets.append(asset(band + ".tif", "measurement", band=band, resolution=resolution))
        assets.extend(
            [
                asset("MTD_MSIL2A.xml", "metadata"),
                asset("granule/MTD_TL.xml", "metadata"),
                asset("SCL.xml", "classification", band="SCL", resolution=20),
            ]
        )
    return CatalogMediaManifestDraft(
        contract_version="2.1",
        product_root="product.SAFE",
        canonical_safe_name=(
            "S1_IW_GRDH_TEST.SAFE" if sensor == VesselSensor.SENTINEL_1 else "S2_TEST.SAFE"
        ),
        product_type="GRD" if sensor == VesselSensor.SENTINEL_1 else "S2MSI2A",
        completeness="complete-safe",
        inventory_sha256="1" * 64,
        tree_sha256="2" * 64,
        assets=tuple(assets),
        default_inspection_asset_id=assets[1].id,
        total_byte_size=len(assets) * 10,
    )


def _committed_finding(tmp_path, sensor, count):
    """A succeeded detector run and its committed Ship finding, as the live roles leave them.

    The retired collection sweeps' fixture built these before #91; the durable observers
    (``vessel-collection-observer``) publish the same finding through the generic path.
    """
    manifest = _source(sensor)
    store = MemoryVesselDetectionStore()
    run = store.create_run(
        project_id=PROJECT,
        sensor=sensor,
        source=CollectionRecordRef(collection=COLLECTION, record_id="scene"),
        idempotency_key="publication-fixture",
    )
    profile = S1 if sensor == VesselSensor.SENTINEL_1 else S2
    completed_at = datetime.now(UTC)
    result = VesselDetectionResult(
        run_id=run.id,
        sensor=sensor,
        source={
            "collection": COLLECTION,
            "record_id": "scene",
            "product_type": manifest.product_type,
            "canonical_product_name": manifest.canonical_safe_name,
            "inventory_sha256": manifest.inventory_sha256,
            "tree_sha256": manifest.tree_sha256,
        },
        detections=tuple(
            {
                "id": f"candidate-{i}",
                "classification": "vessel_candidate",
                "geometry": {"type": "Point", "coordinates": [4.032, 51.968]},
                "confidence": 0.8,
                "calibrated": False,
                "score_type": "detector_score",
            }
            for i in range(count)
        ),
        total=count,
        completed_at=completed_at,
        limitations=("OFFLINE_DETERMINISTIC_FIXTURE",),
        provenance={
            "service_version": "1",
            "tool_version": "1",
            "model": profile.model,
            "model_revision": profile.model_revision,
            "checkpoint_sha256": profile.checkpoint_sha256,
            "preprocessing_profile": profile.preprocessing,
            "worker_image": f"offline/s{1 if sensor == VesselSensor.SENTINEL_1 else 2}:fixed",
        },
    )
    store.set_phase(run.id, project_id=PROJECT, phase=VesselRunPhase.INFERENCE)
    store.complete_run(run.id, result, project_id=PROJECT)
    pages, cursor = [], None
    while True:
        page = store.get_result(run.id, project_id=PROJECT, limit=200, cursor=cursor)
        pages.append(page.model_dump(mode="json"))
        cursor = page.next_cursor
        if cursor is None:
            break
    key = "collection-finding:scene"
    artifact_id = stable_artifact_id(key)
    created_at = completed_at.replace(microsecond=0)
    skills = os.environ.get("GEONEMO_TEST_SKILLS_ROOT")
    if skills:
        # The maritime skill's own builder, when the skills are checked out (ci/validate.sh).
        script = Path(skills) / "skills/geonemo-ship-knowledge/scripts/build_ship_observation.py"
        payload = {
            "bundle": {
                "run": store.get_run(run.id, project_id=PROJECT).model_dump(mode="json"),
                "result_pages": pages,
            },
            "limitations": [],
            "catalog_context": {
                "collection": COLLECTION,
                "record_id": "scene",
                "acquired_at": "2026-09-01T00:00:00Z",
            },
            "idempotency_key": key,
            "artifact_id": artifact_id,
            "project_id": PROJECT,
            "created_at": created_at.isoformat(),
        }
        response = subprocess.run(
            [sys.executable, str(script), "build-finding"],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        draft = json.loads(response.stdout)["data"]["draft"]
        draft["supersedes"] = []
        markdown = ClientArtifact.from_draft(draft_from_dict(draft)).markdown
    else:
        aggregate = {k: v for k, v in pages[0].items() if k != "next_cursor"}
        aggregate["detections"] = [d for p in pages for d in p["detections"]]
        extension = {k: v for k, v in aggregate.items() if k != "schema_version"}
        extension.update(
            service_result_schema=aggregate["schema_version"],
            page_digests=[digest(p) for p in pages],
            analysis_digest=digest(aggregate),
        )
        markdown = ClientArtifact.from_draft(
            ArtifactDraft(
                artifact_id=artifact_id,
                project_id=PROJECT,
                kind="observation",
                title="Vessel finding",
                summary="Complete detector result",
                source=Source("offline-fixture"),
                confidence=1,
                finding="Vessel candidates are uncalibrated detector outputs.",
                created_at=created_at,
                extensions={DETECTION: extension},
                supersedes=[],
            )
        ).markdown
    repository = FilesystemKnowledgeRepository(tmp_path / "gkb")
    RepositoryKnowledgeSink(repository).contribute_artifact(
        KnowledgeArtifact.parse(markdown), idempotency_key=key
    )
    runtime = SimpleNamespace(
        vessel_detection_store=store,
        repository=repository,
        validate_artifact=KnowledgeArtifact.parse,
    )
    return runtime, markdown


class FrozenPublications:
    """The orchestration port's frozen publications, in memory: the first stored wins."""

    def __init__(self):
        self.rows = {}

    def publication(self, deployment_id, key):
        return self.rows.get((deployment_id, key))

    def freeze_publication(self, deployment_id, key, request):
        return self.rows.setdefault(
            (deployment_id, key),
            FrozenPublication(
                key=key, artifact_id=request.artifact_id, markdown=request.markdown
            ),
        )


@pytest.fixture
def durable_task():
    """A durable task's request, admitted for the publishing instance."""
    instance = WorkloadInstance(
        id="generic",
        durable=True,
        project_id=PROJECT,
        collections=[COLLECTION],
        publication_requested=True,
    )
    admission = WorkloadAdmission(
        deployment_id="deployment", owner_id="owner", active=True, instance=instance
    )
    principal_token = current_principal.set(SimpleNamespace(deployment_id="deployment"))
    workload_token = current_workload.set(admission)
    yield admission
    current_workload.reset(workload_token)
    current_principal.reset(principal_token)


@pytest.mark.parametrize("sensor", [VesselSensor.SENTINEL_1, VesselSensor.SENTINEL_2])
@pytest.mark.parametrize("count", [0, 253])
def test_generic_publication_exact_pages_and_recovery(tmp_path, durable_task, sensor, count):
    runtime, markdown = _committed_finding(tmp_path, sensor, count)
    runtime.orchestration = FrozenPublications()
    runtime.parts = parts.load_parts(("geonemo.packs.maritime.vessel_detection.part",))
    runtime.artifact_parser = KnowledgeArtifact.parse
    instance = durable_task.instance
    artifact = KnowledgeArtifact.parse(markdown)
    frozen, identity = durable_calls.freeze_publication(runtime, artifact, "publication-key")
    assert frozen.metadata["extensions"][DETECTION]["total"] == count
    assert frozen.markdown == runtime.repository.get(artifact.artifact_id).markdown
    # A fresh scheduler/client can recover the issued bytes without model prose.
    resumed, same = durable_calls.freeze_publication(runtime, artifact, "publication-key")
    assert same == identity and resumed.markdown == frozen.markdown
    assert runtime.orchestration.rows[identity].markdown == frozen.markdown
    tampered = artifact.markdown.replace(
        artifact.metadata["extensions"][DETECTION]["page_digests"][0], "f" * 64
    )
    with pytest.raises(ConflictError, match="authoritative"):
        durable_calls.freeze_publication(
            runtime, KnowledgeArtifact.parse(tampered), "tampered-key"
        )
    assert len(runtime.orchestration.rows) == 1  # A refused attempt freezes nothing.
    metadata = dict(artifact.metadata)
    metadata.update(
        artifact_id="gkb_regional",
        kind="inference",
        document_type="summary",
        derived_from=[artifact.artifact_id],
        extensions={
            NAMESPACE: {
                "source_artifact_ids": [artifact.artifact_id],
                "source_count": 1,
                "source_set_sha256": digest([artifact.artifact_id]),
                "ordering_time_basis": "source_acquisition_time",
                "series": [finding_row(artifact)],
                "changes": [],
                "outcomes": [],
            }
        },
    )
    regional = KnowledgeArtifact.parse(
        "---\n"
        + yaml.safe_dump(metadata)
        + "---\n\n# "
        + metadata["title"]
        + "\n\n"
        + artifact.markdown.split("---", 2)[2].split("\n", 2)[-1]
    )
    runtime.vessel_detection_store = None  # Temporary run records have been evicted.
    validate_assessment(runtime, instance, regional)
    assert publication.check_publication(runtime, durable_task, regional) is regional


def test_a_publication_without_ship_extensions_passes_unchanged(durable_task):
    generic = SimpleNamespace(metadata={"extensions": {"example.note/v1": {}}})
    assert publication.check_publication(SimpleNamespace(), durable_task, generic) is generic


def test_the_maritime_pack_checks_what_durable_tasks_publish():
    registry = parts.load_parts(("geonemo.packs.maritime.vessel_detection.part",))
    assert len(registry.publication_checks) == 1
