# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Knowledge's settings: the GKB, the catalog, media, embeddings and retrieval.

Core composes these fields into its Settings (``PartRegistry.add_settings``), so they read
the same ``GEONEMO_`` environment variables and configuration file keys as before
(decision P131).
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator


class KnowledgeSettings(BaseModel):
    """The GKB, the catalog, collection layers, media, embedding hosting and retrieval."""

    # (configuration file section, key) -> field name
    YAML_KEYS: ClassVar[dict[tuple[str, str], str]] = {
        ("gkb", "enabled"): "gkb_enabled",
        ("collection_layers", "enabled"): "collection_layers_enabled",
        ("gkb", "writer_set_id"): "gkb_writer_set_id",
        ("gkb", "writer_lease_ttl_seconds"): "gkb_writer_lease_ttl_seconds",
        ("gkb", "writer_lease_refresh_seconds"): "gkb_writer_lease_refresh_seconds",
        ("gkb", "compaction_target_mib"): "gkb_compaction_target_mib",
        ("gkb", "compaction_max_artifacts"): "gkb_compaction_max_artifacts",
        ("gkb", "compaction_grace_minutes"): "gkb_compaction_grace_minutes",
        ("gkb", "loose_retention_days"): "gkb_loose_retention_days",
        ("gkb", "backup_interval_minutes"): "gkb_backup_interval_minutes",
    }

    collection_layers_enabled: bool = Field(
        default=False,
        description=(
            "Whether the collection layers area (generic layer records and ontology views) is"
            " served."
        ),
    )
    collection_assets_root: Path = Field(
        default=Path("/var/lib/geonemo/collection-assets"),
        description="Directory holding collection layer assets.",
    )

    gkb_root: Path = Field(
        default=Path("/var/lib/geonemo/gkb"),
        description=(
            "Canonical GKB Markdown root. The single source of truth; PostgreSQL projections "
            "are rebuilt from it."
        ),
    )
    media_roots: list[Path] = Field(
        default_factory=lambda: [Path("/storage")],
        description=(
            "Directories the media and ingest endpoints may read files from. JSON list of paths."
        ),
    )
    media_product_roots: dict[str, Path] = Field(
        default_factory=dict,
        description=(
            "Directory serving the source files of each product type, by product name. JSON object."
        ),
    )
    media_preview_product_roots: dict[str, Path] = Field(
        default_factory=dict,
        description=(
            "Directory serving the preview files of each product type, by product name. JSON "
            "object."
        ),
    )
    max_ingest_media_bytes: int = Field(
        default=20 * 1024 * 1024,
        ge=1,
        description="Largest media file ingested into a record, in bytes.",
    )
    max_ingest_directory_files: int = Field(
        default=5_000,
        ge=1,
        le=100_000,
        description="Most files one directory ingest may take in (1-100000).",
    )
    media_gateway_enabled: bool = Field(
        default=False,
        description="Whether the media gateway serves catalog media; reported in discovery.",
    )
    max_media_source_bytes: int = Field(
        default=100 * 1024 * 1024,
        ge=1,
        description="Largest source media file the gateway reads, in bytes.",
    )
    max_media_pixels: int = Field(
        default=100_000_000, ge=1, description="Largest image the gateway decodes, in pixels."
    )
    max_manifest_media_source_bytes: int = Field(
        default=2 * 1024**3,
        ge=1,
        le=2 * 1024**3,
        description="Largest media file named by a product manifest, in bytes (at most 2 GiB).",
    )
    max_manifest_media_pixels: int = Field(
        default=1_000_000_000,
        ge=1,
        le=1_000_000_000,
        description="Largest image named by a product manifest, in pixels (at most 1,000,000,000).",
    )
    max_manifest_media_download_bytes: int = Field(
        default=2 * 1024**3,
        ge=1,
        le=2 * 1024**3,
        description="Most bytes read when downloading a manifest's media (at most 2 GiB).",
    )
    max_media_response_bytes: int = Field(
        default=20 * 1024 * 1024,
        ge=1,
        description="Largest media response the gateway returns, in bytes.",
    )
    extension_registry_root: Path = Field(
        default=Path("/etc/geonemo/extensions"),
        description=(
            "Directory of GKB extension schema manifests, loaded before those of the loaded parts."
        ),
    )
    gkb_database_url: SecretStr = Field(
        default=SecretStr("postgresql://geonemo_gkb_runtime@postgres:5432/geonemo_gkb"),
        description="Connection URL of the GKB projection database, used at runtime. Secret.",
    )
    catalog_database_url: SecretStr = Field(
        default=SecretStr("postgresql://geonemo_catalog_runtime@postgres:5432/geonemo_catalog"),
        description="Connection URL of the catalog database, used at runtime. Secret.",
    )
    gkb_migration_database_url: SecretStr = Field(
        default=SecretStr("postgresql://geonemo_gkb_migrator@postgres:5432/geonemo_gkb"),
        description=(
            "Connection URL of the GKB projection database for schema migrations, a login "
            "with schema rights. Secret."
        ),
    )
    catalog_migration_database_url: SecretStr = Field(
        default=SecretStr("postgresql://geonemo_catalog_migrator@postgres:5432/geonemo_catalog"),
        description=(
            "Connection URL of the catalog database for schema migrations, a login with "
            "schema rights. Secret."
        ),
    )
    gkb_projection_enabled: bool = Field(
        default=True,
        description=(
            "Whether the PostgreSQL GKB projection is built and read; the canonical Markdown "
            "is unaffected."
        ),
    )
    gkb_enabled: bool = Field(default=True, description="Whether the GKB is enabled.")
    gkb_writer_set_id: str = Field(
        default="geonemo-services-v1",
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
        description=(
            "Identifier of the one writer set allowed to write the canonical GKB root; "
            "letters, digits, dot, underscore and hyphen."
        ),
    )
    gkb_writer_lease_ttl_seconds: float = Field(
        default=30.0,
        ge=5,
        le=3600,
        description="Seconds a GKB writer lease lasts without a refresh (5-3600).",
    )
    gkb_writer_lease_refresh_seconds: float = Field(
        default=10.0,
        ge=1,
        description=(
            "Seconds between refreshes of the GKB writer lease; must be shorter than the lease TTL."
        ),
    )

    catalog_collection: str = Field(
        default="imagery",
        description="Name of the catalog collection the server creates and serves by default.",
    )
    # The deployment's embedding profiles (rule R3). The toolkit has none by default: a
    # profile's adapter and input types may come from packs, so each deployment names its
    # file (deploy/compose.yml names deploy/configs/embedding-models.yaml; P108).
    embedding_models_file: Path | None = Field(
        default=None,
        description=(
            "Path of the YAML file naming the deployment's embedding profiles. Unset, there "
            "are none."
        ),
    )
    retrieval_config_file: Path | None = Field(
        default=None,
        description=(
            "Path of the YAML file configuring hosted retrieval. Unset, retrieval is not "
            "configured."
        ),
    )
    retrieval_worker_required: bool = Field(
        default=False,
        description=(
            "Whether health reports the retrieval worker as required, so a missing worker is "
            "unhealthy."
        ),
    )

    @field_validator("retrieval_config_file", "embedding_models_file", mode="before")
    @classmethod
    def optional_retrieval_config(cls, value):
        return None if value == "" else value

    gkb_s3_endpoint: str | None = Field(
        default=None,
        description=(
            "Endpoint URL of the S3-compatible store for GKB backups. Unset disables the backup."
        ),
    )
    gkb_s3_bucket: str | None = Field(default=None, description="Bucket for GKB backups.")
    gkb_s3_prefix: str = Field(
        default="gkb", description="Key prefix inside the bucket for GKB backups."
    )
    gkb_s3_region: str = Field(default="us-east-1", description="Region of the GKB backup bucket.")
    gkb_s3_access_key: SecretStr | None = Field(
        default=None, description="Access key for the GKB backup store. Secret."
    )
    gkb_s3_secret_key: SecretStr | None = Field(
        default=None, description="Secret key for the GKB backup store. Secret."
    )
    gkb_s3_require_versioning: bool = Field(
        default=True,
        description=(
            "Whether the backup bucket must have object versioning enabled; the backup fails "
            "if not."
        ),
    )
    gkb_s3_require_object_lock: bool = Field(
        default=False,
        description=(
            "Whether the backup bucket must have object lock enabled; the backup fails if not."
        ),
    )
    gkb_backup_interval_minutes: int = Field(
        default=15, ge=1, description="Minutes between GKB backups (at least 1)."
    )
    gkb_compaction_grace_minutes: int = Field(
        default=15,
        ge=0,
        le=1440,
        description=(
            "Minutes after midnight UTC during which the previous day is not yet compacted "
            "(0-1440)."
        ),
    )
    gkb_compaction_target_mib: int = Field(
        default=64, ge=1, description="Target size in MiB of one compacted GKB pack."
    )
    gkb_compaction_max_artifacts: int = Field(
        default=10_000, ge=1, description="Most artifacts in one compacted GKB pack."
    )
    gkb_loose_retention_days: int = Field(
        default=7,
        ge=0,
        description="Days a loose artifact is kept after it has been compacted into a pack.",
    )

    inference_gateways_file: Path = Field(
        default=Path("deploy/configs/inference-gateways.yaml"),
        description="Path of the YAML file naming the inference gateways the server may call.",
    )

    @model_validator(mode="after")
    def validate_writer_lease_window(self):
        if self.gkb_writer_lease_refresh_seconds >= self.gkb_writer_lease_ttl_seconds:
            raise ValueError("GKB writer lease refresh must be shorter than its TTL")
        return self

    def resolve_catalog_database_url(self) -> str:
        return self.catalog_database_url.get_secret_value()

    def resolve_gkb_database_url(self) -> str:
        return self.gkb_database_url.get_secret_value()

    def resolve_catalog_migration_database_url(self) -> str:
        return self.catalog_migration_database_url.get_secret_value()

    def resolve_gkb_migration_database_url(self) -> str:
        return self.gkb_migration_database_url.get_secret_value()
