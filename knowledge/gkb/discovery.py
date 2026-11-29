# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned, self-contained discovery documents embedded in every GKB corpus."""

from __future__ import annotations

ROOT_README_MARKER = "<!-- gkb-generated: root-readme/v2 -->"
PROJECT_README_MARKER = "<!-- gkb-generated: project-readme/v2 -->"
AGENT_GUIDE_MARKER = "<!-- gkb-generated: agent-guide/v1 -->"

LEGACY_ROOT_README = (
    "# Geospatial Knowledge Base\n\n"
    "Canonical Markdown is under `projects/<project>/journal` for the "
    "open day and `projects/<project>/days` for compacted history.\n\n"
    "Use `grep -Rin <term> .` for filesystem-native discovery. "
    "`GKB_STATE.yaml` records corpus, compaction, and backup freshness.\n"
)


def root_readme() -> str:
    return f"""\
{ROOT_README_MARKER}
# Geospatial Knowledge Base

This directory is the operational source of truth for the GKB. Knowledge is immutable
CommonMark Markdown with YAML front matter. PostgreSQL indexes are rebuildable; files
under this root are canonical.

Start here:

1. Read `GKB_STATE.yaml` for corpus, projection, compaction, and backup freshness.
2. Read `AGENT_GUIDE.md` for the retrieval and contribution contract.
3. Choose a project under `projects/`.
4. Read daily summaries first, recent journal entries second, then packed history.

Do not edit, rename, delete, or create files directly. Contribute through the GKB
API, CLI, or `KnowledgeSink`.
"""


def agent_guide() -> str:
    return f"""\
{AGENT_GUIDE_MARKER}
# GKB agent guide

This guide is intentionally self-contained. It is safe to use without the harness,
PostgreSQL, S3, network access, or external documentation.

## What is authoritative

- Canonical knowledge is immutable Markdown under `projects/`.
- `GKB_STATE.yaml` reports freshness. A projection sequence behind the committed
  sequence means indexed results may omit recent files.
- `.operations/` contains retry and locator metadata. It is not knowledge.
- S3 is backup only and is never an agent read path.

## Directory map

```text
projects/<project>/
  journal/YYYY/MM/DD/HH/<hash>/<artifact-id>.md   # recent loose artifacts
  days/YYYY/MM/DD/
    summaries/project.md                          # begin closed-day reading here
    summaries/subjects/*.md                       # subject-specific synthesis
    manifest.yaml                                 # day inventory and hashes
    artifacts.idx.jsonl                           # artifact byte ranges
    packs/*.md                                    # exact historical artifact bytes
```

Compaction concatenates exact artifact bytes into packs. It does not summarize,
deduplicate, supersede, or discard findings. Summary files are additional derived
artifacts with lineage; they never replace their sources.

## Retrieval protocol

1. Read `GKB_STATE.yaml` and the selected project README.
2. If an indexed GKB query is available and current, use it for spatial, temporal,
   lexical, or semantic ranking.
3. Resolve every selected result to its canonical Markdown.
4. Read project and subject summaries first.
5. Check recent journal artifacts and summary sections describing revisions or
   competing findings.
6. Follow `derived_from`, `supersedes`, `relations`, and evidence URIs into atomic
   findings before drawing a conclusion.
7. If projections are stale or unavailable, search files directly:

```bash
grep -Rin -C 6 "search terms" projects/<project>
find projects/<project>/days -path "*/summaries/*.md" -print
find projects/<project>/journal -name "*.md" -print
```

A match in a pack is readable in place. Use the artifact ID and
`artifacts.idx.jsonl` when exact document boundaries are required. Cite stable
artifact IDs, never pack offsets.

## Interpretation rules

- `observation` reports a direct tool, sensor, or human observation.
- `inference` derives a conclusion and should cite `derived_from`.
- `assertion` records a belief or review decision without claiming direct sensing.
- Confidence is source-calibrated, not a universal probability.
- Evidence and limitations are part of the finding.
- A newer artifact may declare `supersedes`; the older artifact remains history.
- Competing successors and contradictory findings remain visible. Do not silently
  select one without explaining the evidence and review state.
- Summaries are navigation aids. Verify important claims against atomic sources.

## Contribution contract

The filesystem is read-only to agents. Create a new immutable artifact through the
GKB API, CLI, or `KnowledgeSink`. Include a title, standalone summary, source,
confidence, and nonempty `Finding`, `Evidence`, and `Limitations` sections. Cite
source artifact IDs in `derived_from`; declare corrections with `supersedes`.
Arbitrary skill data belongs in namespaced `extensions`, with its important meaning
also explained in prose.

Never edit an earlier artifact to correct it. Never write directly into `journal/`,
`days/`, `.operations/`, or pack files.
"""


def project_readme(project_id: str) -> str:
    return f"""\
{PROJECT_README_MARKER}
# GKB project: {project_id}

This project contains canonical immutable Markdown.

- Start closed-day discovery in `days/YYYY/MM/DD/summaries/`.
- Search the recent open journal in `journal/YYYY/MM/DD/`.
- Use `days/YYYY/MM/DD/manifest.yaml` to verify day membership.
- Use `days/YYYY/MM/DD/artifacts.idx.jsonl` to resolve exact ranges in `packs/`.
- Follow artifact IDs, lineage, supersession, relations, evidence, and limitations.

Read the corpus-root `AGENT_GUIDE.md` before interpreting or contributing knowledge.
Do not modify this tree directly.
"""


def legacy_project_readme(project_id: str) -> str:
    return (
        f"# GKB project: {project_id}\n\n"
        "`journal/` contains loose artifacts for recent UTC days. "
        "`days/` contains lossless Markdown packs, lookup indexes, manifests, "
        "and lineage-backed summaries for closed days.\n"
    )
