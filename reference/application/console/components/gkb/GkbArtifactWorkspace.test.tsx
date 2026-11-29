// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { renderWithQueries, withCapabilities } from "@/test-utils";
import { fireEvent, screen, waitFor, within, type RenderOptions } from "@testing-library/react";
import type { ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "@/lib/api";
import { TOOLKIT_CAPABILITIES } from "@/lib/capability-fixtures";
import type { GkbArtifactDetail } from "@/lib/types";
import { ShipFindingView } from "@/plugins/ship-findings/ShipFindingView";
import { GkbArtifactWorkspace } from "./GkbArtifactWorkspace";

vi.mock("@/lib/api", () => ({
  api: {
    getGkbArtifact: vi.fn(),
    getGkbArtifactActivity: vi.fn(),
  },
}));
// The maritime plugin's view, which the workspace reaches only through the plugin registry.
vi.mock("@/plugins/ship-findings/ShipFindingView", () => ({
  ShipFindingView: vi.fn(({ artifactId }: { artifactId: string }) => <section aria-label="Ship findings view">{artifactId}</section>),
}));

/** Renders inside a deployment with every part, as the shell would. */
function render(element: ReactElement, options?: RenderOptions) {
  return renderWithQueries(element, { wrapper: withCapabilities(), ...options });
}

const detail: GkbArtifactDetail = {
  artifact_id: "gkb_01J00000000000000000000000",
  canonical_markdown: "---\ngkb_schema: '1.0'\n---\n# Shoreline\n",
  metadata: {
    gkb_schema: "1.0",
    artifact_id: "gkb_01J00000000000000000000000",
    title: "Shoreline finding",
    summary: "Developer-facing detail.",
    project_id: "coast",
    document_type: "finding",
    kind: "observation",
    visibility: "private",
    confidence: 0.8,
    created_at: "2026-07-30T12:00:00Z",
    source: { name: "shoreline-agent", version: "1.0" },
    evidence: [
      {
        uri: "https://example.test/evidence",
        role: "source",
        media_type: "application/geo+json",
      },
    ],
    subject: "shoreline-sector-7",
    place_names: ["Cape One"],
    tags: ["shoreline", "change"],
    measures: { distance: { value: 10, unit: "m" } },
    valid_time: { from: "2026-01-01T00:00:00Z", to: null },
    geometry: { type: "Point", coordinates: [10, 20] },
    run: { agent_id: "shoreline-agent", run_id: "run-1" },
    extensions: { "example.test/v1": { unknown_id: "opaque" } },
  },
  schema_version: "1.0",
  content_hash: "a".repeat(64),
  physical_locator_kind: "loose_file",
  sections: {
    finding: "The **shoreline** moved inland.",
    evidence: "- https://example.test/evidence",
    limitations: "- Tide was not normalized.",
  },
  catalog_status: {
    artifact_id: "gkb_01J00000000000000000000000",
    artifact_uri: "file:///gkb/artifact.md",
    content_hash: "a".repeat(64),
    committed_at: "2026-07-30T12:01:00Z",
    review_state: "reviewed",
    commit_sequence: 1,
    outbox_state: "completed",
    projections: [
      {
        projection: "artifact-search",
        version: "1",
        status: "completed",
        indexed_at: "2026-07-30T12:02:00Z",
        error: null,
      },
    ],
    diagnostics: [],
  },
  committed_at: "2026-07-30T12:01:00Z",
  review_state: "reviewed",
  outgoing_relations: [
    {
      target_artifact_id: "gkb_01J00000000000000000000002",
      relation_type: "supports",
      confidence: 0.9,
      href: "/gkb/gkb_01J00000000000000000000002",
      available: true,
    },
  ],
  activity: {
    items: [
      {
        at: "2026-07-30T12:03:00Z",
        kind: "review",
        related_artifact_id: "gkb_01J00000000000000000000003",
        available: true,
        relation_type: null,
        confidence: null,
        review_state: "reviewed",
        reviewer: "review-agent",
      },
    ],
    next_cursor: "activity-next",
    counts: { relations: 1, reviews: 1, total: 2 },
  },
  latest_activity: {
    at: "2026-07-30T12:03:00Z",
    kind: "review",
    related_artifact_id: "gkb_01J00000000000000000000003",
  },
  lifecycle_state: "current",
  superseding_artifact_id: null,
  superseding_artifact_available: null,
  references: [
    {
      path: '$["run"]["agent_id"]',
      value: "shoreline-agent",
      kind: "agent",
      href: "/agents?agent=shoreline-agent",
      external: false,
      available: true,
    },
    {
      path: '$["extensions"]["example.test/v1"]["related"]',
      value: "gkb_01J00000000000000000000999",
      kind: "artifact",
      href: "/gkb/gkb_01J00000000000000000000999",
      external: false,
      available: false,
    },
    {
      path: '$["evidence"][0]["uri"]',
      value: "https://example.test/evidence",
      kind: "external",
      href: "https://example.test/evidence",
      external: true,
      available: true,
    },
  ],
  capabilities: {
    canonical: true,
    outgoing_relations: true,
    references: true,
    incoming_relations: true,
    reviews: true,
    latest_activity: true,
    currentness: true,
    diagnostics: true,
  },
  warnings: [],
};

describe("GKB artifact workspace", () => {
  beforeEach(() => {
    vi.mocked(api.getGkbArtifact).mockReset();
    vi.mocked(api.getGkbArtifactActivity).mockReset();
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText: vi.fn() },
      configurable: true,
    });
    Object.defineProperty(URL, "createObjectURL", {
      value: vi.fn(() => "blob:test"),
      configurable: true,
    });
    Object.defineProperty(URL, "revokeObjectURL", {
      value: vi.fn(),
      configurable: true,
    });
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    vi.mocked(api.getGkbArtifact).mockResolvedValue(detail);
    vi.mocked(api.getGkbArtifactActivity).mockResolvedValue({
      items: [
        {
          at: "2026-07-30T12:00:00Z",
          kind: "relation",
          related_artifact_id: "gkb_01J00000000000000000000004",
          available: true,
          relation_type: "supports",
          confidence: 0.7,
          review_state: null,
          reviewer: null,
        },
      ],
      next_cursor: null,
      counts: { relations: 1, reviews: 1, total: 2 },
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders purpose-built immutable sections, provenance, and geometry", async () => {
    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />);

    expect(await screen.findByRole("heading", { name: "Shoreline finding" })).toBeInTheDocument();
    expect(
      screen.getByText((_, element) =>
        Boolean(element?.tagName === "P" && element.textContent === "The shoreline moved inland."),
      ),
    ).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Limitations" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Artifact geometry: Point/ })).toBeInTheDocument();
    expect(screen.getAllByText("shoreline-agent").length).toBeGreaterThan(0);
    expect(screen.getAllByText("shoreline-sector-7").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Cape One").length).toBeGreaterThan(0);
    expect(screen.getByText("shoreline, change")).toBeInTheDocument();
    expect(screen.getByText("Media type: application/geo+json")).toBeInTheDocument();
    expect(screen.queryByText("Updated")).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: /shoreline-agent/ })).toHaveAttribute(
      "href",
      "/agents?agent=shoreline-agent",
    );
    expect(screen.getByText("Raw canonical Markdown")).toBeInTheDocument();
    expect(screen.getByText("Missing target")).toBeInTheDocument();
    expect(
      screen.getAllByRole("link", {
        name: /https:\/\/example\.test\/evidence External/,
      })[0],
    ).toHaveAttribute("rel", "noopener noreferrer");
    expect(
      screen.queryByRole("link", {
        name: "gkb_01J00000000000000000000999",
      }),
    ).not.toBeInTheDocument();
  });

  it("ignores a stale detail response after the artifact ID changes", async () => {
    let resolveFirst: (value: GkbArtifactDetail) => void = () => {};
    let resolveSecond: (value: GkbArtifactDetail) => void = () => {};
    vi.mocked(api.getGkbArtifact)
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveFirst = resolve;
          }),
      )
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveSecond = resolve;
          }),
      );
    const second = {
      ...detail,
      artifact_id: "gkb_01J00000000000000000000042",
      metadata: { ...detail.metadata, title: "Second artifact" },
    };
    const { rerender } = render(
      <GkbArtifactWorkspace artifactId={detail.artifact_id} />,
    );
    rerender(<GkbArtifactWorkspace artifactId={second.artifact_id} />);

    resolveSecond(second);
    expect(
      await screen.findByRole("heading", { name: "Second artifact" }),
    ).toBeInTheDocument();
    resolveFirst(detail);
    await waitFor(() =>
      expect(
        screen.queryByRole("heading", { name: "Shoreline finding" }),
      ).not.toBeInTheDocument(),
    );
  });

  it("ignores stale paginated activity after the artifact ID changes", async () => {
    let resolveActivity: (
      value: Awaited<ReturnType<typeof api.getGkbArtifactActivity>>,
    ) => void = () => {};
    vi.mocked(api.getGkbArtifactActivity).mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveActivity = resolve;
        }),
    );
    const second = {
      ...detail,
      artifact_id: "gkb_01J00000000000000000000042",
      metadata: { ...detail.metadata, title: "Second artifact" },
      activity: {
        items: [],
        next_cursor: null,
        counts: { relations: 0, reviews: 0, total: 0 },
      },
    };
    vi.mocked(api.getGkbArtifact)
      .mockResolvedValueOnce(detail)
      .mockResolvedValueOnce(second);
    const { rerender } = render(
      <GkbArtifactWorkspace artifactId={detail.artifact_id} />,
    );
    await screen.findByRole("heading", { name: "Shoreline finding" });
    fireEvent.click(screen.getByRole("button", { name: "Load more activity" }));
    await waitFor(() => expect(api.getGkbArtifactActivity).toHaveBeenCalled());

    rerender(<GkbArtifactWorkspace artifactId={second.artifact_id} />);
    expect(
      await screen.findByRole("heading", { name: "Second artifact" }),
    ).toBeInTheDocument();
    resolveActivity({
      items: [
        {
          at: "2026-07-30T12:04:00Z",
          kind: "relation",
          related_artifact_id: "gkb_01J00000000000000000000998",
          available: true,
          relation_type: "supports",
          confidence: 0.7,
          review_state: null,
          reviewer: null,
        },
      ],
      next_cursor: null,
      counts: { relations: 1, reviews: 0, total: 1 },
    });

    await waitFor(() =>
      expect(
        screen.queryByText("gkb_01J00000000000000000000998"),
      ).not.toBeInTheDocument(),
    );
  });

  it("allows body links only when an available API descriptor names the destination", async () => {
    const bodyArtifactId = "gkb_01J00000000000000000000077";
    vi.mocked(api.getGkbArtifact).mockResolvedValueOnce({
      ...detail,
      sections: {
        ...detail.sections,
        finding: [
          `[described](gkb://artifact/${bodyArtifactId})`,
          "[unresolved](/runs?run_id=missing)",
          "[website](https://example.test/body)",
        ].join(" "),
      },
      references: [
        ...detail.references,
        {
          path: "$canonical_markdown.finding[0]",
          value: `gkb://artifact/${bodyArtifactId}`,
          kind: "artifact",
          href: `/gkb/${bodyArtifactId}`,
          external: false,
          available: true,
        },
      ],
    });

    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />);
    await screen.findByRole("heading", { name: "Shoreline finding" });

    expect(screen.getByRole("link", { name: "described" })).toHaveAttribute(
      "href",
      `/gkb/${bodyArtifactId}`,
    );
    expect(
      screen.queryByRole("link", { name: "unresolved" }),
    ).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "website External" })).toHaveAttribute(
      "target",
      "_blank",
    );
  });

  it("renders a resolved structured Evidence URI once as a link", async () => {
    const evidenceArtifactId = "gkb_01J00000000000000000000078";
    const evidenceUri = `gkb://artifact/${evidenceArtifactId}`;
    const evidenceHref = `/gkb/${evidenceArtifactId}`;
    const evidenceTitle = "Resolved source artifact";
    vi.mocked(api.getGkbArtifact).mockResolvedValueOnce({
      ...detail,
      metadata: {
        ...detail.metadata,
        evidence: [{ uri: evidenceUri, role: "source" }],
      },
      sections: {
        ...detail.sections,
        evidence: `- \`${evidenceUri}\` — source`,
      },
      references: [
        ...detail.references.filter(
          (reference) => reference.path !== '$["evidence"][0]["uri"]',
        ),
        {
          path: '$["evidence"][0]["uri"]',
          value: evidenceUri,
          kind: "artifact",
          href: evidenceHref,
          label: evidenceTitle,
          external: false,
          available: true,
        },
        {
          path: "$markdown[100]",
          value: evidenceUri,
          kind: "artifact",
          href: evidenceHref,
          label: evidenceTitle,
          external: false,
          available: true,
        },
      ],
    });

    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />);
    await screen.findByRole("heading", { name: "Shoreline finding" });

    const evidencePanel = within(screen.getByTestId("gkb-evidence"));
    const link = evidencePanel.getByRole("link", { name: evidenceTitle });
    expect(link).toHaveAttribute("href", evidenceHref);
    expect(link).toHaveAttribute("title", evidenceUri);
    expect(evidencePanel.queryByText(evidenceUri)).not.toBeInTheDocument();
  });

  it("uses resolved titles for relation, activity, and superseder links", async () => {
    const supersederId = "gkb_01J00000000000000000000088";
    vi.mocked(api.getGkbArtifact).mockResolvedValueOnce({
      ...detail,
      lifecycle_state: "superseded",
      superseding_artifact_id: supersederId,
      superseding_artifact_title: "New shoreline assessment",
      superseding_artifact_available: true,
      outgoing_relations: [
        {
          ...detail.outgoing_relations[0],
          target_artifact_title: "Supporting shoreline observation",
        },
      ],
      activity: {
        ...detail.activity,
        items: [
          {
            ...detail.activity.items[0],
            related_artifact_title: "Shoreline review decision",
          },
        ],
      },
    });

    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />);
    await screen.findByRole("heading", { name: "Shoreline finding" });

    expect(
      screen.getByRole("link", { name: "Supporting shoreline observation" }),
    ).toHaveAttribute("title", detail.outgoing_relations[0].target_artifact_id);
    expect(
      screen.getByRole("link", { name: "Shoreline review decision" }),
    ).toHaveAttribute("title", detail.activity.items[0].related_artifact_id);
    expect(
      screen.getByRole("link", {
        name: "Superseded by New shoreline assessment",
      }),
    ).toHaveAttribute("title", supersederId);
  });

  it("preserves supplemental Evidence narrative after removing structured duplicates", async () => {
    const evidenceArtifactId = "gkb_01J00000000000000000000079";
    const evidenceUri = `gkb://artifact/${evidenceArtifactId}`;
    const evidenceHref = `/gkb/${evidenceArtifactId}`;
    vi.mocked(api.getGkbArtifact).mockResolvedValueOnce({
      ...detail,
      metadata: {
        ...detail.metadata,
        evidence: [{ uri: evidenceUri, role: "source" }],
      },
      sections: {
        ...detail.sections,
        evidence: [
          `- \`${evidenceUri}\` — source`,
          "",
          "Additional **collection context** remains visible.",
        ].join("\n"),
      },
      references: [
        ...detail.references.filter(
          (reference) => reference.path !== '$["evidence"][0]["uri"]',
        ),
        {
          path: '$["evidence"][0]["uri"]',
          value: evidenceUri,
          kind: "artifact",
          href: evidenceHref,
          external: false,
          available: true,
        },
      ],
    });

    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />);
    await screen.findByRole("heading", { name: "Shoreline finding" });

    const evidencePanel = within(screen.getByTestId("gkb-evidence"));
    expect(evidencePanel.getAllByText(evidenceUri)).toHaveLength(1);
    expect(
      evidencePanel.getByText((_, element) =>
        Boolean(
          element?.tagName === "P" &&
            element.textContent ===
              "Additional collection context remains visible.",
        ),
      ),
    ).toBeInTheDocument();
  });

  it("renders an unresolved structured Evidence URI once as plain text", async () => {
    const evidenceUri =
      "gkb://artifact/gkb_01J00000000000000000000999";
    vi.mocked(api.getGkbArtifact).mockResolvedValueOnce({
      ...detail,
      metadata: {
        ...detail.metadata,
        evidence: [{ uri: evidenceUri, role: "source" }],
      },
      sections: {
        ...detail.sections,
        evidence: `- \`${evidenceUri}\` — source`,
      },
      references: [
        ...detail.references.filter(
          (reference) => reference.path !== '$["evidence"][0]["uri"]',
        ),
        {
          path: '$["evidence"][0]["uri"]',
          value: evidenceUri,
          kind: "artifact",
          href: "/gkb/gkb_01J00000000000000000000999",
          external: false,
          available: false,
        },
      ],
    });

    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />);
    await screen.findByRole("heading", { name: "Shoreline finding" });

    const evidencePanel = within(screen.getByTestId("gkb-evidence"));
    expect(evidencePanel.getAllByText(evidenceUri)).toHaveLength(1);
    expect(
      evidencePanel.queryByRole("link", { name: evidenceUri }),
    ).not.toBeInTheDocument();
  });

  it("renders resolved catalog image evidence as one linked thumbnail unit", async () => {
    const sourcePath = "/storage/example/support image.tif";
    const recordUri =
      "catalog://imagery-main/record/%2Fstorage%2Fexample%2Fsupport%20image.tif";
    const snapshotUri =
      "catalog://imagery-main/snapshot/sha256%3Aabc123";
    const mediaHref =
      "/api/media?path=/storage/example/support%20image.tif";
    vi.mocked(api.getGkbArtifact).mockResolvedValueOnce({
      ...detail,
      metadata: {
        ...detail.metadata,
        evidence: [
          { uri: recordUri, role: "supporting catalog record" },
          { uri: snapshotUri, role: "catalog snapshot" },
        ],
        extensions: {
          "example.test/v1": {
            support_ids_sample: [sourcePath],
          },
        },
      },
      sections: {
        ...detail.sections,
        evidence: [
          `- \`${recordUri}\` — supporting catalog record`,
          `- \`${snapshotUri}\` — catalog snapshot`,
        ].join("\n"),
      },
      references: [
        {
          path: '$["evidence"][0]["uri"]',
          value: recordUri,
          kind: "image",
          href: mediaHref,
          external: false,
          available: true,
        },
        {
          path:
            '$["extensions"]["example.test/v1"]["support_ids_sample"][0]',
          value: sourcePath,
          kind: "image",
          href: mediaHref,
          external: false,
          available: true,
        },
      ],
    });

    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />);
    await screen.findByRole("heading", { name: "Shoreline finding" });

    const evidencePanel = within(screen.getByTestId("gkb-evidence"));
    const recordItem = within(
      evidencePanel.getByTestId("gkb-evidence-item-0"),
    );
    expect(
      recordItem.getByRole("img", {
        name: "Image evidence for supporting catalog record",
      }),
    ).toHaveAttribute("src", mediaHref);
    expect(
      recordItem.getByRole("link", {
        name: "Open image for supporting catalog record",
      }),
    ).toHaveAttribute("href", mediaHref);
    expect(recordItem.getByRole("link", { name: recordUri })).toHaveAttribute(
      "href",
      mediaHref,
    );
    expect(recordItem.getAllByText(recordUri)).toHaveLength(1);

    const snapshotItem = within(
      evidencePanel.getByTestId("gkb-evidence-item-1"),
    );
    expect(snapshotItem.getAllByText(snapshotUri)).toHaveLength(1);
    expect(
      snapshotItem.queryByRole("link", { name: snapshotUri }),
    ).not.toBeInTheDocument();
    expect(snapshotItem.queryByRole("img")).not.toBeInTheDocument();
    expect(
      evidencePanel.queryByText("Additional referenced images"),
    ).not.toBeInTheDocument();
  });

  it("keeps unavailable catalog image evidence as one plain-text item", async () => {
    const recordUri =
      "catalog://imagery-main/record/%2Fmissing%2Fsupport.tif";
    vi.mocked(api.getGkbArtifact).mockResolvedValueOnce({
      ...detail,
      metadata: {
        ...detail.metadata,
        evidence: [{ uri: recordUri, role: "supporting catalog record" }],
      },
      sections: {
        ...detail.sections,
        evidence: `- \`${recordUri}\` — supporting catalog record`,
      },
      references: [],
    });

    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />);
    await screen.findByRole("heading", { name: "Shoreline finding" });

    const evidencePanel = within(screen.getByTestId("gkb-evidence"));
    expect(evidencePanel.getAllByText(recordUri)).toHaveLength(1);
    expect(
      evidencePanel.queryByRole("link", { name: recordUri }),
    ).not.toBeInTheDocument();
    expect(evidencePanel.queryByRole("img")).not.toBeInTheDocument();
  });

  it("pages persisted incoming activity", async () => {
    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />);
    await screen.findByRole("heading", { name: "Shoreline finding" });

    fireEvent.click(screen.getByRole("button", { name: "Load more activity" }));
    await waitFor(() =>
      expect(api.getGkbArtifactActivity).toHaveBeenCalledWith(detail.artifact_id, {
        cursor: "activity-next",
      }),
    );
    expect(
      await screen.findByText("gkb_01J00000000000000000000004"),
    ).toBeInTheDocument();
  });

  it("retains loaded activity and offers a retry when pagination fails", async () => {
    vi.mocked(api.getGkbArtifactActivity).mockRejectedValueOnce(
      new Error("Activity is temporarily unavailable."),
    );
    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />);
    await screen.findByRole("heading", { name: "Shoreline finding" });

    fireEvent.click(screen.getByRole("button", { name: "Load more activity" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Activity is temporarily unavailable.",
    );
    expect(screen.getByText("gkb_01J00000000000000000000003")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Load more activity" }));
    expect(
      await screen.findByText("gkb_01J00000000000000000000004"),
    ).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByRole("alert")).not.toBeInTheDocument());
  });

  it("offers exact Markdown, metadata, ID, hash, and link copy/download actions", async () => {
    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />);
    await screen.findByRole("heading", { name: "Shoreline finding" });

    fireEvent.click(screen.getByRole("button", { name: /Markdown/ }));
    fireEvent.click(screen.getByRole("button", { name: /Metadata/ }));
    expect(URL.createObjectURL).toHaveBeenCalledTimes(2);

    fireEvent.click(screen.getByRole("button", { name: "Copy Artifact ID" }));
    fireEvent.click(screen.getByRole("button", { name: "Copy Content hash" }));
    fireEvent.click(screen.getByRole("button", { name: "Copy Page link" }));
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith(detail.artifact_id);
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith(detail.content_hash);
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith(window.location.href);
  });

  it("keeps Arbitrary data in the main column and preserves mobile DOM order", async () => {
    const metadata = { ...detail.metadata };
    delete metadata.evidence;
    delete metadata.measures;
    delete metadata.geometry;
    delete metadata.valid_time;
    vi.mocked(api.getGkbArtifact).mockResolvedValueOnce({
      ...detail,
      metadata,
      sections: { finding: "", evidence: "", limitations: "" },
      references: [],
    });
    const { container } = render(
      <GkbArtifactWorkspace artifactId={detail.artifact_id} />,
    );
    await screen.findByRole("heading", { name: "Shoreline finding" });

    expect(screen.getByText("No Finding content is present.")).toBeInTheDocument();
    expect(screen.getByText("No evidence is present.")).toBeInTheDocument();
    expect(screen.getByText("No limitations are recorded.")).toBeInTheDocument();
    expect(screen.getByText("No measures are recorded.")).toBeInTheDocument();
    expect(screen.getByText("No geometry is present.")).toBeInTheDocument();
    expect(screen.getByText("No valid-time bounds are present.")).toBeInTheDocument();
    const main = container.querySelector('[data-testid="gkb-canonical-content"]');
    const sidebar = container.querySelector('[data-testid="gkb-derived-sidebar"]');
    const arbitraryData = container.querySelector(
      '[data-testid="gkb-arbitrary-data"]',
    );
    expect(main).not.toBeNull();
    expect(sidebar).not.toBeNull();
    expect(arbitraryData).not.toBeNull();
    expect(main!.contains(arbitraryData)).toBe(true);
    expect(sidebar!.contains(arbitraryData)).toBe(false);
    expect(
      main!.compareDocumentPosition(sidebar!) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  it("does not present unavailable degraded counts or currentness as zero", async () => {
    vi.mocked(api.getGkbArtifact).mockResolvedValueOnce({
      ...detail,
      catalog_status: null,
      activity: {
        items: [],
        next_cursor: null,
        counts: { relations: 0, reviews: 0, total: 0 },
      },
      latest_activity: null,
      lifecycle_state: "unknown",
      superseding_artifact_id: "gkb_01J00000000000000000000088",
      capabilities: {
        ...detail.capabilities,
        incoming_relations: false,
        reviews: false,
        latest_activity: false,
        currentness: false,
        diagnostics: false,
      },
    });

    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />);
    await screen.findByRole("heading", { name: "Shoreline finding" });

    expect(
      screen.getByText(/Relations unavailable.*Reviews unavailable/),
    ).toBeInTheDocument();
    expect(screen.queryByText("0 relations · 0 reviews")).not.toBeInTheDocument();
    expect(
      screen.getByText(/Currentness and superseder information are unavailable/),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("link", {
        name: /Superseded by gkb_01J00000000000000000000088/,
      }),
    ).not.toBeInTheDocument();
    expect(
      screen.getByText(/Diagnostics are unavailable in canonical fallback mode/),
    ).toBeInTheDocument();
  });

  it("keeps unavailable activity and superseder targets inert and copyable", async () => {
    const missingActivityId = "gkb_01J00000000000000000000066";
    const missingSupersederId = "gkb_01J00000000000000000000067";
    vi.mocked(api.getGkbArtifact).mockResolvedValueOnce({
      ...detail,
      lifecycle_state: "superseded",
      superseding_artifact_id: missingSupersederId,
      superseding_artifact_available: false,
      activity: {
        items: [
          {
            ...detail.activity.items[0],
            related_artifact_id: missingActivityId,
            available: false,
          },
        ],
        next_cursor: null,
        counts: { relations: 0, reviews: 1, total: 1 },
      },
    });

    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />);
    await screen.findByRole("heading", { name: "Shoreline finding" });

    expect(
      screen.queryByRole("link", { name: missingActivityId }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("link", {
        name: `Superseded by ${missingSupersederId}`,
      }),
    ).not.toBeInTheDocument();
    fireEvent.click(
      screen.getByRole("button", { name: "Copy missing activity target" }),
    );
    fireEvent.click(
      screen.getByRole("button", { name: "Copy missing superseder target" }),
    );
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith(missingActivityId);
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith(missingSupersederId);
  });

  it("shows a saved Ship finding through the maritime plugin when the deployment has it", async () => {
    vi.mocked(api.getGkbArtifact).mockResolvedValue({
      ...detail,
      metadata: { ...detail.metadata, extensions: { "geonemo.ship-detection/v4": { total: 0, detections: [] } } },
    });
    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />);

    expect(await screen.findByRole("region", { name: "Ship findings view" })).toHaveTextContent(detail.artifact_id);
    const evidence = screen.getByTestId("gkb-evidence");
    const ship = screen.getByRole("region", { name: "Ship findings view" });
    expect(ship.compareDocumentPosition(evidence) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("renders a Ship finding without the Ship view when the deployment has no maritime pack", async () => {
    vi.mocked(ShipFindingView).mockClear();
    vi.mocked(api.getGkbArtifact).mockResolvedValue({
      ...detail,
      metadata: { ...detail.metadata, extensions: { "geonemo.ship-detection/v4": { total: 0, detections: [] } } },
    });
    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />, { wrapper: withCapabilities(TOOLKIT_CAPABILITIES) });

    expect(await screen.findByRole("heading", { name: "Shoreline finding" })).toBeInTheDocument();
    expect(screen.getByTestId("gkb-evidence")).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Ship findings view" })).not.toBeInTheDocument();
    expect(ShipFindingView).not.toHaveBeenCalled();
  });

  it("shows no Ship view for an artifact without the Ship extension", async () => {
    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />);

    expect(await screen.findByRole("heading", { name: "Shoreline finding" })).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Ship findings view" })).not.toBeInTheDocument();
  });

  it("shows a reference to a page the deployment lacks as text", async () => {
    render(<GkbArtifactWorkspace artifactId={detail.artifact_id} />, { wrapper: withCapabilities(TOOLKIT_CAPABILITIES) });

    expect(await screen.findByRole("heading", { name: "Shoreline finding" })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /shoreline-agent/ })).not.toBeInTheDocument();
    expect(screen.getAllByText("shoreline-agent").length).toBeGreaterThan(0);
    // Only the absent artifact reads as missing; the agent exists outside this deployment.
    expect(screen.getAllByText("Missing target")).toHaveLength(1);
  });

  it("announces a missing artifact response", async () => {
    vi.mocked(api.getGkbArtifact).mockRejectedValueOnce(
      new Error("404: Artifact not found."),
    );
    render(<GkbArtifactWorkspace artifactId="gkb_missing" />);

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "404: Artifact not found.",
    );
  });
});
