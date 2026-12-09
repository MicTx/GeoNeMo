// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useEffect, useMemo, useRef, useState } from "react";
import dynamic from "next/dynamic";
import { useQuery } from "@tanstack/react-query";
import { useGkbSession } from "@/components/query-provider";
import { Copy, Download, ExternalLink, Loader2 } from "lucide-react";
import { api } from "@/lib/api";
import type {
  GkbActivityItem,
  GkbArtifactDetail,
  GkbReferenceDescriptor,
} from "@/lib/types";
import { usePageAvailable } from "@/components/capability-gate";
import type { LocaleFormat } from "@/lib/i18n/messages";
import { PageShell } from "@/components/PageShell";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
const ArbitraryDataExplorer = dynamic(() => import("./ArbitraryDataExplorer").then(module => module.ArbitraryDataExplorer));
import { GeoJsonMap } from "./GeoJsonMap";
import { MeasureGrid } from "./MeasureGrid";
import { GkbPluginViews } from "./GkbPluginViews";
import { SafeMarkdown } from "./SafeMarkdown";

function date(value: unknown, { t, intlLocale }: LocaleFormat) {
  if (typeof value !== "string" || !value) return t("Unavailable");
  const parsed = new Date(value);
  return Number.isNaN(parsed.valueOf())
    ? value
    : parsed.toLocaleString(intlLocale, { dateStyle: "medium", timeStyle: "long" });
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

function withoutStructuredEvidenceDuplicates(
  markdown: string,
  evidence: Record<string, unknown>[],
) {
  if (!markdown.trim() || evidence.length === 0) return markdown;
  const structuredLines = new Set(
    evidence.map((item) => {
      const uri = String(item.uri ?? "").trim();
      const role = String(item.role ?? "").trim();
      return `- \`${uri}\`${role ? ` — ${role}` : ""}`;
    }),
  );
  return markdown
    .split("\n")
    .filter((line) => !structuredLines.has(line.trim()))
    .join("\n")
    .trim();
}

function download(filename: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

function CopyValue({ label, value }: { label: string; value: string }) {
  const locale = useLocale();
  const { t } = locale;
  return (
    <Button
      variant="ghost"
      size="icon"
      title={t("Copy {p1}", { p1: label })}
      aria-label={t("Copy {p1}", { p1: label })}
      onClick={() => navigator.clipboard.writeText(value)}
    >
      <Copy className="h-3.5 w-3.5" />
    </Button>
  );
}

function Property({
  label,
  children,
  copy,
}: {
  label: string;
  children: React.ReactNode;
  copy?: string;
}) {
  return (
    <div className="grid grid-cols-[7rem_1fr_auto] items-start gap-2 border-b border-border py-2 text-xs last:border-0">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="min-w-0 break-all">{children}</dd>
      {copy !== undefined ? <CopyValue label={label} value={copy} /> : <span />}
    </div>
  );
}

function ActivityRow({ item }: { item: GkbActivityItem }) {
  const locale = useLocale();
  const { t } = locale;
  return (
    <li className="rounded border border-border p-2 text-xs">
      <div className="flex items-center gap-2">
        <Badge>{item.kind}</Badge>
        <span className="text-muted-foreground">{date(item.at, locale)}</span>
      </div>
      {item.available ? (
        <a
          href={`/gkb/${encodeURIComponent(item.related_artifact_id)}`}
          title={item.related_artifact_id}
          target="_blank"
          rel="noopener noreferrer"
          className="mt-1 inline-flex items-center gap-1 break-all text-primary hover:underline"
        >
          {item.related_artifact_title ?? item.related_artifact_id}{" "}
          <ExternalLink aria-hidden="true" className="h-3 w-3" />
        </a>
      ) : (
        <div className="mt-1 flex items-start gap-1">
          <span className="break-all">{item.related_artifact_id}</span>
          <Badge>{t("Missing target")}</Badge>
          <CopyValue
            label={t("missing activity target")}
            value={item.related_artifact_id}
          />
        </div>
      )}
      <div className="mt-1 text-muted-foreground">
        {item.kind === "relation"
          ? t("{p1} · confidence {p2}", { p1: item.relation_type, p2: item.confidence ?? "unknown" })
          : `${item.review_state} · ${item.reviewer ?? "unknown reviewer"}`}
      </div>
    </li>
  );
}

function ReferenceValue({
  reference,
  value,
}: {
  reference: GkbReferenceDescriptor | undefined;
  value: string;
}) {
  const locale = useLocale();
  const { t } = locale;
  if (!reference?.available) {
    return <span>{value}</span>;
  }
  const opensNewTab = reference.external || reference.kind === "image";
  const displayValue =
    reference.kind === "artifact" && reference.label ? reference.label : value;
  return (
    <a
      href={reference.href}
      title={displayValue !== value ? value : undefined}
      target={opensNewTab ? "_blank" : undefined}
      rel={opensNewTab ? "noopener noreferrer" : undefined}
      className="inline-flex items-center gap-1 text-primary hover:underline"
    >
      {displayValue}
      {reference.external && (
        <span className="text-[10px] font-medium uppercase">{t("External")}</span>
      )}
      <ExternalLink aria-hidden="true" className="h-3 w-3 shrink-0" />
    </a>
  );
}

export function GkbArtifactWorkspace({ artifactId }: { artifactId: string }) {
  const locale = useLocale();
  const { t, text: localText } = locale;
  const session = useGkbSession();
  const detailQuery = useQuery({queryKey: ["gkb", session, "detail-v1", artifactId],
    queryFn: ({signal}) => api.getGkbArtifact(artifactId, signal), staleTime: 30_000, gcTime: 300_000, enabled: session !== "pending"});
  const detail = detailQuery.data ?? null;
  const loading = detailQuery.isPending;
  const error = detailQuery.error?.message ?? null;
  const [metadataOpen, setMetadataOpen] = useState(false);
  const [markdownOpen, setMarkdownOpen] = useState(false);
  const [activity, setActivity] = useState<GkbActivityItem[]>([]);
  const [activityCursor, setActivityCursor] = useState<string | null>(null);
  const [activityLoading, setActivityLoading] = useState(false);
  const [activityError, setActivityError] = useState<string | null | LocalMessage>(null);
  const currentArtifactId = useRef(artifactId);
  const activityRequestSequence = useRef(0);
  currentArtifactId.current = artifactId;

  useEffect(() => {
    activityRequestSequence.current += 1;
    setActivity(detail?.activity.items ?? []);
    setActivityCursor(detail?.activity.next_cursor ?? null);
    setActivityLoading(false);
    setActivityError(null);
  }, [artifactId, detail]);
  useEffect(() => { setMetadataOpen(false); setMarkdownOpen(false); }, [artifactId]);

  const metadata = detail?.metadata ?? {};
  const source = asRecord(metadata.source);
  const run = asRecord(metadata.run);
  const validTime = asRecord(metadata.valid_time);
  const measures = asRecord(metadata.measures);
  const placeNames = Array.isArray(metadata.place_names)
    ? metadata.place_names.map(String)
    : [];
  const tags = Array.isArray(metadata.tags) ? metadata.tags.map(String) : [];
  const evidence = useMemo(() => {
    const values = detail?.metadata.evidence;
    return Array.isArray(values)
      ? values.filter((item): item is Record<string, unknown> =>
          Boolean(item && typeof item === "object" && !Array.isArray(item)),
        )
      : [];
  }, [detail]);
  const supplementalEvidenceMarkdown = withoutStructuredEvidenceDuplicates(
    detail?.sections.evidence ?? "",
    evidence,
  );
  const pageAvailable = usePageAvailable();
  // A reference to a console page this deployment lacks, such as an agent's, is not
  // linked, as the navigation leaves that page out. `available` here means the console
  // links it; `notInDeployment` keeps such a reference from reading as a missing target.
  const references = useMemo(
    (): (GkbReferenceDescriptor & { notInDeployment?: boolean })[] =>
      (detail?.references ?? []).map((reference) =>
        reference.available && !reference.external && !pageAvailable(reference.href)
          ? { ...reference, available: false, notInDeployment: true }
          : reference,
      ),
    [detail?.references, pageAvailable],
  );
  const referenceImages = useMemo(
    () =>
      references.filter(
        (reference) => reference.kind === "image" && reference.available,
      ),
    [references],
  );
  const availableInternalHrefs = useMemo(
    () => {
      const hrefs = new Set(
        references
          .filter((reference) => reference.available && !reference.external)
          .map((reference) => reference.href),
      );
      for (const relation of detail?.outgoing_relations ?? []) {
        if (relation.available) hrefs.add(relation.href);
      }
      if (
        detail?.capabilities.currentness &&
        detail.superseding_artifact_id &&
        detail.superseding_artifact_available
      ) {
        hrefs.add(`/gkb/${encodeURIComponent(detail.superseding_artifact_id)}`);
      }
      return hrefs;
    },
    [detail, references],
  );
  const availableInternalLinkLabels = useMemo(() => {
    const labels = new Map<string, string>();
    for (const reference of references) {
      if (
        reference.available &&
        !reference.external &&
        reference.kind === "artifact" &&
        reference.label
      ) {
        labels.set(reference.href, reference.label);
      }
    }
    for (const relation of detail?.outgoing_relations ?? []) {
      if (relation.available && relation.target_artifact_title) {
        labels.set(relation.href, relation.target_artifact_title);
      }
    }
    for (const item of activity) {
      if (item.available && item.related_artifact_title) {
        labels.set(
          `/gkb/${encodeURIComponent(item.related_artifact_id)}`,
          item.related_artifact_title,
        );
      }
    }
    if (
      detail?.superseding_artifact_id &&
      detail.superseding_artifact_available &&
      detail.superseding_artifact_title
    ) {
      labels.set(
        `/gkb/${encodeURIComponent(detail.superseding_artifact_id)}`,
        detail.superseding_artifact_title,
      );
    }
    return labels;
  }, [activity, detail, references]);
  const referencesByPath = useMemo(
    () =>
      new Map(
        references.map((reference) => [
          reference.path,
          reference,
        ]),
      ),
    [references],
  );
  const evidenceImageHrefs = useMemo(
    () =>
      new Set(
        evidence
          .map((_, index) =>
            referencesByPath.get(`$["evidence"][${index}]["uri"]`),
          )
          .filter(
            (reference): reference is GkbReferenceDescriptor =>
              reference?.kind === "image" && reference.available,
          )
          .map((reference) => reference.href),
      ),
    [evidence, referencesByPath],
  );
  const unassociatedReferenceImages = useMemo(
    () =>
      referenceImages.filter(
        (reference) => !evidenceImageHrefs.has(reference.href),
      ),
    [evidenceImageHrefs, referenceImages],
  );

  function loadMoreActivity() {
    if (!detail || !activityCursor || activityLoading) return;
    const requestedArtifactId = detail.artifact_id;
    const requestedCursor = activityCursor;
    const sequence = ++activityRequestSequence.current;
    setActivityLoading(true);
    setActivityError(null);
    api
      .getGkbArtifactActivity(requestedArtifactId, { cursor: requestedCursor })
      .then((response) => {
        if (
          sequence !== activityRequestSequence.current ||
          currentArtifactId.current !== requestedArtifactId
        ) {
          return;
        }
        setActivity((current) => [...current, ...response.items]);
        setActivityCursor(response.next_cursor);
      })
      .catch((caught: unknown) => {
        if (
          sequence !== activityRequestSequence.current ||
          currentArtifactId.current !== requestedArtifactId
        ) {
          return;
        }
        setActivityError(
          caught instanceof Error
            ? caught.message
            : message("More activity could not be loaded."),
        );
      })
      .finally(() => {
        if (
          sequence === activityRequestSequence.current &&
          currentArtifactId.current === requestedArtifactId
        ) {
          setActivityLoading(false);
        }
      });
  }

  if (loading) {
    return (
      <PageShell title={t("GKB artifact")} description={artifactId}>
        <div role="status" className="flex items-center gap-2 text-sm">
          <Loader2 className="h-4 w-4 animate-spin" />{" " + t("Loading canonical artifact…")}
        </div>
      </PageShell>
    );
  }
  if (error || !detail) {
    return (
      <PageShell title={t("GKB artifact")} description={artifactId}>
        <div role="alert" className="rounded border border-destructive/40 bg-destructive/10 p-4 text-destructive">
          {error ?? t("Artifact not found.")}
        </div>
      </PageShell>
    );
  }

  return (
    <PageShell
      title={String(metadata.title ?? detail.artifact_id)}
      description={String(metadata.summary ?? "")}
      actions={
        <>
          <Badge>{detail.lifecycle_state}</Badge>
          <Badge>{detail.review_state}</Badge>
          <Button
            variant="outline"
            size="sm"
            onClick={() =>
              download(`${detail.artifact_id}.md`, detail.canonical_markdown, "text/markdown")
            }
          >
            <Download className="h-4 w-4" /> Markdown
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() =>
              download(
                `${detail.artifact_id}.metadata.json`,
                JSON.stringify(detail.metadata, null, 2),
                "application/json",
              )
            }
          >
            <Download className="h-4 w-4" />{" " + t("Metadata")}
          </Button>
        </>
      }
    >
      <div className="space-y-3">
        {detail.warnings.map((warning) => (
          <div key={warning} role="status" className="rounded border border-amber-400/50 bg-amber-500/10 p-3 text-sm text-amber-800 dark:text-amber-200">
            {warning}
          </div>
        ))}
        <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_24rem]">
          <main
            data-testid="gkb-canonical-content"
            className="min-w-0 space-y-5"
          >
            <Card>
              <CardHeader><CardTitle>{t("Finding")}</CardTitle></CardHeader>
              <CardContent>
                {detail.sections.finding.trim() ? (
                  <SafeMarkdown
                    availableInternalHrefs={availableInternalHrefs}
                    internalLinkLabels={availableInternalLinkLabels}
                  >
                    {detail.sections.finding}
                  </SafeMarkdown>
                ) : (
                  <p className="text-sm text-muted-foreground">
                    {t("No Finding content is present.")}
                  </p>
                )}
              </CardContent>
            </Card>

            <GkbPluginViews artifactId={artifactId} contentHash={detail.content_hash} metadata={metadata} />

            <Card data-testid="gkb-evidence">
              <CardHeader><CardTitle>{t("Evidence")}</CardTitle></CardHeader>
              <CardContent className="space-y-4">
                {evidence.length > 0 && (
                  <ul className="divide-y divide-border rounded border border-border">
                    {evidence.map((item, index) => {
                      const role = String(
                        item.role ?? `Evidence ${index + 1}`,
                      );
                      const reference = referencesByPath.get(
                        `$["evidence"][${index}]["uri"]`,
                      );
                      const imageReference =
                        reference?.kind === "image" && reference.available
                          ? reference
                          : undefined;
                      return (
                        <li
                          key={index}
                          data-testid={`gkb-evidence-item-${index}`}
                          className="space-y-2 px-3 py-3 text-xs"
                        >
                          <div className="font-medium">{role}</div>
                          {imageReference && (
                            <a
                              href={imageReference.href}
                              target="_blank"
                              rel="noopener noreferrer"
                              aria-label={t("Open image for {p1}", { p1: role })}
                              className="block w-fit overflow-hidden rounded border border-border bg-muted/30 hover:border-ring"
                            >
                              {/* The API emitted this URL only after the current media allowlist resolved it. */}
                              {/* eslint-disable-next-line @next/next/no-img-element */}
                              <img
                                src={imageReference.href}
                                alt={t("Image evidence for {p1}", { p1: role })}
                                className="max-h-64 max-w-full object-contain"
                              />
                            </a>
                          )}
                          <div className="break-all text-muted-foreground">
                            <ReferenceValue
                              reference={reference}
                              value={String(item.uri ?? "")}
                            />
                          </div>
                          {Boolean(item.media_type) && (
                            <div className="text-[11px] text-muted-foreground">
                              {t("Media type: {p1}", { p1: String(item.media_type) })}
                            </div>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                )}
                {supplementalEvidenceMarkdown ? (
                  <SafeMarkdown
                    availableInternalHrefs={availableInternalHrefs}
                    internalLinkLabels={availableInternalLinkLabels}
                  >
                    {supplementalEvidenceMarkdown}
                  </SafeMarkdown>
                ) : evidence.length === 0 && referenceImages.length === 0 ? (
                  <p className="text-sm text-muted-foreground">
                    {t("No evidence is present.")}
                  </p>
                ) : null}
                {unassociatedReferenceImages.length > 0 && (
                  <div className="space-y-2">
                    <div className="text-xs font-medium">
                      {t("Additional referenced images")}
                    </div>
                    <div className="flex flex-wrap gap-3">
                      {unassociatedReferenceImages.map((reference) => (
                        <a
                          key={reference.path}
                          href={reference.href}
                          target="_blank"
                          rel="noopener noreferrer"
                          aria-label={t("Open referenced image at {p1}", { p1: reference.path })}
                          className="block w-fit overflow-hidden rounded border border-border bg-muted/30 hover:border-ring"
                        >
                          {/* The API emitted this URL only after the current media allowlist resolved it. */}
                          {/* eslint-disable-next-line @next/next/no-img-element */}
                          <img
                            src={reference.href}
                            alt={t("Referenced artifact image at {p1}", { p1: reference.path })}
                            className="max-h-64 max-w-full object-contain"
                          />
                        </a>
                      ))}
                    </div>
                  </div>
                )}
              </CardContent>
            </Card>

            <Card className="border-amber-400/60 bg-amber-500/5">
              <CardHeader><CardTitle>{t("Limitations")}</CardTitle></CardHeader>
              <CardContent>
                {detail.sections.limitations.trim() ? (
                  <SafeMarkdown
                    availableInternalHrefs={availableInternalHrefs}
                    internalLinkLabels={availableInternalLinkLabels}
                  >
                    {detail.sections.limitations}
                  </SafeMarkdown>
                ) : (
                  <p className="text-sm text-muted-foreground">
                    {t("No limitations are recorded.")}
                  </p>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader><CardTitle>{t("Measures")}</CardTitle></CardHeader>
              <CardContent>
                <MeasureGrid measures={measures} />
              </CardContent>
            </Card>

            <Card>
              <CardHeader><CardTitle>{t("Spatial context")}</CardTitle></CardHeader>
              <CardContent>
                {metadata.geometry ? (
                  <GeoJsonMap geometry={metadata.geometry} />
                ) : (
                  <p className="text-sm text-muted-foreground">
                    {t("No geometry is present.")}
                  </p>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader><CardTitle>{t("Temporal context")}</CardTitle></CardHeader>
              <CardContent>
                {Boolean(validTime.from || validTime.to) ? (
                  <dl>
                    <Property label={t("Valid from")} copy={String(validTime.from ?? "")}>
                      {date(validTime.from, locale)}
                    </Property>
                    <Property label={t("Valid to")} copy={String(validTime.to ?? "")}>
                      {date(validTime.to, locale)}
                    </Property>
                  </dl>
                ) : (
                  <p className="text-sm text-muted-foreground">
                    {t("No valid-time bounds are present.")}
                  </p>
                )}
              </CardContent>
            </Card>

            <Card data-testid="gkb-arbitrary-data">
              <CardHeader><CardTitle>{t("Arbitrary data")}</CardTitle></CardHeader>
              <CardContent>
                <details onToggle={event => setMetadataOpen(event.currentTarget.open)}>
                  <summary className="cursor-pointer">{t("Explore complete metadata")}</summary>
                  {metadataOpen && <ArbitraryDataExplorer data={detail.metadata} references={references} />}
                </details>
              </CardContent>
            </Card>

            <details className="rounded-lg border border-border" onToggle={event => setMarkdownOpen(event.currentTarget.open)}>
              <summary className="cursor-pointer p-4 text-sm font-semibold">{t("Raw canonical Markdown")}</summary>
              {markdownOpen && <pre className="max-h-[42rem] overflow-auto whitespace-pre-wrap border-t border-border bg-muted p-4 text-xs">
                {detail.canonical_markdown}
              </pre>}
            </details>
          </main>

          <aside
            data-testid="gkb-derived-sidebar"
            className="min-w-0 space-y-4 xl:sticky xl:top-0"
          >
            <Card>
              <CardHeader><CardTitle>{t("Properties")}</CardTitle></CardHeader>
              <CardContent>
                <dl>
                  <Property label={t("Artifact ID")} copy={detail.artifact_id}>
                    <code>{detail.artifact_id}</code>
                  </Property>
                  <Property label={t("Project")} copy={String(metadata.project_id ?? "")}>
                    {String(metadata.project_id ?? "")}
                  </Property>
                  <Property label={t("Type")}>{String(metadata.document_type ?? "")}</Property>
                  <Property label={t("Kind")}>{String(metadata.kind ?? "")}</Property>
                  <Property label={t("Visibility")}>{String(metadata.visibility ?? "")}</Property>
                  <Property label={t("Confidence")}>{String(metadata.confidence ?? "")}</Property>
                  <Property label={t("Subject")} copy={String(metadata.subject ?? "")}>
                    {String(metadata.subject ?? "Unavailable")}
                  </Property>
                  <Property label={t("Places")} copy={placeNames.join(", ")}>
                    {placeNames.length > 0 ? placeNames.join(", ") : t("None")}
                  </Property>
                  <Property label={t("Tags")} copy={tags.join(", ")}>
                    {tags.length > 0 ? tags.join(", ") : t("None")}
                  </Property>
                  <Property label={t("Created")} copy={String(metadata.created_at ?? "")}>
                    {date(metadata.created_at, locale)}
                  </Property>
                  <Property label={t("Committed")} copy={detail.committed_at ?? ""}>
                    {date(detail.committed_at, locale)}
                  </Property>
                  <Property label={t("Latest activity")}>
                    {detail.latest_activity
                      ? `${date(detail.latest_activity.at, locale)} · ${detail.latest_activity.kind}`
                      : t("Unavailable")}
                  </Property>
                  <Property label={t("Schema")}>{detail.schema_version}</Property>
                  <Property label={t("Locator")}>{detail.physical_locator_kind}</Property>
                  <Property label={t("Content hash")} copy={detail.content_hash}>
                    <code>{detail.content_hash}</code>
                  </Property>
                  <Property
                    label={t("Page link")}
                    copy={typeof window === "undefined" ? "" : window.location.href}
                  >
                    {t("Current URL")}
                  </Property>
                </dl>
              </CardContent>
            </Card>

            <Card>
              <CardHeader><CardTitle>{t("Producer and provenance")}</CardTitle></CardHeader>
              <CardContent>
                <dl>
                  <Property label={t("Producer")} copy={String(source.name ?? "")}>
                    {String(source.name ?? "Unknown")}
                  </Property>
                  <Property label={t("Version")} copy={String(source.version ?? "")}>
                    {String(source.version ?? "Unavailable")}
                  </Property>
                  {Object.entries(run).map(([name, value]) => (
                    <Property
                      key={name}
                      label={t("Run {p1}", { p1: name })}
                      copy={typeof value === "string" ? value : JSON.stringify(value)}
                    >
                      {typeof value === "string" ? value : JSON.stringify(value)}
                    </Property>
                  ))}
                </dl>
                <div className="mt-3 space-y-2">
                  {references.map((reference) => (
                    <div key={reference.path} className="rounded border border-border p-2 text-xs">
                      <code className="block break-all text-[10px] text-muted-foreground">{reference.path}</code>
                      {reference.available ? (
                        <a
                          href={reference.href}
                          target={reference.external ? "_blank" : undefined}
                          rel={reference.external ? "noopener noreferrer" : undefined}
                          className="inline-flex items-center gap-1 break-all text-primary hover:underline"
                        >
                          {reference.value}
                          {reference.external && (
                            <span className="text-[10px] font-medium uppercase">
                              {t("External")}
                            </span>
                          )}
                          <ExternalLink aria-hidden="true" className="h-3 w-3" />
                        </a>
                      ) : (
                        <div className="flex items-start gap-1">
                          <span className="break-all">{reference.value}</span>
                          {!reference.notInDeployment && <Badge>{t("Missing target")}</Badge>}
                          <CopyValue
                            label={t("reference at {p1}", { p1: reference.path })}
                            value={reference.value}
                          />
                        </div>
                      )}
                    </div>
                  ))}
                  {references.length === 0 && (
                    <p className="text-xs text-muted-foreground">{t("No explicit supported references.")}</p>
                  )}
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader><CardTitle>{t("Lifecycle and outgoing relations")}</CardTitle></CardHeader>
              <CardContent className="space-y-3">
                <div className="flex gap-2">
                  <Badge>{detail.lifecycle_state}</Badge>
                  {detail.capabilities.currentness &&
                    detail.superseding_artifact_id &&
                    (detail.superseding_artifact_available ? (
                      <a
                        href={`/gkb/${encodeURIComponent(detail.superseding_artifact_id)}`}
                        title={detail.superseding_artifact_id}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-xs text-primary hover:underline"
                      >
                        {t("Superseded by") + " "}
                        {detail.superseding_artifact_title ??
                          detail.superseding_artifact_id}
                      </a>
                    ) : (
                      <div className="flex items-start gap-1 text-xs">
                        <span className="break-all">
                          {t("Superseded by {p1}", { p1: detail.superseding_artifact_id })}
                        </span>
                        <Badge>{t("Missing target")}</Badge>
                        <CopyValue
                          label={t("missing superseder target")}
                          value={detail.superseding_artifact_id}
                        />
                      </div>
                    ))}
                </div>
                {!detail.capabilities.currentness && (
                  <p className="text-xs text-amber-700">
                    {t("Currentness and superseder information are unavailable.")}
                  </p>
                )}
                <ul className="space-y-2">
                  {detail.outgoing_relations.map((relation, index) => (
                    <li key={`${relation.target_artifact_id}-${relation.relation_type}-${index}`} className="rounded border border-border p-2 text-xs">
                      <Badge>{relation.relation_type}</Badge>
                      {relation.available ? (
                        <a
                          href={relation.href}
                          title={relation.target_artifact_id}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="mt-1 block break-all text-primary hover:underline"
                        >
                          {relation.target_artifact_title ??
                            relation.target_artifact_id}
                        </a>
                      ) : (
                        <div className="mt-1 flex items-start gap-1">
                          <span className="break-all">{relation.target_artifact_id}</span>
                          <Badge>{t("Missing target")}</Badge>
                          <CopyValue
                            label={t("missing relation target")}
                            value={relation.target_artifact_id}
                          />
                        </div>
                      )}
                      <span className="text-muted-foreground">{t("Confidence {p1}", { p1: relation.confidence })}</span>
                    </li>
                  ))}
                  {detail.outgoing_relations.length === 0 && (
                    <li className="text-xs text-muted-foreground">{t("No outgoing canonical relations.")}</li>
                  )}
                </ul>
              </CardContent>
            </Card>

            <Card>
              <CardHeader><CardTitle>{t("Incoming relations and review activity")}</CardTitle></CardHeader>
              <CardContent className="space-y-3">
                <p className="text-xs text-muted-foreground">
                  {detail.capabilities.incoming_relations
                    ? t("{p1} relations", { p1: detail.activity.counts.relations })
                    : t("Relations unavailable")}{" "}
                  ·{" "}
                  {detail.capabilities.reviews
                    ? t("{p1} reviews", { p1: detail.activity.counts.reviews })
                    : t("Reviews unavailable")}
                </p>
                <ul className="space-y-2">
                  {activity.map((item, index) => (
                    <ActivityRow key={`${item.kind}-${item.related_artifact_id}-${item.at}-${index}`} item={item} />
                  ))}
                </ul>
                {activity.length === 0 &&
                  (detail.capabilities.incoming_relations ||
                    detail.capabilities.reviews) && (
                    <p className="text-xs text-muted-foreground">
                      {t("No persisted incoming relations or reviews.")}
                    </p>
                  )}
                {(!detail.capabilities.incoming_relations ||
                  !detail.capabilities.reviews) && (
                  <p className="text-xs text-amber-700">
                    {t("Some projection-derived activity is unavailable.")}
                  </p>
                )}
                {activityError && (
                  <p role="alert" className="text-xs text-destructive">
                    {localText(activityError)}
                  </p>
                )}
                {activityCursor &&
                  (detail.capabilities.incoming_relations ||
                    detail.capabilities.reviews) && (
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={activityLoading}
                    onClick={loadMoreActivity}
                  >
                    {activityLoading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                    {t("Load more activity")}
                  </Button>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader><CardTitle>{t("Projection diagnostics")}</CardTitle></CardHeader>
              <CardContent className="space-y-3 text-xs">
                {detail.catalog_status ? (
                  <>
                    <dl>
                      <Property label={t("Outbox")}>{detail.catalog_status.outbox_state}</Property>
                      <Property label={t("Sequence")}>
                        {detail.catalog_status.commit_sequence ?? t("Unavailable")}
                      </Property>
                    </dl>
                    {detail.catalog_status.projections.map((projection) => (
                      <div key={projection.projection} className="rounded border border-border p-2">
                        <div className="font-medium">{projection.projection} · {projection.status}</div>
                        <div className="text-muted-foreground">v{projection.version} · {date(projection.indexed_at, locale)}</div>
                        {projection.error && <div className="text-destructive">{projection.error}</div>}
                      </div>
                    ))}
                    {detail.catalog_status.diagnostics.map((diagnostic) => (
                      <div key={`${diagnostic.projection}-${diagnostic.code}-${diagnostic.message}`} className="rounded border border-destructive/40 p-2">
                        <div className="font-medium">{diagnostic.code}</div>
                        <div>{diagnostic.message}</div>
                      </div>
                    ))}
                  </>
                ) : (
                  <p className="text-muted-foreground">{t("Diagnostics are unavailable in canonical fallback mode.")}</p>
                )}
              </CardContent>
            </Card>
          </aside>
        </div>
      </div>
    </PageShell>
  );
}
