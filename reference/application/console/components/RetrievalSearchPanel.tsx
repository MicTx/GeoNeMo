// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { issue, LocalError, message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useState, type FormEvent } from "react";
import {
  retrievalApi,
  sourceLabel,
  type Artifact,
  type Profile,
  type Result,
  type Search,
  type Space,
} from "@/lib/retrieval-api";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

export function RetrievalResults({
  result,
  onUse,
  onOpenSource,
}: {
  result: Result;
  onUse?: (artifactId: string) => void;
  onOpenSource?: (source: Artifact["source"]) => void;
}) {
  const { t } = useLocale();
  return (
    <div className="space-y-3" aria-label={t("Retrieval results")}>
      <p role="status">
        {result.coverage.searchable_vectors ?? 0}{" " + t("searchable vectors ·") + " "}
        {result.coverage.eligible_sources ?? 0}{" " + t("eligible sources ·") + " "}
        {result.coverage.missing_source_spaces ?? 0}{" " + t("missing source/space branches")}
      </p>
      {result.partial && (
        <p className="text-amber-700">
          {t("Coverage is incomplete. Results cover the available indexed data.")}
        </p>
      )}
      {result.truncated && (
        <p className="text-amber-700">
          {t("The search budget was reached; additional matches may exist.")}
        </p>
      )}
      {result.historical && (
        <p>
          {t("Historical snapshot:") + " "}
          <code className="break-all">{result.snapshot_id}</code>
        </p>
      )}
      {!result.items.length && <p>{t("No searchable matches in this response.")}</p>}
      {result.items.map((item) => (
        <article key={item.id} className="rounded border p-3">
          <p className="font-medium">
            {item.matches[0] ? sourceLabel(item.matches[0].source) : item.id}
          </p>
          <p className="text-sm text-muted-foreground">
            {t("Fusion score {p1}", { p1: item.score.toFixed(5) })}
          </p>
          {item.matches.map((match) => (
            <div key={match.artifact_id} className="mt-2 text-sm">
              <p>
                {match.origin === "external"
                  ? t("Imported vector")
                  : t("Generated vector")}{" " + t("· channel rank {p1} · score {p2}", { p1: match.rank, p2: match.score.toFixed(5) })}
              </p>
              {onUse && (
                <Button
                  variant="outline"
                  onClick={() => onUse(match.artifact_id)}
                >
                  {t("Use as query")}
                </Button>
              )}
              {onOpenSource && (
                <Button
                  variant="outline"
                  onClick={() => onOpenSource(match.source)}
                >
                  {t("Inspect source")}
                </Button>
              )}
              <details className="mt-2">
                <summary className="cursor-pointer">{t("Provenance")}</summary>
                <pre className="overflow-auto whitespace-pre-wrap break-all text-xs">
                  {JSON.stringify(match, null, 2)}
                </pre>
              </details>
            </div>
          ))}
        </article>
      ))}
    </div>
  );
}

export function RetrievalSearchPanel({
  corpusId,
  space,
  profile,
  artifacts,
  setupId,
}: {
  corpusId: string;
  space: Space;
  profile: Profile;
  artifacts: Artifact[];
  setupId: string | null;
}) {
  const { t, text: localText } = useLocale();
  const [kind, setKind] = useState<"artifact" | "text" | "vector" | "content">(
    artifacts.length ? "artifact" : space.encoding_enabled ? "text" : "vector",
  );
  const [artifactId, setArtifactId] = useState(artifacts[0]?.artifact_id ?? "");
  const [text, setText] = useState("");
  const [rawVector, setRawVector] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [mediaType, setMediaType] = useState("");
  const [snapshotId, setSnapshotId] = useState("");
  const [useSnapshot, setUseSnapshot] = useState(false);
  const [requireCurrent, setRequireCurrent] = useState(false);
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | LocalMessage | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | LocalMessage>("");

  async function search(event: FormEvent) {
    event.preventDefault();
    setError(null);
    setNotice("");
    setResult(null);
    setBusy(true);
    try {
      let query: Search["queries"][string];
      if (kind === "artifact") query = { kind, artifact_id: artifactId };
      else if (kind === "text") query = { kind, text };
      else if (kind === "vector") {
        const values: unknown = JSON.parse(rawVector);
        if (
          !Array.isArray(values) ||
          values.length !== space.dimension ||
          !values.every(
            (value) => typeof value === "number" && Number.isFinite(value),
          )
        )
          throw new LocalError(message("Enter {p1} finite numeric components as a JSON array.", { p1: space.dimension }));
        query = { kind, values: values as number[] };
      } else {
        if (!file || !mediaType)
          throw new LocalError(message("Choose an image/tensor file and its media type."));
        if (file.size > 8 * 1024 * 1024)
          throw new LocalError(message("Query files must be at most 8 MiB."));
        const data = await new Promise<string>((resolve, reject) => {
          const reader = new FileReader();
          reader.onerror = () =>
            reject(new LocalError(message("The file could not be read.")));
          reader.onload = () => resolve(String(reader.result));
          reader.readAsDataURL(file);
        });
        query = {
          kind,
          media_type: mediaType,
          content_base64: data.slice(data.indexOf(",") + 1),
        };
      }
      if ((kind === "text" || kind === "content") && !setupId)
        throw new LocalError(message("Choose an available execution setup to encode this query."));
      const response = await retrievalApi.search({
        corpus_id: corpusId,
        profile_id: profile.id,
        queries: { [space.id]: query },
        limit: 20,
        require_current: requireCurrent,
        ...(useSnapshot ? { snapshot_id: snapshotId } : {}),
        ...(kind === "text" || kind === "content"
          ? { execution_setup_id: setupId }
          : {}),
      });
      setResult(response);
    } catch (value) {
      setError(issue(value));
    } finally {
      setBusy(false);
    }
  }
  async function snapshot() {
    setBusy(true);
    setError(null);
    try {
      const response = await retrievalApi.snapshot(corpusId, profile.id);
      setSnapshotId(response.snapshot_id);
      setNotice(message("Complete snapshot published."));
    } catch (value) {
      setError(issue(value));
    } finally {
      setBusy(false);
    }
  }
  return (
    <Card>
      <CardHeader>
        <CardTitle>{t("Search")}</CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        {error && (
          <p role="alert" className="notice error">
            {localText(error)}
          </p>
        )}
        {notice && <p role="status">{localText(notice)}</p>}
        <form onSubmit={search} className="space-y-3">
          <fieldset disabled={busy} className="space-y-3">
            <label className="block text-sm">
              {t("Query type")}
              <Select
                aria-label={t("Query type")}
                value={kind}
                onChange={(event) => {
                  setKind(event.target.value as typeof kind);
                  setResult(null);
                }}
              >
                <option value="artifact">{t("Retained embedding")}</option>
                <option value="vector">{t("Supplied vector")}</option>
                <option value="text" disabled={!space.encoding_enabled}>
                  {t("Text")}
                </option>
                <option value="content" disabled={!space.encoding_enabled}>
                  {t("Image or tensor")}
                </option>
              </Select>
            </label>
            {kind === "artifact" && (
              <label className="block text-sm">
                {t("Query artifact")}
                <Input
                  aria-label={t("Query artifact")}
                  list="retrieval-artifacts"
                  value={artifactId}
                  onChange={(event) => setArtifactId(event.target.value)}
                  required
                />
                <datalist id="retrieval-artifacts">
                  {artifacts.map((artifact) => (
                    <option
                      key={artifact.artifact_id}
                      value={artifact.artifact_id}
                    >
                      {sourceLabel(artifact.source)}
                    </option>
                  ))}
                </datalist>
              </label>
            )}
            {kind === "text" && (
              <label className="block text-sm">
                {t("Query text")}
                <Textarea
                  aria-label={t("Query text")}
                  value={text}
                  onChange={(event) => setText(event.target.value)}
                  required
                />
              </label>
            )}
            {kind === "vector" && (
              <label className="block text-sm">
                {t("Original vector ({p1} components)", { p1: space.dimension })}
                <Textarea
                  aria-label={t("Query vector")}
                  value={rawVector}
                  onChange={(event) => setRawVector(event.target.value)}
                  required
                />
              </label>
            )}
            {kind === "content" && (
              <>
                <label className="block text-sm">
                  {t("Query file")}
                  <Input
                    aria-label={t("Query file")}
                    type="file"
                    onChange={(event) => {
                      const selected = event.target.files?.[0] ?? null;
                      setFile(selected);
                      setMediaType(selected?.type ?? "");
                    }}
                    required
                  />
                </label>
                <label className="block text-sm">
                  {t("Media type")}
                  <Input
                    aria-label={t("Query media type")}
                    value={mediaType}
                    onChange={(event) => setMediaType(event.target.value)}
                    placeholder="image/jpeg"
                    required
                  />
                </label>
                <p className="text-sm text-muted-foreground">
                  {t("The selected execution setup encodes this file. Its format must match the space’s preparation contract.")}
                </p>
              </>
            )}
            <label className="flex gap-2 text-sm">
              <input
                type="checkbox"
                checked={useSnapshot}
                onChange={(event) => setUseSnapshot(event.target.checked)}
              />
              {t("Search a snapshot")}
            </label>
            {useSnapshot && (
              <label className="block text-sm">
                {t("Snapshot ID")}
                <Input
                  aria-label={t("Snapshot ID")}
                  value={snapshotId}
                  onChange={(event) => setSnapshotId(event.target.value)}
                  required
                />
              </label>
            )}
            <label className="flex gap-2 text-sm">
              <input
                type="checkbox"
                checked={requireCurrent}
                onChange={(event) => setRequireCurrent(event.target.checked)}
              />
              {t("Require current source revisions")}
            </label>
            <div className="flex flex-wrap gap-2">
              <Button type="submit">{busy ? t("Working…") : t("Search")}</Button>
              <Button
                type="button"
                variant="outline"
                onClick={() => void snapshot()}
              >
                {t("Create complete snapshot")}
              </Button>
            </div>
          </fieldset>
        </form>
        {snapshotId && (
          <p className="break-all text-xs">{t("Snapshot:") + " "}{snapshotId}</p>
        )}
        {result && (
          <RetrievalResults
            result={result}
            onUse={(id) => {
              setArtifactId(id);
              setKind("artifact");
            }}
          />
        )}
      </CardContent>
    </Card>
  );
}
