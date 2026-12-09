// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useCallback, useEffect, useRef, useState } from "react";
import { embeddingApi, type EmbeddingSetup } from "@/lib/embedding-api";
import {
  retrievalApi,
  sourceLabel,
  type ArtifactPage,
  type Contracts,
  type Corpus,
  type JobPage,
  type Original,
  type SourcePage,
} from "@/lib/retrieval-api";
import { RetrievalSearchPanel } from "./RetrievalSearchPanel";
import { PageLink } from "./capability-gate";
import { Button } from "./ui/button";
import { Select } from "./ui/select";
import { Card, CardContent, CardHeader, CardTitle } from "./ui/card";
import { useVisibleRefresh } from "./embeddings/common";

const failure = (value: unknown) =>
  value instanceof Error ? value.message : String(value);

export function RetrievalWorkbench({
  corpus,
  contracts,
  mode = "all",
  canExecute = true,
}: {
  corpus: Corpus;
  contracts: Contracts;
  mode?: "all" | "configuration" | "activity";
  canExecute?: boolean;
}) {
  const { t, text: localText } = useLocale();
  const [spaceId, setSpaceId] = useState(contracts.spaces[0]?.id ?? "");
  const [sourceKey, setSourceKey] = useState("");
  const [sources, setSources] = useState<SourcePage>({ items: [] });
  const [jobs, setJobs] = useState<JobPage>({ items: [] });
  const [artifacts, setArtifacts] = useState<ArtifactPage>({ items: [] });
  const [setups, setSetups] = useState<EmbeddingSetup[]>([]);
  const [setupId, setSetupId] = useState("");
  const [setupError, setSetupError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | LocalMessage>("");
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [original, setOriginal] = useState<Original | null>(null);
  const [requestSubmitted, setRequestSubmitted] = useState(false);
  const requestId = useRef("");
  const loadingVersion = useRef(0);
  const space = contracts.spaces.find((item) => item.id === spaceId);
  const profile = contracts.profiles.find(
    (item) => item.spaces.length === 1 && item.spaces[0] === spaceId,
  );
  const compatible = setups.filter(
    (item) => item.embedding.profile_id === space?.execution_profile_id,
  );
  const setup = compatible.find((item) => item.id === setupId);

  const reload = useCallback(async () => {
    const version = ++loadingVersion.current;
    try {
      const [nextSources, nextJobs, nextArtifacts] = await Promise.all([
        mode !== "activity" ? retrievalApi.sources(corpus.id) : Promise.resolve({ items: [] }),
        mode !== "configuration" ? retrievalApi.jobs(corpus.id) : Promise.resolve({ items: [] }),
        mode === "all" ? retrievalApi.artifacts(corpus.id, sourceKey || undefined) : Promise.resolve({ items: [] }),
      ]);
      if (version === loadingVersion.current) {
        setSources(nextSources);
        setJobs(nextJobs);
        setArtifacts(nextArtifacts);
        setLoading(false);
      }
    } catch (value) {
      if (version === loadingVersion.current) {
        setError(failure(value));
        setLoading(false);
      }
    }
  }, [corpus.id, sourceKey, mode]);
  useVisibleRefresh(jobs.items.some(job => ["queued", "running"].includes(job.state)), reload);
  useEffect(() => {
    setLoading(true);
    setArtifacts({ items: [] });
    setOriginal(null);
    void reload();
    return () => {
      ++loadingVersion.current;
    };
  }, [reload]);
  useEffect(() => {
    if (mode === "activity" || !canExecute) return;
    let active = true;
    void embeddingApi
      .setups()
      .then((value) => {
        if (active) setSetups(value.items);
      })
      .catch((value) => {
        if (active) setSetupError(failure(value));
      });
    return () => {
      active = false;
    };
  }, [mode, canExecute]);
  useEffect(() => {
    const first = setups.find(
      (item) =>
        item.available &&
        item.embedding.profile_id === space?.execution_profile_id,
    );
    setSetupId(first?.id ?? "");
  }, [setups, space?.execution_profile_id]);
  useEffect(() => {
    requestId.current = "";
    setRequestSubmitted(false);
  }, [spaceId, sourceKey, setupId]);

  async function operate(operation: () => Promise<void>) {
    setBusy(true);
    setError(null);
    setNotice("");
    try {
      await operation();
    } catch (value) {
      setError(failure(value));
    } finally {
      setBusy(false);
    }
  }
  async function generate() {
    if (!sourceKey || !space || !setup?.available) return;
    await operate(async () => {
      requestId.current ||= crypto.randomUUID();
      const job = await retrievalApi.submit(corpus.id, {
        target: "searchable",
        source_key: sourceKey,
        space_id: space.id,
        execution_setup_id: setup.id,
        idempotency_key: requestId.current,
      });
      setNotice(message("Embedding request accepted: {p1}", { p1: job.id }));
      setRequestSubmitted(true);
      await reload();
    });
  }
  async function more(kind: "sources" | "jobs" | "artifacts") {
    await operate(async () => {
      if (kind === "sources" && sources.next_after) {
        const page = await retrievalApi.sources(corpus.id, sources.next_after);
        setSources({ ...page, items: [...sources.items, ...page.items] });
      }
      if (kind === "jobs" && jobs.next_after) {
        const page = await retrievalApi.jobs(corpus.id, jobs.next_after);
        setJobs({ ...page, items: [...jobs.items, ...page.items] });
      }
      if (kind === "artifacts" && artifacts.next_after) {
        const page = await retrievalApi.artifacts(
          corpus.id,
          sourceKey || undefined,
          artifacts.next_after,
        );
        setArtifacts({ ...page, items: [...artifacts.items, ...page.items] });
      }
    });
  }
  const visibleArtifacts = artifacts.items.filter(
    (item) => item.space_id === spaceId,
  );
  return (
    <div className="space-y-4">
      {error && (
        <p role="alert" className="notice error">
          {error}
        </p>
      )}
      {notice && (
        <p role="status" className="break-all">
          {localText(notice)}
        </p>
      )}
      {mode !== "activity" && <Card>
        <CardHeader>
          <CardTitle>{corpus.id}</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <p>
            {corpus.counts.sources ?? 0}{" " + t("captured sources · revision {p1} ·", { p1: corpus.revision }) + " "}
            {corpus.maintained ? t("Maintained membership") : t("Fixed membership")}
          </p>
          <label className="block text-sm">
            {mode === "configuration" ? t("Generation space") : t("Embedding space")}
            <Select
              aria-label={mode === "configuration" ? t("Generation space") : t("Embedding space")}
              disabled={busy}
              value={spaceId}
              onChange={(event) => {
                setSpaceId(event.target.value);
                setOriginal(null);
              }}
            >
              {contracts.spaces.map((item) => (
                <option key={item.id} value={item.id}>
                  {t("{p1} · {p2} dimensions · {p3}", { p1: item.model, p2: item.dimension, p3: item.id.slice(-8) })}
                </option>
              ))}
            </Select>
          </label>
          <label className="block text-sm">
            {t("Source")}
            <Select
              aria-label={t("Corpus source")}
              value={sourceKey}
              disabled={busy || loading}
              onChange={(event) => setSourceKey(event.target.value)}
            >
              <option value="">{t("All sources (browse)")}</option>
              {sources.items.map((item) => (
                <option key={item.source_key} value={item.source_key}>
                  {sourceLabel(item.source)}
                </option>
              ))}
            </Select>
          </label>
          {sources.next_after && (
            <Button
              disabled={busy}
              variant="outline"
              onClick={() => void more("sources")}
            >
              {t("Load more sources")}
            </Button>
          )}
          {space?.encoding_enabled && canExecute ? (
            <>
              <label className="block text-sm">
                {t("Execution setup")}
                <Select
                  aria-label={t("Execution setup")}
                  value={setupId}
                  disabled={busy}
                  onChange={(event) => setSetupId(event.target.value)}
                >
                  <option value="">{t("Choose a setup")}</option>
                  {compatible.map((item) => (
                    <option
                      key={item.id}
                      value={item.id}
                      disabled={!item.available}
                    >
                      {item.name}
                      {!item.available ? " " + t("(unavailable)") : ""}
                    </option>
                  ))}
                </Select>
              </label>
              {setup && (
                <p className="text-sm text-muted-foreground">
                  {setup.profile_name} ·{" "}
                  {setup.connection_name ?? t("Service hosted")}
                  {setup.gateway_name ? ` · ${setup.gateway_name}` : ""}
                </p>
              )}
              {setupError && (
                <p className="text-sm">
                  {t("Execution setups unavailable:") + " "}{setupError}
                </p>
              )}
              <PageLink
                href="/settings/connections#embedding-setups"
                className="block text-sm underline"
              >
                {t("Configure execution setups")}
              </PageLink>
              <div className="flex flex-wrap gap-2">
                <Button
                  disabled={busy || !sourceKey || !setup?.available}
                  onClick={() => void generate()}
                >
                  {t("Generate embedding")}
                </Button>
                {requestSubmitted && (
                  <Button
                    variant="outline"
                    disabled={busy}
                    onClick={() => {
                      requestId.current = "";
                      setRequestSubmitted(false);
                      setNotice(message("A new request will run the model again."));
                    }}
                  >
                    {t("Start another request")}
                  </Button>
                )}
              </div>
            </>
          ) : (
            <p className="text-sm">
              {canExecute ? t("This space contains precomputed vectors. Browse and search them without an execution setup.") : t("Embedding generation is unavailable with read-only access.")}
            </p>
          )}
          <Button
            variant="outline"
            disabled={busy}
            onClick={() => void operate(reload)}
          >
            {t("Refresh")}
          </Button>
        </CardContent>
      </Card>}
      {mode !== "configuration" && <Card>
        <CardHeader>
          <CardTitle>{t("My embedding jobs")}</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <p className="text-sm text-muted-foreground">
            {t("Use Refresh to update job progress and retained artifacts.")}
          </p>
          {!jobs.items.length && (
            <p>{t("No jobs owned by this account on this page.")}</p>
          )}
          {jobs.items.map((job) => (
            <div className="rounded border p-3 text-sm" key={job.id}>
              <p className="break-all">{job.id}</p>
              <p>
                {job.state} · {job.stage} · {job.artifact_ids?.length ?? 0}{" " + t("retained artifacts")}{job.error ? ` · ${job.error}` : ""}
              </p>
              {canExecute && <div className="mt-2 flex gap-2">
                {(job.state === "queued" || job.state === "running") && (
                  <Button
                    disabled={busy}
                    variant="outline"
                    onClick={() =>
                      void operate(async () => {
                        await retrievalApi.action(corpus.id, job.id, "pause");
                        await reload();
                      })
                    }
                  >
                    {t("Pause")}
                  </Button>
                )}
                {job.state === "paused" && (
                  <Button
                    disabled={busy}
                    variant="outline"
                    onClick={() =>
                      void operate(async () => {
                        await retrievalApi.action(
                          corpus.id,
                          job.id,
                          "resume",
                          job.error === "AMBIGUOUS_PROVIDER_OUTCOME",
                        );
                        await reload();
                      })
                    }
                  >
                    {job.error === "AMBIGUOUS_PROVIDER_OUTCOME"
                      ? t("Retry inference")
                      : t("Resume")}
                  </Button>
                )}
                {!["completed", "cancelled", "failed"].includes(job.state) && (
                  <Button
                    disabled={busy}
                    variant="outline"
                    onClick={() =>
                      void operate(async () => {
                        await retrievalApi.action(corpus.id, job.id, "cancel");
                        await reload();
                      })
                    }
                  >
                    {t("Cancel")}
                  </Button>
                )}
              </div>}
            </div>
          ))}
          {jobs.next_after && (
            <Button
              disabled={busy}
              variant="outline"
              onClick={() => void more("jobs")}
            >
              {t("Load more job records")}
            </Button>
          )}
        </CardContent>
      </Card>}
      {mode === "all" && <Card>
        <CardHeader>
          <CardTitle>{t("Retained originals")}</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          {loading ? (
            <p role="status">{t("Loading corpus…")}</p>
          ) : (
            !visibleArtifacts.length && (
              <p>{t("No retained artifacts in this space on the current page.")}</p>
            )
          )}
          <p className="text-sm text-muted-foreground">
            {t("Retained originals are readable before indexing completes.")}
          </p>
          {visibleArtifacts.map((artifact) => (
            <div
              key={artifact.artifact_id}
              className="rounded border p-3 text-sm"
            >
              <p>{sourceLabel(artifact.source)}</p>
              <p>
                {artifact.origin === "external" ? t("Imported") : t("Generated")} ·{" "}
                {artifact.dimension ?? space?.dimension}{" " + t("dimensions")}
              </p>
              <p className="break-all text-xs">{artifact.artifact_id}</p>
              <Button
                variant="outline"
                disabled={busy}
                onClick={() =>
                  void operate(async () => {
                    setOriginal(
                      await retrievalApi.original(
                        corpus.id,
                        artifact.artifact_id,
                      ),
                    );
                  })
                }
              >
                {t("Inspect original")}
              </Button>
            </div>
          ))}
          {artifacts.next_after && (
            <Button
              disabled={busy}
              variant="outline"
              onClick={() => void more("artifacts")}
            >
              {t("Load more artifacts")}
            </Button>
          )}
          {original && (
            <details open>
              <summary>{t("Original vector and provenance")}</summary>
              <p className="text-sm">
                {t("{p1} components · norm {p2}", { p1: original.values.length, p2: Math.sqrt(
                  original.values.reduce(
                    (sum, value) => sum + value * value,
                    0,
                  ),
                ).toFixed(6) })}
              </p>
              <pre className="max-h-80 overflow-auto whitespace-pre-wrap break-all text-xs">
                {JSON.stringify(original, null, 2)}
              </pre>
            </details>
          )}
        </CardContent>
      </Card>}
      {mode === "all" && space && profile && !loading && (
        <RetrievalSearchPanel
          key={`${space.id}:${sourceKey}`}
          corpusId={corpus.id}
          space={space}
          profile={profile}
          artifacts={visibleArtifacts}
          setupId={setup?.available ? setup.id : null}
        />
      )}
    </div>
  );
}
