// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useEffect, useRef, useState } from "react";
import {
  retrievalApi,
  type Artifact,
  type Contracts,
  type CorpusPage,
  type Result,
} from "@/lib/retrieval-api";
import { PageLink } from "@/components/capability-gate";
import { RetrievalResults } from "@/components/RetrievalSearchPanel";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";

export function RelatedRetrieval({
  collection,
  recordId,
  onInspectId,
}: {
  collection: string;
  recordId: string;
  onInspectId: (id: string) => void;
}) {
  const { t, text: localText } = useLocale();
  const [contracts, setContracts] = useState<Contracts | null>(null);
  const [corpora, setCorpora] = useState<CorpusPage>({ items: [] });
  const [sourceKey, setSourceKey] = useState("");
  const [corpusId, setCorpusId] = useState("");
  const [artifacts, setArtifacts] = useState<Artifact[]>([]);
  const [artifactsAfter, setArtifactsAfter] = useState<string | null>(null);
  const [artifactId, setArtifactId] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | null | LocalMessage>(null);
  const [loading, setLoading] = useState(true);
  const artifactContext = useRef(0);
  const setupLink = `/embeddings?${new URLSearchParams({ authority: "catalog", collection, source: recordId })}`;

  useEffect(() => {
    let active = true;
    void Promise.all([
      retrievalApi.contracts(),
      retrievalApi.resolve({
        authority: "catalog",
        collection,
        source_id: recordId,
      }),
    ])
      .then(async ([schema, source]) => {
        const page = await retrievalApi.corpora(undefined, source.source_key);
        if (active) {
          setContracts(schema);
          setSourceKey(source.source_key);
          setCorpora(page);
          setCorpusId(page.items[0]?.id ?? "");
          setLoading(false);
        }
      })
      .catch((value) => {
        if (active) {
          setError(value instanceof Error ? value.message : String(value));
          setLoading(false);
        }
      });
    return () => {
      active = false;
    };
  }, [collection, recordId]);
  useEffect(() => {
    ++artifactContext.current;
    if (!corpusId || !sourceKey || !contracts) return;
    let active = true;
    setLoading(true);
    setResult(null);
    setArtifacts([]);
    setArtifactsAfter(null);
    setError(null);
    void retrievalApi
      .artifacts(corpusId, sourceKey)
      .then((page) => {
        if (active) {
          const available = page.items.filter((item) =>
            contracts.spaces.some((space) => space.id === item.space_id),
          );
          setArtifacts(available);
          setArtifactsAfter(page.next_after ?? null);
          setArtifactId(available[0]?.artifact_id ?? "");
          setLoading(false);
        }
      })
      .catch((value) => {
        if (active) {
          setError(value instanceof Error ? value.message : String(value));
          setLoading(false);
        }
      });
    return () => {
      active = false;
      ++artifactContext.current;
    };
  }, [corpusId, sourceKey, contracts]);
  useEffect(() => {
    const artifact = artifacts.find((item) => item.artifact_id === artifactId);
    const profile = contracts?.profiles.find(
      (item) =>
        item.spaces.length === 1 && item.spaces[0] === artifact?.space_id,
    );
    if (!artifact || !profile) return;
    let active = true;
    setLoading(true);
    setResult(null);
    setError(null);
    void retrievalApi
      .search({
        corpus_id: corpusId,
        profile_id: profile.id,
        queries: {
          [artifact.space_id]: {
            kind: "artifact",
            artifact_id: artifact.artifact_id,
          },
        },
        limit: 12,
        require_current: true,
        filters: [
          { field: "authority", op: "eq", value: "catalog" },
          { field: "metadata.collection", op: "eq", value: collection },
        ],
      })
      .then((value) => {
        if (active) {
          setResult(value);
          setLoading(false);
        }
      })
      .catch((value) => {
        if (active) {
          setError(value instanceof Error ? value.message : String(value));
          setLoading(false);
        }
      });
    return () => {
      active = false;
    };
  }, [artifactId, artifacts, contracts, corpusId, collection]);
  async function more() {
    if (!corpora.next_after) return;
    try {
      const page = await retrievalApi.corpora(corpora.next_after, sourceKey);
      setCorpora({ ...page, items: [...corpora.items, ...page.items] });
    } catch (value) {
      setError(value instanceof Error ? value.message : String(value));
    }
  }
  async function moreArtifacts() {
    if (!artifactsAfter) return;
    const context = artifactContext.current;
    try {
      const page = await retrievalApi.artifacts(
        corpusId,
        sourceKey,
        artifactsAfter,
      );
      if (context !== artifactContext.current) return;
      const available = page.items.filter((item) =>
        contracts?.spaces.some((space) => space.id === item.space_id),
      );
      setArtifacts((previous) => [
        ...new Map(
          [...previous, ...available].map((item) => [item.artifact_id, item]),
        ).values(),
      ]);
      setArtifactsAfter(page.next_after ?? null);
      if (!artifactId) setArtifactId(available[0]?.artifact_id ?? "");
    } catch (value) {
      if (context === artifactContext.current)
        setError(value instanceof Error ? value.message : String(value));
    }
  }
  function open(source: Artifact["source"]) {
    try {
      const key: unknown = JSON.parse(source.source_id);
      if (
        source.authority === "catalog" &&
        Array.isArray(key) &&
        key[0] === collection &&
        typeof key[1] === "string"
      )
        onInspectId(key[1]);
    } catch {
      setError(message("This match has no navigable catalog identity."));
    }
  }
  return (
    <div className="space-y-3">
      <p className="text-sm">
        {t("Related records use a retained embedding in a shared corpus.")}
      </p>
      <PageLink href={setupLink} className="text-sm underline">
        {t("Manage this source’s embeddings")}
      </PageLink>
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {localText(error)}
        </p>
      )}
      {corpora.items.length > 0 && (
        <label className="block text-sm">
          {t("Related corpus")}
          <Select
            aria-label={t("Related corpus")}
            value={corpusId}
            onChange={(event) => setCorpusId(event.target.value)}
          >
            {corpora.items.map((item) => (
              <option key={item.id} value={item.id}>
                {item.id}
              </option>
            ))}
          </Select>
        </label>
      )}
      {corpora.next_after && (
        <Button variant="outline" onClick={() => void more()}>
          {t("Load more related corpora")}
        </Button>
      )}
      {artifacts.length > 0 && (
        <label className="block text-sm">
          {t("Query embedding")}
          <Select
            aria-label={t("Related query embedding")}
            value={artifactId}
            onChange={(event) => setArtifactId(event.target.value)}
          >
            {artifacts.map((item) => (
              <option key={item.artifact_id} value={item.artifact_id}>
                {
                  contracts?.spaces.find((space) => space.id === item.space_id)
                    ?.model
                }{" "}
                · {item.artifact_id.slice(-8)}
              </option>
            ))}
          </Select>
        </label>
      )}
      {artifactsAfter && (
        <Button
          variant="outline"
          disabled={loading}
          onClick={() => void moreArtifacts()}
        >
          {t("Load more query embeddings")}
        </Button>
      )}
      {loading && <p role="status">{t("Loading related results…")}</p>}
      {!loading && !error && !artifacts.length && (
        <p className="text-sm">
          {t("No current retained embeddings for this record in the selected corpus.")}
        </p>
      )}
      {result && <RetrievalResults result={result} onOpenSource={open} />}
    </div>
  );
}
