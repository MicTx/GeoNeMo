// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { useEffect, useState } from "react";
import { CollectionOntology } from "./CollectionOntology";
import { api } from "@/lib/api";
import { Select } from "@/components/ui/select";
import { Button } from "@/components/ui/button";
import type { components } from "@/lib/generated/schema";

type Layer = components["schemas"]["CollectionLayer"];
type RecordPage = components["schemas"]["LayerRecordPage"];

export function CollectionLayers({ collectionId }: { collectionId: string }) {
  const { t } = useLocale();
  const [open, setOpen] = useState(false);
  const [layers, setLayers] = useState<Layer[]>([]);
  const [selected, setSelected] = useState("");
  const [page, setPage] = useState<RecordPage | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [recordsLoading, setRecordsLoading] = useState(false);
  const [after, setAfter] = useState("");
  const [recordAfter, setRecordAfter] = useState("");
  // Cursors of the pages before the current one, so both lists can step back.
  const [layerHistory, setLayerHistory] = useState<string[]>([]);
  const [recordHistory, setRecordHistory] = useState<string[]>([]);
  const [nextLayer, setNextLayer] = useState<string | null>(null);
  const base = `/v1/catalog/collections/${encodeURIComponent(collectionId)}/layers`;

  useEffect(() => {
    setSelected(""); setPage(null); setAfter(""); setLayerHistory([]); setRecordAfter(""); setRecordHistory([]); setLayers([]); setError("");
  }, [collectionId]);

  useEffect(() => {
    if (!open || !collectionId) return;
    const controller = new AbortController();
    setLoading(true); setError("");
    api<components["schemas"]["LayerPage"]>(`${base}?limit=100&after=${encodeURIComponent(after)}`, { signal: controller.signal })
      .then(result => { setLayers(result.items); setNextLayer(result.next_cursor ?? null); })
      .catch(reason => { if (!controller.signal.aborted) setError(String(reason)); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [open, collectionId, base, after]);

  const layer = layers.find(item => item.id === selected);
  const canRead = (layer?.capabilities ?? []).includes("enumerate");

  useEffect(() => {
    setPage(null);
    // Records load separately from the layer list, so an aborted record
    // request can never leave the layer list looking busy.
    setRecordsLoading(false);
    if (!selected || !canRead) return;
    const controller = new AbortController();
    setError(""); setRecordsLoading(true);
    api<RecordPage>(`${base}/${encodeURIComponent(selected)}/records?limit=20&after=${encodeURIComponent(recordAfter)}`, { signal: controller.signal })
      .then(setPage)
      .catch(reason => { if (!controller.signal.aborted) setError(String(reason)); })
      .finally(() => { if (!controller.signal.aborted) setRecordsLoading(false); });
    return () => controller.abort();
  }, [base, selected, canRead, recordAfter]);

  return <div className="space-y-3"><CollectionOntology collectionId={collectionId} /><details className="rounded border border-border p-3" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary className="cursor-pointer font-medium">{t("Collection layers")}</summary>
    {open && <div className="mt-3 space-y-3">
      {loading && <p role="status">{t("Loading layers…")}</p>}
      {recordsLoading && <p role="status">{t("Loading records…")}</p>}
      {error && <p role="alert">{error}</p>}
      {!loading && !error && layers.length === 0 && <p>{t("No layers registered in this collection.")}</p>}
      <label>{t("Layer") + " "}<Select aria-label={t("Collection layer")} value={selected} onChange={event => { setSelected(event.target.value); setRecordAfter(""); setRecordHistory([]); setError(""); }}>
        <option value="">{t("Select a layer")}</option>
        {layers.map(item => <option key={item.id} value={item.id}>{item.name} ({item.data_kind})</option>)}
      </Select></label>
      {layerHistory.length > 0 && <Button disabled={loading || recordsLoading} onClick={() => {
        setSelected(""); setRecordAfter(""); setRecordHistory([]);
        setAfter(layerHistory[layerHistory.length - 1]); setLayerHistory(layerHistory.slice(0, -1));
      }}>{t("Previous layers")}</Button>}
      {nextLayer && <Button disabled={loading || recordsLoading} onClick={() => {
        setSelected(""); setRecordAfter(""); setRecordHistory([]);
        setLayerHistory([...layerHistory, after]); setAfter(nextLayer);
      }}>{t("Next layers")}</Button>}
      {layer && <>
        <p>{t("Schema {p1} · Available operations:", { p1: layer.schema_version }) + " "}{(layer.capabilities ?? []).join(", ") || t("metadata only")}</p>
        <details><summary>{t("Schema and metadata")}</summary><pre className="max-h-64 overflow-auto whitespace-pre-wrap">{JSON.stringify(layer, null, 2)}</pre></details>
        {!canRead && <p>{t("This layer provides metadata only. Record browsing is unavailable.")}</p>}
        {page?.items.map(record => <details key={record.id}>
          <summary>{t("{p1} · source revision {p2}", { p1: record.id, p2: record.source_revision })}</summary>
          <pre className="max-h-64 overflow-auto whitespace-pre-wrap">{JSON.stringify(record, null, 2)}</pre>
        </details>)}
        {page?.partial && <p role="status">{t("Source coverage is incomplete.")}</p>}
        {canRead && recordHistory.length > 0 && <Button disabled={loading || recordsLoading} onClick={() => {
          setRecordAfter(recordHistory[recordHistory.length - 1]); setRecordHistory(recordHistory.slice(0, -1));
        }}>{t("Previous records")}</Button>}
        {page?.next_cursor && <Button disabled={loading || recordsLoading} onClick={() => {
          setRecordHistory([...recordHistory, recordAfter]); setRecordAfter(page.next_cursor ?? "");
        }}>{t("Next records")}</Button>}
      </>}
    </div>}
  </details></div>;
}
