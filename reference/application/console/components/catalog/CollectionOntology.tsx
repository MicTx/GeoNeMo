// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { issue, LocalError, message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import { Select } from "@/components/ui/select";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import type { components } from "@/lib/generated/schema";

type View = components["schemas"]["OntologyView"];
type Result = components["schemas"]["SemanticResult"];
type ValueType = "text" | "number" | "boolean";

// Exact matches are type-sensitive, so the typed value follows the explicit
// choice instead of guessing: "123" stays text unless Number is selected.
function typedValue(raw: string, kind: ValueType): unknown {
  if (kind === "text") return raw;
  const trimmed = raw.trim();
  if (kind === "number") {
    const parsed = Number(trimmed);
    if (!trimmed || !Number.isFinite(parsed)) throw new LocalError(message("Enter a number for a numeric comparison."));
    return parsed;
  }
  if (trimmed === "true" || trimmed === "false") return trimmed === "true";
  throw new LocalError(message("Enter true or false for a true/false comparison."));
}

export function CollectionOntology({ collectionId }: { collectionId: string }) {
  const { t, text } = useLocale();
  const [open, setOpen] = useState(false);
  const [versions, setVersions] = useState<View[]>([]);
  const [after, setAfter] = useState("");
  const [next, setNext] = useState<string | null>(null);
  const [version, setVersion] = useState("");
  const [concept, setConcept] = useState("");
  const [property, setProperty] = useState("");
  const [operator, setOperator] = useState("eq");
  const [value, setValue] = useState("");
  const [valueType, setValueType] = useState<ValueType>("text");
  const [relationship, setRelationship] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | LocalMessage>("");
  const [busy, setBusy] = useState(false);
  const [searching, setSearching] = useState(false);
  // Only the latest search may apply its result; selection changes cancel it.
  const searchRef = useRef<AbortController | null>(null);
  function cancelSearch() {
    searchRef.current?.abort(); searchRef.current = null; setSearching(false);
  }
  // A filter edit invalidates any shown or pending result for the old filters.
  function changeFilter(apply: () => void) {
    cancelSearch(); apply(); setResult(null);
  }
  const collectionVersions = versions.filter(v => (v.document.mappings ?? []).some(m => m.collection_id === collectionId));
  const selected = versions.find(v => v.version_id === version);
  const concepts = selected?.document.concepts.filter(c => (selected.document.mappings ?? []).some(m => m.concept_id === c.id && m.collection_id === collectionId)) ?? [];
  const mappings = selected?.document.mappings?.filter(m => m.concept_id === concept) ?? [];
  const properties = Array.from(new Set(mappings.map(m => m.property_id)));
  const relationships = selected?.document.relationships?.filter(r => r.source_concept === concept && r.source_property && r.target_property) ?? [];

  useEffect(() => {
    cancelSearch();
    setVersions([]); setAfter(""); setNext(null); setVersion(""); setConcept(""); setResult(null); setError("");
  }, [collectionId]);
  useEffect(() => () => searchRef.current?.abort(), []);
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    setBusy(true); setError("");
    api<components["schemas"]["OntologyPage"]>(`/v1/ontology/versions?limit=20&after=${encodeURIComponent(after)}`, { signal: controller.signal })
      .then(page => {
        // Reopening the panel refetches the current page; never append it twice.
        setVersions(previous => {
          if (!after) return page.items;
          const seen = new Set(previous.map(v => v.version_id));
          return [...previous, ...page.items.filter(v => !seen.has(v.version_id))];
        });
        setNext(page.next_cursor ?? null);
      })
      .catch(reason => { if (!controller.signal.aborted) setError(String(reason)); })
      .finally(() => { if (!controller.signal.aborted) setBusy(false); });
    return () => controller.abort();
  }, [open, after, collectionId]);

  async function search() {
    cancelSearch();
    setError(""); setResult(null);
    let typed: unknown;
    try { typed = property ? typedValue(value, valueType) : undefined; }
    catch (reason) { setError(issue(reason)); return; }
    const controller = new AbortController();
    searchRef.current = controller;
    setSearching(true);
    try {
      const found = await api<Result>("/v1/ontology/search", { method: "POST", signal: controller.signal, body: JSON.stringify({
        ontology_version: version, concept,
        predicates: property ? [{ property_id: property, op: operator, value: typed }] : [],
        related: relationship ? [{ relationship_id: relationship }] : [],
        max_records: 1000, limit: 20,
      }) });
      if (searchRef.current === controller) setResult(found);
    } catch (reason) { if (searchRef.current === controller) setError(String(reason)); }
    finally { if (searchRef.current === controller) { searchRef.current = null; setSearching(false); } }
  }
  return <details className="rounded border border-border p-3" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary className="cursor-pointer font-medium">{t("Explore by meaning")}</summary>
    {open && <div className="mt-3 space-y-3">
      <p>{t("Choose reviewed concepts to search across their mapped collection layers.")}</p>
      {error && <p role="alert">{text(error)}</p>}
      {(busy || searching) && <p role="status">{t("Loading ontology results…")}</p>}
      <label>{t("Ontology") + " "}<Select aria-label={t("Reviewed ontology")} value={version} onChange={event => { cancelSearch(); setVersion(event.target.value); setConcept(""); setProperty(""); setRelationship(""); setResult(null); }}>
        <option value="">{t("Select an ontology")}</option>
        {collectionVersions.map(v => <option key={v.version_id} value={v.version_id}>{v.document.name}</option>)}
      </Select></label>
      {next && <Button disabled={busy} onClick={() => setAfter(next)}>{t("More ontologies")}</Button>}
      {!busy && !error && !next && collectionVersions.length === 0 && <p>{t("No reviewed ontologies available.")}</p>}
      {selected && <>
        <p>{t("Reviewed by") + " "}{selected.reviewed_by ?? t("reviewer")}{" " + t("· Version {p1}", { p1: selected.version_id })}</p>
        <label>{t("Concept") + " "}<Select aria-label={t("Ontology concept")} value={concept} onChange={event => { cancelSearch(); setConcept(event.target.value); setProperty(""); setRelationship(""); setResult(null); }}>
          <option value="">{t("Select a concept")}</option>
          {concepts.map(c => <option key={c.id} value={c.id}>{c.name}</option>)}
        </Select></label>
        {concept && <>
          <p>{concepts.find(c => c.id === concept)?.description}</p>
          <label>{t("Property") + " "}<Select aria-label={t("Concept property")} value={property} onChange={event => changeFilter(() => setProperty(event.target.value))}><option value="">{t("All records")}</option>{properties.map(p => <option key={p}>{p}</option>)}</Select></label>
          {property && <><label>{t("Comparison") + " "}<Select aria-label={t("Property comparison")} value={operator} onChange={event => changeFilter(() => setOperator(event.target.value))}><option value="eq">{t("Equals")}</option><option value="gte">{t("At least")}</option><option value="lte">{t("At most")}</option></Select></label><label>{t("Value type") + " "}<Select aria-label={t("Property value type")} value={valueType} onChange={event => changeFilter(() => setValueType(event.target.value as ValueType))}><option value="text">{t("Text")}</option><option value="number">{t("Number")}</option><option value="boolean">{t("True/false")}</option></Select></label><label>{t("Value") + " "}<Input className="bg-background text-foreground" aria-label={t("Property value")} value={value} onChange={event => changeFilter(() => setValue(event.target.value))} /></label></>}
          {!!relationships.length && <label>{t("Related evidence") + " "}<Select aria-label={t("Concept relationship")} value={relationship} onChange={event => changeFilter(() => setRelationship(event.target.value))}><option value="">{t("No relationship filter")}</option>{relationships.map(r => <option key={r.id} value={r.id}>{r.id} · {r.description}</option>)}</Select></label>}
          <details><summary>{t("Reviewed mappings")}</summary><ul>{mappings.map(m => <li key={`${m.collection_id}/${m.layer_id}/${m.property_id}`}>{m.property_id} → {m.collection_id}/{m.layer_id} · {m.field}{m.unit ? ` (${m.unit})` : ""}{m.crs ? ` · ${m.crs}` : ""}{m.time_basis ? ` · ${m.time_basis}` : ""}</li>)}</ul></details>
          <Button disabled={busy || searching} onClick={search}>{t("Search concept")}</Button>
        </>}
      </>}
      {result && <div aria-label={t("Semantic results")}>
        <p>{t("{p1} results · {p2} records examined ·", { p1: result.evidence.length, p2: result.scanned }) + " "}{result.partial ? t("Incomplete source coverage") : t("Source scan complete")}{result.truncated ? t("· More matches exist") : ""}</p>
        {result.warnings.map(w => <p key={w} role="status">{w}</p>)}
        {result.evidence.map(record => <details key={record.id + record.layer_id}><summary>{record.collection_id}/{record.layer_id}/{record.id}</summary><p>{t("Exact source revision: {p1}", { p1: record.source_revision })}</p><pre className="max-h-64 overflow-auto whitespace-pre-wrap">{JSON.stringify(record, null, 2)}</pre></details>)}
        {(result.related_evidence ?? []).map(record => <details key={`related/${record.layer_id}/${record.id}`}><summary>{t("Supporting evidence: {p1}/{p2}", { p1: record.layer_id, p2: record.id })}</summary><pre className="max-h-64 overflow-auto whitespace-pre-wrap">{JSON.stringify(record, null, 2)}</pre></details>)}
      </div>}
    </div>}
  </details>;
}
