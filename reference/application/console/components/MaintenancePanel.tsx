// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useEffect, useState, type FormEvent } from "react";
import { embeddingApi, type EmbeddingSetup } from "@/lib/embedding-api";
import { ServiceApiError } from "@/lib/api";
import { retrievalApi, type Contracts, type Maintenance } from "@/lib/retrieval-api";
import { Button } from "./ui/button";
import { Input } from "./ui/input";
import { Select } from "./ui/select";
import { Card, CardContent, CardHeader, CardTitle } from "./ui/card";

export function MaintenancePanel({ corpusId, contracts }: { corpusId: string; contracts: Contracts }) {
  const [policy, setPolicy] = useState<Maintenance | null>(null);
  const [setups, setSetups] = useState<EmbeddingSetup[]>([]);
  const [authority, setAuthority] = useState<"catalog" | "gkb">("catalog");
  const [scope, setScope] = useState("");
  const [interval, setInterval] = useState(300);
  const [bindings, setBindings] = useState<Record<string, string>>({});
  const [filterField, setFilterField] = useState("");
  const [filterValue, setFilterValue] = useState("");
  const [filtersEdited, setFiltersEdited] = useState(false);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState("");

  function populate(value: Maintenance) {
    setPolicy(value);
    setAuthority(value.selection.authority);
    setScope(value.selection.scope);
    setInterval(value.interval_seconds);
    setBindings(Object.fromEntries(value.bindings.map(row => [row.space_id, row.execution_setup_id])));
    const first = value.selection.filters?.[0];
    setFilterField(first?.field ?? "");
    setFilterValue(typeof first?.value === "string" ? first.value : "");
    setFiltersEdited(false);
  }

  useEffect(() => {
    let active = true;
    void Promise.all([
      embeddingApi.setups(),
      retrievalApi.maintenance(corpusId).catch(value => {
        if (value instanceof ServiceApiError && value.status === 404) return null;
        throw value;
      }),
    ]).then(([available, value]) => {
      if (active) {
        setSetups(available.items);
        if (value) populate(value);
      }
    }).catch(value => { if (active) setError(value instanceof Error ? value.message : String(value)); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [corpusId]);

  async function operate(work: () => Promise<Maintenance>, message: string, reload = false) {
    setBusy(true); setError(null); setNotice("");
    try {
      const value = await work();
      if (reload) populate(value); else setPolicy(value);
      setNotice(message);
    } catch (value) { setError(value instanceof Error ? value.message : String(value)); }
    finally { setBusy(false); }
  }

  async function save(event: FormEvent) {
    event.preventDefault();
    const selected = Object.entries(bindings).filter(([, setup]) => setup);
    if (!selected.length || selected.length > 8) { setError("Choose setups for one to eight spaces."); return; }
    // Preserve richer filters received from the API unless this simple exact
    // filter editor has changed; refreshing or pausing never rewrites a policy.
    const prior = policy?.selection.filters ?? [];
    await operate(() => retrievalApi.configureMaintenance(corpusId, {
      selection: {
        authority, scope: scope.trim(),
        filters: !filtersEdited ? prior : filterField ? [{ field: filterField.trim(), op: "eq", value: filterValue }] : [],
      },
      bindings: selected.map(([space_id, execution_setup_id]) => ({ space_id, execution_setup_id })),
      interval_seconds: interval,
    }), "Maintenance configuration saved.", true);
  }

  return <Card>
    <CardHeader><CardTitle>Maintain this corpus</CardTitle></CardHeader>
    <CardContent className="space-y-3">
      {error && <p role="alert" className="notice error">{error}</p>}
      {notice && <p role="status">{notice}</p>}
      {policy && <div className="text-sm space-y-1">
        <p>Maintenance {policy.paused ? "paused" : "active"} · {policy.phase}</p>
        <p>{policy.completed_at ? `Last complete scan: ${new Date(policy.completed_at * 1000).toLocaleString()}` : "No complete scan yet."}</p>
        {policy.unavailable > 0 && <p>{policy.unavailable} sources unavailable. Deletion reconciliation is waiting for a complete scan.</p>}
        {policy.error && <p>Maintenance status: {policy.error}</p>}
        <div className="flex gap-2">
          <Button variant="outline" disabled={busy || loading} onClick={() => void operate(
            () => retrievalApi.maintenanceAction(corpusId, policy.paused ? "resume" : "pause"),
            policy.paused ? "Maintenance resumed." : "Maintenance paused.",
          )}>{policy.paused ? "Resume maintenance" : "Pause maintenance"}</Button>
          <Button variant="outline" disabled={busy || loading} onClick={() => void operate(
            () => retrievalApi.maintenance(corpusId), "Maintenance status refreshed.", true,
          )}>Refresh maintenance</Button>
        </div>
      </div>}
      <form onSubmit={save}>
        <fieldset disabled={busy || loading} className="space-y-3">
          <p className="text-sm">Scan an enabled collection or GKB project periodically. Matching additions and revisions receive embeddings in each selected space. Removals are reconciled after a complete scan.</p>
          <label className="block text-sm">Source authority
            <Select aria-label="Maintenance authority" value={authority} onChange={event => setAuthority(event.target.value as "catalog" | "gkb")}>
              <option value="catalog">Catalog collection</option><option value="gkb">GKB project</option>
            </Select>
          </label>
          <label className="block text-sm">{authority === "gkb" ? "Project ID" : "Collection ID"}
            <Input aria-label="Maintenance scope" value={scope} required pattern="[A-Za-z0-9][A-Za-z0-9_.-]*" maxLength={128} onChange={event => setScope(event.target.value)} />
          </label>
          <label className="block text-sm">Optional exact filter field
            <Input aria-label="Maintenance filter field" placeholder="metadata.sensor" value={filterField} onChange={event => { setFilterField(event.target.value); setFiltersEdited(true); }} />
          </label>
          <label className="block text-sm">Filter value
            <Input aria-label="Maintenance filter value" value={filterValue} onChange={event => { setFilterValue(event.target.value); setFiltersEdited(true); }} />
          </label>
          <label className="block text-sm">Scan interval (seconds)
            <Input aria-label="Maintenance interval" type="number" min={1} max={86400} required value={interval} onChange={event => setInterval(Number(event.target.value))} />
          </label>
          {contracts.spaces.filter(space => space.encoding_enabled).map(space => <label className="block text-sm" key={space.id}>
            {space.model} · {space.output}
            <Select aria-label={`Maintenance setup for ${space.id}`} value={bindings[space.id] ?? ""} onChange={event => setBindings(previous => ({ ...previous, [space.id]: event.target.value }))}>
              <option value="">Do not maintain this space</option>
              {setups.filter(setup => setup.embedding.profile_id === space.execution_profile_id).map(setup => <option key={setup.id} value={setup.id} disabled={!setup.available}>{setup.name}{setup.available ? "" : " (unavailable)"}</option>)}
            </Select>
          </label>)}
          <Button type="submit">Save maintenance</Button>
        </fieldset>
      </form>
    </CardContent>
  </Card>;
}
