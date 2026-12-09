// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useEffect, useState, type FormEvent } from "react";
import { embeddingApi, type EmbeddingProfile, type EmbeddingSelection, type EmbeddingSetupList } from "@/lib/embedding-api";
import type { Connection } from "@/lib/inference-api";
import { EmbeddingSelector } from "./EmbeddingSelector";
import { Button } from "./ui/button";
import { Input } from "./ui/input";

export function EmbeddingSetupSettings({ connections }: { connections: Connection[] }) {
  const { t, text: localText } = useLocale();
  const [profiles, setProfiles] = useState<EmbeddingProfile[]>([]);
  const [data, setData] = useState<EmbeddingSetupList>({ items: [], default_setup_id: null });
  const [editing, setEditing] = useState<string | undefined>();
  const [name, setName] = useState("");
  const [selection, setSelection] = useState<EmbeddingSelection | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | LocalMessage>("");
  useEffect(() => {
    let active = true;
    Promise.all([embeddingApi.models(), embeddingApi.setups()]).then(([models, setups]) => {
      if (active) { setProfiles(models.items); setData(setups); }
    }).catch((value) => { if (active) setError(String(value)); });
    return () => { active = false; };
  }, []);
  const profile = profiles.find((item) => item.id === selection?.profile_id);
  const valid = !!selection && profile?.available !== false && (profile?.requires_connection === false || !!selection.connection_id);
  async function save(event: FormEvent) {
    event.preventDefault(); if (!selection) return;
    setBusy(true); setError(null);
    try {
      await embeddingApi.saveSetup({ name: name.trim(), embedding: selection }, editing);
      setData(await embeddingApi.setups()); setName(""); setSelection(null); setEditing(undefined);
      setNotice(message("Embedding setup saved."));
    } catch (value) { setError(value instanceof Error ? value.message : String(value)); }
    finally { setBusy(false); }
  }
  async function action(id: string, operation: "default" | "delete") {
    setBusy(true); setError(null);
    try { setData(await (operation === "default" ? embeddingApi.defaultSetup(id) : embeddingApi.deleteSetup(id))); setNotice(operation === "default" ? message("Embedding default saved.") : message("Embedding setup removed. Stored vectors remain available.")); }
    catch (value) { setError(value instanceof Error ? value.message : String(value)); }
    finally { setBusy(false); }
  }
  return <section id="embedding-setups" className="space-y-4"><h2 className="text-xl font-semibold">{t("My embedding setups")}</h2>
    <p className="text-sm text-muted-foreground">{t("Choose a hosted model or save a model with your private connection, then select that setup in Embeddings and Related.")}</p>
    {error && <p role="alert">{error}</p>}{notice && <p role="status">{localText(notice)}</p>}
    {data.items.map((setup) => <article key={setup.id} className="space-y-2 rounded border p-4" aria-label={t("Embedding setup {p1}", { p1: setup.name })}>
      <h3 className="font-medium">{setup.name}{data.default_setup_id === setup.id ? t("· My default") : ""}</h3>
      <p className="text-sm">{setup.profile_name} · {setup.dimension ?? t("Unknown")}{" " + t("dimensions ·") + " "}{setup.connection_name ?? t("Service hosted")}{setup.gateway_name ? ` · ${setup.gateway_name}` : ""}</p>
      {!setup.available && <p className="text-sm">{t("{p1}. Stored embeddings remain readable.", { p1: setup.unavailable_reason })}</p>}
      <div className="flex gap-2"><Button variant="outline" disabled={busy} onClick={() => { setEditing(setup.editable ? setup.id : undefined); setName(setup.name); setSelection(setup.embedding); setNotice(""); }}>{setup.editable ? t("Edit setup") : t("Save as named setup")}</Button>
        {setup.editable && <><Button disabled={busy || !setup.available || data.default_setup_id === setup.id} onClick={() => void action(setup.id, "default")}>{t("Use as my default")}</Button><Button variant="outline" disabled={busy} onClick={() => void action(setup.id, "delete")}>{t("Remove setup")}</Button></>}
      </div>
    </article>)}
    <form onSubmit={save} className="space-y-3 rounded border p-4"><h3 className="font-medium">{editing ? t("Edit embedding setup") : t("New embedding setup")}</h3>
      <label className="block text-sm">{t("Setup name")}<Input aria-label={t("Setup name")} value={name} onChange={(event) => setName(event.target.value)} required maxLength={128} placeholder={t("Nemotron on NVIDIA Build")} /></label>
      <EmbeddingSelector profiles={profiles} connections={connections} value={selection} onChange={setSelection} disabled={busy} allowDefault={false} />
      <Button disabled={busy || !name.trim() || !valid}>{t("Save embedding setup")}</Button>
      {(editing || selection) && <Button type="button" variant="outline" disabled={busy} onClick={() => { setEditing(undefined); setName(""); setSelection(null); }}>{t("Cancel setup changes")}</Button>}
    </form>
  </section>;
}
