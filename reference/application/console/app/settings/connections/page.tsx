// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";
import { issue, message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useEffect, useState, type FormEvent } from "react";
import { inferenceRequest, type Gateway, type Connection } from "@/lib/inference-api";
import { EmbeddingSetupSettings } from "@/components/EmbeddingSetupSettings";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";

export default function ConnectionsPage() {
  const { t, text: localText } = useLocale();
  const [gateways, setGateways] = useState<Gateway[]>([]);
  const [connections, setConnections] = useState<Connection[]>([]);
  const [gateway, setGateway] = useState("");
  const [name, setName] = useState("My connection");
  const [key, setKey] = useState("");
  const [gatewayUrl, setGatewayUrl] = useState("");
  const [discoveryEnabled, setDiscoveryEnabled] = useState(true);
  const [rotateId, setRotateId] = useState("");
  const [error, setError] = useState<string | LocalMessage>("");
  const [busy, setBusy] = useState(false);
  const [usage, setUsage] = useState<LocalMessage[]>([]);
  async function reload() {
    const [g, c] = await Promise.all([
      inferenceRequest<{ items: Gateway[] }>("inference-gateways"),
      inferenceRequest<{ items: Connection[] }>("inference-connections"),
    ]);
    setGateways(g.items); setGateway((value) => value || g.items[0]?.id || ""); setConnections(c.items);
  }
  useEffect(() => { void reload().catch(() => setError(message("Could not load connections."))); }, []);
  async function save(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError("");
    try {
      await inferenceRequest(rotateId ? `inference-connections/${rotateId}/rotate` : "inference-connections",
        rotateId ? { api_key: key } : {
          name, api_key: key,
          ...(gateway === "custom" ? { custom_gateway: {
            name, base_url: gatewayUrl, protocol: "openai-compatible",
            authentication: "bearer", models_path: discoveryEnabled ? "/models" : null,
          } } : { gateway_id: gateway }),
        });
      setRotateId(""); await reload();
    } catch (cause) { setError(issue(cause)); }
    finally { setKey(""); setBusy(false); }
  }
  async function action(id: string, operation: string) {
    setBusy(true); setError("");
    try {
      await inferenceRequest(`inference-connections/${id}/${operation}`, {});
      const response = await inferenceRequest<{ items: { id: string; status: string; connection_revision: number }[] }>(`inference-connections/${id}/deployments`);
      setUsage(response.items.map((r) => message("{p1}: {p2} (credential revision {p3})", { p1: r.id, p2: r.status, p3: r.connection_revision })));
      await reload();
    } catch (cause) { setError(issue(cause)); } finally { setBusy(false); }
  }
  return <main className="mx-auto max-w-3xl space-y-6 p-6"><h1 className="text-2xl font-semibold">{t("My inference connections")}</h1><p className="text-muted-foreground">{t("Gateway credentials are private to your account and are used for your models and agents. Rotating a key requires running agents to reconnect.")}</p>{error && <p role="alert">{localText(error)}</p>}
    <form onSubmit={save} className="grid gap-3 rounded border p-4">
      <label>{t("Gateway")}<Select value={gateway} disabled={!!rotateId} onChange={(e) => setGateway(e.target.value)}>{gateways.map((g) => <option key={g.id} value={g.id}>{g.name}</option>)}<option value="custom">{t("Add my own gateway URL")}</option></Select></label>
      {!rotateId && gateway === "custom" && <>
        <label>{t("Gateway base URL")}<Input type="url" value={gatewayUrl} onChange={(event) => setGatewayUrl(event.target.value)} placeholder="https://provider.example/v1" required /><span className="text-xs text-muted-foreground">{t("OpenAI-compatible API base URL. Do not include credentials in the URL.")}</span></label>
        <label className="flex gap-2 text-sm"><input type="checkbox" checked={discoveryEnabled} onChange={(event) => setDiscoveryEnabled(event.target.checked)} />{t("This gateway supports model discovery")}</label>
      </>}
      {!rotateId && <label>{t("Name")}<Input value={name} onChange={(e) => setName(e.target.value)} required /></label>}
      <label>{t("API key")}<Input type="password" autoComplete="off" value={key} onChange={(e) => setKey(e.target.value)} required /></label>
      <Button disabled={busy || !gateway}>{rotateId ? t("Replace credential and reconnect") : t("Add connection")}</Button>
      {rotateId && <Button type="button" variant="outline" onClick={() => { setRotateId(""); setKey(""); }}>{t("Cancel rotation")}</Button>}
    </form>
    {connections.map((c) => <section key={c.id} className="space-y-3 rounded border p-4"><h2 className="font-medium">{c.name} · {gateways.find((g) => g.id === c.gateway_id)?.name ?? c.gateway_name ?? c.gateway_id}</h2>{c.gateway_url && <p className="break-all text-xs text-muted-foreground">{c.gateway_url}</p>}<p>{t("Revision {p1} ·", { p1: c.revision }) + " "}{c.requires_reconnection ? t("Reconnect required") : c.disabled ? t("Disabled") : c.verified_at ? t("Verified") : t("Unverified")}</p><div className="flex gap-2"><Button disabled={busy || c.disabled || c.requires_reconnection} onClick={() => void action(c.id, "verify")}>{t("Verify")}</Button><Button variant="outline" disabled={busy} onClick={() => { setRotateId(c.id); setGateway(c.gateway_id); setKey(""); }}>{t("Rotate key")}</Button><Button variant="outline" disabled={busy || c.disabled} onClick={() => void action(c.id, "disable")}>{t("Disable connection")}</Button></div></section>)}
    <EmbeddingSetupSettings connections={connections} />
    {!!usage.length && <section><h2>{t("Deployments using this connection")}</h2>{usage.map((line, index) => <p key={index} className="text-sm">{localText(line)}</p>)}</section>}
  </main>;
}
