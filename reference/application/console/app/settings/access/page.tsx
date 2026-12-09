// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";
import { message, type LocalMessage } from "@/lib/i18n/messages";
import { issue } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useEffect, useState, type FormEvent } from "react";
import { inferenceRequest } from "@/lib/inference-api";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
const scopes = ["services:read", "tools:execute", "agents:control", "gkb:publish", "connections:manage"];
type Token = { id: string; name: string; expires_at: number; scopes: string[]; audience: string };
export default function AccessPage() {
  const { t, intlLocale, text: localText } = useLocale();
  const [tokens, setTokens] = useState<Token[]>([]);
  const [name, setName] = useState("External agent");
  const [audience, setAudience] = useState("api");
  const [selected, setSelected] = useState(scopes.slice(0, 3));
  const [value, setValue] = useState("");
  const [error, setError] = useState<string | LocalMessage>("");
  async function reload() { setTokens((await inferenceRequest<{ items: Token[] }>("auth/tokens")).items); }
  useEffect(() => { void reload().catch(() => setError(message("Could not load access tokens."))); }, []);
  async function create(event: FormEvent) {
    event.preventDefault(); setError(""); setValue("");
    try {
      const result = await inferenceRequest<{ token: string }>("auth/tokens", { name, audience, scopes: selected, lifetime_days: 90 });
      setValue(result.token); await reload();
    } catch (cause) { setError(issue(cause)); }
  }
  return <main className="mx-auto max-w-3xl space-y-5 p-6"><h1 className="text-2xl font-semibold">{t("External access")}</h1><p>{t("Use browser authorization when your client supports it. Otherwise create a revocable token for REST/Python/stdio or HTTP MCP. Tokens expire after 90 days and are shown once.")}</p>{error && <p role="alert">{localText(error)}</p>}
    <form onSubmit={create} className="space-y-3 rounded border p-4"><label>{t("Name")}<Input value={name} onChange={(e) => setName(e.target.value)} required /></label><label>{t("Client interface")}<Select value={audience} onChange={(e) => setAudience(e.target.value)}><option value="api">{t("REST, Python or stdio")}</option><option value="mcp">{t("HTTP MCP")}</option></Select></label>{scopes.map((scope) => <label className="block" key={scope}><input type="checkbox" checked={selected.includes(scope)} onChange={(e) => setSelected((current) => e.target.checked ? [...current, scope] : current.filter((s) => s !== scope))} /> {scope}</label>)}<Button disabled={!selected.length}>{t("Create token")}</Button></form>
    {value && <section role="status" className="rounded border p-4"><p>{t("Copy this token now. It will not be shown again.")}</p><code className="break-all">{value}</code><Button variant="outline" onClick={() => void navigator.clipboard.writeText(value)}>{t("Copy token")}</Button><Button variant="outline" onClick={() => setValue("")}>{t("Done")}</Button></section>}
    {tokens.map((token) => <section key={token.id} className="flex justify-between rounded border p-4"><span>{t("{p1} · expires {p2}", { p1: token.name, p2: new Date(token.expires_at * 1000).toLocaleDateString(intlLocale) })}</span><Button variant="outline" onClick={() => { void inferenceRequest(`auth/tokens/${token.id}`, undefined, "DELETE").then(reload).catch(() => setError(message("Could not revoke token."))); }}>{t("Revoke")}</Button></section>)}
    <form method="post" action="/api/services/v1/auth/logout"><Button variant="outline">{t("Sign out")}</Button></form>
  </main>;
}
