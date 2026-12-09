// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import Link from "next/link";
import { inferenceRequest, type Gateway, type Connection, type InferenceModel } from "@/lib/inference-api";
import { embeddingApi, type EmbeddingProfile, type EmbeddingSelection } from "@/lib/embedding-api";
import { EmbeddingSelector } from "@/components/EmbeddingSelector";
import { newRequestId } from "@/lib/request-id";
import { Download, LockKeyhole, Play, RefreshCw, Save, ShieldAlert } from "lucide-react";
import { type FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { DeploymentLifetimePicker } from "./DeploymentLifetimePicker";
import { CollectionScopePicker, useCollectionScope } from "./CollectionScopePicker";
import { DatasetScopePicker, useDatasetScope } from "./DatasetScopePicker";
import { InstanceManager } from "./InstanceManager";
import { RunConditions, defaultWakePolicy } from "./RunConditions";
import { InstanceStatus } from "./InstanceStatus";
import { AgentSurfaceNav } from "./AgentSurfaceNav";
import { PageLink } from "@/components/capability-gate";
import { PageShell } from "@/components/PageShell";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { SearchableMultiSelect } from "@/components/ui/searchable-multi-select";
import { Textarea } from "@/components/ui/textarea";
import { agentsApi, type AgentDefinition, type AgentInstance, type AgentRelease, type DefinitionOptions, type DefinitionUpdate } from "@/lib/agents-api";

const fallbackOptions: DefinitionOptions = { model_ids: [], skills: [], tools: [] };
type ModelDiscovery = { connection: string; status: "loading" | "ready" | "failed"; models: InferenceModel[] };

function startingSpecialization(definition: AgentDefinition): AgentDefinition {
  return !definition.custom && definition.temperature === 0 ? { ...definition, temperature: 0.3 } : definition;
}

function editableDefinition(definition: AgentDefinition): DefinitionUpdate {
  return {
    description: definition.description,
    system_instructions: definition.system_instructions,
    task_instructions: definition.task_instructions,
    model_id: definition.model_id,
    temperature: definition.temperature,
    skills: definition.skills,
    allowed_tools: definition.allowed_tools,
    timeout_seconds: definition.timeout_seconds,
    max_turns: definition.max_turns,
    lifecycle: definition.lifecycle,
    interaction_modes: definition.interaction_modes,
    expected_definition_digest: definition.definition_digest,
  };
}

function fingerprint(definition: AgentDefinition): string {
  return JSON.stringify(editableDefinition(definition));
}

export function DefinitionDetailWorkspace({ agentId }: { agentId: string }) {
  const { t, text: localText, intlLocale } = useLocale();
  const [definition, setDefinition] = useState<AgentDefinition | null>(null);
  const [savedFingerprint, setSavedFingerprint] = useState("");
  const [options, setOptions] = useState(fallbackOptions);
  const [collectionRequiredTools, setCollectionRequiredTools] = useState<string[]>([]);
  const [imageInputRequiredTools, setImageInputRequiredTools] = useState<string[]>([]);
  const [optionsLoading, setOptionsLoading] = useState(true);
  const [optionsError, setOptionsError] = useState<string | null | LocalMessage>(null);
  const [selectedRelease, setSelectedRelease] = useState("");
  const [releaseLoading, setReleaseLoading] = useState(false);
  const [releases, setReleases] = useState<AgentRelease[]>([]);
  const [startingDefinition, setStartingDefinition] = useState<AgentDefinition | null>(null);
  const [gateways, setGateways] = useState<Gateway[]>([]);
  const [connections, setConnections] = useState<Connection[]>([]);
  const [gatewayId, setGatewayId] = useState("");
  const [connectionId, setConnectionId] = useState("");
  const [embeddingProfiles, setEmbeddingProfiles] = useState<EmbeddingProfile[]>([]);
  const [embedding, setEmbedding] = useState<EmbeddingSelection | null>(null);
  const embeddingProfile = embeddingProfiles.find((profile) => profile.id === embedding?.profile_id);
  const embeddingValid = !embedding || embeddingProfile?.requires_connection === false || !!embedding.connection_id;
  const [modelDiscovery, setModelDiscovery] = useState<ModelDiscovery>({ connection: "", status: "ready", models: [] });
  const [modelRefresh, setModelRefresh] = useState(0);
  const [manualModel, setManualModel] = useState(false);
  const [modelSearch, setModelSearch] = useState("");
  const [modelNotice, setModelNotice] = useState<string | LocalMessage>("");
  const selectedGateway = gateways.find((gateway) => gateway.id === gatewayId);
  const supportsDiscovery = selectedGateway?.model_discovery !== false;
  const currentDiscovery: ModelDiscovery = modelDiscovery.connection === connectionId ? modelDiscovery : { connection: connectionId, status: "loading", models: [] };
  const modelsLoading = !!connectionId && supportsDiscovery && currentDiscovery.status === "loading";
  const requiredCapabilities = ["chat", "streaming", "temperature", ...(definition?.allowed_tools.length ? ["tools"] : []), ...(definition?.allowed_tools.some((tool) => imageInputRequiredTools.includes(tool)) ? ["images"] : [])];
  const capabilitiesFor = (model: InferenceModel) => {
    const capabilities = { ...selectedGateway?.capabilities, ...model.capabilities };
    for (const [name, value] of Object.entries(selectedGateway?.capabilities ?? {})) if (value === false) capabilities[name] = false;
    return capabilities;
  };
  const incompatibleInputs = (model: InferenceModel) => ["agent_llm", ...requiredCapabilities].filter((name) => capabilitiesFor(model)[name] === false);
  const eligibleModels = currentDiscovery.models.filter((model) => !incompatibleInputs(model).length);
  const models = eligibleModels.map((model) => model.id);
  const selectedModel = currentDiscovery.models.find((model) => model.id === definition?.model_id);
  const selectedCapabilities = capabilitiesFor(selectedModel ?? { id: definition?.model_id ?? "" });
  const unsupportedInputs = ["agent_llm", ...requiredCapabilities].filter((name) => selectedCapabilities[name] === false);
  const unknownInputs = requiredCapabilities.filter((name) => selectedCapabilities[name] !== true && selectedCapabilities[name] !== false);
  const useManualModel = manualModel || !connectionId || !supportsDiscovery || currentDiscovery.status === "failed" || (currentDiscovery.status === "ready" && !currentDiscovery.models.length);
  useEffect(() => {
    void embeddingApi.models().then((response) => setEmbeddingProfiles(response.items)).catch(() => setModelNotice(message("Could not load embedding models. Retry before choosing an explicit embedding model.")));
    void Promise.all([
      inferenceRequest<{items: Gateway[]}>("inference-gateways"),
      inferenceRequest<{items: Connection[]}>("inference-connections"),
    ]).then(([g, c]) => { setGateways(g.items); setConnections(c.items); })
      .catch(() => setModelNotice(message("Could not load your connections. Open My connections to retry.")));
  }, []);
  useEffect(() => {
    let active = true;
    setModelNotice("");
    if (!connectionId || !supportsDiscovery) return;
    setModelDiscovery({ connection: connectionId, status: "loading", models: [] });
    void inferenceRequest<{items: InferenceModel[]}>(`inference-connections/${connectionId}/model-catalog?refresh=true`)
      .then((r) => {
        if (active) setModelDiscovery({ connection: connectionId, status: "ready", models: [...new Map(r.items.map((model) => [model.id, model])).values()].sort((a, b) => a.id.localeCompare(b.id)) });
      })
      .catch(() => {
        if (active) setModelDiscovery({ connection: connectionId, status: "failed", models: [] });
      });
    return () => { active = false; };
  }, [connectionId, supportsDiscovery, modelRefresh]);
  const [launched, setLaunched] = useState<AgentInstance | null>(null);
  const [revision, setRevision] = useState(0);
  const [name, setName] = useState("");
  const [prompt, setPrompt] = useState("");
  const [swarm, setSwarm] = useState("");
  const [copyName, setCopyName] = useState("");
  const [profileLifecycle, setProfileLifecycle] = useState<AgentDefinition["lifecycle"]>("active");
  const launchRetry = useRef<{ body: string; key: string } | null>(null);
  const [error, setError] = useState<string | null | LocalMessage>(null);
  const [notice, setNotice] = useState<string | null | LocalMessage>(null);
  const [busy, setBusy] = useState(false);
  const [project, setProject] = useState("default");
  const collectionsRequired = definition?.allowed_tools.some((tool) => collectionRequiredTools.includes(tool)) ?? false;
  const collectionScope = useCollectionScope({ required: collectionsRequired });
  const retrievalEnabled = Boolean(definition?.allowed_tools.some(tool => tool.startsWith("retrieval_")));
  const datasetScope = useDatasetScope(retrievalEnabled);
  const [ttl, setTtl] = useState("8");
  const [unlimitedLifetime, setUnlimitedLifetime] = useState(false);
  const [runImmediately, setRunImmediately] = useState(true);
  const [wakePolicy, setWakePolicy] = useState(defaultWakePolicy);
  const [publicationRequested, setPublicationRequested] = useState(false);

  const loadOptions = useCallback(async () => {
    setOptionsLoading(true);
    setOptionsError(null);
    try {
      const [nextOptions, requirements] = await Promise.all([
        selectedRelease ? agentsApi.definitionOptions(agentId, selectedRelease) : agentsApi.definitionOptions(agentId),
        agentsApi.launchRequirements(agentId, selectedRelease || undefined),
      ]);
      setOptions(nextOptions);
      setCollectionRequiredTools(requirements.collection_required_tools);
      setImageInputRequiredTools(requirements.image_input_required_tools ?? []);
    } catch {
      setOptionsError(message("Could not load models, tools, and skills."));
    } finally {
      setOptionsLoading(false);
    }
  }, [agentId, selectedRelease]);

  const load = useCallback(async () => {
    setReleaseLoading(true);
    setError(null);
    try {
      const [next, nextReleases] = await Promise.all([
        selectedRelease ? agentsApi.getDefinition(agentId, selectedRelease) : agentsApi.getDefinition(agentId),
        agentsApi.listReleases(agentId),
      ]);
      setDefinition(startingSpecialization(next));
      setSavedFingerprint(fingerprint(next));
      setReleases(nextReleases.items);
      setStartingDefinition(startingSpecialization(next));
      setProfileLifecycle(next.lifecycle);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : message("Definition is unavailable."));
    } finally { setReleaseLoading(false); }
  }, [agentId, selectedRelease]);

  useEffect(() => { void load(); }, [load]);
  useEffect(() => { void loadOptions(); }, [loadOptions]);

  useEffect(() => {
    if (!launched?.id) return;
    let active = true;
    const id = launched.id;
    const timer = setInterval(() => { void (async () => {
      try { const next = await agentsApi.getInstance(id); if (active) setLaunched(next.instance); }
      catch { /* The launched receipt remains visible while state reads retry. */ }
    })(); }, 15000);
    return () => { active = false; clearInterval(timer); };
  }, [launched?.id]);

  const optionsReady = !optionsLoading && !optionsError;
  const modelApproved = !!definition?.model_id.trim() && !unsupportedInputs.length && (useManualModel || models.includes(definition.model_id));
  const editorProblems = useMemo(() => {
    if (!definition || !optionsReady) return [];
    const problems: LocalMessage[] = [];
    if (!modelApproved) problems.push(unsupportedInputs.length ? message("This model cannot run this agent: unsupported {p1}.", { p1: unsupportedInputs.join(", ") }) : message("Choose an available model or enter an exact model ID."));
    if (!definition.skills.length) problems.push(message("Select at least one skill."));
    if (!definition.allowed_tools.length) problems.push(message("Select at least one tool."));
    if (definition.skills.some((skill) => !options.skills.includes(skill))) problems.push(message("Remove unavailable skills before launching or saving."));
    if (definition.allowed_tools.some((tool) => !options.tools.includes(tool))) problems.push(message("Remove unavailable tools before launching or saving."));
    for (const tool of definition.allowed_tools) {
      const skill = options.tool_skill_requirements?.[tool];
      if (skill && !definition.skills.includes(skill)) problems.push(message("Select {p1} to use {p2}.", { p1: skill.replace("./workspace/skills/", ""), p2: tool }));
    }
    return problems;
  }, [definition, options, optionsReady, modelApproved, unsupportedInputs.join(",")]);
  const editorValid = optionsReady && !releaseLoading && !editorProblems.length;

  function update<K extends keyof AgentDefinition>(key: K, value: AgentDefinition[K]) {
    setDefinition((current) => current ? { ...current, [key]: value } : current);
    setNotice(null);
  }

  async function saveCustomDefinition(event: FormEvent) {
    event.preventDefault();
    if (!definition || !editorValid) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const saved = await agentsApi.copyDefinition(agentId, copyName, editableDefinition(definition), selectedRelease || undefined);
      setNotice(message("Reusable definition {p1} saved. The starting definition and launched agents are unchanged.", { p1: saved.agent.name }));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : message("The custom definition could not be saved."));
    } finally {
      setBusy(false);
    }
  }

  async function deploy(event: FormEvent) {
    event.preventDefault();
    const releaseId = definition?.release_id;
    if (!connectionId || !releaseId || !embeddingValid || !collectionScope.valid || !datasetScope.valid) return;
    setBusy(true);
    setError(null);
    try {
      if (!definition || !name.trim() || !prompt.trim() || !editorValid || launched) return;
      const body = {
        agent_id: agentId, release_id: releaseId, channel: "instance",
        connection_id: connectionId, model_id: definition.model_id,
        ...(embedding ? { embedding } : {}),
        name, initial_prompt: prompt, swarm_name: swarm || null,
        specialization: editableDefinition(definition), project_id: project,
        collections: collectionScope.selected,
        ...(datasetScope.selected.length ? { datasets: datasetScope.selected } : {}),
        run_immediately: runImmediately, wake_policy: wakePolicy, publication_requested: publicationRequested,
        ttl_seconds: unlimitedLifetime ? null : Number(ttl) * 3600,
      };
      const encoded = JSON.stringify(body);
      if (launchRetry.current?.body !== encoded) launchRetry.current = { body: encoded, key: newRequestId() };
      const accepted = await agentsApi.launchInstance(body, launchRetry.current.key);
      setLaunched(accepted.instance);
      setRevision((value) => value + 1);
      setNotice(message("Agent {p1} accepted. Its deployment and initial task are being prepared.", { p1: accepted.instance.name }));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : message("Deployment failed."));
    } finally {
      setBusy(false);
    }
  }

  async function downloadCustomDefinition() {
    if (!definition || !editorValid) return;
    setBusy(true);
    setError(null);
    try {
      const download = await agentsApi.downloadCustomDefinition(agentId, editableDefinition(definition), selectedRelease || undefined);
      const url = URL.createObjectURL(download.blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = download.filename;
      anchor.click();
      URL.revokeObjectURL(url);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : message("The definition could not be downloaded."));
    } finally {
      setBusy(false);
    }
  }

  const dirty = useMemo(() => definition ? fingerprint(definition) !== savedFingerprint : false, [definition, savedFingerprint]);
  if (!definition) return <PageShell title={t("Agent definition")} description={t("Loading definition and orchestration state…")}><AgentSurfaceNav active="definitions" />{error && <p role="alert" className="mt-4 text-sm text-destructive">{localText(error)}</p>}</PageShell>;

  const nativeFields = definition.native_fields ?? {};
  const latestRelease = releases.find((release) => release.id === definition.release_id) ?? releases[0];
  const isLocalCustom = definition.custom;

  return <PageShell eyebrow={t("Definition")} title={definition.agent.name} description={definition.agent.description} actions={<><Link href="/agents/definitions" className="text-xs text-muted-foreground hover:text-foreground">{t("All definitions")}</Link><Button variant="outline" size="sm" onClick={() => { void load(); void loadOptions(); }}><RefreshCw className="h-3.5 w-3.5" />{t("Refresh")}</Button></>}>
    <div className="space-y-5">
      <AgentSurfaceNav active="definitions" />
      {error && <div role="alert" className="rounded-lg border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">{localText(error)}</div>}
      {notice && <div role="status" className="rounded-lg border border-primary/35 bg-primary/10 p-3 text-sm">{localText(notice)}</div>}
      {optionsLoading && <p role="status" className="text-sm text-muted-foreground">{t("Loading models, tools, and skills…")}</p>}
      {optionsError && <div role="alert" className="flex items-center gap-3 rounded-lg border border-destructive/40 p-3 text-sm"><span>{localText(optionsError)}</span><Button type="button" variant="outline" size="sm" onClick={() => void loadOptions()}>{t("Retry editor options")}</Button></div>}
      {!!editorProblems.length && <div role="alert" className="space-y-1 rounded-lg border border-amber-500/35 p-3 text-sm">{editorProblems.map((problem, index) => <p key={`${problem.key}:${index}`}>{localText(problem)}</p>)}</div>}
      <div className="grid gap-5 2xl:grid-cols-[minmax(0,1.35fr)_minmax(21rem,.65fr)]">
        <form onSubmit={saveCustomDefinition} className="space-y-4">
          <Card>
            <CardHeader><CardTitle>{t("Specialize this agent")}</CardTitle><p className="text-xs text-muted-foreground">{t("These edits are captured at launch. Saving a reusable definition is optional.")}</p></CardHeader>
            <CardContent className="grid gap-4 sm:grid-cols-2">
              <label className="space-y-1 text-sm sm:col-span-2">{t("Description")}<Textarea value={definition.description} onChange={(event) => update("description", event.target.value)} /></label>
              <label className="space-y-1 text-sm sm:col-span-2">{t("System instructions")}<Textarea className="min-h-36 font-mono text-xs" value={definition.system_instructions} onChange={(event) => update("system_instructions", event.target.value)} /></label>
              <label className="space-y-1 text-sm sm:col-span-2">{t("Task instructions")}<Textarea className="min-h-28 font-mono text-xs" value={definition.task_instructions} onChange={(event) => update("task_instructions", event.target.value)} /></label>
              <label className="space-y-1 text-sm">{t("Gateway")}<Select aria-label={t("Gateway")} value={gatewayId} onChange={(e) => {
                const id = e.target.value;
                const eligible = connections.filter((connection) => connection.gateway_id === id && !connection.disabled && !connection.requires_reconnection);
                setGatewayId(id); setConnectionId(eligible.length === 1 ? eligible[0].id : ""); setManualModel(false); setModelSearch("");
              }}><option value="">{t("Choose gateway…")}</option>{gateways.map((g) => <option key={g.id} value={g.id}>{g.name}</option>)}</Select></label>
              <label className="space-y-1 text-sm">{t("My connection")}<Select aria-label={t("My connection")} value={connectionId} onChange={(e) => { setConnectionId(e.target.value); setManualModel(false); setModelSearch(""); }}><option value="">{t("Choose connection…")}</option>{connections.filter((c) => c.gateway_id === gatewayId && !c.disabled && !c.requires_reconnection).map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}</Select><PageLink className="text-xs underline" href="/settings/connections">{t("Manage my connections")}</PageLink></label>
              <div className="space-y-2 text-sm">
                <label className="block space-y-1">{t("Model ID")}{useManualModel
                  ? <Input aria-label={t("Model ID")} value={definition.model_id} onChange={(e) => update("model_id", e.target.value)} placeholder={t("Enter an exact model ID")} />
                  : <Select aria-label={t("Model ID")} value={models.includes(definition.model_id) ? definition.model_id : ""} disabled={modelsLoading} onChange={(e) => update("model_id", e.target.value)}>
                    <option value="">{modelsLoading ? t("Loading models…") : t("Choose a model…")}</option>
                    {[true, false].map((confirmed) => <optgroup key={String(confirmed)} label={confirmed ? t("Required capabilities confirmed") : t("Capabilities not fully known")}>
                      {eligibleModels.filter((model) => requiredCapabilities.every((name) => capabilitiesFor(model)[name] === true) === confirmed).filter((model) => model.id === definition.model_id || model.id.toLowerCase().includes(modelSearch.trim().toLowerCase())).map((model) => <option key={model.id} value={model.id}>{model.id}</option>)}
                    </optgroup>)}
                  </Select>}
                </label>
                {!useManualModel && !modelsLoading && <Input aria-label={t("Filter models")} placeholder={t("Filter available models…")} value={modelSearch} onChange={(e) => setModelSearch(e.target.value)} />}
                {!!connectionId && supportsDiscovery && <div className="flex flex-wrap items-center gap-2">
                  <Button type="button" variant="outline" size="sm" disabled={modelsLoading} onClick={() => setModelRefresh((value) => value + 1)}><RefreshCw className="h-3.5 w-3.5" />{t("Refresh models")}</Button>
                  {currentDiscovery.status === "ready" && <span className="text-xs text-muted-foreground">{t("{p1} models available", { p1: models.length })}</span>}
                </div>}
                {!!connectionId && supportsDiscovery && <label className="flex items-center gap-2 text-xs"><input type="checkbox" checked={manualModel} onChange={(e) => setManualModel(e.target.checked)} />{t("Enter model ID manually")}</label>}
                {modelsLoading && <p role="status" className="text-xs text-muted-foreground">{t("Loading models from your gateway…")}</p>}
                {!!connectionId && !supportsDiscovery && <p role="status" className="text-xs text-muted-foreground">{t("This gateway does not provide model discovery. Enter an exact model ID.")}</p>}
                {!!connectionId && supportsDiscovery && currentDiscovery.status === "failed" && <p role="status" className="text-xs text-muted-foreground">{t("Model discovery is unavailable. Check your connection and refresh, or enter an exact model ID.")}</p>}
                {!!connectionId && supportsDiscovery && currentDiscovery.status === "ready" && !currentDiscovery.models.length && <p role="status" className="text-xs text-muted-foreground">{t("No models were returned for this connection. Enter an exact model ID or refresh.")}</p>}
                {!!connectionId && currentDiscovery.models.length > 0 && !models.length && <p role="status" className="text-xs text-muted-foreground">{t("No discovered models support this agent’s required capabilities. Choose another connection or adjust the tools.")}</p>}
                {!!connectionId && currentDiscovery.models.length > models.length && <p className="text-xs text-muted-foreground">{currentDiscovery.models.length - models.length}{" " + t("models hidden because they do not support this agent’s required capabilities.")}</p>}
                {!!connectionId && !!definition.model_id && !unsupportedInputs.length && !!unknownInputs.length && <p className="text-xs text-muted-foreground">{t("Capabilities not confirmed for this model:") + " "}{unknownInputs.join(", ")}{t(". Availability in the gateway does not guarantee agent compatibility.")}</p>}
                {!useManualModel && !modelsLoading && !!definition.model_id && !currentDiscovery.models.some((model) => model.id === definition.model_id) && <p className="text-xs text-muted-foreground">{t("Saved model {p1} is not in this gateway’s list. Choose a model or enter its ID manually.", { p1: definition.model_id })}</p>}
                {modelNotice && <p role="status" className="text-xs">{localText(modelNotice)}</p>}
              </div>
              <label className="space-y-1 text-sm">{t("Temperature")}<Input aria-label={t("Temperature")} type="number" min="0" max="2" step="0.1" value={definition.temperature} onChange={(event) => update("temperature", Number(event.target.value))} /><span className="block text-xs text-muted-foreground">{t("Suggested starting value: 0.3. Lower values reduce variation; model support varies.")}</span></label>
              <label className="space-y-1 text-sm">{t("Timeout seconds")}<Input type="number" min="1" max="3600" value={definition.timeout_seconds} onChange={(event) => update("timeout_seconds", Number(event.target.value))} /></label>
              <label className="space-y-1 text-sm">{t("Maximum turns")}<Input type="number" min="1" max="128" value={definition.max_turns} onChange={(event) => update("max_turns", Number(event.target.value))} /></label>
              <label className="flex items-center gap-2 self-end rounded-md border p-2 text-sm"><input type="checkbox" checked={definition.interaction_modes.includes("chat")} onChange={(event) => update("interaction_modes", event.target.checked ? ["chat"] : [])} />{t("Chat interaction")}</label>
              <div className="sm:col-span-2"><SearchableMultiSelect label={t("Skills")} options={options.skills.map((skill) => ({ value: skill, label: skill.replace("./workspace/skills/", "") }))} value={definition.skills} onChange={(skills) => update("skills", skills)} disabled={!optionsReady} /></div>
              <div className="sm:col-span-2"><SearchableMultiSelect label={t("Allowed tools")} options={options.tools.map((tool) => ({ value: tool, description: options.tool_skill_requirements?.[tool] ? `Requires ${options.tool_skill_requirements[tool].replace("./workspace/skills/", "")}` : undefined }))} value={definition.allowed_tools} onChange={(tools) => update("allowed_tools", tools)} disabled={!optionsReady} /></div>
              <div className="flex flex-wrap items-center gap-3 sm:col-span-2">
                <label className="space-y-1 text-xs">{t("New reusable definition name")}<Input required pattern="[a-z0-9][a-z0-9-]{0,127}" placeholder="coast-review" value={copyName} onChange={(e) => setCopyName(e.target.value)} /></label><Button disabled={busy || !editorValid}><Save className="h-4 w-4" />{t("Save as reusable definition")}</Button>
                <Button type="button" variant="outline" disabled={busy || !editorValid} onClick={() => void downloadCustomDefinition()}><Download className="h-4 w-4" />{t("Download YAML")}</Button>
                {dirty && <span className="text-xs text-muted-foreground">{t("The download includes these unsaved edits without activating them.")}</span>}
              </div>
            </CardContent>
          </Card>
          <Card><CardHeader><CardTitle className="flex items-center gap-2"><LockKeyhole className="h-4 w-4 text-muted-foreground" />{t("Runtime-owned fields")}</CardTitle><p className="text-xs text-muted-foreground">{t("Security-critical wiring is visible but never editable here.")}</p></CardHeader><CardContent><dl className="grid gap-3 sm:grid-cols-2">{Object.entries(nativeFields).map(([key, value]) => <div key={key} className="rounded-md bg-background/45 p-3"><dt className="text-[10px] uppercase tracking-wide text-muted-foreground">{key.replaceAll("_", " ")}</dt><dd className="mt-1 break-all font-mono text-xs">{Array.isArray(value) ? value.join(", ") : value}</dd></div>)}</dl></CardContent></Card>
        </form>
        <aside className="space-y-4">
          <Card><CardHeader><CardTitle>{t("Launch one agent")}</CardTitle><p className="text-xs text-muted-foreground">{t("Specialize the draft for one task. Several collections still launch one agent.")}</p></CardHeader><CardContent><form onSubmit={deploy} className="space-y-3">
            <label className="block space-y-1 text-xs">{t("Starting release")}<Select value={definition.release_id} disabled={busy || releaseLoading || !!launched} onChange={(e) => setSelectedRelease(e.target.value)}>{releases.map((release) => <option key={release.id} value={release.id}>{t("Release {p1}", { p1: release.sequence })}</option>)}</Select></label>
            <label className="block space-y-1 text-xs">{t("Agent name")}<Input required maxLength={128} value={name} onChange={(e) => setName(e.target.value)} /></label>
            <label className="block space-y-1 text-xs">{t("Task prompt")}<Textarea required maxLength={100000} value={prompt} onChange={(e) => setPrompt(e.target.value)} /></label>
            <label className="block space-y-1 text-xs">{t("Swarm (optional)")}<Input maxLength={128} value={swarm} onChange={(e) => setSwarm(e.target.value)} /></label>
            <label className="block space-y-1 text-xs">{t("Project")}<Input required value={project} onChange={(event) => setProject(event.target.value)} /></label>
            <EmbeddingSelector profiles={embeddingProfiles} connections={connections} value={embedding} onChange={setEmbedding} disabled={busy || !!launched} />
            <p className="text-xs text-muted-foreground">{t("The selected embedding connection is bound when the agent starts. Choose your default to use your saved embedding selection.")}</p>
            <label className="flex gap-2 text-xs"><input type="checkbox" checked={runImmediately} onChange={event => setRunImmediately(event.target.checked)} />{t("Run immediately after launch")}</label>
            <RunConditions value={wakePolicy} onChange={setWakePolicy} canReadKnowledge={definition.allowed_tools.includes("gkb_read")} disabled={busy || !!launched} />
            <label className="flex gap-2 text-xs"><input type="checkbox" checked={publicationRequested} onChange={event => setPublicationRequested(event.target.checked)} />{t("Allow publication through the selected knowledge tools")}</label>
            <CollectionScopePicker scope={collectionScope} />{retrievalEnabled && <DatasetScopePicker scope={datasetScope} />}{collectionsRequired && !collectionScope.selected.length && <p className="text-sm text-destructive">{t("Select at least one imagery collection for this agent’s selected tools.")}</p>}<DeploymentLifetimePicker hours={ttl} unlimited={unlimitedLifetime} onHoursChange={setTtl} onUnlimitedChange={setUnlimitedLifetime} />
            <Button disabled={busy || !connectionId || !embeddingValid || !!launched || !latestRelease || startingDefinition?.lifecycle !== "active" || !collectionScope.valid || !datasetScope.valid || !editorValid || !name.trim() || !prompt.trim() || !project.trim()}><Play className="h-4 w-4" />{t("Launch agent")}</Button>
          </form>{launched && <div role="status" className="mt-4 space-y-3 rounded-lg border p-3 text-sm"><p>{launched.name} <InstanceStatus status={launched.status} /></p><PageLink className="text-primary" href={`/agents/monitoring/${launched.id}`}>{t("View agent details →")}</PageLink><Button type="button" variant="outline" onClick={() => { if (startingDefinition) setDefinition(structuredClone(startingDefinition)); setName(""); setPrompt(""); setSwarm(""); setCopyName(""); collectionScope.setSelected([]); setLaunched(null); setRunImmediately(true); setWakePolicy(defaultWakePolicy); setPublicationRequested(false); launchRetry.current = null; setNotice(null); }}>{t("Prepare another agent")}</Button></div>}</CardContent></Card>
          <Card><CardHeader><CardTitle>{t("Starting definition lifecycle")}</CardTitle><p className="text-xs text-muted-foreground">{t("An explicit template action, separate from this agent's specialization.")}</p></CardHeader><CardContent className="space-y-3"><label className="block text-xs">{t("Lifecycle")}<Select value={profileLifecycle} onChange={(e) => setProfileLifecycle(e.target.value as AgentDefinition["lifecycle"])}><option value="active">{t("Active")}</option><option value="deprecated">{t("Deprecated")}</option><option value="archived">{t("Archived")}</option></Select></label><Button type="button" variant="outline" disabled={busy} onClick={() => void (async () => { setBusy(true); setError(null); try { const profile = await agentsApi.updateDefinitionProfile(agentId, profileLifecycle); setStartingDefinition((current) => current ? { ...current, lifecycle: profile.lifecycle, agent: profile } : current); setNotice(message("Starting definition lifecycle updated.")); } catch (cause) { setError(cause instanceof Error ? cause.message : message("Profile update failed.")); } finally { setBusy(false); } })()}>{t("Update definition lifecycle")}</Button></CardContent></Card>
          <Card><CardHeader><CardTitle className="flex items-center gap-2"><ShieldAlert className="h-4 w-4" />{t("Definition provenance")}</CardTitle></CardHeader><CardContent className="text-xs text-muted-foreground">{isLocalCustom ? <><Badge className="mb-3">{t("Local · unreviewed")}</Badge><p>{t("This release exists only in Services. Download it for review or version control.")}</p></> : <><p>{t("Source revision") + " "}<span className="font-mono text-foreground">{definition.agent.source_revision ?? t("not synchronized")}</span></p><p className="mt-2">{t("Last sync") + " "}{definition.agent.source_synchronized_at ? new Date(definition.agent.source_synchronized_at).toLocaleString(intlLocale) : t("unavailable")}</p></>}</CardContent></Card>
        </aside>
      </div>
      <InstanceManager agentId={agentId} revision={revision} />
    </div>
  </PageShell>;
}
