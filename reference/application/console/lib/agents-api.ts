// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { ServiceApiError } from "./api";
import type { components } from "./generated/schema";

export type AgentImportStatus = components["schemas"]["ImportStatus"];
export type AgentDeploymentStatus = components["schemas"]["DeploymentStatus"];
export type AgentRunStatus = components["schemas"]["RunStatus"];
export type AgentLifecycle = components["schemas"]["AgentLifecycle"];
export type AgentSummary = components["schemas"]["Agent"];
export type AgentImport = components["schemas"]["AgentImport"];
export type AgentRelease = components["schemas"]["AgentRelease"];
export type AgentDeployment = components["schemas"]["AgentDeployment"];
export type AgentDefinition = components["schemas"]["AgentDefinition"];
export type DefinitionOptions = components["schemas"]["AgentDefinitionOptions"];
export type DefinitionUpdate = components["schemas"]["SaveAgentDefinitionRequest"];
export type MonitoringMetric = components["schemas"]["AgentResourceSample"];
export type ResourceAvailability = components["schemas"]["ResourceAvailability"];
export type FleetAgentSummary = components["schemas"]["AgentMonitoringSummary"];
export type AgentMonitoringDetail = components["schemas"]["AgentMonitoringDetail"];
export type AgentActivity = components["schemas"]["AgentActivity"];
export type MessageReference = components["schemas"]["MessageReference"];
export type AgentDeploymentLog = components["schemas"]["DeploymentLog"];
export type AgentConversation = components["schemas"]["Conversation"];
export type ConversationSession = components["schemas"]["ConversationSessionView"];
export type AgentMessage = components["schemas"]["ConversationMessage"];
export type AgentRun = components["schemas"]["Run"];

export type AgentInstance = components["schemas"]["MonitoredInstanceView"];
export type InstanceMonitoringDetail = components["schemas"]["MonitoredInstanceDetail"];
export type InstanceMonitoringHistory = components["schemas"]["MonitoredInstanceHistory"];
export type InstanceMonitoringPage = components["schemas"]["MonitoredInstancePage"];
export type AgentFailure = components["schemas"]["AgentFailure"];
export type WakePolicy = components["schemas"]["WakePolicy"];
export type WakeHistory = components["schemas"]["WakeHistoryPage"];
export type InstanceDetail = components["schemas"]["InstanceDetail"];
export type InstanceHistory = components["schemas"]["InstanceHistory"];
export type InstanceLaunch = Omit<components["schemas"]["LaunchAgentInstanceRequest"], "work_mode">;
export type InstancePage = components["schemas"]["InstancePage"];

export interface AgentRunEvent {
  run_id: string;
  sequence: number;
  event: string;
  data: Record<string, unknown>;
  created_at: string;
}

export interface PageResponse<T> {
  items: T[];
  next_sequence?: number;
}

export type ConversationDetail = components["schemas"]["ConversationDetail"];
export type RunAccepted = components["schemas"]["RunAccepted"];

function identifier(value: string): string {
  return encodeURIComponent(value);
}

function apiErrorMessage(detail: unknown, status: number): string {
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail)) {
    const messages = detail.flatMap((item) => {
      if (!item || typeof item !== "object") return [];
      const issue = item as { loc?: unknown; msg?: unknown };
      if (typeof issue.msg !== "string") return [];
      const location = Array.isArray(issue.loc)
        ? issue.loc.filter((part): part is string | number => typeof part === "string" || typeof part === "number").join(".")
        : "";
      return [location ? `${location}: ${issue.msg}` : issue.msg];
    });
    if (messages.length) return messages.join("; ");
  }
  return `Service request failed (${status})`;
}

async function serviceRequest(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(`/api/services${path}`, {
    ...init,
    headers,
    cache: "no-store",
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({})) as { detail?: unknown };
    throw new ServiceApiError(apiErrorMessage(body.detail, response.status), response.status);
  }
  return response;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await serviceRequest(path, init);
  return response.json() as Promise<T>;
}

function parseServerSentEvents(payload: string): AgentRunEvent[] {
  const events: AgentRunEvent[] = [];
  for (const block of payload.split(/\r?\n\r?\n/)) {
    const data = block
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");
    if (!data) continue;
    events.push(JSON.parse(data) as AgentRunEvent);
  }
  return events;
}

export const agentsApi = {
  monitoringInstances: (query = "") => request<InstanceMonitoringPage>(`/v1/agent-instance-monitoring${query ? `?${query}` : ""}`),
  monitoringInstance: (id: string) => request<InstanceMonitoringDetail>(`/v1/agent-instance-monitoring/${identifier(id)}`),
  monitoringHistory: (id: string, offset = 0) => request<InstanceMonitoringHistory>(`/v1/agent-instance-monitoring/${identifier(id)}/history?limit=25&offset=${offset}`),
  launchRequirements: (id: string, releaseId?: string) => request<components["schemas"]["AgentLaunchRequirements"]>(`/v1/agent-definitions/${identifier(id)}/launch-requirements${releaseId ? `?release_id=${identifier(releaseId)}` : ""}`),
  listTraces: (query = "") => request<components["schemas"]["AgentTracePage"]>(`/v1/agent-traces${query ? `?${query}` : ""}`),
  traceRelations: (id: string, offset = 0) => request<components["schemas"]["AgentTraceRelations"]>(`/v1/agent-traces/${identifier(id)}/relations?limit=25&offset=${offset}`),
  executionTasks: (id: string, offset = 0) => request<components["schemas"]["TaskPage"]>(`/v1/agent-instances/${identifier(id)}/execution/tasks?limit=50&offset=${offset}`),
  controlExecution: (id: string, action: "pause" | "resume" | "retry") => request<components["schemas"]["TaskPage"]>(`/v1/agent-instances/${identifier(id)}/execution/${action}`, { method: "POST" }),
  setWakePolicy: (id: string, policy: WakePolicy) => request<AgentInstance>(`/v1/agent-instances/${identifier(id)}/wake-policy`, { method: "PUT", body: JSON.stringify(policy) }),
  wakeInstance: (id: string, key: string) => request<AgentInstance>(`/v1/agent-instances/${identifier(id)}/wake`, { method: "POST", headers: { "Idempotency-Key": key } }),
  wakeHistory: (id: string, offset = 0) => request<WakeHistory>(`/v1/agent-instances/${identifier(id)}/wakes?limit=25&offset=${offset}`),
  listInstances: (query = "") => request<InstancePage>(`/v1/agent-instances${query ? `?${query}` : ""}`),
  getInstance: (id: string) => request<InstanceDetail>(`/v1/agent-instances/${identifier(id)}`),
  instanceHistory: (id: string, offset = 0) => request<InstanceHistory>(`/v1/agent-instances/${identifier(id)}/history?limit=25&offset=${offset}`),
  launchInstance: (body: InstanceLaunch, key: string) => request<components["schemas"]["InstanceAccepted"]>("/v1/agent-instances", { method: "POST", headers: { "Idempotency-Key": key }, body: JSON.stringify(body) }),
  stopInstance: (id: string) => request<AgentInstance>(`/v1/agent-instances/${identifier(id)}/stop`, { method: "POST" }),
  updateInstance: (id: string, body: { name: string; swarm_name: string | null }) => request<AgentInstance>(`/v1/agent-instances/${identifier(id)}`, { method: "PATCH", body: JSON.stringify(body) }),
  submitInstanceTask: (id: string, message: string, key: string) => request<AgentRun | components["schemas"]["AgentTask"]>(`/v1/agent-instances/${identifier(id)}/tasks`, { method: "POST", headers: { "Idempotency-Key": key }, body: JSON.stringify({ message }) }),
  copyDefinition: (id: string, name: string, specialization: DefinitionUpdate, releaseId?: string) => request<AgentDefinition>(`/v1/agent-definitions/${identifier(id)}/copy`, { method: "POST", body: JSON.stringify({ name, specialization, ...(releaseId ? { release_id: releaseId } : {}) }) }),
  updateDefinitionProfile: (id: string, lifecycle: AgentLifecycle) => request<AgentSummary>(`/v1/agent-definitions/${identifier(id)}/profile`, { method: "PATCH", body: JSON.stringify({ lifecycle }) }),
  listAgents: () => request<PageResponse<AgentSummary>>("/v1/agents"),
  getAgent: (agentId: string) => request<AgentSummary>(`/v1/agents/${identifier(agentId)}`),
  listDefinitions: () => request<PageResponse<AgentSummary>>("/v1/agent-definitions?include_archived=true"),
  definitionOptions: (agentId?: string, releaseId?: string) => request<DefinitionOptions>(agentId ? `/v1/agent-definitions/${identifier(agentId)}/editor-options${releaseId ? `?release_id=${identifier(releaseId)}` : ""}` : "/v1/agent-definitions/editor-options"),
  getDefinition: (agentId: string, releaseId?: string) => request<AgentDefinition>(`/v1/agent-definitions/${identifier(agentId)}${releaseId ? `?release_id=${identifier(releaseId)}` : ""}`),
  saveCustomDefinition: (agentId: string, body: DefinitionUpdate) => request<AgentDefinition>(`/v1/agent-definitions/${identifier(agentId)}`, {
    method: "PUT",
    body: JSON.stringify(body),
  }),
  async downloadCustomDefinition(agentId: string, body: DefinitionUpdate, releaseId?: string): Promise<{ blob: Blob; filename: string }> {
    const response = await serviceRequest(`/v1/agent-definitions/${identifier(agentId)}/download${releaseId ? `?release_id=${identifier(releaseId)}` : ""}`, {
      method: "POST",
      body: JSON.stringify(body),
    });
    const disposition = response.headers.get("Content-Disposition") ?? "";
    const match = disposition.match(/filename="?([^";]+)"?/i);
    const supplied = match?.[1]?.split(/[\\/]/).pop();
    return { blob: await response.blob(), filename: supplied || `${agentId}-agent.yaml` };
  },
  createImport(
    agentRoot: File,
    imageRef: string,
    options: { sourceRepository?: string; sourceRevision?: string } = {},
  ) {
    const body = new FormData();
    body.set("agent_root", agentRoot);
    body.set("image_ref", imageRef);
    if (options.sourceRepository) body.set("source_repository", options.sourceRepository);
    if (options.sourceRevision) body.set("source_revision", options.sourceRevision);
    return request<AgentImport>("/v1/agent-imports", { method: "POST", body });
  },
  getImport: (importId: string) => request<AgentImport>(`/v1/agent-imports/${identifier(importId)}`),
  commitImport: (importId: string) => request<AgentRelease>(`/v1/agent-imports/${identifier(importId)}/commit`, { method: "POST" }),
  listReleases: (agentId: string) => request<PageResponse<AgentRelease>>(`/v1/agents/${identifier(agentId)}/releases`),
  promoteRelease: (agentId: string, releaseId: string, channel: string) => request<AgentSummary>(`/v1/agents/${identifier(agentId)}/releases/${identifier(releaseId)}/promote`, { method: "POST", body: JSON.stringify({ channel }) }),
  listDeployments: (agentId: string) => request<PageResponse<AgentDeployment>>(`/v1/agents/${identifier(agentId)}/deployments`),
  listAllDeployments: (query = "") => request<PageResponse<AgentDeployment>>(`/v1/deployments${query ? `?${query}` : ""}`),
  createDeployment(agentId: string, body: { release_id: string; channel: string; ttl_seconds?: number | null; project_id: string; collections: string[]; datasets?: string[] }) {
    return request<AgentDeployment>(`/v1/agents/${identifier(agentId)}/deployments`, { method: "POST", body: JSON.stringify(body) });
  },
  getDeployment: (deploymentId: string) => request<AgentDeployment>(`/v1/deployments/${identifier(deploymentId)}`),
  stopDeployment: (deploymentId: string) => request<AgentDeployment>(`/v1/deployments/${identifier(deploymentId)}/stop`, { method: "POST" }),
  retryDeployment: (deploymentId: string) => request<AgentDeployment>(`/v1/deployments/${identifier(deploymentId)}/retry`, { method: "POST" }),
  deploymentLogs: (deploymentId: string, afterSequence = 0) => request<PageResponse<AgentDeploymentLog>>(`/v1/deployments/${identifier(deploymentId)}/logs?after_sequence=${afterSequence}`),
  listConversations: (projectId?: string) => request<PageResponse<AgentConversation>>(`/v1/conversations${projectId ? `?project_id=${identifier(projectId)}` : ""}`),
  getConversation: (conversationId: string) => request<ConversationDetail>(`/v1/conversations/${identifier(conversationId)}`),
  createConversation: (body: { agent_id: string; deployment_id?: string; project_id: string; title?: string }) => request<AgentConversation>("/v1/conversations", { method: "POST", body: JSON.stringify(body) }),
  createRun: (
    conversationId: string,
    message: string,
    idempotencyKey: string,
    references: MessageReference[] = [],
  ) => request<RunAccepted>(`/v1/conversations/${identifier(conversationId)}/turns`, {
    method: "POST",
    headers: { "Idempotency-Key": idempotencyKey },
    body: JSON.stringify({ message, references }),
  }),
  closeConversation: (conversationId: string) => request<AgentConversation>(`/v1/conversations/${identifier(conversationId)}/close`, { method: "POST" }),
  getConversationSession: (conversationId: string) => request<ConversationSession>(`/v1/conversations/${identifier(conversationId)}/session`),
  listRuns: (query = "") => request<PageResponse<AgentRun>>(`/v1/runs${query ? `?${query}` : ""}`),
  getRun: (runId: string) => request<AgentRun>(`/v1/runs/${identifier(runId)}`),
  runActivity: (runId: string) => request<PageResponse<AgentActivity>>(`/v1/runs/${identifier(runId)}/activity`),
  fleetMonitoring: () => request<PageResponse<FleetAgentSummary>>("/v1/agent-monitoring"),
  agentMonitoring: (agentId: string, query = "") => request<AgentMonitoringDetail>(`/v1/agent-monitoring/${identifier(agentId)}${query ? `?${query}` : ""}`),
  async runEvents(runId: string, afterSequence = 0): Promise<AgentRunEvent[]> {
    const response = await serviceRequest(`/v1/runs/${identifier(runId)}/events?after_sequence=${afterSequence}`);
    return parseServerSentEvents(await response.text());
  },
  cancelRun: (runId: string) => request<AgentRun>(`/v1/runs/${identifier(runId)}/cancel`, { method: "POST" }),
};
