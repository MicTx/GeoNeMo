// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import type { Connection } from "@/lib/inference-api";
import type { EmbeddingProfile, EmbeddingSelection } from "@/lib/embedding-api";
import { Select } from "@/components/ui/select";

export function EmbeddingSelector({ profiles, connections, value, onChange, disabled = false, allowDefault = true }: {
  profiles: EmbeddingProfile[];
  connections: Connection[];
  value: EmbeddingSelection | null;
  onChange: (value: EmbeddingSelection | null) => void;
  disabled?: boolean;
  allowDefault?: boolean;
}) {
  const profile = profiles.find((item) => item.id === value?.profile_id);
  const eligible = connections.filter((item) => !item.disabled && !item.requires_reconnection);
  return <div className="grid gap-3 sm:grid-cols-2">
    <label className="space-y-1 text-sm">Embedding model<Select aria-label="Embedding model" value={value?.profile_id ?? ""} disabled={disabled} onChange={(event) => onChange(event.target.value ? { profile_id: event.target.value, connection_id: null } : null)}>
      <option value="">{allowDefault ? "Use my default" : "Choose a model…"}</option>
      {profiles.map((item) => <option key={item.id} value={item.id}>{item.name} · {item.dimension} dimensions</option>)}
    </Select></label>
    {!!value && (profile?.requires_connection !== false || !!value.connection_id) && <label className="space-y-1 text-sm">My embedding connection<Select aria-label="My embedding connection" value={value.connection_id ?? ""} disabled={disabled} onChange={(event) => onChange({ ...value, connection_id: event.target.value || null })}>
      <option value="">Choose my connection…</option>{eligible.map((item) => <option key={item.id} value={item.id}>{item.name}{item.gateway_name ? ` · ${item.gateway_name}` : ""}</option>)}
    </Select></label>}
    {profile?.requires_connection === false && !value?.connection_id && <p className="text-sm sm:col-span-2">Hosted by this service. No personal API key is required.</p>}
    {profile?.available === false && <p role="status" className="text-sm sm:col-span-2">{profile.unavailable_reason ?? "This model is unavailable."}</p>}
  </div>;
}
