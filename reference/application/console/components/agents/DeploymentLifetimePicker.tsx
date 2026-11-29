// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useId } from "react";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";

export function DeploymentLifetimePicker({ hours, unlimited, onHoursChange, onUnlimitedChange }: {
  hours: string;
  unlimited: boolean;
  onHoursChange: (hours: string) => void;
  onUnlimitedChange: (unlimited: boolean) => void;
}) {
  const id = useId();
  return <div className="space-y-2">
    <label htmlFor={id} className="block text-sm">Lifetime</label>
    <Select id={id} aria-label="Deployment lifetime" value={unlimited ? "unlimited" : "fixed"} onChange={(event) => onUnlimitedChange(event.target.value === "unlimited")} aria-describedby={`${id}-help`}>
      <option value="fixed">Fixed duration</option>
      <option value="unlimited">Unlimited</option>
    </Select>
    {!unlimited && <label className="block space-y-1 text-xs">Duration (hours)<Input aria-label="Deployment lifetime in hours" type="number" min="1" max="24" value={hours} onChange={(event) => onHoursChange(event.target.value)} required /></label>}
    <p id={`${id}-help`} className="text-xs text-muted-foreground">{unlimited ? "No expiration. Runs until you stop it." : "Automatically stops after 1–24 hours."}</p>
  </div>;
}
