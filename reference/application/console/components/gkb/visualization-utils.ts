// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { english, type LocaleFormat } from "@/lib/i18n/messages";
import type { GkbVisualizationArtifact } from "@/lib/types";

export const artifactHref = (artifactId: string) =>
  `/gkb/${encodeURIComponent(artifactId)}`;

export const artifactLabel = (artifact: GkbVisualizationArtifact) =>
  artifact.title || artifact.artifact_id;

export function utcLabel(value: string | null, { t, intlLocale }: LocaleFormat = english) {
  if (!value) return t("Not recorded");
  const parsed = new Date(value);
  return Number.isNaN(parsed.valueOf())
    ? t("Invalid date")
    : new Intl.DateTimeFormat(intlLocale, {
        year: "numeric",
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
        timeZone: "UTC",
        timeZoneName: "short",
      }).format(parsed);
}

export function stableHash(value: string) {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}
