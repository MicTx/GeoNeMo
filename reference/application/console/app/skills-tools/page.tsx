// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useCallback, useEffect, useState } from "react";
import { BookOpen, CheckCircle2, FileCode2, Loader2, RefreshCw, Wrench } from "lucide-react";
import { PageShell } from "@/components/PageShell";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { api } from "@/lib/api";
import type { McpCatalog, McpToolAnnotations } from "@/lib/types";

function Schema({ label, value }: { label: string; value?: Record<string, unknown> | null }) {
  if (!value) return null;
  return (
    <details className="rounded-md border border-border bg-muted/30">
      <summary className="cursor-pointer px-3 py-2 text-xs font-medium">{label}</summary>
      <pre className="max-h-80 overflow-auto border-t border-border p-3 text-[11px] leading-relaxed">
        {JSON.stringify(value, null, 2)}
      </pre>
    </details>
  );
}

function annotationLabels(annotations?: McpToolAnnotations | null) {
  if (!annotations) return [];
  const labels: string[] = [];
  if (annotations.readOnlyHint) labels.push("read only");
  if (annotations.idempotentHint) labels.push("idempotent");
  if (annotations.destructiveHint) labels.push("destructive");
  if (annotations.openWorldHint) labels.push("open world");
  return labels;
}

function CountCard({ label, value, icon: Icon }: { label: string; value: number; icon: typeof BookOpen }) {
  return (
    <Card>
      <CardContent className="flex items-center gap-3 pt-4">
        <Icon className="h-5 w-5 text-primary" aria-hidden="true" />
        <div><p className="text-2xl font-semibold">{value}</p><p className="text-xs text-muted-foreground">{label}</p></div>
      </CardContent>
    </Card>
  );
}

export default function SkillsToolsPage() {
  const [catalog, setCatalog] = useState<McpCatalog | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      setCatalog(await api<McpCatalog>("/v1/console/mcp/catalog"));
      setError(null);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "MCP catalog is unavailable");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);

  return (
    <PageShell
      eyebrow="MCP inventory"
      title="Skills & Tools"
      description="Live capabilities registered by the deployed MCP server. This view follows the catalog automatically as skills and tools are published."
      actions={<Button variant="outline" size="sm" onClick={() => void refresh()} disabled={loading}>{loading ? <Loader2 className="mr-2 h-4 w-4 animate-spin" /> : <RefreshCw className="mr-2 h-4 w-4" />}Refresh</Button>}
    >
      {error && <div role="alert" className="mb-4 rounded-md border border-destructive/50 bg-destructive/10 p-3 text-sm text-destructive">{error}</div>}
      {!catalog && loading && <div className="flex items-center gap-2 text-sm text-muted-foreground"><Loader2 className="h-4 w-4 animate-spin" />Loading live MCP inventory…</div>}
      {catalog && (
        <div className="space-y-6">
          <div className="grid gap-3 sm:grid-cols-3">
            <CountCard label="Skill resources" value={catalog.resources.length} icon={BookOpen} />
            <CountCard label="Tools" value={catalog.tools.length} icon={Wrench} />
            <CountCard label="Resource templates" value={catalog.resource_templates.length} icon={FileCode2} />
          </div>

          <Card>
            <CardContent className="flex flex-wrap items-center gap-3 pt-4 text-sm">
              <Badge className="border-green-500/40 text-green-600 dark:text-green-400"><CheckCircle2 className="mr-1 h-3 w-3" />{catalog.status}</Badge>
              <span className="text-muted-foreground">Catalog digest</span>
              <code className="min-w-0 break-all text-xs">{catalog.catalog.digest}</code>
            </CardContent>
          </Card>

          <section aria-labelledby="skills-heading">
            <h2 id="skills-heading" className="mb-3 text-base font-semibold">Skill resources</h2>
            <div className="grid gap-3 lg:grid-cols-2">
              {catalog.resources.map((resource) => (
                <Card key={resource.uri}>
                  <CardHeader><CardTitle>{resource.title || resource.name}</CardTitle></CardHeader>
                  <CardContent className="space-y-2">
                    {resource.description && <p className="text-sm text-muted-foreground">{resource.description}</p>}
                    <code className="block break-all rounded bg-muted px-2 py-1 text-xs">{resource.uri}</code>
                    {resource.mimeType && <Badge>{resource.mimeType}</Badge>}
                  </CardContent>
                </Card>
              ))}
              {!catalog.resources.length && <p className="text-sm text-muted-foreground">No skill resources are registered.</p>}
            </div>
          </section>

          <section aria-labelledby="tools-heading">
            <h2 id="tools-heading" className="mb-3 text-base font-semibold">Tools</h2>
            <div className="grid gap-3">
              {catalog.tools.map((tool) => (
                <Card key={tool.name}>
                  <CardHeader>
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <CardTitle>{tool.title || tool.name}</CardTitle>
                      <div className="flex flex-wrap gap-1">{annotationLabels(tool.annotations).map((label) => <Badge key={label}>{label}</Badge>)}</div>
                    </div>
                  </CardHeader>
                  <CardContent className="space-y-3">
                    <code className="text-xs text-primary">{tool.name}</code>
                    {tool.description && <p className="text-sm text-muted-foreground">{tool.description}</p>}
                    <div className="grid gap-2 lg:grid-cols-2"><Schema label="Input schema" value={tool.inputSchema} /><Schema label="Output schema" value={tool.outputSchema} /></div>
                  </CardContent>
                </Card>
              ))}
              {!catalog.tools.length && <p className="text-sm text-muted-foreground">No tools are registered.</p>}
            </div>
          </section>

          <section aria-labelledby="templates-heading">
            <h2 id="templates-heading" className="mb-3 text-base font-semibold">Resource templates</h2>
            <div className="grid gap-3">
              {catalog.resource_templates.map((template) => (
                <Card key={template.uriTemplate}>
                  <CardHeader><CardTitle>{template.title || template.name}</CardTitle></CardHeader>
                  <CardContent className="space-y-2">
                    {template.description && <p className="text-sm text-muted-foreground">{template.description}</p>}
                    <code className="block break-all rounded bg-muted px-2 py-1 text-xs">{template.uriTemplate}</code>
                  </CardContent>
                </Card>
              ))}
              {!catalog.resource_templates.length && <p className="text-sm text-muted-foreground">No resource templates are registered.</p>}
            </div>
          </section>
        </div>
      )}
    </PageShell>
  );
}
