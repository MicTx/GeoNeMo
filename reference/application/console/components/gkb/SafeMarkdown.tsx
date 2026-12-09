// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import type { Root } from "mdast";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

interface MutableMarkdownNode {
  type: string;
  value?: string;
  url?: string;
  title?: string;
  children?: MutableMarkdownNode[];
}

function safeHref(
  href: string | undefined,
  availableInternalHrefs: ReadonlySet<string>,
) {
  if (!href) return null;
  if (href.startsWith("gkb://artifact/")) {
    const artifactId = href.slice("gkb://artifact/".length);
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(artifactId)) return null;
    const destination = `/gkb/${encodeURIComponent(artifactId)}`;
    return availableInternalHrefs.has(destination) ? destination : null;
  }
  if (
    /^\/(?!\/)[^\u0000-\u001f\\]*$/.test(href) &&
    !/%5c/i.test(href)
  ) {
    return availableInternalHrefs.has(href) ? href : null;
  }
  try {
    const parsed = new URL(href);
    return (parsed.protocol === "http:" || parsed.protocol === "https:") && parsed.host
      ? href
      : null;
  } catch {
    return null;
  }
}

function referenceLinkPlugin(
  availableInternalHrefs: ReadonlySet<string>,
  internalLinkLabels: ReadonlyMap<string, string>,
) {
  return () => (tree: Root) => {
    const transformChildren = (parent: MutableMarkdownNode) => {
      if (!parent.children) return;
      const transformed: MutableMarkdownNode[] = [];
      for (const child of parent.children) {
        if (
          child.type === "inlineCode" &&
          child.value?.startsWith("gkb://artifact/")
        ) {
          const safe = safeHref(child.value, availableInternalHrefs);
          if (safe) {
            const label = internalLinkLabels.get(safe);
            transformed.push({
              type: "link",
              url: safe,
              title: child.value,
              children: label
                ? [{ type: "inlineCode", value: label }]
                : [child],
            });
            continue;
          }
        }
        if (child.type === "text" && child.value) {
          const matcher =
            /gkb:\/\/artifact\/[A-Za-z0-9][A-Za-z0-9._-]{0,127}(?![A-Za-z0-9._-])/g;
          let offset = 0;
          let linked = false;
          for (const match of child.value.matchAll(matcher)) {
            const value = match[0];
            const index = match.index;
            const safe = safeHref(value, availableInternalHrefs);
            if (!safe) continue;
            if (index > offset) {
              transformed.push({
                type: "text",
                value: child.value.slice(offset, index),
              });
            }
            transformed.push({
              type: "link",
              url: safe,
              title: value,
              children: [
                {
                  type: "text",
                  value: internalLinkLabels.get(safe) ?? value,
                },
              ],
            });
            offset = index + value.length;
            linked = true;
          }
          if (linked) {
            if (offset < child.value.length) {
              transformed.push({
                type: "text",
                value: child.value.slice(offset),
              });
            }
            continue;
          }
        }
        if (
          child.children &&
          child.type !== "link" &&
          child.type !== "linkReference"
        ) {
          transformChildren(child);
        }
        transformed.push(child);
      }
      parent.children = transformed;
    };

    transformChildren(tree as unknown as MutableMarkdownNode);
  };
}

export function SafeMarkdown({
  children,
  availableInternalHrefs = new Set(),
  internalLinkLabels = new Map(),
}: {
  children: string;
  availableInternalHrefs?: ReadonlySet<string>;
  internalLinkLabels?: ReadonlyMap<string, string>;
}) {
  const { t } = useLocale();
  return (
    <div className="prose prose-sm max-w-none dark:prose-invert">
      <ReactMarkdown
        remarkPlugins={[
          remarkGfm,
          referenceLinkPlugin(availableInternalHrefs, internalLinkLabels),
        ]}
        urlTransform={(url) => safeHref(url, availableInternalHrefs) ?? ""}
        components={{
          a: ({ href, title, children: label }) => {
            const safe = safeHref(href, availableInternalHrefs);
            if (!safe) return <span>{label}</span>;
            const external = safe.startsWith("http://") || safe.startsWith("https://");
            return (
              <a
                href={safe}
                title={title}
                target={external ? "_blank" : undefined}
                rel={external ? "noopener noreferrer" : undefined}
              >
                {label}
                {external && (
                  <span className="ml-1 text-[0.7em] font-medium uppercase">
                    {t("External")}
                  </span>
                )}
              </a>
            );
          },
          img: ({ alt }) => <span>{alt ? t("[Image: {p1}]", { p1: alt }) : t("[Image omitted]")}</span>,
        }}
      >
        {children}
      </ReactMarkdown>
    </div>
  );
}
