// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import Link from "next/link";
import { ChevronDown, LogOut, UserCircle } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

type Account =
  | { status: "loading" | "anonymous" | "unavailable" }
  | { status: "authenticated"; name: string };

export function useAccount(pathname: string) {
  const [account, setAccount] = useState<Account>({ status: "loading" });
  const [attempt, setAttempt] = useState(0);
  const retry = useCallback(() => setAttempt((value) => value + 1), []);

  useEffect(() => {
    if (pathname === "/login") {
      window.dispatchEvent(new CustomEvent("geonemo-account", {detail: "anonymous"}));
      setAccount({ status: "anonymous" });
      return;
    }
    const controller = new AbortController();
    setAccount({ status: "loading" });
    async function load() {
      try {
        const response = await fetch("/api/services/v1/auth/me", {
          cache: "no-store", credentials: "same-origin",
          signal: AbortSignal.any([controller.signal, AbortSignal.timeout(5000)]),
        });
        if (controller.signal.aborted) return;
        if (response.status === 401) {
          window.dispatchEvent(new CustomEvent("geonemo-account", {detail: "anonymous"}));
          setAccount({ status: "anonymous" });
          return;
        }
        if (!response.ok) throw new Error("Account unavailable");
        const user = await response.json();
        if (typeof user.name !== "string" || !user.name.trim()) {
          throw new Error("Account unavailable");
        }
        if (!controller.signal.aborted) {
          window.dispatchEvent(new CustomEvent("geonemo-account", {detail: `${user.id ?? user.name}:${user.cache_scope ?? ""}:${JSON.stringify(user.scopes ?? [])}`}));
          setAccount({ status: "authenticated", name: user.name });
        }
      } catch {
        if (!controller.signal.aborted) {
          window.dispatchEvent(new CustomEvent("geonemo-account", {detail: "unavailable"}));
          setAccount({ status: "unavailable" });
        }
      }
    }
    void load();
    return () => controller.abort();
  }, [pathname, attempt]);

  useEffect(() => {
    window.addEventListener("focus", retry);
    return () => window.removeEventListener("focus", retry);
  }, [retry]);

  return { account, retry };
}

export function AccountMenu({ account, onRetry, above = false, compact = false, connections = true }: {
  account: Account;
  onRetry: () => void;
  above?: boolean;
  compact?: boolean;
  /** Whether the deployment provides private inference connections. */
  connections?: boolean;
}) {
  const { t } = useLocale();
  const details = useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    function closeOutside(event: PointerEvent) {
      if (event.target instanceof Node && !details.current?.contains(event.target)) {
        if (details.current) details.current.open = false;
      }
    }
    function closeOnEscape(event: KeyboardEvent) {
      if (event.key === "Escape" && details.current?.open) {
        details.current.open = false;
        details.current.querySelector("summary")?.focus();
      }
    }
    document.addEventListener("pointerdown", closeOutside);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOutside);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, []);

  if (account.status === "loading") {
    return <span className="text-xs text-muted-foreground" role="status">{t("Checking account…")}</span>;
  }
  if (account.status === "anonymous") {
    return <Link href="/login" className="text-sm text-primary underline">{t("Sign in")}</Link>;
  }
  const name = account.status === "authenticated" ? account.name : t("Account unavailable");
  const close = () => { if (details.current) details.current.open = false; };
  return (
    <details ref={details} className="relative min-w-0">
      <summary
        aria-label={account.status === "authenticated" ? t("Account: {p1}", { p1: name }) : name}
        title={name}
        className="flex cursor-pointer list-none items-center gap-2 rounded-md border border-border px-2 py-2 text-sm hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <UserCircle className="h-5 w-5 shrink-0 text-primary" aria-hidden="true" />
        <span className={cn("min-w-0 flex-1 truncate", compact && "hidden sm:block sm:max-w-32")}>{name}</span>
        <ChevronDown className="h-3 w-3 shrink-0" aria-hidden="true" />
      </summary>
      <div className={cn(
        "absolute z-50 rounded-md border border-border bg-card p-3 shadow-xl",
        above ? "bottom-full left-0 mb-2 w-full" : "right-0 top-full mt-2 w-64",
      )}>
        {account.status === "authenticated"
          ? <div className="mb-3 border-b border-border pb-3"><p className="text-xs text-muted-foreground">{t("Signed in as")}</p><p className="break-words text-sm font-medium">{name}</p></div>
          : <div className="mb-3"><p className="text-sm">{t("Could not load your account.")}</p><Button type="button" variant="outline" size="sm" className="mt-2" onClick={onRetry}>{t("Retry")}</Button></div>}
        {connections && <Link href="/settings/connections" onClick={close} className="block rounded px-2 py-2 text-sm hover:bg-accent">{t("My connections")}</Link>}
        <Link href="/settings/access" onClick={close} className="block rounded px-2 py-2 text-sm hover:bg-accent">{t("External access")}</Link>
        <form method="post" action="/api/services/v1/auth/logout" className="mt-2 border-t border-border pt-2">
          <Button type="submit" variant="ghost" className="w-full justify-start"><LogOut className="h-4 w-4" aria-hidden="true" />{t("Log out")}</Button>
        </form>
      </div>
    </details>
  );
}
