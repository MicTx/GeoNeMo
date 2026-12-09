// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { Button } from "@/components/ui/button";

export default function PageError({ reset }: { reset: () => void }) {
  const { t } = useLocale();
  return (
    <section role="alert" className="space-y-4 p-6">
      <h1 className="font-semibold">{t("This page could not be displayed.")}</h1>
      <Button type="button" onClick={reset}>{t("Try again")}</Button>
    </section>
  );
}
