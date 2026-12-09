// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { catalog } from "./catalog";
import { DEFAULT_LOCALE, FORMAT_LOCALES, type Locale } from "./locale";

export type MessageKey = keyof typeof catalog;
type Primitive = string | number | null | undefined;
export type MessageValues = Readonly<Record<string, Primitive | LocalMessage>>;
export type Translator = (key: MessageKey, values?: MessageValues) => string;

const variants: Readonly<Record<string, readonly [string]>> = catalog;

function translate(locale: Locale, key: MessageKey, values?: MessageValues): string {
  const translations: readonly [string] | undefined = Object.hasOwn(variants, key) ? variants[key] : undefined;
  const template: string = (locale === "zh-CN" ? translations?.[0] : undefined) ?? key;
  return values ? template.replace(/\{([a-zA-Z][a-zA-Z0-9_]*)\}/g, (token, name: string) => {
    if (!Object.hasOwn(values, name)) return token;
    const value = values[name];
    // A slot may carry another message, so nested copy follows the locale too.
    return typeof value === "object" && value !== null ? translate(locale, value.key, value.values) : String(value ?? "");
  }) : template;
}

export interface LocalMessage {
  key: MessageKey;
  values?: MessageValues;
}

/** Carry the message, not its translation, through asynchronous state. */
export function message(key: MessageKey, values?: MessageValues): LocalMessage {
  return { key, values };
}

export class LocalError extends Error {
  constructor(readonly copy: LocalMessage) {
    super(english.t(copy.key, copy.values));
  }
}

/** Backend detail and unexpected diagnostics remain in their original language. */
export function issue(value: unknown): LocalMessage | string {
  if (value instanceof LocalError) return value.copy;
  return value instanceof Error ? value.message : String(value);
}

export function createLocale(locale: Locale) {
  const intlLocale = FORMAT_LOCALES[locale];
  // Format counts explicitly at presentation sites; an interpolated number can also be an ID.
  const t: Translator = (key, values) => translate(locale, key, values);
  function text(value: string | LocalMessage): string;
  function text(value: string | LocalMessage | null | undefined): string | null | undefined;
  function text(value: string | LocalMessage | null | undefined) {
    return value == null || typeof value === "string" ? value : t(value.key, value.values);
  }
  return {
    locale,
    intlLocale,
    t,
    text,
    number: (value: number, options?: Intl.NumberFormatOptions) => new Intl.NumberFormat(intlLocale, options).format(value),
    date: (value: string | number | Date, options?: Intl.DateTimeFormatOptions) => {
      const parsed = value instanceof Date ? value : new Date(value);
      return Number.isNaN(parsed.valueOf()) ? String(value) : parsed.toLocaleString(intlLocale, options);
    },
    list: (items: string[], options?: Intl.ListFormatOptions) => new Intl.ListFormat(intlLocale, options).format(items),
    plural: (value: number, options?: Intl.PluralRulesOptions) => new Intl.PluralRules(intlLocale, options).select(value),
  };
}

export type LocaleFormat = ReturnType<typeof createLocale>;
export const english = createLocale(DEFAULT_LOCALE);
