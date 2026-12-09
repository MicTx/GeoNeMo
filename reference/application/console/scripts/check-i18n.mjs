// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Check catalog entries and the copy that TSX can identify as display text.
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import ts from "typescript";

const root = new URL("../", import.meta.url);
const read = (name) => readFileSync(new URL(name, root), "utf8");
const parse = (name) => ts.createSourceFile(name, read(name), ts.ScriptTarget.Latest, true);
const errors = [];
const entries = new Map();
const slots = (s) => [...new Set([...s.matchAll(/\{([A-Za-z][A-Za-z0-9_]*)\}/g)].map((m) => m[1]))].sort().join(",");
const fail = (sf, node, detail) => errors.push(sf.fileName + ":" + (sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1) + ": " + detail);

for (const name of readdirSync(new URL("lib/i18n/catalogs/", root)).sort()) {
  if (!name.endsWith(".ts")) continue;
  const sf = parse("lib/i18n/catalogs/" + name);
  const declaration = sf.statements[0]?.declarationList?.declarations[0];
  const table = declaration?.initializer?.expression;
  if (!table || !ts.isObjectLiteralExpression(table)) {
    errors.push(sf.fileName + ": expected an exported const message table");
    continue;
  }
  for (const entry of table.properties) {
    if (!ts.isPropertyAssignment(entry) || !ts.isStringLiteral(entry.name) || !ts.isArrayLiteralExpression(entry.initializer)) {
      fail(sf, entry, "expected an English string key and a one-element translation tuple");
      continue;
    }
    const key = entry.name.text;
    if (entries.has(key)) fail(sf, entry, "duplicate catalog key " + JSON.stringify(key));
    entries.set(key, slots(key));
    const translations = entry.initializer.elements;
    if (!key.trim() || translations.length !== 1 || !translations.every((item) => ts.isStringLiteral(item) && item.text.trim())) {
      fail(sf, entry, "the Simplified Chinese translation is required");
      continue;
    }
    if (/[\u3040-\u30ff]/u.test(key + translations[0].text)) fail(sf, entry, "Japanese copy is outside the console locale set");
    for (const version of translations) {
      if (slots(version.text) !== slots(key)) fail(sf, version, "interpolation slots differ from " + JSON.stringify(key));
    }
  }
}

const neutral = new Set([
  "GeoNeMo", "GKB", "MCP", "HTTP MCP", "HTTP", "HTTPS", "CPU", "GPU", "GiB", "MiB", "CPU / RAM",
  "ID", "H3", "UTC", "OTLP:", "SSE", "JSON", "JSONL", "STAC", "COG", "Markdown", "GeoJSON", "OpenAPI",
  "Phoenix", "NVIDIA", "NaN", "EPSG:4326", "EPSG:3857", "© OpenStreetMap contributors", "· Clay",
  "data/images", "https://provider.example/v1", "metadata.sensor", "coast-review", "image/jpeg", "gkb_…",
]);
const copyAttributes = new Set([
  "aria-label", "aria-description", "alt", "title", "label", "placeholder", "description",
  "eyebrow", "empty", "hint", "caption", "message", "loadingLabel",
]);
function displayLiteral(sf, node, value) {
  const clean = value.trim().replace(/\s+/g, " ");
  if (/[A-Za-z]{2}/.test(clean) && !neutral.has(clean)) fail(sf, node, "use a catalog message for " + JSON.stringify(clean));
}

function visitDisplay(sf, expression) {
  if (ts.isStringLiteralLike(expression)) displayLiteral(sf, expression, expression.text);
  else if (ts.isParenthesizedExpression(expression)) visitDisplay(sf, expression.expression);
  else if (ts.isConditionalExpression(expression)) {
    visitDisplay(sf, expression.whenTrue);
    visitDisplay(sf, expression.whenFalse);
  } else if (ts.isBinaryExpression(expression) && [ts.SyntaxKind.AmpersandAmpersandToken, ts.SyntaxKind.QuestionQuestionToken, ts.SyntaxKind.BarBarToken].includes(expression.operatorToken.kind)) {
    if (expression.operatorToken.kind !== ts.SyntaxKind.AmpersandAmpersandToken) visitDisplay(sf, expression.left);
    visitDisplay(sf, expression.right);
  }
}

function auditSource(name) {
  const sf = parse(name);
  const hasMessageImport = sf.statements.some((statement) => ts.isImportDeclaration(statement) &&
    statement.moduleSpecifier.text === "@/lib/i18n/messages" &&
    statement.importClause?.namedBindings?.elements?.some((binding) => binding.name.text === "message"));
  function visit(node) {
    if (ts.isJsxText(node)) displayLiteral(sf, node, node.getFullText(sf));
    if (ts.isJsxAttribute(node) && copyAttributes.has(node.name.getText(sf)) && node.initializer) {
      if (ts.isStringLiteral(node.initializer)) displayLiteral(sf, node.initializer, node.initializer.text);
      else if (ts.isJsxExpression(node.initializer) && node.initializer.expression) visitDisplay(sf, node.initializer.expression);
    }
    if (ts.isJsxExpression(node) && node.expression && !ts.isJsxAttribute(node.parent)) visitDisplay(sf, node.expression);
    if (ts.isCallExpression(node) && ts.isIdentifier(node.expression) && (node.expression.text === "t" || hasMessageImport && node.expression.text === "message") && node.arguments[0] && ts.isStringLiteralLike(node.arguments[0])) {
      const key = node.arguments[0].text;
      const expected = entries.get(key);
      if (expected == null) fail(sf, node, "unknown catalog key " + JSON.stringify(key));
      const values = node.arguments[1];
      if (expected != null && (!values || ts.isObjectLiteralExpression(values))) {
        const actual = values?.properties.map((entry) => entry.name?.getText(sf)).sort().join(",") ?? "";
        if (expected !== actual) fail(sf, node, "incorrect interpolation arguments for " + JSON.stringify(key));
      }
    }
    ts.forEachChild(node, visit);
  }
  visit(sf);
}

function files(dir) {
  return readdirSync(new URL(dir + "/", root), { withFileTypes: true }).flatMap((entry) => {
    const name = join(dir, entry.name);
    return entry.isDirectory() ? files(name) : [name];
  });
}
for (const name of ["app", "components", "plugins", "lib"].flatMap(files).sort()) {
  if (/\.tsx?$/.test(name) && !/\.test\.|\/fixtures\/|\/generated\/|\/catalogs\//.test(name)) auditSource(name);
}
if (errors.length) {
  console.error(errors.join("\n"));
  process.exitCode = 1;
} else {
  console.log("Console localization: " + entries.size + " messages checked in English and Simplified Chinese.");
}
