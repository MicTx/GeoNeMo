// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, test } from "@playwright/test";

test.beforeEach(async ({ context }) => {
  await context.addCookies([{ name: 'geonemo_session', value: 'offline-fixture', url: process.env.GEONEMO_TEST_CONSOLE_URL ?? 'http://127.0.0.1:3199' }]);
});

test('dashboard and explorer traverse the authenticated proxy without generating work', async ({ page }) => {
  const inference: string[] = [];
  page.on('request', request => { if (request.method() === 'POST' && /\/(jobs|imports|prepared-inputs)$/.test(request.url())) inference.push(request.url()); });
  await page.goto('/embeddings');
  await expect(page.getByRole('heading', { name: 'Embedding datasets', exact: true })).toBeVisible();
  await expect(page.getByRole('link', { name: 'fixture-corpus', exact: true })).toBeVisible();
  await page.screenshot({ path: 'test-results/embedding-dashboard.png', fullPage: true });
  await page.getByLabel('Search datasets', { exact: true }).fill('fixture-corpus');
  await expect(page.getByText('1 matching datasets', { exact: false })).toBeVisible();
  await page.getByRole('row').filter({ hasText: 'fixture-corpus' }).getByRole('link', { name: 'Explore', exact: true }).click();
  await expect(page.getByRole('tab', { name: 'explore', exact: true })).toHaveAttribute('aria-selected', 'true');
  await page.getByLabel('Embedding browser').getByText('imagery / record-1', { exact: true }).click();
  await expect(page.getByLabel('Embedding inspector')).toContainText('imagery / record-1');
  await page.getByRole('button', { name: 'Find similar to this embedding', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Nearest neighbors', exact: true })).toBeVisible();
  await expect(page.getByLabel('Embedding browser')).toContainText('Similarity 0.90000');
  await page.screenshot({ path: 'test-results/embedding-explorer.png', fullPage: true });
  await page.getByRole('button', { name: 'Back to browsing', exact: true }).click();
  await page.getByRole('button', { name: 'New sample', exact: true }).click();
  await expect(page.getByText(/Deterministic ID-window sample/)).toContainText('biased, not representative');
  await page.getByRole('tab', { name: 'overview', exact: true }).focus();
  await page.keyboard.press('ArrowRight');
  await expect(page.getByRole('tab', { name: 'explore', exact: true })).toBeFocused();
  for (const width of [390, 736, 1280]) {
    await page.setViewportSize({ width, height: 1000 });
    await expect(page.getByRole('heading', { name: 'Browse embeddings', exact: true })).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  }
  expect(inference).toEqual([]);
});

test('metadata editing preserves corpus identity and denied routes stay denied', async ({ page }) => {
  const resolved = await page.request.post('/api/services/v1/retrieval/sources/resolve', { data: { authority: 'catalog', collection: 'imagery', source_id: 'record-1' } });
  const { source } = await resolved.json();
  const id = 'benchmark'; // A valid corpus ID must coexist with the existing benchmark route.
  expect((await page.request.post('/api/services/v1/retrieval/corpora', { data: { id, sources: [source] } })).ok()).toBe(true);
  await page.goto(`/embeddings/datasets/${id}?tab=configuration`);
  await page.getByLabel('Display name', { exact: true }).fill('Reviewed embedding dataset');
  await page.getByLabel('Description', { exact: true }).fill('A source-scoped review collection.');
  await page.getByRole('button', { name: 'Save metadata', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Reviewed embedding dataset', exact: true })).toBeVisible();
  await page.reload();
  await expect(page.getByRole('heading', { name: 'Reviewed embedding dataset', exact: true })).toBeVisible();
  expect(new URL(page.url()).pathname).toBe(`/embeddings/datasets/${id}`);
  const summary = await page.request.get(`/api/services/v1/retrieval/corpora/${id}/summary`);
  expect((await summary.json()).id).toBe(id);
  for (const [method, path] of [['POST', 'directory'], ['DELETE', `corpora/${id}/metadata`], ['POST', `corpora/${id}/sample`], ['PUT', `corpora/${id}/summary`]]) {
    expect((await page.request.fetch(`/api/services/v1/retrieval/${path}`, { method })).status()).toBe(404);
  }
});

test('L2A cards resolve shared source imagery and crop distinct real tiles through the authenticated proxy', async ({page}) => {
  await page.setViewportSize({width:1280,height:1200});
  const calls: string[]=[];
  page.on('request',request=>{calls.push(`${request.method()} ${new URL(request.url()).pathname}`);});
  await page.goto('/embeddings/datasets/preview-corpus?tab=explore');
  await expect(page.getByRole('img',{name:'RGB chip preview · 128 × 128 pixels'})).toHaveCount(2);
  const images=page.getByRole('img',{name:'RGB chip preview · 128 × 128 pixels'}).locator('img');
  await expect.poll(()=>images.evaluateAll(images=>images.every(image=>image instanceof HTMLImageElement && image.complete && image.naturalWidth===256))).toBe(true);
  await expect(images.nth(0)).toHaveCSS('left','0px');
  expect(await images.nth(1).evaluate(image=>parseFloat(getComputedStyle(image).left))).toBeLessThan(0);
  expect(calls.filter(call=>call.endsWith('/v1/catalog/collections'))).toHaveLength(1);
  expect(calls.filter(call=>call.endsWith('/v1/catalog/search-page'))).toHaveLength(1);
  expect(calls.filter(call=>call.endsWith('/inspect'))).toHaveLength(1);
  expect(calls.some(call=>/\/jobs$|\/search$|\/imports$|\/prepared-inputs$/.test(call))).toBe(false);
  await page.screenshot({path:'test-results/embedding-source-previews.png',fullPage:true});
  await page.getByRole('button',{name:'List view'}).click();
  await expect(page.getByRole('img',{name:'RGB chip preview · 128 × 128 pixels'})).toHaveCount(2);
  await page.getByLabel('Embedding browser').getByText('S2A_EMBEDDING_PREVIEW.SAFE',{exact:true}).first().click();
  await expect(page.getByLabel('Embedding inspector')).toContainText('S2A_EMBEDDING_PREVIEW.SAFE');
});

test('source preview access failures preserve usable embedding browsing and inspection',async({page})=>{
  await page.goto('/embeddings/datasets/preview-denied-corpus?tab=explore');
  await expect(page.getByText('Preview access denied.')).toHaveCount(2);
  await page.getByLabel('Embedding browser').getByText('S2A_EMBEDDING_PREVIEW.SAFE',{exact:true}).first().click();
  await expect(page.getByLabel('Embedding inspector')).toContainText('S2A_EMBEDDING_PREVIEW.SAFE');
  await expect(page.getByRole('button',{name:'Find similar to this embedding'})).toBeEnabled();
});
