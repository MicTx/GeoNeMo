// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, mkdir, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { test } from 'node:test';
import { collect } from './collect-attribution.mjs';

const script = new URL('./collect-attribution.mjs', import.meta.url).pathname;
test('copies original bytes and reports missing files and symlinks', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  const put = async (name, content) => {
    const p = path.join(root, name);
    await mkdir(path.dirname(p), { recursive: true });
    await writeFile(p, content);
  };
  await put('package-lock.json', JSON.stringify({ packages: {
    'node_modules/next': { version: '1', integrity: 'sha512-next' },
    'node_modules/@scope/build': { version: '2', dev: true },
    'node_modules/next/node_modules/build': { version: '3' },
  } }));
  await put('node_modules/next/package.json', '{"name":"next","version":"1"}');
  await put('node_modules/next/LICENSE', Buffer.from([0, 1, 255]));
  await put('node_modules/next/dist/compiled/dep/package.json', '{"name":"dep","version":"4"}');
  await put('node_modules/next/dist/compiled/dep/NOTICE.txt', 'notice\n');
  await put('node_modules/next/dist/compiled/missing/package.json', '{}');
  await put('node_modules/next/dist/compiled/missing/ThirdPartyNotices.txt', 'third-party notice');
  await put('node_modules/@scope/build/package.json', '{"name":"@scope/build","version":"2"}');
  await put('node_modules/@scope/build/Licence.md', 'build license');
  await put('node_modules/@scope/build/README.md', 'supplemental text');
  await put('node_modules/next/node_modules/build/package.json', '{"name":"build","version":"3"}');
  await put('node_modules/next/node_modules/build/NOTICE', 'nested notice');
  await put('node_modules/next/test/shadowed_core/node_modules/util/index.js', 'fixture');
  await put('node_modules/next/test/shadowed_core/node_modules/util/LICENSE', 'fixture terms');
  await symlink('/etc/passwd', path.join(root, 'node_modules/next/LICENSE.link'));
  const out = path.join(temp, 'out');
  const { inventory, failed } = await collect(root, out, { strict: true });
  assert.equal(failed, true);
  assert.equal(inventory.packages.length, 3);
  assert.deepEqual(await readFile(path.join(out, 'files/node_modules/next/LICENSE')), Buffer.from([0, 1, 255]));
  const next = inventory.packages.find(p => p.name === 'next');
  assert.equal(inventory.packages.find(p => p.name === '@scope/build').supplemental.length, 1);
  assert.equal(next.lock_integrity, 'sha512-next');
  assert(next.attribution.some(f => f.source.endsWith('/test/shadowed_core/node_modules/util/LICENSE')));
  assert(inventory.packages.some(p => p.path === 'node_modules/next/node_modules/build'));
  assert.equal(next.attribution.find(f => f.source.endsWith('/LICENSE')).sha256,
    createHash('sha256').update(Buffer.from([0, 1, 255])).digest('hex'));
  assert.equal(next.vendored.find(p => p.name === 'dep').attribution.length, 1);
  assert.deepEqual(next.vendored.find(p => p.name === null).problems, ['no adjacent attribution file']);
  assert.equal(await readFile(path.join(out, 'files/node_modules/next/dist/compiled/missing/ThirdPartyNotices.txt'), 'utf8'), 'third-party notice');
  assert(inventory.issues.some(i => i.reason === 'symlink not followed'));
  await assert.rejects(readFile(path.join(out, 'files/node_modules/next/LICENSE.link')));
  assert.equal(spawnSync(process.execPath, [script, root, path.join(temp, 'strict'), '--strict']).status, 1);
  assert.equal(spawnSync(process.execPath, [script, root, path.join(temp, 'normal')]).status, 0);
  assert.deepEqual(await readFile(path.join(out, 'inventory.json')), await readFile(path.join(temp, 'normal/inventory.json')));
});

test('README alone remains unresolved and package metadata symlinks are rejected', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  await mkdir(path.join(root, 'node_modules/pkg'), { recursive: true });
  await writeFile(path.join(root, 'package-lock.json'), '{"packages":{"node_modules/pkg":{"version":"1"}}}');
  await writeFile(path.join(root, 'node_modules/pkg/package.json'), '{"name":"pkg","version":"1"}');
  await writeFile(path.join(root, 'node_modules/pkg/README.md'), 'upstream embedded notice');
  const result = await collect(root, path.join(temp, 'out'), { strict: true });
  assert.equal(result.failed, true);
  assert.equal(result.inventory.packages[0].supplemental.length, 1);
  assert(result.inventory.packages[0].problems.includes('no adjacent attribution file'));
  assert.equal(await readFile(path.join(temp, 'out/files/node_modules/pkg/README.md'), 'utf8'), 'upstream embedded notice');
  await rm(path.join(root, 'node_modules/pkg/package.json'));
  await symlink(path.join(root, 'package-lock.json'), path.join(root, 'node_modules/pkg/package.json'));
  await assert.rejects(collect(root, path.join(temp, 'out2')), /metadata is not a regular file/);
  await symlink(root, path.join(temp, 'alias'));
  await assert.rejects(collect(root, path.join(temp, 'alias/escaped-output')), /outside/);
});

test('retains the V8 notice in the exact locked stackback source', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  const pkg = path.join(root, 'node_modules/stackback');
  await mkdir(pkg, { recursive: true });
  const source = new URL('../third-party/stackback/FORMATSTACK-SOURCE', import.meta.url);
  const content = await readFile(source);
  const lockEntry = {
    version: '0.0.2',
    resolved: 'https://registry.npmjs.org/stackback/-/stackback-0.0.2.tgz',
    integrity: 'sha512-1XMJE5fQo1jGH6Y/7ebnwPOBEkIEnT4QF32d5R1+VXdXveM0IBMJt8zfaxX1P3QhVwrYe+576+jkANtSS2mBbw==',
  };
  const writeLock = async entry => writeFile(path.join(root, 'package-lock.json'),
    JSON.stringify({ packages: { 'node_modules/stackback': entry } }));
  await writeLock(lockEntry);
  await writeFile(path.join(pkg, 'package.json'), JSON.stringify({ name: 'stackback', version: '0.0.2' }));
  await writeFile(path.join(pkg, 'formatstack.js'), content);
  const out = path.join(temp, 'out');
  const { inventory, failed } = await collect(root, out, { strict: true });
  const record = inventory.packages[0];
  assert.equal(failed, true);
  assert(record.problems.includes('embedded third-party notice requires attribution review'));
  assert(record.problems.includes('no adjacent attribution file'));
  const notice = record.supplemental.find(file => file.source.endsWith('/formatstack.js'));
  assert.equal(notice.sha256, '3c1191bd7094a36098418e7d1606e2a49e7ee25b5ddee54b0b2514ea1a43b8a7');
  assert.deepEqual(await readFile(path.join(out, notice.destination)), content);
  await writeFile(path.join(pkg, 'formatstack.js'), Buffer.concat([content, Buffer.from('changed')]));
  await assert.rejects(collect(root, path.join(temp, 'altered')), /embedded notice digest mismatch/);
  await rm(path.join(pkg, 'formatstack.js'));
  await assert.rejects(collect(root, path.join(temp, 'missing')));
  await symlink(source.pathname, path.join(pkg, 'formatstack.js'));
  await assert.rejects(collect(root, path.join(temp, 'symlink')), /embedded notice is not a regular file/);
  await rm(path.join(pkg, 'formatstack.js'));
  await writeFile(path.join(pkg, 'formatstack.js'), content);
  for (const key of ['name', 'version', 'resolved', 'integrity']) {
    await writeLock({ ...lockEntry, [key]: 'changed' });
    await assert.rejects(collect(root, path.join(temp, `identity-${key}`)), /embedded notice package identity mismatch/);
  }
});

test('recognizes the pinned murmurhash-js README and rejects altered evidence', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  const pkg = path.join(root, 'node_modules/murmurhash-js');
  await mkdir(pkg, { recursive: true });
  const source = new URL('../third-party/murmurhash-js/PACKAGE-README', import.meta.url);
  const readme = await readFile(source);
  const lockEntry = {
    version: '1.0.0',
    resolved: 'https://registry.npmjs.org/murmurhash-js/-/murmurhash-js-1.0.0.tgz',
    integrity: 'sha512-TvmkNhkv8yct0SVBSy+o8wYzXjE4Zz3PCesbfs8HiCXXdcTuocApFv11UWlNFWKYsP2okqrhb7JNlSm9InBhIw==',
  };
  const writeLock = async entry => writeFile(path.join(root, 'package-lock.json'),
    JSON.stringify({ packages: { 'node_modules/murmurhash-js': entry } }));
  await writeLock(lockEntry);
  await writeFile(path.join(pkg, 'package.json'), JSON.stringify({ name: 'murmurhash-js', version: '1.0.0' }));
  await writeFile(path.join(pkg, 'README.md'), readme);
  const out = path.join(temp, 'out');
  const { inventory, failed } = await collect(root, out, { strict: true });
  const record = inventory.packages[0];
  assert.equal(failed, true);
  assert(record.problems.includes('embedded upstream license requires attribution review'));
  assert(!record.problems.includes('no adjacent attribution file'));
  assert.equal(record.attribution[0].sha256, 'e137ced8967fc334ec9b5fc5c8500992f9e49d2e9cc0f6e2439e46af2f2481a4');
  assert.deepEqual(await readFile(path.join(out, record.attribution[0].destination)), readme);
  await writeFile(path.join(pkg, 'README.md'), Buffer.concat([readme, Buffer.from('changed')]));
  await assert.rejects(collect(root, path.join(temp, 'altered')), /embedded license digest mismatch/);
  await rm(path.join(pkg, 'README.md'));
  await assert.rejects(collect(root, path.join(temp, 'missing')));
  await symlink(source.pathname, path.join(pkg, 'README.md'));
  await assert.rejects(collect(root, path.join(temp, 'symlink')), /embedded license is not a regular file/);
  await rm(path.join(pkg, 'README.md'));
  await writeFile(path.join(pkg, 'README.md'), readme);
  await writeLock({ ...lockEntry, integrity: 'sha512-changed' });
  await assert.rejects(collect(root, path.join(temp, 'identity')), /embedded license package identity mismatch/);
});

test('preserves notice variants and license sidecars without resolving missing package licenses', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  const pkg = path.join(root, 'node_modules/pkg');
  await mkdir(path.join(pkg, 'lib/transform'), { recursive: true });
  await writeFile(path.join(root, 'package-lock.json'), '{"packages":{"node_modules/pkg":{"version":"1"}}}');
  await writeFile(path.join(pkg, 'package.json'), '{"name":"pkg","version":"1"}');
  const names = ['CopyrightNotice.txt', 'ThirdPartyNotices.txt', 'THIRD-PARTY-LICENSE',
    'ThirdPartyNoticeText.txt', 'lib/transform/babelBundle.js.LICENSE', 'lib/MIT.LICENSE'];
  for (const [i, name] of names.entries()) {
    await writeFile(path.join(pkg, name), Buffer.from([0, i, 255]));
  }
  await writeFile(path.join(pkg, 'ThirdPartyNoticeText.js'), 'not a notice');
  const out = path.join(temp, 'out');
  const { inventory, failed } = await collect(root, out, { strict: true });
  assert.equal(failed, true);
  assert(inventory.packages[0].problems.includes('no adjacent attribution file'));
  for (const [i, name] of names.entries()) {
    assert.deepEqual(await readFile(path.join(out, 'files/node_modules/pkg', name)), Buffer.from([0, i, 255]));
  }
  await assert.rejects(readFile(path.join(out, 'files/node_modules/pkg/ThirdPartyNoticeText.js')));
});

test('preserves standalone copyright files without treating them as package licenses', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  const packages = ['with-license', 'without-license'];
  const lock = { packages: Object.fromEntries(packages.map(name => [`node_modules/${name}`, { version: '1' }])) };
  await mkdir(root);
  await writeFile(path.join(root, 'package-lock.json'), JSON.stringify(lock));
  const names = ['COPYRIGHT', 'COPYRIGHT.txt', 'copyright.md', 'Copyright.rst'];
  for (const name of packages) {
    const pkg = path.join(root, 'node_modules', name);
    await mkdir(pkg, { recursive: true });
    await writeFile(path.join(pkg, 'package.json'), JSON.stringify({ name, version: '1' }));
    for (const [i, file] of names.entries()) {
      await writeFile(path.join(pkg, file), Buffer.from([0, i, 255]));
    }
    await writeFile(path.join(pkg, 'COPYRIGHT.txt.map'), 'not a notice');
    await writeFile(path.join(pkg, 'COPYRIGHT.js'), 'not a notice');
    await writeFile(path.join(pkg, 'COPYRIGHTED.txt'), 'not a notice');
  }
  await writeFile(path.join(root, 'node_modules/with-license/LICENSE'), 'license');
  const out = path.join(temp, 'out');
  const { inventory, failed } = await collect(root, out, { strict: true });
  assert.equal(failed, true);
  assert.deepEqual(inventory.packages.find(p => p.name === 'with-license').problems, []);
  assert(inventory.packages.find(p => p.name === 'without-license').problems.includes('no adjacent attribution file'));
  for (const pkg of packages) {
    for (const [i, file] of names.entries()) {
      const source = `node_modules/${pkg}/${file}`;
      const item = inventory.packages.find(p => p.name === pkg).attribution.find(f => f.source === source);
      assert.equal(item.sha256, createHash('sha256').update(Buffer.from([0, i, 255])).digest('hex'));
      assert.deepEqual(await readFile(path.join(out, item.destination)), Buffer.from([0, i, 255]));
    }
    for (const file of ['COPYRIGHT.txt.map', 'COPYRIGHT.js', 'COPYRIGHTED.txt']) {
      await assert.rejects(readFile(path.join(out, 'files/node_modules', pkg, file)));
    }
  }
});

test('retains attribution-like code and maps without treating them as notices', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  const pkg = path.join(root, 'node_modules/example');
  await mkdir(path.join(pkg, 'src/rules/common/__tests__'), { recursive: true });
  await writeFile(path.join(root, 'package-lock.json'), '{"packages":{"node_modules/example":{"version":"1"}}}');
  await writeFile(path.join(pkg, 'package.json'), '{"name":"example","version":"1"}');
  const candidates = [
    'LICENSE.test.js', 'NOTICE.test.ts', 'COPYING.test.tsx', 'LICENSE.test.mjs',
    'LICENSE.test.cjs', 'LICENSE.test.jsx', 'LICENSE.txt.map',
    'src/rules/common/__tests__/license-url.test.ts',
  ];
  for (const name of candidates) await writeFile(path.join(pkg, name), `source ${name}\n`);
  const out = path.join(temp, 'out');
  const { inventory, failed } = await collect(root, out, { strict: true });
  assert.equal(failed, true);
  const record = inventory.packages[0];
  assert(record.problems.includes('no adjacent attribution file'));
  assert.equal(record.attribution.length, 0);
  for (const name of candidates) {
    const source = `node_modules/example/${name}`;
    const item = record.supplemental.find(file => file.source === source);
    assert(item);
    assert.deepEqual(await readFile(path.join(out, item.destination)), await readFile(path.join(pkg, name)));
    assert(inventory.issues.some(issue => issue.path === source && issue.reason === 'attribution-like source or map; review'));
  }
  await writeFile(path.join(pkg, 'LICENSE-MIT'), 'license terms');
  await writeFile(path.join(pkg, 'LICENSE.TXT'), 'license terms');
  const withNotices = await collect(root, path.join(temp, 'with-notices'), { strict: true });
  assert.equal(withNotices.failed, true);
  assert(!withNotices.inventory.packages[0].problems.includes('no adjacent attribution file'));
  for (const name of ['LICENSE-MIT', 'LICENSE.TXT']) {
    assert(withNotices.inventory.packages[0].attribution.some(file => file.source === `node_modules/example/${name}`));
  }
});

test('recognizes only the exact Next Babel runtime module marker', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const licenseDigest = '117da2af0d4ce0fe1c8e19b5cff9dcd806adf973d328d27b11d4448c4ff24f76';
  const licenseBytes = Buffer.from('fixture Babel license\n');
  const checker = await readFile(script, 'utf8');
  assert(checker.includes(licenseDigest));
  const fixtureScript = path.join(temp, 'collector.mjs');
  await writeFile(fixtureScript, checker.replace(licenseDigest, createHash('sha256').update(licenseBytes).digest('hex')));
  const { collect: collectFixture } = await import(pathToFileURL(fixtureScript).href);
  for (const [i, packagePath] of ['node_modules/next', 'node_modules/next-alias'].entries()) {
    const root = path.join(temp, `app-${i}`);
    const pkg = path.join(root, packagePath);
    const runtime = path.join(pkg, 'dist/compiled/@babel/runtime');
    const marker = path.join(runtime, 'helpers/esm/package.json');
    const markerBytes = Buffer.from('{"type":"module","dependencies":{}}');
    const parentMeta = path.join(runtime, 'package.json');
    const license = path.join(runtime, 'LICENSE');
    const lock = { version: '16.4.6', resolved: 'https://registry.npmjs.org/next/-/next-16.4.6.tgz',
      integrity: 'sha512-QZJiYhaZLJMo2KpkQGQIwvmd79WVsAWeYIU554a8d7zArS3si/IRy3lBNV/rtYhE70oLwdLYhPAXLPx8HwcwtA==' };
    if (i) lock.name = 'next';
    const saveLock = () => writeFile(path.join(root, 'package-lock.json'), JSON.stringify({ packages: { [packagePath]: lock } }));
    const saveParent = () => writeFile(parentMeta, '{"name":"@babel/runtime","version":"7.27.0","license":"MIT"}');
    await mkdir(path.dirname(marker), { recursive: true });
    await mkdir(path.join(pkg, 'dist/compiled/unrelated'), { recursive: true });
    await writeFile(path.join(pkg, 'package.json'), '{"name":"next","version":"16.4.6"}');
    await writeFile(path.join(pkg, 'LICENSE'), 'parent terms');
    await writeFile(path.join(pkg, 'dist/compiled/unrelated/package.json'), '{"type":"module"}');
    await saveParent(); await writeFile(license, licenseBytes); await writeFile(marker, markerBytes); await saveLock();
    const out = path.join(temp, `valid-${i}`);
    const { inventory, failed } = await collectFixture(root, out, { strict: true });
    assert.equal(failed, true);
    const pkgRecord = inventory.packages[0];
    const parent = pkgRecord.vendored.find(v => v.name === '@babel/runtime');
    assert.equal(parent.version, '7.27.0');
    assert(parent.attribution.some(file => file.source.endsWith('/@babel/runtime/LICENSE')));
    assert(!pkgRecord.vendored.some(v => v.path.endsWith('/@babel/runtime/helpers/esm')));
    assert(pkgRecord.vendored.some(v => v.path.endsWith('/unrelated') && v.name === null && v.problems.includes('no adjacent attribution file')));
    const item = pkgRecord.supplemental.find(file => file.source.endsWith('/@babel/runtime/helpers/esm/package.json'));
    assert(item);
    assert.deepEqual(await readFile(path.join(out, item.destination)), markerBytes);
    for (const key of ['version', 'resolved', 'integrity']) {
      const old = lock[key]; lock[key] = 'altered'; await saveLock();
      await assert.rejects(collectFixture(root, path.join(temp, `bad-lock-${i}-${key}`)));
      lock[key] = old;
    }
    if (i) {
      delete lock.name; await saveLock();
      await assert.rejects(collectFixture(root, path.join(temp, `bad-alias-${i}`)));
      lock.name = 'next';
    }
    await saveLock();
    for (const [label, value] of [['name', '{"name":"other","version":"7.27.0","license":"MIT"}'],
      ['version', '{"name":"@babel/runtime","version":"other","license":"MIT"}'],
      ['license', '{"name":"@babel/runtime","version":"7.27.0","license":"other"}'],
      ['missing-license', '{"name":"@babel/runtime","version":"7.27.0"}']]) {
      await writeFile(parentMeta, value);
      await assert.rejects(collectFixture(root, path.join(temp, `bad-parent-${i}-${label}`)));
    }
    await rm(parentMeta);
    await assert.rejects(collectFixture(root, path.join(temp, `missing-parent-${i}`)));
    await saveParent();
    for (const [label, target, original] of [['license', license, licenseBytes], ['marker', marker, markerBytes]]) {
      await writeFile(target, 'altered');
      await assert.rejects(collectFixture(root, path.join(temp, `altered-${label}-${i}`)));
      await rm(target);
      await assert.rejects(collectFixture(root, path.join(temp, `missing-${label}-${i}`)));
      await symlink(path.join(root, 'package-lock.json'), target);
      await assert.rejects(collectFixture(root, path.join(temp, `symlink-${label}-${i}`)));
      await rm(target); await writeFile(target, original);
    }
  }
});

test('preserves bundled JavaScript legal sidecars without clearing vendor warnings', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  const pkg = path.join(root, 'node_modules/next');
  const compiled = path.join(pkg, 'dist/compiled/@edge-runtime/example');
  await mkdir(compiled, { recursive: true });
  await writeFile(path.join(root, 'package-lock.json'),
    '{"packages":{"node_modules/next":{"version":"1"}}}');
  await writeFile(path.join(pkg, 'package.json'), '{"name":"next","version":"1"}');
  await writeFile(path.join(pkg, 'LICENSE'), 'package terms');
  await writeFile(path.join(compiled, 'package.json'), '{"name":"primitives","version":"1"}');
  const content = Buffer.from([0, 10, 255, 32]);
  for (const name of ['fetch.js.LEGAL.txt', 'load.js.LEGAL.txt']) {
    await writeFile(path.join(compiled, name), content);
  }
  await writeFile(path.join(compiled, 'fetch.js.LEGAL.txt.map'), 'not a notice');
  await writeFile(path.join(compiled, 'fetch.js.LEGAL.js'), 'not a notice');
  const out = path.join(temp, 'out');
  const { inventory, failed } = await collect(root, out, { strict: true });
  assert.equal(failed, true);
  const vendor = inventory.packages[0].vendored.find(v => v.name === 'primitives');
  assert(vendor.problems.includes('no adjacent attribution file'));
  for (const name of ['fetch.js.LEGAL.txt', 'load.js.LEGAL.txt']) {
    const source = `node_modules/next/dist/compiled/@edge-runtime/example/${name}`;
    const item = vendor.attribution.find(f => f.source === source);
    assert.equal(item.sha256, createHash('sha256').update(content).digest('hex'));
    assert.deepEqual(await readFile(path.join(out, item.destination)), content);
  }
  await assert.rejects(readFile(path.join(out,
    'files/node_modules/next/dist/compiled/@edge-runtime/example/fetch.js.LEGAL.txt.map')));
  await assert.rejects(readFile(path.join(out,
    'files/node_modules/next/dist/compiled/@edge-runtime/example/fetch.js.LEGAL.js')));
});

test('preserves the candidate license for exact locked Next primitives and aliases', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  for (const [i, packagePath] of ['node_modules/next', 'node_modules/next-alias'].entries()) {
    const root = path.join(temp, `app-${i}`);
    const pkg = path.join(root, packagePath);
    const compiled = path.join(pkg, 'dist/compiled/@edge-runtime/primitives');
    const source = path.join(root, 'third-party/edge-runtime-primitives/LICENSE.md');
    const lock = { version: '16.4.6', resolved: 'https://registry.npmjs.org/next/-/next-16.4.6.tgz',
      integrity: 'sha512-QZJiYhaZLJMo2KpkQGQIwvmd79WVsAWeYIU554a8d7zArS3si/IRy3lBNV/rtYhE70oLwdLYhPAXLPx8HwcwtA==' };
    if (i) lock.name = 'next';
    const saveLock = () => writeFile(path.join(root, 'package-lock.json'), JSON.stringify({ packages: { [packagePath]: lock } }));
    const vendor = { name: '@edge-runtime/primitives', version: '6.0.0' };
    const saveVendor = () => writeFile(path.join(compiled, 'package.json'), JSON.stringify(vendor));
    await mkdir(compiled, { recursive: true });
    await mkdir(path.dirname(source), { recursive: true });
    await writeFile(path.join(pkg, 'package.json'), '{"name":"next","version":"16.4.6"}');
    await writeFile(path.join(pkg, 'LICENSE'), 'parent license');
    await writeFile(path.join(compiled, 'empty.js.LEGAL.txt'), '');
    const original = await readFile(new URL('../third-party/edge-runtime-primitives/LICENSE.md', import.meta.url));
    await writeFile(source, original);
    await saveVendor();
    await saveLock();
    const out = path.join(temp, `valid-${i}`);
    const { inventory, failed } = await collect(root, out, { strict: true });
    assert.equal(failed, true);
    const item = inventory.packages[0].vendored.find(v => v.name === vendor.name);
    assert(item.problems.includes('no adjacent attribution file'));
    assert(item.problems.includes('supplemental upstream license requires attribution review'));
    assert(inventory.issues.some(issue => issue.path.endsWith('empty.js.LEGAL.txt') && issue.reason === 'empty attribution file; review'));
    assert.equal(item.supplemental.length, 1);
    assert.equal(item.supplemental[0].sha256, 'e4f76a7a19ef2989dd79339bd3abf8afcf1d6f065e5a10c76c19415ffd727eb3');
    assert.deepEqual(await readFile(path.join(out, item.supplemental[0].destination)), original);
    for (const key of ['version', 'resolved', 'integrity']) {
      const old = lock[key]; lock[key] = 'altered'; await saveLock();
      await assert.rejects(collect(root, path.join(temp, `bad-lock-${i}-${key}`)), /identity mismatch/);
      lock[key] = old;
    }
    if (i) {
      lock.name = 'other'; await saveLock();
      await assert.rejects(collect(root, path.join(temp, `bad-alias-name-${i}`)), /identity mismatch/);
      delete lock.name; await saveLock();
      await assert.rejects(collect(root, path.join(temp, `missing-alias-name-${i}`)), /identity mismatch/);
      lock.name = 'next';
    }
    await saveLock();
    await writeFile(path.join(pkg, 'package.json'), '{"name":"other","version":"16.4.6"}');
    await assert.rejects(collect(root, path.join(temp, `bad-parent-name-${i}`)), /identity mismatch/);
    await writeFile(path.join(pkg, 'package.json'), '{"name":"next","version":"other"}');
    await assert.rejects(collect(root, path.join(temp, `bad-parent-version-${i}`)), /identity mismatch/);
    await writeFile(path.join(pkg, 'package.json'), '{"name":"next","version":"16.4.6"}');
    for (const key of ['name', 'version']) {
      const old = vendor[key]; vendor[key] = 'altered'; await saveVendor();
      await assert.rejects(collect(root, path.join(temp, `bad-vendor-${i}-${key}`)), /identity mismatch/);
      vendor[key] = old;
    }
    await saveVendor();
    await rm(path.join(compiled, 'package.json'));
    await assert.rejects(collect(root, path.join(temp, `missing-vendor-${i}`)), /missing compiled primitives metadata/);
    await saveVendor();
    await writeFile(source, 'altered');
    await assert.rejects(collect(root, path.join(temp, `tampered-${i}`)), /digest mismatch/);
    await rm(source);
    await assert.rejects(collect(root, path.join(temp, `missing-license-${i}`)), /ENOENT/);
    await symlink(path.join(root, 'package-lock.json'), source);
    await assert.rejects(collect(root, path.join(temp, `symlink-license-${i}`)), /not a regular file/);
  }
});

test('retains candidate Next bundled licenses for exact parent and compiled identities', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  for (const [i, packagePath] of ['node_modules/next', 'node_modules/next-alias'].entries()) {
    const root = path.join(temp, `app-${i}`);
    const pkg = path.join(root, packagePath);
    const sourceDir = path.join(root, 'third-party/next-bundled');
    const lock = { version: '16.4.6', resolved: 'https://registry.npmjs.org/next/-/next-16.4.6.tgz',
      integrity: 'sha512-QZJiYhaZLJMo2KpkQGQIwvmd79WVsAWeYIU554a8d7zArS3si/IRy3lBNV/rtYhE70oLwdLYhPAXLPx8HwcwtA==' };
    if (i) lock.name = 'next';
    const saveLock = () => writeFile(path.join(root, 'package-lock.json'), JSON.stringify({ packages: { [packagePath]: lock } }));
    await mkdir(pkg, { recursive: true });
    await mkdir(sourceDir, { recursive: true });
    await writeFile(path.join(pkg, 'package.json'), '{"name":"next","version":"16.4.6"}');
    await writeFile(path.join(pkg, 'LICENSE'), 'parent terms');
    for (const name of ['setimmediate', 'punycode']) {
      const dir = path.join(pkg, 'dist/compiled', name);
      await mkdir(dir, { recursive: true });
      await writeFile(path.join(dir, 'package.json'), JSON.stringify({ name }));
      await writeFile(path.join(dir, 'entry.js.LEGAL.txt'), '');
      await writeFile(path.join(sourceDir, `${name.toUpperCase()}-LICENSE`),
        await readFile(new URL(`../third-party/next-bundled/${name.toUpperCase()}-LICENSE`, import.meta.url)));
    }
    await saveLock();
    const out = path.join(temp, `valid-${i}`);
    const { inventory, failed } = await collect(root, out, { strict: true });
    assert.equal(failed, true);
    for (const name of ['setimmediate', 'punycode']) {
      const vendor = inventory.packages[0].vendored.find(v => v.name === name);
      assert(vendor.problems.includes('no adjacent attribution file'));
      assert(vendor.problems.includes('supplemental upstream license requires attribution review'));
      assert(inventory.issues.some(issue => issue.path.endsWith(`${name}/entry.js.LEGAL.txt`) && issue.reason === 'empty attribution file; review'));
      assert.equal(vendor.supplemental.length, 1);
      assert.deepEqual(await readFile(path.join(out, vendor.supplemental[0].destination)),
        await readFile(path.join(sourceDir, `${name.toUpperCase()}-LICENSE`)));
    }
    for (const key of ['version', 'resolved', 'integrity']) {
      const old = lock[key]; lock[key] = 'altered'; await saveLock();
      await assert.rejects(collect(root, path.join(temp, `bad-${i}-${key}`)), /identity mismatch/);
      lock[key] = old;
    }
    if (i) {
      lock.name = 'other'; await saveLock();
      await assert.rejects(collect(root, path.join(temp, `bad-alias-${i}`)), /identity mismatch/);
      delete lock.name; await saveLock();
      await assert.rejects(collect(root, path.join(temp, `missing-alias-${i}`)), /identity mismatch/);
      lock.name = 'next';
    }
    await saveLock();
    await writeFile(path.join(pkg, 'package.json'), '{"name":"other","version":"16.4.6"}');
    await assert.rejects(collect(root, path.join(temp, `bad-parent-${i}`)), /identity mismatch/);
    await writeFile(path.join(pkg, 'package.json'), '{"name":"next","version":"16.4.6"}');
    for (const name of ['setimmediate', 'punycode']) {
      const metadata = path.join(pkg, 'dist/compiled', name, 'package.json');
      for (const value of [{ name: 'other' }, { name, version: 'other' }]) {
        await writeFile(metadata, JSON.stringify(value));
        await assert.rejects(collect(root, path.join(temp, `bad-vendor-${i}-${name}-${value.name}-${value.version}`)), /identity mismatch/);
      }
      await rm(metadata);
      await assert.rejects(collect(root, path.join(temp, `missing-vendor-${i}-${name}`)), /missing compiled package metadata/);
      await writeFile(metadata, JSON.stringify({ name }));
      const source = path.join(sourceDir, `${name.toUpperCase()}-LICENSE`);
      const original = await readFile(source);
      await writeFile(source, 'altered');
      await assert.rejects(collect(root, path.join(temp, `tampered-${i}-${name}`)), /digest mismatch/);
      await rm(source);
      await assert.rejects(collect(root, path.join(temp, `missing-license-${i}-${name}`)), /ENOENT/);
      await symlink(path.join(root, 'package-lock.json'), source);
      await assert.rejects(collect(root, path.join(temp, `symlink-license-${i}-${name}`)), /not a regular file/);
      await rm(source);
      await writeFile(source, original);
    }
  }
});

test('retains candidate Next network notices for exact parent and compiled identities', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  for (const [i, packagePath] of ['node_modules/next', 'node_modules/next-alias'].entries()) {
    const root = path.join(temp, `app-${i}`);
    const pkg = path.join(root, packagePath);
    const sourceDir = path.join(root, 'third-party/next-network-notices');
    const lock = { version: '16.4.6', resolved: 'https://registry.npmjs.org/next/-/next-16.4.6.tgz',
      integrity: 'sha512-QZJiYhaZLJMo2KpkQGQIwvmd79WVsAWeYIU554a8d7zArS3si/IRy3lBNV/rtYhE70oLwdLYhPAXLPx8HwcwtA==' };
    if (i) lock.name = 'next';
    const saveLock = () => writeFile(path.join(root, 'package-lock.json'), JSON.stringify({ packages: { [packagePath]: lock } }));
    await mkdir(pkg, { recursive: true });
    await mkdir(sourceDir, { recursive: true });
    await writeFile(path.join(pkg, 'package.json'), '{"name":"next","version":"16.4.6"}');
    await writeFile(path.join(pkg, 'LICENSE'), 'parent terms');
    for (const name of ['data-uri-to-buffer', 'http-proxy-agent', 'https-proxy-agent']) {
      const dir = path.join(pkg, 'dist/compiled', name);
      await mkdir(dir, { recursive: true });
      await writeFile(path.join(dir, 'package.json'), JSON.stringify({ name }));
      await writeFile(path.join(dir, 'entry.js.LEGAL.txt'), '');
      await writeFile(path.join(sourceDir, `${name.toUpperCase()}-README`),
        await readFile(new URL(`../third-party/next-network-notices/${name.toUpperCase()}-README`, import.meta.url)));
    }
    await saveLock();
    const out = path.join(temp, `valid-${i}`);
    const { inventory, failed } = await collect(root, out, { strict: true });
    assert.equal(failed, true);
    for (const name of ['data-uri-to-buffer', 'http-proxy-agent', 'https-proxy-agent']) {
      const vendor = inventory.packages[0].vendored.find(v => v.name === name);
      assert(vendor.problems.includes('no adjacent attribution file'));
      assert(vendor.problems.includes('supplemental upstream license requires attribution review'));
      assert(inventory.issues.some(issue => issue.path.endsWith(`${name}/entry.js.LEGAL.txt`) && issue.reason === 'empty attribution file; review'));
      assert.equal(vendor.supplemental.length, 1);
      assert.deepEqual(await readFile(path.join(out, vendor.supplemental[0].destination)),
        await readFile(path.join(sourceDir, `${name.toUpperCase()}-README`)));
    }
    for (const key of ['version', 'resolved', 'integrity']) {
      const old = lock[key]; lock[key] = 'altered'; await saveLock();
      await assert.rejects(collect(root, path.join(temp, `bad-${i}-${key}`)), /identity mismatch/);
      lock[key] = old;
    }
    if (i) {
      lock.name = 'other'; await saveLock();
      await assert.rejects(collect(root, path.join(temp, `bad-alias-${i}`)), /identity mismatch/);
      delete lock.name; await saveLock();
      await assert.rejects(collect(root, path.join(temp, `missing-alias-${i}`)), /identity mismatch/);
      lock.name = 'next';
    }
    await saveLock();
    await writeFile(path.join(pkg, 'package.json'), '{"name":"other","version":"16.4.6"}');
    await assert.rejects(collect(root, path.join(temp, `bad-parent-${i}`)), /identity mismatch/);
    await writeFile(path.join(pkg, 'package.json'), '{"name":"next","version":"16.4.6"}');
    for (const name of ['data-uri-to-buffer', 'http-proxy-agent', 'https-proxy-agent']) {
      const metadata = path.join(pkg, 'dist/compiled', name, 'package.json');
      for (const value of [{ name: 'other' }, { name, version: 'other' }]) {
        await writeFile(metadata, JSON.stringify(value));
        await assert.rejects(collect(root, path.join(temp, `bad-vendor-${i}-${name}-${value.name}-${value.version}`)), /identity mismatch/);
      }
      await rm(metadata);
      await assert.rejects(collect(root, path.join(temp, `missing-vendor-${i}-${name}`)), /missing compiled package metadata/);
      await writeFile(metadata, JSON.stringify({ name }));
      const source = path.join(sourceDir, `${name.toUpperCase()}-README`);
      const original = await readFile(source);
      await writeFile(source, 'altered');
      await assert.rejects(collect(root, path.join(temp, `tampered-${i}-${name}`)), /digest mismatch/);
      await rm(source);
      await assert.rejects(collect(root, path.join(temp, `missing-license-${i}-${name}`)), /ENOENT/);
      await symlink(path.join(root, 'package-lock.json'), source);
      await assert.rejects(collect(root, path.join(temp, `symlink-license-${i}-${name}`)), /not a regular file/);
      await rm(source);
      await writeFile(source, original);
    }
  }
});

test('retains Edge Runtime candidate for exact locked cookies and ponyfill files', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const cases = [
    { name: '@edge-runtime/cookies', version: '6.0.0', data: Buffer.from('cookie fixture'),
      digest: '078a208032232fcedaa17a3471421688e4be15f5cb71cb1f189d0514b393ed94' },
    { name: '@edge-runtime/ponyfill', version: '4.0.0', data: Buffer.from('ponyfill fixture'),
      digest: '2947a158434e3de30291ea1d0b888fe57d6ef4fc84125096e12fb3a4370d8579' },
  ];
  let checker = await readFile(script, 'utf8');
  for (const item of cases) {
    assert(checker.includes(item.digest));
    checker = checker.replace(item.digest, createHash('sha256').update(item.data).digest('hex'));
  }
  const fixtureScript = path.join(temp, 'collector.mjs');
  await writeFile(fixtureScript, checker);
  const { collect: collectFixture } = await import(pathToFileURL(fixtureScript).href);
  for (const [i, packagePath] of ['node_modules/next', 'node_modules/next-alias'].entries()) {
    const root = path.join(temp, `app-${i}`);
    const pkg = path.join(root, packagePath);
    const source = path.join(root, 'third-party/edge-runtime-primitives/LICENSE.md');
    const lock = { version: '16.4.6', resolved: 'https://registry.npmjs.org/next/-/next-16.4.6.tgz',
      integrity: 'sha512-QZJiYhaZLJMo2KpkQGQIwvmd79WVsAWeYIU554a8d7zArS3si/IRy3lBNV/rtYhE70oLwdLYhPAXLPx8HwcwtA==' };
    if (i) lock.name = 'next';
    const saveLock = () => writeFile(path.join(root, 'package-lock.json'), JSON.stringify({ packages: { [packagePath]: lock } }));
    await mkdir(pkg, { recursive: true });
    await mkdir(path.dirname(source), { recursive: true });
    await writeFile(path.join(pkg, 'package.json'), '{"name":"next","version":"16.4.6"}');
    await writeFile(path.join(pkg, 'LICENSE'), 'parent terms');
    const original = await readFile(new URL('../third-party/edge-runtime-primitives/LICENSE.md', import.meta.url));
    await writeFile(source, original);
    for (const item of cases) {
      const dir = path.join(pkg, 'dist/compiled', item.name);
      await mkdir(dir, { recursive: true });
      await writeFile(path.join(dir, 'package.json'), JSON.stringify({ name: item.name, version: item.version }));
      await writeFile(path.join(dir, 'index.js'), item.data);
      await writeFile(path.join(dir, 'index.js.LEGAL.txt'), '');
    }
    await saveLock();
    const out = path.join(temp, `valid-${i}`);
    const { inventory, failed } = await collectFixture(root, out, { strict: true });
    assert.equal(failed, true);
    for (const item of cases) {
      const vendor = inventory.packages[0].vendored.find(v => v.name === item.name);
      assert(vendor.problems.includes('no adjacent attribution file'));
      assert(vendor.problems.includes('supplemental upstream license requires attribution review'));
      assert(inventory.issues.some(issue => issue.path.endsWith(`${item.name}/index.js.LEGAL.txt`) && issue.reason === 'empty attribution file; review'));
      assert.equal(vendor.supplemental.length, 1);
      assert.deepEqual(await readFile(path.join(out, vendor.supplemental[0].destination)), original);
    }
    for (const key of ['version', 'resolved', 'integrity']) {
      const old = lock[key]; lock[key] = 'altered'; await saveLock();
      await assert.rejects(collectFixture(root, path.join(temp, `bad-lock-${i}-${key}`)), /identity mismatch/);
      lock[key] = old;
    }
    if (i) {
      lock.name = 'other'; await saveLock();
      await assert.rejects(collectFixture(root, path.join(temp, `bad-alias-${i}`)), /identity mismatch/);
      delete lock.name; await saveLock();
      await assert.rejects(collectFixture(root, path.join(temp, `missing-alias-${i}`)), /identity mismatch/);
      lock.name = 'next';
    }
    await saveLock();
    await writeFile(path.join(pkg, 'package.json'), '{"name":"other","version":"16.4.6"}');
    await assert.rejects(collectFixture(root, path.join(temp, `bad-parent-${i}`)), /identity mismatch/);
    await writeFile(path.join(pkg, 'package.json'), '{"name":"next","version":"16.4.6"}');
    for (const item of cases) {
      const dir = path.join(pkg, 'dist/compiled', item.name);
      const metadata = path.join(dir, 'package.json');
      const dataPath = path.join(dir, 'index.js');
      for (const [j, value] of [{ name: 'other', version: item.version }, { name: item.name, version: 'other' }].entries()) {
        await writeFile(metadata, JSON.stringify(value));
        await assert.rejects(collectFixture(root, path.join(temp, `bad-vendor-${i}-${item.version}-${j}`)), /identity mismatch/);
      }
      await rm(metadata);
      await assert.rejects(collectFixture(root, path.join(temp, `missing-vendor-${i}-${item.version}`)), /missing compiled package metadata/);
      await writeFile(metadata, JSON.stringify({ name: item.name, version: item.version }));
      await writeFile(dataPath, 'altered');
      await assert.rejects(collectFixture(root, path.join(temp, `altered-data-${i}-${item.version}`)), /bundled data digest mismatch/);
      await rm(dataPath);
      await assert.rejects(collectFixture(root, path.join(temp, `missing-data-${i}-${item.version}`)), /ENOENT/);
      await symlink(path.join(root, 'package-lock.json'), dataPath);
      await assert.rejects(collectFixture(root, path.join(temp, `symlink-data-${i}-${item.version}`)), /bundled data is not a regular file/);
      await rm(dataPath); await writeFile(dataPath, item.data);
    }
    await writeFile(source, 'altered');
    await assert.rejects(collectFixture(root, path.join(temp, `tampered-license-${i}`)), /digest mismatch/);
    await rm(source);
    await assert.rejects(collectFixture(root, path.join(temp, `missing-license-${i}`)), /ENOENT/);
    await symlink(path.join(root, 'package-lock.json'), source);
    await assert.rejects(collectFixture(root, path.join(temp, `symlink-license-${i}`)), /not a regular file/);
  }
});

test('retains constants-browserify candidate only for matching locked Next data', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const pinned = '92fbd2596dc1cb9ff728c8df2ff2002413f205a7636c50dbbd7a814531304127';
  const data = Buffer.from('{"fixture":1}\n');
  const checker = await readFile(script, 'utf8');
  assert(checker.includes(pinned));
  const fixtureScript = path.join(temp, 'collector.mjs');
  await writeFile(fixtureScript, checker.replace(pinned, createHash('sha256').update(data).digest('hex')));
  const { collect: collectFixture } = await import(pathToFileURL(fixtureScript).href);
  for (const [i, packagePath] of ['node_modules/next', 'node_modules/next-alias'].entries()) {
    const root = path.join(temp, `app-${i}`);
    const pkg = path.join(root, packagePath);
    const compiled = path.join(pkg, 'dist/compiled/constants-browserify');
    const source = path.join(root, 'third-party/next-constants-browserify/PACKAGE-README');
    const lock = { version: '16.4.6', resolved: 'https://registry.npmjs.org/next/-/next-16.4.6.tgz',
      integrity: 'sha512-QZJiYhaZLJMo2KpkQGQIwvmd79WVsAWeYIU554a8d7zArS3si/IRy3lBNV/rtYhE70oLwdLYhPAXLPx8HwcwtA==' };
    if (i) lock.name = 'next';
    const saveLock = () => writeFile(path.join(root, 'package-lock.json'), JSON.stringify({ packages: { [packagePath]: lock } }));
    const metadata = path.join(compiled, 'package.json');
    const dataPath = path.join(compiled, 'constants.json');
    await mkdir(compiled, { recursive: true });
    await mkdir(path.dirname(source), { recursive: true });
    await writeFile(path.join(pkg, 'package.json'), '{"name":"next","version":"16.4.6"}');
    await writeFile(path.join(pkg, 'LICENSE'), 'parent terms');
    await writeFile(metadata, '{"name":"constants-browserify"}');
    await writeFile(dataPath, data);
    const original = await readFile(new URL('../third-party/next-constants-browserify/PACKAGE-README', import.meta.url));
    await writeFile(source, original);
    await saveLock();
    const out = path.join(temp, `valid-${i}`);
    const { inventory, failed } = await collectFixture(root, out, { strict: true });
    assert.equal(failed, true);
    const vendor = inventory.packages[0].vendored.find(v => v.name === 'constants-browserify');
    assert(vendor.problems.includes('no adjacent attribution file'));
    assert(vendor.problems.includes('supplemental upstream license requires attribution review'));
    assert.equal(vendor.supplemental.length, 1);
    assert.deepEqual(await readFile(path.join(out, vendor.supplemental[0].destination)), original);
    for (const key of ['version', 'resolved', 'integrity']) {
      const old = lock[key]; lock[key] = 'altered'; await saveLock();
      await assert.rejects(collectFixture(root, path.join(temp, `bad-lock-${i}-${key}`)), /identity mismatch/);
      lock[key] = old;
    }
    if (i) {
      lock.name = 'other'; await saveLock();
      await assert.rejects(collectFixture(root, path.join(temp, `bad-alias-${i}`)), /identity mismatch/);
      delete lock.name; await saveLock();
      await assert.rejects(collectFixture(root, path.join(temp, `missing-alias-${i}`)), /identity mismatch/);
      lock.name = 'next';
    }
    await saveLock();
    for (const value of [{ name: 'other' }, { name: 'constants-browserify', version: '1' }]) {
      await writeFile(metadata, JSON.stringify(value));
      await assert.rejects(collectFixture(root, path.join(temp, `bad-vendor-${i}-${value.name}-${value.version}`)), /identity mismatch/);
    }
    await rm(metadata);
    await assert.rejects(collectFixture(root, path.join(temp, `missing-vendor-${i}`)), /missing compiled package metadata/);
    await writeFile(metadata, '{"name":"constants-browserify"}');
    await writeFile(dataPath, 'altered');
    await assert.rejects(collectFixture(root, path.join(temp, `altered-data-${i}`)), /bundled data digest mismatch/);
    await rm(dataPath);
    await assert.rejects(collectFixture(root, path.join(temp, `missing-data-${i}`)), /ENOENT/);
    await symlink(path.join(root, 'package-lock.json'), dataPath);
    await assert.rejects(collectFixture(root, path.join(temp, `symlink-data-${i}`)), /bundled data is not a regular file/);
    await rm(dataPath); await writeFile(dataPath, data);
    await writeFile(source, 'altered');
    await assert.rejects(collectFixture(root, path.join(temp, `tampered-license-${i}`)), /digest mismatch/);
    await rm(source);
    await assert.rejects(collectFixture(root, path.join(temp, `missing-license-${i}`)), /ENOENT/);
    await symlink(path.join(root, 'package-lock.json'), source);
    await assert.rejects(collectFixture(root, path.join(temp, `symlink-license-${i}`)), /not a regular file/);
  }
});

test('supplements the exact locked protoc package and fails closed on identity or source changes', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  const packagePath = 'node_modules/@protobuf-ts/protoc';
  const pkg = path.join(root, packagePath);
  const source = path.join(root, 'third-party/protobuf-ts-protoc/LICENSE');
  const resolved = 'https://registry.npmjs.org/@protobuf-ts/protoc/-/protoc-2.11.1.tgz';
  const integrity = 'sha512-mUZJaV0daGO6HUX90o/atzQ6A7bbN2RSuHtdwo8SSF2Qoe3zHwa4IHyCN1evftTeHfLmdz+45qo47sL+5P8nyg==';
  const original = await readFile(new URL('../third-party/protobuf-ts-protoc/LICENSE', import.meta.url));
  const lock = { version: '2.11.1', resolved, integrity };
  const saveLock = async () => writeFile(path.join(root, 'package-lock.json'),
    JSON.stringify({ packages: { [packagePath]: lock } }));
  await mkdir(pkg, { recursive: true });
  await mkdir(path.dirname(source), { recursive: true });
  await writeFile(path.join(pkg, 'package.json'), '{"name":"@protobuf-ts/protoc","version":"2.11.1"}');
  await writeFile(source, original);
  await saveLock();
  const out = path.join(temp, 'valid');
  const { inventory, failed } = await collect(root, out, { strict: true });
  assert.equal(failed, true);
  assert(inventory.packages[0].problems.includes('no adjacent attribution file'));
  const file = inventory.packages[0].supplemental[0];
  assert.equal(file.sha256, '5e3400b93bbb099e83e52bab885e7441750673c21f97988ca3f1240639b63283');
  assert.deepEqual(await readFile(path.join(out, file.destination)), original);
  await writeFile(path.join(pkg, 'LICENSE'), 'adjacent terms');
  const adjacent = await collect(root, path.join(temp, 'adjacent'), { strict: true });
  assert.equal(adjacent.failed, true);
  assert(adjacent.inventory.packages[0].problems.includes('supplemental upstream license requires attribution review'));
  for (const key of ['version', 'resolved', 'integrity']) {
    const value = lock[key];
    lock[key] = 'altered';
    await saveLock();
    await assert.rejects(collect(root, path.join(temp, `mismatch-${key}`)), /identity mismatch/);
    lock[key] = value;
  }
  await saveLock();
  await writeFile(path.join(pkg, 'package.json'), '{"name":"other","version":"2.11.1"}');
  await assert.rejects(collect(root, path.join(temp, 'mismatch-name')), /identity mismatch/);
  await writeFile(path.join(pkg, 'package.json'), '{"name":"@protobuf-ts/protoc","version":"2.11.1"}');
  await writeFile(source, 'altered');
  await assert.rejects(collect(root, path.join(temp, 'tampered')), /digest mismatch/);
  await rm(source);
  await assert.rejects(collect(root, path.join(temp, 'missing')), /ENOENT/);
  await symlink(path.join(root, 'package-lock.json'), source);
  await assert.rejects(collect(root, path.join(temp, 'symlink')), /not a regular file/);
});

test('preserves the candidate saxes license only for the exact locked package', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  const packagePath = 'node_modules/saxes';
  const pkg = path.join(root, packagePath);
  const source = path.join(root, 'third-party/saxes/LICENSE');
  const original = await readFile(new URL('../third-party/saxes/LICENSE', import.meta.url));
  const lock = { version: '6.0.0', resolved: 'https://registry.npmjs.org/saxes/-/saxes-6.0.0.tgz',
    integrity: 'sha512-xAg7SOnEhrm5zI3puOOKyy1OMcMlIJZYNJY7xLBwSze0UjhPLnWfj2GF2EpT0jmzaJKIWKHLsaSSajf35bcYnA==' };
  const saveLock = () => writeFile(path.join(root, 'package-lock.json'), JSON.stringify({ packages: { [packagePath]: lock } }));
  await mkdir(pkg, { recursive: true });
  await mkdir(path.dirname(source), { recursive: true });
  await writeFile(path.join(pkg, 'package.json'), '{"name":"saxes","version":"6.0.0"}');
  await writeFile(source, original);
  await saveLock();
  const out = path.join(temp, 'valid');
  const { inventory, failed } = await collect(root, out, { strict: true });
  assert.equal(failed, true);
  assert(inventory.packages[0].problems.includes('supplemental upstream license requires attribution review'));
  assert(inventory.packages[0].problems.includes('no adjacent attribution file'));
  const file = inventory.packages[0].supplemental[0];
  assert.equal(file.sha256, '0fac2374380621b22e6b50451057721a9c52935b02d16d106a9f04897f061d0e');
  assert.deepEqual(await readFile(path.join(out, file.destination)), original);
  await writeFile(path.join(pkg, 'LICENSE'), 'adjacent terms');
  assert.equal((await collect(root, path.join(temp, 'adjacent'), { strict: true })).failed, true);
  for (const key of ['version', 'resolved', 'integrity']) {
    const value = lock[key];
    lock[key] = 'altered';
    await saveLock();
    await assert.rejects(collect(root, path.join(temp, `mismatch-${key}`)), /identity mismatch/);
    lock[key] = value;
  }
  await saveLock();
  await writeFile(path.join(pkg, 'package.json'), '{"name":"other","version":"6.0.0"}');
  await assert.rejects(collect(root, path.join(temp, 'mismatch-name')), /identity mismatch/);
  await writeFile(path.join(pkg, 'package.json'), '{"name":"saxes","version":"6.0.0"}');
  await writeFile(source, 'altered');
  await assert.rejects(collect(root, path.join(temp, 'tampered')), /digest mismatch/);
  await rm(source);
  await assert.rejects(collect(root, path.join(temp, 'missing')), /ENOENT/);
  await symlink(path.join(root, 'package-lock.json'), source);
  await assert.rejects(collect(root, path.join(temp, 'symlink')), /not a regular file/);
});

test('preserves the candidate change-case license only for the exact locked package', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  const packagePath = 'node_modules/change-case';
  const pkg = path.join(root, packagePath);
  const source = path.join(root, 'third-party/change-case/LICENSE');
  const original = await readFile(new URL('../third-party/change-case/LICENSE', import.meta.url));
  const lock = { version: '5.4.4', resolved: 'https://registry.npmjs.org/change-case/-/change-case-5.4.4.tgz',
    integrity: 'sha512-HRQyTk2/YPEkt9TnUPbOpr64Uw3KOicFWPVBb+xiHvd6eBx/qPr9xqfBFDT8P2vWsvvz4jbEkfDe71W3VyNu2w==' };
  const saveLock = () => writeFile(path.join(root, 'package-lock.json'), JSON.stringify({ packages: { [packagePath]: lock } }));
  await mkdir(pkg, { recursive: true });
  await mkdir(path.dirname(source), { recursive: true });
  await writeFile(path.join(pkg, 'package.json'), '{"name":"change-case","version":"5.4.4"}');
  await writeFile(source, original);
  await saveLock();
  const out = path.join(temp, 'valid');
  const { inventory, failed } = await collect(root, out, { strict: true });
  assert.equal(failed, true);
  assert(inventory.packages[0].problems.includes('supplemental upstream license requires attribution review'));
  assert(inventory.packages[0].problems.includes('no adjacent attribution file'));
  const file = inventory.packages[0].supplemental[0];
  assert.equal(file.sha256, '4eeb3271453a891df609e5a9f4ee79a68307f730c13417a3bfeffa604ac8cf25');
  assert.deepEqual(await readFile(path.join(out, file.destination)), original);
  await writeFile(path.join(pkg, 'LICENSE'), 'adjacent terms');
  assert.equal((await collect(root, path.join(temp, 'adjacent'), { strict: true })).failed, true);
  for (const key of ['version', 'resolved', 'integrity']) {
    const value = lock[key];
    lock[key] = 'altered';
    await saveLock();
    await assert.rejects(collect(root, path.join(temp, `mismatch-${key}`)), /identity mismatch/);
    lock[key] = value;
  }
  await saveLock();
  await writeFile(path.join(pkg, 'package.json'), '{"name":"other","version":"5.4.4"}');
  await assert.rejects(collect(root, path.join(temp, 'mismatch-name')), /identity mismatch/);
  await writeFile(path.join(pkg, 'package.json'), '{"name":"change-case","version":"5.4.4"}');
  await writeFile(source, 'altered');
  await assert.rejects(collect(root, path.join(temp, 'tampered')), /digest mismatch/);
  await rm(source);
  await assert.rejects(collect(root, path.join(temp, 'missing')), /ENOENT/);
  await symlink(path.join(root, 'package-lock.json'), source);
  await assert.rejects(collect(root, path.join(temp, 'symlink')), /not a regular file/);
});

test('preserves the candidate Redocly license only for the exact locked package', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  const packagePath = 'node_modules/@redocly/openapi-core';
  const pkg = path.join(root, packagePath);
  const source = path.join(root, 'third-party/redocly-openapi-core/LICENSE.md');
  const original = await readFile(new URL('../third-party/redocly-openapi-core/LICENSE.md', import.meta.url));
  const lock = { version: '1.34.19', resolved: 'https://registry.npmjs.org/@redocly/openapi-core/-/openapi-core-1.34.19.tgz',
    integrity: 'sha512-o/0VgsBXgwcY1lyeqcVtSGdTQAPnVggo0fbFVPlxl5XVDKUcVH0OLRqt3CbkwByT5FU305E0iE0O7MzThjDblw==' };
  const saveLock = () => writeFile(path.join(root, 'package-lock.json'), JSON.stringify({ packages: { [packagePath]: lock } }));
  await mkdir(pkg, { recursive: true });
  await mkdir(path.dirname(source), { recursive: true });
  await writeFile(path.join(pkg, 'package.json'), '{"name":"@redocly/openapi-core","version":"1.34.19"}');
  await writeFile(source, original);
  await saveLock();
  const out = path.join(temp, 'valid');
  const { inventory, failed } = await collect(root, out, { strict: true });
  assert.equal(failed, true);
  assert(inventory.packages[0].problems.includes('supplemental upstream license requires attribution review'));
  assert(inventory.packages[0].problems.includes('no adjacent attribution file'));
  const file = inventory.packages[0].supplemental[0];
  assert.equal(file.sha256, 'f6bf9ce4d84b47c1cdda9d8988ac977efc314f00ad65e498fc514ddf118440b5');
  assert.deepEqual(await readFile(path.join(out, file.destination)), original);
  await writeFile(path.join(pkg, 'LICENSE'), 'adjacent terms');
  assert.equal((await collect(root, path.join(temp, 'adjacent'), { strict: true })).failed, true);
  for (const key of ['version', 'resolved', 'integrity']) {
    const value = lock[key];
    lock[key] = 'altered';
    await saveLock();
    await assert.rejects(collect(root, path.join(temp, `mismatch-${key}`)), /identity mismatch/);
    lock[key] = value;
  }
  await saveLock();
  await writeFile(path.join(pkg, 'package.json'), '{"name":"other","version":"1.34.19"}');
  await assert.rejects(collect(root, path.join(temp, 'mismatch-name')), /identity mismatch/);
  await writeFile(path.join(pkg, 'package.json'), '{"name":"@redocly/openapi-core","version":"1.34.19"}');
  await writeFile(source, 'altered');
  await assert.rejects(collect(root, path.join(temp, 'tampered')), /digest mismatch/);
  await rm(source);
  await assert.rejects(collect(root, path.join(temp, 'missing')), /ENOENT/);
  await symlink(path.join(root, 'package-lock.json'), source);
  await assert.rejects(collect(root, path.join(temp, 'symlink')), /not a regular file/);
});

test('flags lock and installed package identity mismatches while accepting npm aliases', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  const packagePath = 'node_modules/alias';
  const pkg = path.join(root, packagePath);
  await mkdir(pkg, { recursive: true });
  await writeFile(path.join(pkg, 'package.json'), '{"name":"real-package","version":"1"}');
  await writeFile(path.join(pkg, 'LICENSE'), 'terms');
  for (const [label, entry, expected] of [
    ['alias', { version: '1', name: 'real-package' }, false],
    ['mismatch', { version: '1' }, true],
    ['malformed', { version: '1', name: '' }, true],
    ['wrong', { version: '1', name: 'other' }, true],
  ]) {
    await writeFile(path.join(root, 'package-lock.json'), JSON.stringify({ packages: { [packagePath]: entry } }));
    const result = await collect(root, path.join(temp, label), { strict: true });
    assert.equal(result.failed, expected);
    assert.equal(result.inventory.packages[0].problems.includes('lock package name missing, malformed or mismatch'), expected);
  }
});

test('preserves candidate protobuf notices only for the exact locked package', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  const packagePath = 'node_modules/@bufbuild/protobuf';
  const pkg = path.join(root, packagePath);
  const sourceDir = path.join(root, 'third-party/bufbuild-protobuf');
  const lock = { version: '2.15.0', resolved: 'https://registry.npmjs.org/@bufbuild/protobuf/-/protobuf-2.15.0.tgz',
    integrity: 'sha512-DAheWUkVr/SJTWCc+lg9dhY0eN4SaWlf4+bG1KzHeXbnqt0AfB/NX0Z+VunGlM1ki1B4zVvye27MpKh/svySUA==' };
  const saveLock = () => writeFile(path.join(root, 'package-lock.json'), JSON.stringify({ packages: { [packagePath]: lock } }));
  await mkdir(pkg, { recursive: true });
  await mkdir(sourceDir, { recursive: true });
  await writeFile(path.join(pkg, 'package.json'), '{"name":"@bufbuild/protobuf","version":"2.15.0"}');
  const names = ['APACHE-LICENSE', 'BSD-NOTICE'];
  for (const name of names) {
    await writeFile(path.join(sourceDir, name), await readFile(new URL(`../third-party/bufbuild-protobuf/${name}`, import.meta.url)));
  }
  await saveLock();
  const out = path.join(temp, 'valid');
  const { inventory, failed } = await collect(root, out, { strict: true });
  assert.equal(failed, true);
  assert(inventory.packages[0].problems.includes('no adjacent attribution file'));
  assert(inventory.packages[0].problems.includes('supplemental upstream license requires attribution review'));
  assert.equal(inventory.packages[0].supplemental.length, 2);
  for (const item of inventory.packages[0].supplemental) {
    assert.deepEqual(await readFile(path.join(out, item.destination)), await readFile(path.join(root, item.source)));
  }
  for (const key of ['version', 'resolved', 'integrity']) {
    const value = lock[key];
    lock[key] = 'altered';
    await saveLock();
    await assert.rejects(collect(root, path.join(temp, `mismatch-${key}`)), /identity mismatch/);
    lock[key] = value;
  }
  await saveLock();
  await writeFile(path.join(pkg, 'package.json'), '{"name":"other","version":"2.15.0"}');
  await assert.rejects(collect(root, path.join(temp, 'mismatch-name')), /identity mismatch/);
  await writeFile(path.join(pkg, 'package.json'), '{"name":"@bufbuild/protobuf","version":"2.15.0"}');
  for (const [i, name] of names.entries()) {
    const source = path.join(sourceDir, name);
    const original = await readFile(source);
    await writeFile(source, 'altered');
    await assert.rejects(collect(root, path.join(temp, `tampered-${i}`)), /digest mismatch/);
    await rm(source);
    await assert.rejects(collect(root, path.join(temp, `missing-${i}`)), /ENOENT/);
    await symlink(path.join(root, 'package-lock.json'), source);
    await assert.rejects(collect(root, path.join(temp, `symlink-${i}`)), /not a regular file/);
    await rm(source);
    await writeFile(source, original);
  }
});

test('preserves candidate Rolldown notices for exact locked native packages', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const variants = [
    ['gnu', 'sha512-4/GyVjmhR+Tc6HLJvwc1sOhPqAZtySiSMesOZyX6JQ5XBxoTDEMKQzvo07NIK6nTon/SivlZqvhzvuVBNQhObQ=='],
    ['musl', 'sha512-l9eeLsCNvPpmSXUej0etw/J1eqV0Jj1D5G/xG6YTijmE6dkv6E2QezgWbTfQk63v952DPqrjOCoiqxq7Bw0YUQ=='],
  ];
  for (const [variant, integrity] of variants) {
    const root = path.join(temp, variant);
    const name = `@rolldown/binding-linux-x64-${variant}`;
    const packagePath = `node_modules/${name}`;
    const pkg = path.join(root, packagePath);
    const sourceDir = path.join(root, 'third-party/rolldown');
    const lock = { version: '1.2.4',
      resolved: `https://registry.npmjs.org/${name}/-/binding-linux-x64-${variant}-1.2.4.tgz`, integrity };
    const saveLock = () => writeFile(path.join(root, 'package-lock.json'), JSON.stringify({ packages: { [packagePath]: lock } }));
    await mkdir(pkg, { recursive: true });
    await mkdir(sourceDir, { recursive: true });
    await writeFile(path.join(pkg, 'package.json'), JSON.stringify({ name, version: '1.2.4' }));
    for (const file of ['LICENSE', 'THIRD-PARTY-LICENSE']) {
      await writeFile(path.join(sourceDir, file), await readFile(new URL(`../third-party/rolldown/${file}`, import.meta.url)));
    }
    await saveLock();
    const out = path.join(temp, `valid-${variant}`);
    const { inventory, failed } = await collect(root, out, { strict: true });
    assert.equal(failed, true);
    const record = inventory.packages[0];
    assert(record.problems.includes('no adjacent attribution file'));
    assert(record.problems.includes('supplemental upstream license requires attribution review'));
    assert.equal(record.supplemental.length, 2);
    for (const item of record.supplemental) {
      assert.deepEqual(await readFile(path.join(out, item.destination)), await readFile(path.join(root, item.source)));
    }
    for (const key of ['version', 'resolved', 'integrity']) {
      const old = lock[key]; lock[key] = 'altered'; await saveLock();
      await assert.rejects(collect(root, path.join(temp, `bad-${variant}-${key}`)), /identity mismatch/);
      lock[key] = old;
    }
    await saveLock();
    await writeFile(path.join(pkg, 'package.json'), JSON.stringify({ name: 'other', version: '1.2.4' }));
    await assert.rejects(collect(root, path.join(temp, `bad-${variant}-name`)), /identity mismatch/);
    await writeFile(path.join(pkg, 'package.json'), JSON.stringify({ name, version: '1.2.4' }));
    for (const file of ['LICENSE', 'THIRD-PARTY-LICENSE']) {
      const source = path.join(sourceDir, file);
      const original = await readFile(source);
      await writeFile(source, 'altered');
      await assert.rejects(collect(root, path.join(temp, `altered-${variant}-${file}`)), /digest mismatch/);
      await rm(source);
      await assert.rejects(collect(root, path.join(temp, `missing-${variant}-${file}`)), /ENOENT/);
      await symlink(path.join(root, 'package-lock.json'), source);
      await assert.rejects(collect(root, path.join(temp, `symlink-${variant}-${file}`)), /not a regular file/);
      await rm(source);
      await writeFile(source, original);
    }
  }
});

test('preserves candidate notices for explicitly locked npm aliases', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const cases = [
    { name: '@rolldown/binding-linux-x64-gnu', version: '1.2.4', resolved: 'https://registry.npmjs.org/@rolldown/binding-linux-x64-gnu/-/binding-linux-x64-gnu-1.2.4.tgz',
      integrity: 'sha512-4/GyVjmhR+Tc6HLJvwc1sOhPqAZtySiSMesOZyX6JQ5XBxoTDEMKQzvo07NIK6nTon/SivlZqvhzvuVBNQhObQ==',
      files: ['rolldown/LICENSE', 'rolldown/THIRD-PARTY-LICENSE'] },
    { name: '@rolldown/binding-linux-x64-musl', version: '1.2.4', resolved: 'https://registry.npmjs.org/@rolldown/binding-linux-x64-musl/-/binding-linux-x64-musl-1.2.4.tgz',
      integrity: 'sha512-l9eeLsCNvPpmSXUej0etw/J1eqV0Jj1D5G/xG6YTijmE6dkv6E2QezgWbTfQk63v952DPqrjOCoiqxq7Bw0YUQ==',
      files: ['rolldown/LICENSE', 'rolldown/THIRD-PARTY-LICENSE'] },
    { name: '@redocly/openapi-core', version: '1.34.19', resolved: 'https://registry.npmjs.org/@redocly/openapi-core/-/openapi-core-1.34.19.tgz',
      integrity: 'sha512-o/0VgsBXgwcY1lyeqcVtSGdTQAPnVggo0fbFVPlxl5XVDKUcVH0OLRqt3CbkwByT5FU305E0iE0O7MzThjDblw==',
      files: ['redocly-openapi-core/LICENSE.md'] },
    { name: 'change-case', version: '5.4.4', resolved: 'https://registry.npmjs.org/change-case/-/change-case-5.4.4.tgz',
      integrity: 'sha512-HRQyTk2/YPEkt9TnUPbOpr64Uw3KOicFWPVBb+xiHvd6eBx/qPr9xqfBFDT8P2vWsvvz4jbEkfDe71W3VyNu2w==',
      files: ['change-case/LICENSE'] },
    { name: 'saxes', version: '6.0.0', resolved: 'https://registry.npmjs.org/saxes/-/saxes-6.0.0.tgz',
      integrity: 'sha512-xAg7SOnEhrm5zI3puOOKyy1OMcMlIJZYNJY7xLBwSze0UjhPLnWfj2GF2EpT0jmzaJKIWKHLsaSSajf35bcYnA==',
      files: ['saxes/LICENSE'] },
    { name: '@protobuf-ts/protoc', version: '2.11.1', resolved: 'https://registry.npmjs.org/@protobuf-ts/protoc/-/protoc-2.11.1.tgz',
      integrity: 'sha512-mUZJaV0daGO6HUX90o/atzQ6A7bbN2RSuHtdwo8SSF2Qoe3zHwa4IHyCN1evftTeHfLmdz+45qo47sL+5P8nyg==',
      files: ['protobuf-ts-protoc/LICENSE'] },
    { name: '@next/env', version: '16.4.6', resolved: 'https://registry.npmjs.org/@next/env/-/env-16.4.6.tgz',
      integrity: 'sha512-SunBjJ6t+oBtecS3dTjdVuMhUogP5wD/vrGL5EVuQYM1iS4O5ilL51HkiJ3sPjMzRHiCChvr4dbaSJbR7F3lxA==',
      files: ['next-env/DOTENV-LICENSE', 'next-env/DOTENV-EXPAND-LICENSE'] },
    { name: '@bufbuild/protobuf', version: '2.15.0', resolved: 'https://registry.npmjs.org/@bufbuild/protobuf/-/protobuf-2.15.0.tgz',
      integrity: 'sha512-DAheWUkVr/SJTWCc+lg9dhY0eN4SaWlf4+bG1KzHeXbnqt0AfB/NX0Z+VunGlM1ki1B4zVvye27MpKh/svySUA==',
      files: ['bufbuild-protobuf/APACHE-LICENSE', 'bufbuild-protobuf/BSD-NOTICE'] },
  ];
  for (const [i, item] of cases.entries()) {
    const root = path.join(temp, `app-${i}`);
    const packagePath = `node_modules/@alias/package-${i}`;
    const pkg = path.join(root, packagePath);
    const lock = { name: item.name, version: item.version, resolved: item.resolved, integrity: item.integrity };
    const saveLock = () => writeFile(path.join(root, 'package-lock.json'), JSON.stringify({ packages: { [packagePath]: lock } }));
    await mkdir(pkg, { recursive: true });
    await writeFile(path.join(pkg, 'package.json'), JSON.stringify({ name: item.name, version: item.version }));
    for (const file of item.files) {
      const target = path.join(root, 'third-party', file);
      await mkdir(path.dirname(target), { recursive: true });
      await writeFile(target, await readFile(new URL(`../third-party/${file}`, import.meta.url)));
    }
    await saveLock();
    const output = path.join(temp, `out-${i}`);
    const { inventory, failed } = await collect(root, output, { strict: true });
    assert.equal(failed, true);
    assert(inventory.packages[0].problems.includes('supplemental upstream license requires attribution review'));
    assert(inventory.packages[0].problems.includes('no adjacent attribution file'));
    assert.equal(inventory.packages[0].supplemental.length, item.files.length);
    for (const file of inventory.packages[0].supplemental) {
      assert(file.destination.startsWith(`files/supplemental/${packagePath}/`));
      assert.deepEqual(await readFile(path.join(output, file.destination)), await readFile(path.join(root, file.source)));
    }
    for (const key of ['name', 'version', 'resolved', 'integrity']) {
      const value = lock[key];
      lock[key] = 'altered';
      await saveLock();
      await assert.rejects(collect(root, path.join(temp, `mismatch-${i}-${key}`)), /identity mismatch/);
      lock[key] = value;
    }
    delete lock.name;
    await saveLock();
    await assert.rejects(collect(root, path.join(temp, `missing-name-${i}`)), /identity mismatch/);
  }
});

test('preserves candidate bundled licenses only for the exact locked next env', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  const packagePath = 'node_modules/@next/env';
  const pkg = path.join(root, packagePath);
  const sourceDir = path.join(root, 'third-party/next-env');
  const lock = { version: '16.4.6', resolved: 'https://registry.npmjs.org/@next/env/-/env-16.4.6.tgz',
    integrity: 'sha512-SunBjJ6t+oBtecS3dTjdVuMhUogP5wD/vrGL5EVuQYM1iS4O5ilL51HkiJ3sPjMzRHiCChvr4dbaSJbR7F3lxA==' };
  const saveLock = () => writeFile(path.join(root, 'package-lock.json'), JSON.stringify({ packages: { [packagePath]: lock } }));
  await mkdir(pkg, { recursive: true });
  await mkdir(sourceDir, { recursive: true });
  await writeFile(path.join(pkg, 'package.json'), '{"name":"@next/env","version":"16.4.6"}');
  const names = ['DOTENV-LICENSE', 'DOTENV-EXPAND-LICENSE'];
  for (const name of names) {
    await writeFile(path.join(sourceDir, name), await readFile(new URL(`../third-party/next-env/${name}`, import.meta.url)));
  }
  await saveLock();
  const out = path.join(temp, 'valid');
  const { inventory, failed } = await collect(root, out, { strict: true });
  assert.equal(failed, true);
  assert(inventory.packages[0].problems.includes('no adjacent attribution file'));
  assert(inventory.packages[0].problems.includes('supplemental upstream license requires attribution review'));
  assert.equal(inventory.packages[0].supplemental.length, 2);
  for (const item of inventory.packages[0].supplemental) {
    assert.deepEqual(await readFile(path.join(out, item.destination)), await readFile(path.join(root, item.source)));
  }
  for (const key of ['version', 'resolved', 'integrity']) {
    const value = lock[key];
    lock[key] = 'altered';
    await saveLock();
    await assert.rejects(collect(root, path.join(temp, `mismatch-${key}`)), /identity mismatch/);
    lock[key] = value;
  }
  await saveLock();
  await writeFile(path.join(pkg, 'package.json'), '{"name":"other","version":"16.4.6"}');
  await assert.rejects(collect(root, path.join(temp, 'mismatch-name')), /identity mismatch/);
  await writeFile(path.join(pkg, 'package.json'), '{"name":"@next/env","version":"16.4.6"}');
  await writeFile(path.join(sourceDir, names[0]), 'altered');
  await assert.rejects(collect(root, path.join(temp, 'tampered')), /digest mismatch/);
  await rm(path.join(sourceDir, names[0]));
  await assert.rejects(collect(root, path.join(temp, 'missing')), /ENOENT/);
  await symlink(path.join(root, 'package-lock.json'), path.join(sourceDir, names[0]));
  await assert.rejects(collect(root, path.join(temp, 'symlink')), /not a regular file/);
});

test('preserves only root libvips versions as supplemental bytes', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  const packages = {
    'node_modules/@img/sharp-libvips-linux-x64': { version: '1' },
    'node_modules/@img/sharp-libvips-linuxmusl-arm64': { version: '1' },
    'node_modules/@img/sharp-linux-x64': { version: '1' },
  };
  await mkdir(root);
  await writeFile(path.join(root, 'package-lock.json'), JSON.stringify({ packages }));
  for (const packagePath of Object.keys(packages)) {
    const dir = path.join(root, packagePath);
    await mkdir(path.join(dir, 'nested'), { recursive: true });
    await writeFile(path.join(dir, 'package.json'), JSON.stringify({ name: packagePath.slice('node_modules/'.length), version: '1' }));
    await writeFile(path.join(dir, 'nested/versions.json'), 'nested');
  }
  const bytes = Buffer.from([123, 10, 255, 125]);
  await writeFile(path.join(root, 'node_modules/@img/sharp-libvips-linux-x64/versions.json'), bytes);
  await writeFile(path.join(root, 'node_modules/@img/sharp-linux-x64/versions.json'), 'unrelated');
  await symlink('/etc/passwd', path.join(root, 'node_modules/@img/sharp-libvips-linuxmusl-arm64/versions.json'));
  const out = path.join(temp, 'out');
  const { inventory, failed } = await collect(root, out, { strict: true });
  const pkg = inventory.packages.find(p => p.name === '@img/sharp-libvips-linux-x64');
  assert.equal(failed, true);
  assert.deepEqual(pkg.problems, ['no adjacent attribution file']);
  assert.equal(pkg.attribution.length, 0);
  assert.equal(pkg.supplemental.length, 1);
  assert.equal(pkg.supplemental[0].sha256, createHash('sha256').update(bytes).digest('hex'));
  assert.deepEqual(await readFile(path.join(out, pkg.supplemental[0].destination)), bytes);
  assert.equal(inventory.packages.find(p => p.name === '@img/sharp-linux-x64').supplemental.length, 0);
  assert.equal(inventory.packages.find(p => p.name === '@img/sharp-libvips-linuxmusl-arm64').supplemental.length, 0);
  assert(inventory.issues.some(i => i.path.endsWith('sharp-libvips-linuxmusl-arm64/versions.json') && i.reason === 'symlink not followed'));
  await assert.rejects(readFile(path.join(out, 'files/node_modules/@img/sharp-libvips-linux-x64/nested/versions.json')));
});

test('strict mode accepts a complete fixture and detects lock mismatches', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  const root = path.join(temp, 'app');
  await mkdir(path.join(root, 'node_modules/pkg'), { recursive: true });
  await writeFile(path.join(root, 'package-lock.json'), '{"packages":{"node_modules/pkg":{"version":"1"}}}');
  await writeFile(path.join(root, 'node_modules/pkg/package.json'), '{"name":"pkg","version":"1"}');
  await writeFile(path.join(root, 'node_modules/pkg/LICENSE'), 'terms');
  assert.equal((await collect(root, path.join(temp, 'ok'), { strict: true })).failed, false);
  await writeFile(path.join(root, 'node_modules/pkg/LICENSE'), ' \n\t');
  const empty = await collect(root, path.join(temp, 'empty-license'), { strict: true });
  assert.equal(empty.failed, true);
  assert(empty.inventory.issues.some(i => i.path === 'node_modules/pkg/LICENSE'));
  assert.equal(await readFile(path.join(temp, 'empty-license/files/node_modules/pkg/LICENSE'), 'utf8'), ' \n\t');
  await writeFile(path.join(root, 'node_modules/pkg/LICENSE'), 'terms');
  await writeFile(path.join(root, 'package-lock.json'), '{"packages":{"node_modules/pkg":{"version":"2"}}}');
  const result = await collect(root, path.join(temp, 'mismatch'), { strict: true });
  assert.equal(result.failed, true);
  assert(result.inventory.packages[0].problems.includes('lock entry missing or version mismatch'));
});

test('rejects empty input, malformed metadata and output inside input', async t => {
  const temp = await mkdtemp(path.join(os.tmpdir(), 'attribution-'));
  t.after(() => rm(temp, { recursive: true, force: true }));
  await mkdir(path.join(temp, 'node_modules'));
  await writeFile(path.join(temp, 'package-lock.json'), '{"packages":{}}');
  await assert.rejects(collect(temp, path.join(temp, 'out')), /outside/);
  await assert.rejects(collect(temp, `${temp}-out`), /no installed packages/);
  await mkdir(path.join(temp, 'node_modules/bad'));
  await writeFile(path.join(temp, 'node_modules/bad/package.json'), '{}');
  await assert.rejects(collect(temp, `${temp}-out`), /name or version/);
});
