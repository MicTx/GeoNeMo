// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { createHash } from 'node:crypto';
import { lstat, mkdir, readFile, readdir, realpath, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const adjacentAttributionName = /^(licen[cs]e|notice|copying)(?:[._-].*)?$/i;
const additionalAttributionName = /^(?:(?:third[._-]?party[._-]?(?:notice(?:s|text)?|licen[cs]es?)|copyright(?:[._-]?notices?)?)(?:\.(?:txt|md|rst))?|.+\.licen[cs]e(?:\.(?:txt|md|rst))?|.+\.js\.legal\.txt)$/i;
const stackbackNotice = {
  name: 'stackback', version: '0.0.2',
  resolved: 'https://registry.npmjs.org/stackback/-/stackback-0.0.2.tgz',
  integrity: 'sha512-1XMJE5fQo1jGH6Y/7ebnwPOBEkIEnT4QF32d5R1+VXdXveM0IBMJt8zfaxX1P3QhVwrYe+576+jkANtSS2mBbw==',
  sha256: '3c1191bd7094a36098418e7d1606e2a49e7ee25b5ddee54b0b2514ea1a43b8a7',
};
const murmurhashReadme = {
  name: 'murmurhash-js', version: '1.0.0',
  resolved: 'https://registry.npmjs.org/murmurhash-js/-/murmurhash-js-1.0.0.tgz',
  integrity: 'sha512-TvmkNhkv8yct0SVBSy+o8wYzXjE4Zz3PCesbfs8HiCXXdcTuocApFv11UWlNFWKYsP2okqrhb7JNlSm9InBhIw==',
  sha256: 'e137ced8967fc334ec9b5fc5c8500992f9e49d2e9cc0f6e2439e46af2f2481a4',
};
const protocLicense = {
  name: '@protobuf-ts/protoc', version: '2.11.1',
  resolved: 'https://registry.npmjs.org/@protobuf-ts/protoc/-/protoc-2.11.1.tgz',
  integrity: 'sha512-mUZJaV0daGO6HUX90o/atzQ6A7bbN2RSuHtdwo8SSF2Qoe3zHwa4IHyCN1evftTeHfLmdz+45qo47sL+5P8nyg==',
  source: 'third-party/protobuf-ts-protoc/LICENSE',
  sha256: '5e3400b93bbb099e83e52bab885e7441750673c21f97988ca3f1240639b63283',
  upstream: 'https://github.com/timostamm/protobuf-ts/blob/199f3a74347916250a834ace51ff28fbad18655b/LICENSE',
};
const saxesLicense = {
  name: 'saxes', version: '6.0.0',
  resolved: 'https://registry.npmjs.org/saxes/-/saxes-6.0.0.tgz',
  integrity: 'sha512-xAg7SOnEhrm5zI3puOOKyy1OMcMlIJZYNJY7xLBwSze0UjhPLnWfj2GF2EpT0jmzaJKIWKHLsaSSajf35bcYnA==',
  source: 'third-party/saxes/LICENSE',
  sha256: '0fac2374380621b22e6b50451057721a9c52935b02d16d106a9f04897f061d0e',
  upstream: 'https://github.com/lddubeau/saxes/blob/211fa0ebec9b628affc09219199639887174bfc3/LICENSE',
};
const changeCaseLicense = {
  name: 'change-case', version: '5.4.4',
  resolved: 'https://registry.npmjs.org/change-case/-/change-case-5.4.4.tgz',
  integrity: 'sha512-HRQyTk2/YPEkt9TnUPbOpr64Uw3KOicFWPVBb+xiHvd6eBx/qPr9xqfBFDT8P2vWsvvz4jbEkfDe71W3VyNu2w==',
  source: 'third-party/change-case/LICENSE',
  sha256: '4eeb3271453a891df609e5a9f4ee79a68307f730c13417a3bfeffa604ac8cf25',
  upstream: 'https://github.com/blakeembrey/change-case/blob/8aaff31471c918d3eac2b40939c601bee37375dd/LICENSE',
};
const redoclyLicense = {
  name: '@redocly/openapi-core', version: '1.34.19',
  resolved: 'https://registry.npmjs.org/@redocly/openapi-core/-/openapi-core-1.34.19.tgz',
  integrity: 'sha512-o/0VgsBXgwcY1lyeqcVtSGdTQAPnVggo0fbFVPlxl5XVDKUcVH0OLRqt3CbkwByT5FU305E0iE0O7MzThjDblw==',
  source: 'third-party/redocly-openapi-core/LICENSE.md',
  sha256: 'f6bf9ce4d84b47c1cdda9d8988ac977efc314f00ad65e498fc514ddf118440b5',
  upstream: 'https://github.com/Redocly/redocly-cli/blob/11f4afd7642595ca4a62ec132994930ec77fc33e/LICENSE.md',
};
const rolldownCandidates = [
  { name: '@rolldown/binding-linux-x64-gnu', version: '1.2.4',
    resolved: 'https://registry.npmjs.org/@rolldown/binding-linux-x64-gnu/-/binding-linux-x64-gnu-1.2.4.tgz',
    integrity: 'sha512-4/GyVjmhR+Tc6HLJvwc1sOhPqAZtySiSMesOZyX6JQ5XBxoTDEMKQzvo07NIK6nTon/SivlZqvhzvuVBNQhObQ==' },
  { name: '@rolldown/binding-linux-x64-musl', version: '1.2.4',
    resolved: 'https://registry.npmjs.org/@rolldown/binding-linux-x64-musl/-/binding-linux-x64-musl-1.2.4.tgz',
    integrity: 'sha512-l9eeLsCNvPpmSXUej0etw/J1eqV0Jj1D5G/xG6YTijmE6dkv6E2QezgWbTfQk63v952DPqrjOCoiqxq7Bw0YUQ==' },
];
const rolldownLicenses = [
  { name: 'LICENSE', sha256: '23ecfff35a5a2e80d92142f75228912c3b1abc4b5a8337a821ff4397e2f9f734' },
  { name: 'THIRD-PARTY-LICENSE', sha256: 'a877291d800ed43692f3f9ae09d8e01cc6f7293ad39d43896059c188ffbb8b7c' },
];
const bufbuildProtobuf = {
  name: '@bufbuild/protobuf', version: '2.15.0',
  resolved: 'https://registry.npmjs.org/@bufbuild/protobuf/-/protobuf-2.15.0.tgz',
  integrity: 'sha512-DAheWUkVr/SJTWCc+lg9dhY0eN4SaWlf4+bG1KzHeXbnqt0AfB/NX0Z+VunGlM1ki1B4zVvye27MpKh/svySUA==',
  licenses: [
    { name: 'APACHE-LICENSE', sha256: 'c04b4216f1cd4c5a4f7fb2f2a1b0ae70d847e9e0cac7c9dee9bf8cc03177c449',
      upstream: 'https://github.com/bufbuild/protobuf-es/blob/f72f5295c853b7be8c0828f350e4f2803c8afdde/LICENSE' },
    { name: 'BSD-NOTICE', sha256: '41978a88f0552077104ba5001d6ed73c698c730127a13f54df336c2d27ec6233',
      upstream: 'https://github.com/bufbuild/protobuf-es/blob/f72f5295c853b7be8c0828f350e4f2803c8afdde/packages/protobuf/src/wire/varint.ts' },
  ],
};
const nextEnv = {
  name: '@next/env', version: '16.4.6',
  resolved: 'https://registry.npmjs.org/@next/env/-/env-16.4.6.tgz',
  integrity: 'sha512-SunBjJ6t+oBtecS3dTjdVuMhUogP5wD/vrGL5EVuQYM1iS4O5ilL51HkiJ3sPjMzRHiCChvr4dbaSJbR7F3lxA==',
  licenses: [
    { name: 'DOTENV-LICENSE', sha256: '74b629b24865e1e83c5277ee84590b7937644d6fd959d0c7bdce758676cd2ced',
      upstream: 'https://github.com/motdotla/dotenv/blob/b13ca7bbdae868e2565db1188a033761ff59cb47/LICENSE' },
    { name: 'DOTENV-EXPAND-LICENSE', sha256: '3726b9470c3a6b54e1ebcc1d802d37089b5a5fc97273b52b2cee578a4421ec45',
      upstream: 'https://github.com/motdotla/dotenv-expand/blob/4ac51eac991d6ed87d1d56f35f4b85c77bb4ed5f/LICENSE' },
  ],
};
const nextPrimitives = {
  parent: {
    name: 'next', version: '16.4.6',
    resolved: 'https://registry.npmjs.org/next/-/next-16.4.6.tgz',
    integrity: 'sha512-QZJiYhaZLJMo2KpkQGQIwvmd79WVsAWeYIU554a8d7zArS3si/IRy3lBNV/rtYhE70oLwdLYhPAXLPx8HwcwtA==',
  },
  name: '@edge-runtime/primitives', version: '6.0.0',
  source: 'third-party/edge-runtime-primitives/LICENSE.md',
  sha256: 'e4f76a7a19ef2989dd79339bd3abf8afcf1d6f065e5a10c76c19415ffd727eb3',
  upstream: 'https://registry.npmjs.org/@edge-runtime/primitives/-/primitives-6.0.0.tgz',
};
const nextBabelRuntime = {
  name: '@babel/runtime', version: '7.27.0',
  licenseSha256: '117da2af0d4ce0fe1c8e19b5cff9dcd806adf973d328d27b11d4448c4ff24f76',
  markerSha256: '655b3c79e6852c49301b1ee4359ef1ce79460151261317d0febb15050be6acfd',
};
const nextBundled = [
  { name: '@edge-runtime/cookies', version: '6.0.0',
    source: 'third-party/edge-runtime-primitives/LICENSE.md',
    sha256: 'e4f76a7a19ef2989dd79339bd3abf8afcf1d6f065e5a10c76c19415ffd727eb3',
    upstream: 'https://registry.npmjs.org/@edge-runtime/cookies/-/cookies-6.0.0.tgz',
    dataFile: 'index.js', dataSha256: '078a208032232fcedaa17a3471421688e4be15f5cb71cb1f189d0514b393ed94' },
  { name: '@edge-runtime/ponyfill', version: '4.0.0',
    source: 'third-party/edge-runtime-primitives/LICENSE.md',
    sha256: 'e4f76a7a19ef2989dd79339bd3abf8afcf1d6f065e5a10c76c19415ffd727eb3',
    upstream: 'https://registry.npmjs.org/@edge-runtime/ponyfill/-/ponyfill-4.0.0.tgz',
    dataFile: 'index.js', dataSha256: '2947a158434e3de30291ea1d0b888fe57d6ef4fc84125096e12fb3a4370d8579' },
  { name: 'setimmediate', source: 'third-party/next-bundled/SETIMMEDIATE-LICENSE',
    sha256: 'c4b4ad3a5746f1f5249a6dd90396ec519264e1bb02e01e48a6522c48a3a97cb4',
    upstream: 'https://registry.npmjs.org/setimmediate/-/setimmediate-1.0.5.tgz' },
  { name: 'punycode', source: 'third-party/next-bundled/PUNYCODE-LICENSE',
    sha256: '483acb265f182907d1caf6cff9c16c96f31325ed23792832cc5d8b12d5f88c8a',
    upstream: 'https://registry.npmjs.org/punycode/-/punycode-2.1.1.tgz' },
  { name: 'constants-browserify', source: 'third-party/next-constants-browserify/PACKAGE-README',
    sha256: 'b06569bf170a015c56cbad9b45756519d0b8a682770fe30d66bc1e235e26196a',
    upstream: 'https://registry.npmjs.org/constants-browserify/-/constants-browserify-1.0.0.tgz',
    dataFile: 'constants.json',
    dataSha256: '92fbd2596dc1cb9ff728c8df2ff2002413f205a7636c50dbbd7a814531304127' },
  { name: 'data-uri-to-buffer', source: 'third-party/next-network-notices/DATA-URI-TO-BUFFER-README',
    sha256: '6a14de4d552c0c88bdbbaf57f72f625835685eea97de5047f87a463089b8e9f6',
    upstream: 'https://registry.npmjs.org/data-uri-to-buffer/-/data-uri-to-buffer-3.0.1.tgz' },
  { name: 'http-proxy-agent', source: 'third-party/next-network-notices/HTTP-PROXY-AGENT-README',
    sha256: 'ca0b65367e78e9c255a1c9883eb7ec30aae491d76e1c6815b865563106d21dff',
    upstream: 'https://registry.npmjs.org/http-proxy-agent/-/http-proxy-agent-5.0.0.tgz' },
  { name: 'https-proxy-agent', source: 'third-party/next-network-notices/HTTPS-PROXY-AGENT-README',
    sha256: '32f0856d2c43df7d05cca960fdee84e1e38ab545bd7b2186433dfa41aa90a712',
    upstream: 'https://registry.npmjs.org/https-proxy-agent/-/https-proxy-agent-5.0.1.tgz' },
];
const sort = (a, b) => a < b ? -1 : a > b ? 1 : 0;

export async function collect(root, output, { strict = false } = {}) {
  root = await realpath(root);
  output = path.join(await realpath(path.dirname(path.resolve(output))), path.basename(output));
  if (output === root || output.startsWith(`${root}${path.sep}`)) {
    throw new Error('output must be outside the input tree');
  }
  const lockPath = path.join(root, 'package-lock.json');
  if (!(await lstat(lockPath)).isFile()) throw new Error('lock file is not a regular file');
  const lock = JSON.parse(await readFile(lockPath, 'utf8'));
  if (!lock.packages || typeof lock.packages !== 'object') throw new Error('missing lock packages');
  const records = [];
  const issues = [];
  const files = [];
  const rel = p => path.relative(root, p).split(path.sep).join('/');
  const issue = (p, reason) => issues.push({ path: rel(p), reason });
  const entries = async p => (await readdir(p, { withFileTypes: true })).sort((a, b) => sort(a.name, b.name));
  const modules = path.join(root, 'node_modules');
  if (!(await lstat(modules)).isDirectory()) throw new Error('missing node_modules directory');

  async function scanModules(dir) {
    for (const entry of await entries(dir)) {
      if (entry.name === '.bin' || entry.name === '.package-lock.json') continue;
      const p = path.join(dir, entry.name);
      if (entry.isSymbolicLink()) { issue(p, 'package symlink not followed'); continue; }
      if (!entry.isDirectory()) { issue(p, 'unexpected node_modules entry'); continue; }
      if (entry.name.startsWith('@')) {
        for (const child of await entries(p)) {
          const q = path.join(p, child.name);
          if (child.isSymbolicLink()) issue(q, 'package symlink not followed');
          else if (child.isDirectory()) await scanPackage(q);
          else issue(q, 'unexpected scope entry');
        }
      } else await scanPackage(p);
    }
  }
  async function scanPackage(dir) {
    const packagePath = rel(dir);
    const metadataPath = path.join(dir, 'package.json');
    if (!(await lstat(metadataPath)).isFile()) throw new Error(`package metadata is not a regular file: ${packagePath}`);
    const metadata = JSON.parse(await readFile(metadataPath, 'utf8'));
    if (typeof metadata.name !== 'string' || typeof metadata.version !== 'string') {
      throw new Error(`missing package name or version: ${packagePath}`);
    }
    const locked = lock.packages[packagePath];
    const matchesCandidate = (candidate, expectedPath) =>
      (expectedPath || locked?.name === candidate.name) &&
      (!Object.hasOwn(locked ?? {}, 'name') || locked.name === candidate.name) &&
      metadata.name === candidate.name && metadata.version === candidate.version &&
      locked?.version === candidate.version && locked?.resolved === candidate.resolved &&
      locked?.integrity === candidate.integrity;
    const problems = [];
    if (!locked || locked.version !== metadata.version) problems.push('lock entry missing or version mismatch');
    if (locked) {
      const expectedName = Object.hasOwn(locked, 'name')
        ? locked.name : packagePath.slice(packagePath.lastIndexOf('node_modules/') + 'node_modules/'.length);
      if (typeof expectedName !== 'string' || !expectedName.trim() || expectedName !== expectedName.trim() ||
          expectedName !== metadata.name) {
        problems.push('lock package name missing, malformed or mismatch');
      }
    }
    const record = { path: packagePath, name: metadata.name, version: metadata.version,
      license: metadata.license ?? null, lock_integrity: locked?.integrity ?? null,
      attribution: [], supplemental: [], problems };
    records.push(record);
    for (const candidate of rolldownCandidates) {
      const candidatePath = packagePath === `node_modules/${candidate.name}` ||
        packagePath.endsWith(`/node_modules/${candidate.name}`);
      if (metadata.name !== candidate.name && !candidatePath) continue;
      if (!matchesCandidate(candidate, candidatePath)) {
        throw new Error(`supplemental license package identity mismatch: ${packagePath}`);
      }
      for (const license of rolldownLicenses) {
        const source = `third-party/rolldown/${license.name}`;
        const absolute = path.join(root, source);
        if (!(await lstat(absolute)).isFile() || await realpath(absolute) !== absolute) {
          throw new Error('supplemental license is not a regular file');
        }
        const content = await readFile(absolute);
        if (createHash('sha256').update(content).digest('hex') !== license.sha256) {
          throw new Error('supplemental license digest mismatch');
        }
        const destination = `files/supplemental/${packagePath}/${license.name}`;
        files.push({ destination, content });
        record.supplemental.push({ source, destination, sha256: license.sha256,
          upstream: `https://github.com/rolldown/rolldown/blob/483c64833c0fb0d1b75f1339accf781c0a09b335/${license.name}`,
          kind: 'upstream license' });
      }
      problems.push('supplemental upstream license requires attribution review');
    }
    const redoclyPath = /(?:^|\/)node_modules\/@redocly\/openapi-core$/.test(packagePath);
    if (metadata.name === redoclyLicense.name || redoclyPath) {
      if (!matchesCandidate(redoclyLicense, redoclyPath)) {
        throw new Error(`supplemental license package identity mismatch: ${packagePath}`);
      }
      const source = path.join(root, redoclyLicense.source);
      if (!(await lstat(source)).isFile() || await realpath(source) !== source) {
        throw new Error('supplemental license is not a regular file');
      }
      const content = await readFile(source);
      if (createHash('sha256').update(content).digest('hex') !== redoclyLicense.sha256) {
        throw new Error('supplemental license digest mismatch');
      }
      const destination = `files/supplemental/${packagePath}/LICENSE.md`;
      files.push({ destination, content });
      record.supplemental.push({ source: redoclyLicense.source, destination,
        sha256: redoclyLicense.sha256, upstream: redoclyLicense.upstream,
        kind: 'upstream license' });
      problems.push('supplemental upstream license requires attribution review');
    }
    const changeCasePath = /(?:^|\/)node_modules\/change-case$/.test(packagePath);
    if (metadata.name === changeCaseLicense.name || changeCasePath) {
      if (!matchesCandidate(changeCaseLicense, changeCasePath)) {
        throw new Error(`supplemental license package identity mismatch: ${packagePath}`);
      }
      const source = path.join(root, changeCaseLicense.source);
      if (!(await lstat(source)).isFile() || await realpath(source) !== source) {
        throw new Error('supplemental license is not a regular file');
      }
      const content = await readFile(source);
      if (createHash('sha256').update(content).digest('hex') !== changeCaseLicense.sha256) {
        throw new Error('supplemental license digest mismatch');
      }
      const destination = `files/supplemental/${packagePath}/LICENSE`;
      files.push({ destination, content });
      record.supplemental.push({ source: changeCaseLicense.source, destination,
        sha256: changeCaseLicense.sha256, upstream: changeCaseLicense.upstream,
        kind: 'upstream license' });
      problems.push('supplemental upstream license requires attribution review');
    }
    const bufbuildPath = /(?:^|\/)node_modules\/@bufbuild\/protobuf$/.test(packagePath);
    if (metadata.name === bufbuildProtobuf.name || bufbuildPath) {
      if (!matchesCandidate(bufbuildProtobuf, bufbuildPath)) {
        throw new Error(`supplemental license package identity mismatch: ${packagePath}`);
      }
      for (const license of bufbuildProtobuf.licenses) {
        const source = `third-party/bufbuild-protobuf/${license.name}`;
        const absolute = path.join(root, source);
        if (!(await lstat(absolute)).isFile() || await realpath(absolute) !== absolute) {
          throw new Error('supplemental license is not a regular file');
        }
        const content = await readFile(absolute);
        if (createHash('sha256').update(content).digest('hex') !== license.sha256) {
          throw new Error('supplemental license digest mismatch');
        }
        const destination = `files/supplemental/${packagePath}/${license.name}`;
        files.push({ destination, content });
        record.supplemental.push({ source, destination, sha256: license.sha256,
          upstream: license.upstream, kind: 'upstream license' });
      }
      problems.push('supplemental upstream license requires attribution review');
    }
    const saxesPath = /(?:^|\/)node_modules\/saxes$/.test(packagePath);
    if (metadata.name === saxesLicense.name || saxesPath) {
      if (!matchesCandidate(saxesLicense, saxesPath)) {
        throw new Error(`supplemental license package identity mismatch: ${packagePath}`);
      }
      const source = path.join(root, saxesLicense.source);
      if (!(await lstat(source)).isFile() || await realpath(source) !== source) {
        throw new Error('supplemental license is not a regular file');
      }
      const content = await readFile(source);
      if (createHash('sha256').update(content).digest('hex') !== saxesLicense.sha256) {
        throw new Error('supplemental license digest mismatch');
      }
      const destination = `files/supplemental/${packagePath}/LICENSE`;
      files.push({ destination, content });
      record.supplemental.push({ source: saxesLicense.source, destination,
        sha256: saxesLicense.sha256, upstream: saxesLicense.upstream,
        kind: 'upstream license' });
      problems.push('supplemental upstream license requires attribution review');
    }
    const protocPath = /(?:^|\/)node_modules\/@protobuf-ts\/protoc$/.test(packagePath);
    if (metadata.name === protocLicense.name || protocPath) {
      if (!matchesCandidate(protocLicense, protocPath)) {
        throw new Error(`supplemental license package identity mismatch: ${packagePath}`);
      }
      const source = path.join(root, protocLicense.source);
      if (!(await lstat(source)).isFile() || await realpath(source) !== source) {
        throw new Error('supplemental license is not a regular file');
      }
      const content = await readFile(source);
      if (createHash('sha256').update(content).digest('hex') !== protocLicense.sha256) {
        throw new Error('supplemental license digest mismatch');
      }
      const destination = `files/supplemental/${packagePath}/LICENSE`;
      files.push({ destination, content });
      record.supplemental.push({ source: protocLicense.source, destination,
        sha256: protocLicense.sha256, upstream: protocLicense.upstream,
        kind: 'upstream license' });
      problems.push('supplemental upstream license requires attribution review');
    }
    const nextEnvPath = /(?:^|\/)node_modules\/@next\/env$/.test(packagePath);
    if (metadata.name === nextEnv.name || nextEnvPath) {
      if (!matchesCandidate(nextEnv, nextEnvPath)) {
        throw new Error(`supplemental license package identity mismatch: ${packagePath}`);
      }
      for (const license of nextEnv.licenses) {
        const source = `third-party/next-env/${license.name}`;
        const absolute = path.join(root, source);
        if (!(await lstat(absolute)).isFile() || await realpath(absolute) !== absolute) {
          throw new Error('supplemental license is not a regular file');
        }
        const content = await readFile(absolute);
        if (createHash('sha256').update(content).digest('hex') !== license.sha256) {
          throw new Error('supplemental license digest mismatch');
        }
        const destination = `files/supplemental/${packagePath}/${license.name}`;
        files.push({ destination, content });
        record.supplemental.push({ source, destination, sha256: license.sha256,
          upstream: license.upstream, kind: 'upstream license of bundled code' });
      }
      problems.push('supplemental upstream license requires attribution review');
    }
    const compiled = [];
    const primitivesPath = `${packagePath}/dist/compiled/@edge-runtime/primitives`;
    const babelPath = `${packagePath}/dist/compiled/@babel/runtime`;
    const babelMarker = `${babelPath}/helpers/esm/package.json`;
    const nextPath = /(?:^|\/)node_modules\/next$/.test(packagePath);
    const potentialNext = metadata.name === 'next' || nextPath || locked?.name === 'next';
    let primitivesDirectoryFound = false;
    let babelDirectoryFound = false;
    let babelMarkerFound = false;
    const bundledDirectories = new Set();
    async function walk(current) {
      for (const entry of await entries(current)) {
        const p = path.join(current, entry.name);
        if (current === dir && entry.name === 'node_modules' && entry.isDirectory()) { await scanModules(p); continue; }
        if (entry.isSymbolicLink()) { issue(p, 'symlink not followed'); continue; }
        if (entry.isDirectory()) {
          if (potentialNext && rel(p) === primitivesPath) primitivesDirectoryFound = true;
          if (potentialNext && rel(p) === babelPath) babelDirectoryFound = true;
          if (potentialNext && nextBundled.some(item => rel(p) === `${packagePath}/dist/compiled/${item.name}`)) {
            bundledDirectories.add(rel(p));
          }
          await walk(p); continue;
        }
        if (potentialNext && rel(p) === babelMarker) {
          if (!matchesCandidate(nextPrimitives.parent, nextPath) || !entry.isFile() || await realpath(p) !== p) {
            throw new Error(`Babel module marker identity mismatch: ${babelMarker}`);
          }
          const parentMetadata = path.join(root, babelPath, 'package.json');
          const parentLicense = path.join(root, babelPath, 'LICENSE');
          for (const file of [parentMetadata, parentLicense]) {
            if (!(await lstat(file)).isFile() || await realpath(file) !== file) {
              throw new Error(`Babel parent evidence is not a regular file: ${babelPath}`);
            }
          }
          const babel = JSON.parse(await readFile(parentMetadata, 'utf8'));
          if (babel.name !== nextBabelRuntime.name || babel.version !== nextBabelRuntime.version || babel.license !== 'MIT' ||
              createHash('sha256').update(await readFile(parentLicense)).digest('hex') !== nextBabelRuntime.licenseSha256) {
            throw new Error(`Babel parent identity or license mismatch: ${babelPath}`);
          }
          const content = await readFile(p);
          if (createHash('sha256').update(content).digest('hex') !== nextBabelRuntime.markerSha256) {
            throw new Error(`Babel module marker digest mismatch: ${babelMarker}`);
          }
          const destination = `files/${babelMarker}`;
          files.push({ destination, content });
          record.supplemental.push({ source: babelMarker, destination, sha256: nextBabelRuntime.markerSha256,
            kind: 'nested module marker; parent package attribution remains under review' });
          babelMarkerFound = true;
          continue;
        }
        if (potentialNext && rel(p).startsWith(`${packagePath}/dist/compiled/`) && entry.name === 'package.json') {
          const vendor = JSON.parse(await readFile(p, 'utf8'));
          compiled.push({ path: rel(path.dirname(p)), name: vendor.name ?? null,
            version: vendor.version ?? null, license: vendor.license ?? null,
            attribution: [], problems: [] });
        }
        const attributionLike = adjacentAttributionName.test(entry.name) || additionalAttributionName.test(entry.name);
        const codeOrMap = attributionLike && /\.(?:ts|tsx|js|mjs|cjs|jsx|map)$/i.test(entry.name);
        const attribution = attributionLike && !codeOrMap;
        const supplemental = codeOrMap || (current === dir && (/^readme(?:[._-].*)?$/i.test(entry.name) ||
          (/^@img\/sharp-libvips-[a-z0-9-]+$/.test(metadata.name) && entry.name === 'versions.json')));
        if (!entry.isFile() || (!attribution && !supplemental)) continue;
        const source = rel(p);
        const content = await readFile(p);
        if (codeOrMap) issue(p, 'attribution-like source or map; review');
        if (attribution && /^[\x09-\x0d\x20]*$/.test(content.toString('latin1'))) {
          issue(p, 'empty attribution file; review');
        }
        const destination = `files/${source}`;
        files.push({ destination, content });
        const file = { source, destination, sha256: createHash('sha256').update(content).digest('hex') };
        (attribution ? record.attribution : record.supplemental).push(file);
      }
    }
    await walk(dir);
    const stackbackPath = packagePath === `node_modules/${stackbackNotice.name}` ||
      packagePath.endsWith(`/node_modules/${stackbackNotice.name}`);
    if (metadata.name === stackbackNotice.name || stackbackPath) {
      if (!matchesCandidate(stackbackNotice, stackbackPath)) {
        throw new Error(`embedded notice package identity mismatch: ${packagePath}`);
      }
      const sourceFile = path.join(dir, 'formatstack.js');
      if (!(await lstat(sourceFile)).isFile() || await realpath(sourceFile) !== sourceFile) {
        throw new Error(`embedded notice is not a regular file: ${packagePath}`);
      }
      const content = await readFile(sourceFile);
      if (createHash('sha256').update(content).digest('hex') !== stackbackNotice.sha256) {
        throw new Error(`embedded notice digest mismatch: ${packagePath}`);
      }
      const source = rel(sourceFile);
      const destination = `files/${source}`;
      files.push({ destination, content });
      record.supplemental.push({ source, destination, sha256: stackbackNotice.sha256,
        kind: 'embedded V8 notice' });
      problems.push('embedded third-party notice requires attribution review');
    }
    const murmurhashPath = packagePath === `node_modules/${murmurhashReadme.name}` ||
      packagePath.endsWith(`/node_modules/${murmurhashReadme.name}`);
    if (metadata.name === murmurhashReadme.name || murmurhashPath) {
      if (!matchesCandidate(murmurhashReadme, murmurhashPath)) {
        throw new Error(`embedded license package identity mismatch: ${packagePath}`);
      }
      const readme = path.join(dir, 'README.md');
      if (!(await lstat(readme)).isFile() || await realpath(readme) !== readme) {
        throw new Error(`embedded license is not a regular file: ${packagePath}`);
      }
      const index = record.supplemental.findIndex(file => file.source === rel(readme));
      if (index < 0 || record.supplemental[index].sha256 !== murmurhashReadme.sha256) {
        throw new Error(`embedded license digest mismatch: ${packagePath}`);
      }
      const [file] = record.supplemental.splice(index, 1);
      record.attribution.push({ ...file, kind: 'embedded upstream license' });
      problems.push('embedded upstream license requires attribution review');
    }
    if (primitivesDirectoryFound && !compiled.some(v => v.path === primitivesPath)) {
      throw new Error(`missing compiled primitives metadata: ${primitivesPath}`);
    }
    if (babelDirectoryFound && !babelMarkerFound) {
      throw new Error(`missing compiled Babel module marker: ${babelMarker}`);
    }
    for (const bundledPath of bundledDirectories) {
      if (!compiled.some(v => v.path === bundledPath)) {
        throw new Error(`missing compiled package metadata: ${bundledPath}`);
      }
    }
    for (const vendor of compiled) {
      for (const candidate of nextBundled) {
        const expectedPath = `${packagePath}/dist/compiled/${candidate.name}`;
        if (vendor.path !== expectedPath && vendor.name !== candidate.name) continue;
        if (vendor.path !== expectedPath || vendor.name !== candidate.name || vendor.version !== (candidate.version ?? null) ||
            !matchesCandidate(nextPrimitives.parent, nextPath)) {
          throw new Error(`supplemental license package identity mismatch: ${vendor.path}`);
        }
        if (candidate.dataFile) {
          const dataPath = path.join(root, vendor.path, candidate.dataFile);
          if (!(await lstat(dataPath)).isFile() || await realpath(dataPath) !== dataPath) {
            throw new Error('bundled data is not a regular file');
          }
          if (createHash('sha256').update(await readFile(dataPath)).digest('hex') !== candidate.dataSha256) {
            throw new Error('bundled data digest mismatch');
          }
        }
        const source = path.join(root, candidate.source);
        if (!(await lstat(source)).isFile() || await realpath(source) !== source) {
          throw new Error('supplemental license is not a regular file');
        }
        const content = await readFile(source);
        if (createHash('sha256').update(content).digest('hex') !== candidate.sha256) {
          throw new Error('supplemental license digest mismatch');
        }
        const destination = `files/supplemental/${vendor.path}/${path.posix.basename(candidate.source)}`;
        files.push({ destination, content });
        vendor.supplemental = [{ source: candidate.source, destination, sha256: candidate.sha256,
          upstream: candidate.upstream, kind: 'upstream license of bundled code' }];
        vendor.problems.push('supplemental upstream license requires attribution review');
      }
      if (vendor.path === primitivesPath || vendor.name === nextPrimitives.name) {
        if (vendor.path !== primitivesPath || vendor.name !== nextPrimitives.name ||
            vendor.version !== nextPrimitives.version || !matchesCandidate(nextPrimitives.parent, nextPath)) {
          throw new Error(`supplemental license package identity mismatch: ${vendor.path}`);
        }
        const source = path.join(root, nextPrimitives.source);
        if (!(await lstat(source)).isFile() || await realpath(source) !== source) {
          throw new Error('supplemental license is not a regular file');
        }
        const content = await readFile(source);
        if (createHash('sha256').update(content).digest('hex') !== nextPrimitives.sha256) {
          throw new Error('supplemental license digest mismatch');
        }
        const destination = `files/supplemental/${vendor.path}/LICENSE.md`;
        files.push({ destination, content });
        vendor.supplemental = [{ source: nextPrimitives.source, destination,
          sha256: nextPrimitives.sha256, upstream: nextPrimitives.upstream,
          kind: 'upstream license of bundled code' }];
        vendor.problems.push('supplemental upstream license requires attribution review');
      }
      vendor.attribution = record.attribution.filter(x => path.posix.dirname(x.source) === vendor.path);
      if (!vendor.attribution.some(x => adjacentAttributionName.test(path.posix.basename(x.source)))) {
        vendor.problems.push('no adjacent attribution file');
      }
    }
    record.vendored = compiled;
    if (!record.attribution.some(x => path.posix.dirname(x.source) === packagePath &&
      (adjacentAttributionName.test(path.posix.basename(x.source)) ||
       x.kind === 'embedded upstream license'))) {
      problems.push('no adjacent attribution file');
    }
  }
  await scanModules(modules);
  if (!records.length) throw new Error('no installed packages');
  records.sort((a, b) => sort(a.path, b.path));
  issues.sort((a, b) => sort(a.path, b.path) || sort(a.reason, b.reason));
  const unresolved = issues.length + records.reduce((n, r) => n + r.problems.length +
    r.vendored.reduce((sum, v) => sum + v.problems.length, 0), 0);
  const inventory = { scope: 'installed npm packages and their license and notice files',
    unresolved, packages: records, issues };
  await mkdir(output, { recursive: false });
  for (const file of files) {
    const dest = path.join(output, file.destination);
    await mkdir(path.dirname(dest), { recursive: true });
    await writeFile(dest, file.content, { flag: 'wx' });
  }
  await writeFile(path.join(output, 'inventory.json'), `${JSON.stringify(inventory, null, 2)}\n`, { flag: 'wx' });
  return { inventory, failed: strict && unresolved > 0 };
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  const args = process.argv.slice(2);
  const strict = args.includes('--strict');
  const positional = args.filter(x => x !== '--strict');
  if (positional.length !== 2) throw new Error('usage: node collect-attribution.mjs ROOT OUTPUT [--strict]');
  const result = await collect(positional[0], positional[1], { strict });
  console.log(`Attribution inventory: ${result.inventory.packages.length} packages, ${result.inventory.unresolved} unresolved`);
  if (result.failed) process.exitCode = 1;
}
