import {test, expect, afterEach} from 'bun:test';
import {mkdtempSync, mkdirSync, readFileSync, writeFileSync, existsSync, rmSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {archiveVersion, latestVersion, applyVersion, savedVersion, installVersion} from './updates';
import {digest} from './core';

const A = 'a'.repeat(40), B = 'b'.repeat(40);
const temporary: string[] = [];
function directory() {const path = mkdtempSync(join(tmpdir(), 'ispy-updates-')); temporary.push(path); return path;}
afterEach(() => {for (const path of temporary.splice(0)) rmSync(path, {recursive: true, force: true});});
test('local mode never replaces modified or incomplete existing source with a snapshot', async () => {
  const data = directory(), source = join(data, 'source');
  const original = await archiveVersion(await archive(A), A);
  installVersion(data, source, original, false)?.commit();
  writeFileSync(join(source, 'iSpy/core/game_loop.py'), 'local edits');
  writeFileSync(join(source, 'iSpy/untracked.txt'), 'local file');
  const newer = await archiveVersion(await archive(B), B);
  expect(installVersion(data, source, newer, false)).toBeUndefined();
  expect(readFileSync(join(source, 'iSpy/core/game_loop.py'), 'utf8')).toBe('local edits');
  expect(readFileSync(join(source, 'iSpy/untracked.txt'), 'utf8')).toBe('local file');
  expect(savedVersion(data)?.commit).toBe(A);
  rmSync(join(source, 'pyproject.toml'));
  expect(installVersion(data, source, newer, false)).toBeUndefined();
  expect(existsSync(join(source, 'pyproject.toml'))).toBe(false);
});
async function archive(commit: string, extra: Record<string, string> = {}) {
  const files = {
    'pyproject.toml': '[project]', 'iSpy/__init__.py': '',
    'iSpy/core/game_loop.py': commit, ...extra,
  };
  return new Bun.Archive(Object.fromEntries(Object.entries(files).map(([path, value]) => [`iSpy-FRC-${commit}/${path}`, value])), {compress: 'gzip'}).bytes();
}
const offline = (async () => {throw Error('offline');}) as typeof fetch;

test('downloads the exact new commit and excludes personal data from the archive', async () => {
  const data = directory();
  const bundled = await archiveVersion(await archive(A), A);
  const bytes = await archive(B, {'Config/config.json': 'foreign settings', 'YoloModels/test.onnx': 'foreign model'});
  const urls: string[] = [];
  const request = (async (url: string) => {
    urls.push(url);
    return url.includes('/commits/') ? Response.json({sha: B}) : new Response(bytes);
  }) as typeof fetch;
  const version = await latestVersion(data, bundled, request);
  expect(version.commit).toBe(B);
  expect(urls[1]).toBe(`https://codeload.github.com/aidan-j532/iSpy-FRC/tar.gz/${B}`);
  const source = join(data, 'source');
  applyVersion(data, source, version).commit();
  expect(readFileSync(join(source, 'iSpy/core/game_loop.py'), 'utf8')).toBe(B);
  expect(existsSync(join(source, 'Config'))).toBe(false);
});

test('matching commits skip archive downloads and offline launch retains newer code', async () => {
  const data = directory();
  const bundled = await archiveVersion(await archive(A), A);
  const newest = await archiveVersion(await archive(B), B);
  applyVersion(data, join(data, 'source'), newest).commit();
  let calls = 0;
  const request = (async () => {calls++; return Response.json({sha: B});}) as typeof fetch;
  expect((await latestVersion(data, bundled, request)).commit).toBe(B);
  expect(calls).toBe(1);
  const fallback = await latestVersion(data, bundled, offline);
  expect(fallback.commit).toBe(B);
  expect(fallback.note).toContain('using saved version');
});

test('updates delete stale code, preserve settings/models/recordings, and can roll back', async () => {
  const data = directory(), source = join(data, 'source');
  const original = await archiveVersion(await archive(A, {'iSpy/removed.txt': 'old'}), A);
  applyVersion(data, source, original).commit();
  for (const folder of ['Config', 'YoloModels', 'VideoRecordings', 'Outputs']) {
    mkdirSync(join(source, folder));
    writeFileSync(join(source, folder, 'keep'), folder);
  }
  const next = await archiveVersion(await archive(B), B);
  const change = applyVersion(data, source, next);
  expect(existsSync(join(source, 'iSpy/removed.txt'))).toBe(false);
  expect(savedVersion(data)?.commit).toBe(A);
  for (const folder of ['Config', 'YoloModels', 'VideoRecordings', 'Outputs']) expect(readFileSync(join(source, folder, 'keep'), 'utf8')).toBe(folder);
  change.rollback();
  expect(readFileSync(join(source, 'iSpy/core/game_loop.py'), 'utf8')).toBe(A);
  expect(existsSync(join(source, 'iSpy/removed.txt'))).toBe(true);
});

test('a failed or malformed download keeps the installed code untouched', async () => {
  const data = directory(), source = join(data, 'source');
  const original = await archiveVersion(await archive(A), A);
  applyVersion(data, source, original).commit();
  for (const response of [new Response('rate limited', {status: 429}), Response.json({sha: 'invalid'})]) {
    const version = await latestVersion(data, original, (async () => response) as typeof fetch);
    expect(version.commit).toBe(A);
    expect(readFileSync(join(source, 'iSpy/core/game_loop.py'), 'utf8')).toBe(A);
  }
  const request = (async (url: string) => url.includes('/commits/') ? Response.json({sha: B}) : new Response('broken archive')) as typeof fetch;
  expect((await latestVersion(data, original, request)).commit).toBe(A);
});

test('wrong revision and incomplete archives are rejected before installation', async () => {
  await expect(archiveVersion(await archive(A), B)).rejects.toThrow('revision');
  const bytes = await new Bun.Archive({[`iSpy-FRC-${A}/pyproject.toml`]: '[project]'}).bytes();
  await expect(archiveVersion(bytes, A)).rejects.toThrow('missing');
});

test('tampered cached payload is never accepted', async () => {
  const data = directory();
  const original = await archiveVersion(await archive(A), A);
  applyVersion(data, join(data, 'source'), original).commit();
  const file = join(data, 'current-source.json');
  const cache = JSON.parse(readFileSync(file, 'utf8'));
  writeFileSync(file, JSON.stringify({...cache, payload: Buffer.from('tampered').toString('base64')}));
  expect(savedVersion(data)).toBeUndefined();
});

test('payloads cannot overwrite personal settings or traverse outside code roots', async () => {
  const data = directory(), source = join(data, 'source');
  const original = await archiveVersion(await archive(A), A);
  applyVersion(data, source, original).commit();
  for (const path of ['Config/config.json', 'iSpy/../Config/config.json']) {
    const files = JSON.parse(Buffer.from(Bun.gunzipSync(original.bytes)).toString());
    files[path] = Buffer.from('overwrite').toString('base64');
    const bytes = Bun.gzipSync(Buffer.from(JSON.stringify(files)));
    expect(() => applyVersion(data, source, {...original, bytes, sha256: digest(bytes)})).toThrow();
    expect(readFileSync(join(source, 'iSpy/core/game_loop.py'), 'utf8')).toBe(A);
  }
});
