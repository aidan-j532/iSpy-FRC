import {existsSync, mkdirSync, readFileSync, writeFileSync, renameSync, rmSync, mkdtempSync} from 'node:fs';
import {join} from 'node:path';
import {digest, extractProject} from './core';

const repository = 'aidan-j532/iSpy-FRC';
const roots = ['iSpy', 'pyproject.toml', 'readme.md', 'LICENSE', 'THIRD_PARTY_LICENSES.md'];
export type ProjectVersion = {commit: string; sha256: string; bytes: Uint8Array; note?: string};
const validCommit = (value: unknown): value is string => typeof value === 'string' && /^[a-f0-9]{40}$/.test(value);
function safePath(path: string) {
  if (path.includes('\\') || path.includes(':') || path.split('/').some(p => !p || p === '.' || p === '..')) throw Error('Unsafe application update path.');
}
function validatePayload(version: ProjectVersion) {
  if (!validCommit(version.commit) || digest(version.bytes) !== version.sha256) throw Error('Application update integrity check failed.');
  const files = JSON.parse(Buffer.from(Bun.gunzipSync(version.bytes)).toString()) as Record<string, string>;
  for (const [path, content] of Object.entries(files)) {
    safePath(path);
    if (!roots.includes(path.split('/')[0]) || (path.split('/')[0] !== 'iSpy' && path.includes('/')) || typeof content !== 'string') throw Error('Unexpected application update file.');
  }
  for (const path of ['pyproject.toml', 'iSpy/__init__.py', 'iSpy/core/game_loop.py']) {
    if (!(path in files)) throw Error(`Application update is missing ${path}.`);
  }
}
export function savedVersion(data: string): ProjectVersion | undefined {
  try {
    const saved = JSON.parse(readFileSync(join(data, 'current-source.json'), 'utf8'));
    if (!validCommit(saved.commit)) return;
    const version = {commit: saved.commit, sha256: saved.sha256, bytes: Buffer.from(saved.payload, 'base64')};
    validatePayload(version);
    return version;
  } catch {return;}
}
async function boundedBytes(response: Response) {
  if (!response.ok || !response.body) throw Error(`GitHub returned ${response.status}.`);
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  try {
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      size += value.length;
      if (size > 128 * 1024 * 1024) throw Error('GitHub update download exceeds 128 MB.');
      chunks.push(value);
    }
  } finally {await reader.cancel();}
  return Buffer.concat(chunks);
}
export async function archiveVersion(bytes: Uint8Array, commit: string): Promise<ProjectVersion> {
  if (!validCommit(commit)) throw Error('Invalid GitHub commit.');
  const files = await new Bun.Archive(bytes).files();
  const project: Record<string, string> = {};
  let size = 0;
  const prefix = `iSpy-FRC-${commit}/`;
  for (const [name, file] of files) {
    if (!name.startsWith(prefix)) throw Error('GitHub archive revision does not match.');
    const path = name.slice(prefix.length);
    if (!path || path.endsWith('/')) continue;
    safePath(path);
    if (!roots.includes(path.split('/')[0])) continue;
    size += file.size;
    if (size > 128 * 1024 * 1024) throw Error('Application update exceeds 128 MB.');
    project[path] = Buffer.from(await file.arrayBuffer()).toString('base64');
  }
  const payload = Bun.gzipSync(Buffer.from(JSON.stringify(project)));
  const version = {commit, sha256: digest(payload), bytes: payload};
  validatePayload(version);
  return version;
}
export async function latestVersion(data: string, bundled: ProjectVersion, request: typeof fetch = fetch): Promise<ProjectVersion> {
  const current = savedVersion(data) || bundled;
  validatePayload(current);
  try {
    const response = await request(`https://api.github.com/repos/${repository}/commits/main`, {
      headers: {Accept: 'application/vnd.github+json', 'User-Agent': 'iSpy-FRC-launcher'},
      cache: 'no-store', signal: AbortSignal.timeout(10000),
    });
    if (!response.ok) throw Error(`GitHub returned ${response.status}.`);
    const {sha} = await response.json();
    if (!validCommit(sha)) throw Error('Invalid GitHub revision.');
    if (sha === current.commit) return {...current, note: 'Up to date with GitHub.'};
    const archive = await request(`https://codeload.github.com/${repository}/tar.gz/${sha}`, {signal: AbortSignal.timeout(30000)});
    return {...await archiveVersion(await boundedBytes(archive), sha), note: 'Downloaded the latest GitHub version.'};
  } catch (error) {
    return {...current, note: `GitHub update unavailable; using saved version ${current.commit.slice(0, 7)}. ${String(error.message || error)}`};
  }
}

/** Replace code roots only. All writable runtime data stays in place. */
export function applyVersion(data: string, source: string, version: ProjectVersion) {
  validatePayload(version);
  mkdirSync(data, {recursive: true});
  mkdirSync(source, {recursive: true});
  const transaction = mkdtempSync(join(data, 'code-update-'));
  const staged = join(transaction, 'new');
  const backup = join(transaction, 'previous');
  mkdirSync(staged);
  mkdirSync(backup);
  const replaced: string[] = [];
  const installed: string[] = [];
  const rollback = () => {
    for (const name of installed) rmSync(join(source, name), {recursive: true, force: true});
    for (const name of replaced) renameSync(join(backup, name), join(source, name));
    rmSync(transaction, {recursive: true, force: true});
  };
  try {
    extractProject(version.bytes, version.sha256, staged);
    for (const name of roots) {
      if (existsSync(join(source, name))) {renameSync(join(source, name), join(backup, name)); replaced.push(name);}
      if (existsSync(join(staged, name))) {renameSync(join(staged, name), join(source, name)); installed.push(name);}
    }
  } catch (error) {rollback(); throw error;}
  return {
    rollback,
    commit() {
      writeFileSync(join(data, 'current-source.json.tmp'), JSON.stringify({commit: version.commit, sha256: version.sha256, payload: Buffer.from(version.bytes).toString('base64')}));
      renameSync(join(data, 'current-source.json.tmp'), join(data, 'current-source.json'));
      rmSync(transaction, {recursive: true, force: true});
    },
  };
}

export function hasLocalSource(source: string) {
  return existsSync(join(source, 'iSpy')) || existsSync(join(source, 'pyproject.toml'));
}

/** Local mode must never restore either a downloaded or bundled code snapshot. */
export function installVersion(data: string, source: string, version: ProjectVersion, autoUpdate: boolean) {
  if (!autoUpdate && hasLocalSource(source)) return undefined;
  return applyVersion(data, source, version);
}
