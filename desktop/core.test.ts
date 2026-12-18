import {test, expect} from 'bun:test';
import {mkdtempSync, readFileSync, existsSync, writeFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {digest, extractProject, provisionProject, dataDirectory, parsePort} from './core';

test('provision once preserves edited and untracked files when a newer bundle is opened', () => {
  const directory = mkdtempSync(join(tmpdir(), 'ispy-provision-'));
  const bundle = (version: string) => Bun.gzipSync(Buffer.from(JSON.stringify({
    'pyproject.toml': Buffer.from('[project]').toString('base64'),
    'iSpy/core/game_loop.py': Buffer.from(version).toString('base64'),
  })));
  try {
    const first = bundle('original'), newer = bundle('new bundle');
    expect(provisionProject(first, digest(first), directory)).toBe(true);
    writeFileSync(join(directory, 'iSpy/core/game_loop.py'), 'local edit');
    writeFileSync(join(directory, 'iSpy/local.txt'), 'untracked work');
    expect(provisionProject(newer, digest(newer), directory)).toBe(false);
    expect(readFileSync(join(directory, 'iSpy/core/game_loop.py'), 'utf8')).toBe('local edit');
    expect(readFileSync(join(directory, 'iSpy/local.txt'), 'utf8')).toBe('untracked work');
    rmSync(join(directory, 'iSpy/core/game_loop.py'));
    expect(() => provisionProject(newer, digest(newer), directory)).toThrow('files are missing');
    expect(existsSync(join(directory, 'iSpy/core/game_loop.py'))).toBe(false);
  } finally {rmSync(directory, {recursive: true, force: true});}
});

test('project payload extracts with an integrity check', () => {
  const directory = mkdtempSync(join(tmpdir(), 'ispy-launcher-'));
  const data = Bun.gzipSync(Buffer.from(JSON.stringify({'iSpy/main.py': Buffer.from('ok').toString('base64')})));
  extractProject(data, digest(data), directory);
  expect(readFileSync(join(directory, 'iSpy', 'main.py'), 'utf8')).toBe('ok');
  expect(() => extractProject(data, 'wrong', directory)).toThrow('integrity');
});
test('bundled paths cannot escape the application-data folder', () => {
  for (const path of ['../escape', '/absolute', 'C:/escape', 'folder\\escape']) {
    const data = Bun.gzipSync(Buffer.from(JSON.stringify({[path]: 'eA=='})));
    expect(() => extractProject(data, digest(data), tmpdir())).toThrow('Unsafe');
  }
});
test('data lives outside the app bundle', () => {
  expect(dataDirectory('darwin', '/example')).toBe('/example/Library/Application Support/iSpy FRC');
});
test('dashboard port accepts only whole ports in the supported range', () => {
  for (const port of [1024, 5800, 65535, '5811']) expect(parsePort(port)).toBe(Number(port));
  for (const port of [0, 80, 65536, -1, '5800evil', '5.8e3', '5800.5', '', null]) expect(() => parsePort(port)).toThrow();
});
