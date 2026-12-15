import {test, expect} from 'bun:test';
import {mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {ensureEnvironment, needsEnvironmentSetup} from './environment';

test('bundle version changes do not reprovision an existing environment', () => {
  const root = mkdtempSync(join(tmpdir(), 'ispy-setup-marker-'));
  const python = join(root, 'python'), marker = join(root, 'installed-version');
  try {
    expect(needsEnvironmentSetup(python, marker)).toBe(true);
    writeFileSync(python, 'interpreter');
    expect(needsEnvironmentSetup(python, marker)).toBe(true);
    writeFileSync(marker, 'older bundled version');
    expect(needsEnvironmentSetup(python, marker)).toBe(false);
  } finally {rmSync(root, {recursive: true, force: true});}
});

test('real uv setup survives an update and recovers interrupted creation', async () => {
  const uv = Bun.which('uv');
  if (!uv) throw Error('uv is required for the environment integration check');
  const root = mkdtempSync(join(tmpdir(), 'ispy-environment-'));
  const environment = join(root, 'environment');
  const python = join(environment, process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  const run = async (exe: string, args: string[]) => {
    const child = Bun.spawn([exe, ...args], {stdout: 'pipe', stderr: 'pipe'});
    const [exit, stderr] = await Promise.all([child.exited, new Response(child.stderr).text()]);
    if (exit) throw Error(stderr);
  };
  try {
    mkdirSync(environment);
    writeFileSync(join(environment, 'partial-setup'), 'interrupted');
    await ensureEnvironment(uv, environment, python, run);
    await run(python, ['--version']);
    const retained = join(environment, 'installed-dependency-marker');
    writeFileSync(retained, 'retain me');
    await ensureEnvironment(uv, environment, python, run);
    expect(readFileSync(retained, 'utf8')).toBe('retain me');
    await run(python, ['--version']);
  } finally {rmSync(root, {recursive: true, force: true});}
}, 30000);
