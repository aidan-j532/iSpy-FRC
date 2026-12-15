import {existsSync} from 'node:fs';

export function needsEnvironmentSetup(python: string, marker: string) {
  return !existsSync(python) || !existsSync(marker);
}

/** Payload updates need refreshed dependencies, not a new virtual environment. */
export async function ensureEnvironment(
  uv: string, environment: string, python: string,
  run: (executable: string, args: string[]) => Promise<unknown>,
) {
  if (existsSync(python)) return;
  // An interrupted first setup may have left a directory without Python.
  await run(uv, ['venv', '--allow-existing', '--seed', '--python', '3.12', environment]);
}
