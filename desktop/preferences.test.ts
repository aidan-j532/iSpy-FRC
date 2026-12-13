import {test, expect} from 'bun:test';
import {mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {readPreferences, writePreferences} from './preferences';

test('automatic update opt-out survives saving a port and reloading preferences', () => {
  const directory = mkdtempSync(join(tmpdir(), 'ispy-preferences-'));
  const path = join(directory, 'launcher-settings.json');
  try {
    expect(readPreferences(path)).toEqual({port: 5800, autoUpdate: true});
    writePreferences(path, {port: 5100, autoUpdate: false});
    writePreferences(path, {...readPreferences(path), port: 5811});
    expect(readPreferences(path)).toEqual({port: 5811, autoUpdate: false});
    writeFileSync(path, JSON.stringify({port: 'invalid', autoUpdate: false}));
    expect(readPreferences(path)).toEqual({port: 5800, autoUpdate: false});
  } finally {rmSync(directory, {recursive: true, force: true});}
});
