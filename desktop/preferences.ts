import {readFileSync, writeFileSync} from 'node:fs';
import {parsePort} from './core';

export type LauncherPreferences = {port: number; autoUpdate: boolean};
export function readPreferences(path: string): LauncherPreferences {
  let value: any = {};
  try {value = JSON.parse(readFileSync(path, 'utf8'));} catch {}
  let port = 5800;
  try {port = parsePort(value.port);} catch {}
  return {port, autoUpdate: value.autoUpdate !== false};
}
export function writePreferences(path: string, settings: LauncherPreferences) {
  writeFileSync(path, JSON.stringify({port: parsePort(settings.port), autoUpdate: settings.autoUpdate}));
}
