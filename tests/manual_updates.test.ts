import {test, expect} from 'bun:test';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';
const code = readFileSync(new URL('../iSpy/web/static/js/updates.js', import.meta.url), 'utf8');
const flush = () => new Promise(resolve => setTimeout(resolve, 0));
function page(statuses: (string | {status: string; message: string})[] = []) {
  const elements: any = {};
  for (const id of ['updates-check', 'updates-apply', 'update-ref', 'updates-message']) elements[id] = {value: '', disabled: id === 'updates-apply', textContent: ''};
  const calls: any[] = [], restarts: string[] = [];
  const fetch = async (url: string, options: any = {}) => {
    calls.push({url, body: options.body && JSON.parse(options.body)});
    const status = url.endsWith('/status') ? statuses.shift() : undefined;
    const body = url.endsWith('/check') ? {ref: 'v3', commit: 'a'.repeat(40), apply_supported: true}
      : url.endsWith('/runtime') ? {runtime_id: 'old-runtime'}
      : typeof status === 'object' ? {...status, busy: false} : {status: status || 'applied', busy: false};
    return {ok: true, json: async () => body};
  };
  runInNewContext(code, {document: {getElementById: (id: string) => elements[id]}, fetch,
    window: {awaitISpyRestart: (id: string) => restarts.push(id)}, Date, setTimeout});
  return {elements, calls, restarts};
}
test('opening Settings reads local status but never checks or applies remotely', async () => {
  const p = page(); await flush();
  expect(p.calls.map(c => c.url)).toEqual(['/api/updates/status']);
  expect(p.elements['updates-apply'].disabled).toBe(true);
});
test('Check selects a candidate; Apply is a separate explicit action', async () => {
  const p = page(); await flush();
  await p.elements['updates-check'].onclick();
  expect(p.calls.filter(c => c.url.endsWith('/apply')).length).toBe(0);
  expect(p.elements['updates-apply'].disabled).toBe(false);
  await p.elements['updates-apply'].onclick();
  expect(p.calls.find(c => c.url.endsWith('/apply')).body).toEqual({commit: 'a'.repeat(40)});
  expect(p.elements['updates-message'].textContent).toBe('Update installed.');
});
test('editing the chosen ref invalidates the previously checked selection', async () => {
  const p = page(); await flush();
  await p.elements['updates-check'].onclick();
  p.elements['update-ref'].value = 'another-ref';
  p.elements['update-ref'].oninput();
  await p.elements['updates-apply'].onclick();
  expect(p.elements['updates-apply'].disabled).toBe(true);
  expect(p.calls.filter(c => c.url.endsWith('/apply')).length).toBe(0);
});

test('a page reopened during startup follows local status to completion without waiting for another restart', async () => {
  const p = page(['trial', 'applied']); await flush();
  expect(p.calls.map(c => c.url)).toEqual(['/api/updates/status', '/api/updates/status']);
  expect(p.elements['updates-message'].textContent).toBe('Update installed.');
  expect(p.elements['updates-check'].disabled).toBe(false);
  expect(p.restarts).toEqual([]);
});

test('a rejected attempt is not described as the previously installed update succeeding', async () => {
  const p = page([{status: 'applied', message: 'Update lacks required application files'}]);
  await flush();
  expect(p.elements['updates-message'].textContent).toBe('Update failed. Update lacks required application files');
  expect(p.elements['updates-message'].textContent).not.toContain('Update installed.');
});
