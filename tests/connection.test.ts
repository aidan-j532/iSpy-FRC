import {test, expect} from 'bun:test';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';

const code = readFileSync(new URL('../iSpy/web/static/js/connection.js', import.meta.url), 'utf8');
const flush = () => new Promise(resolve => setTimeout(resolve, 0));
const response = (data: object, ok = true, status = ok ? 200 : 500) => ({ok, status, json: async () => data});
function setup(fetch: Function, source = code) {
  const classes = () => {
    const values = new Set<string>();
    return {add: (s: string) => values.add(s), remove: (s: string) => values.delete(s), contains: (s: string) => values.has(s)};
  };
  const timers = new Map<number, Function>();
  let timerId = 0;
  const overlays: any[] = [];
  const body = {classList: classes(), appendChild(node: any) {overlays.push(node);}};
  const image = {src: 'http://localhost:5800/video/default_cam'};
  const sidebar = {hidden: false};
  const window: any = {dispatchEvent() {}};
  const context = {window, document: {body, createElement: () => {const node = {classList: classes(), setAttribute() {}, innerHTML: '', remove() {overlays.splice(overlays.indexOf(node), 1);}}; return node;}, querySelectorAll: (selector: string) => selector === '.conn-overlay' ? [...overlays] : selector === '.sidebar-bottom' ? [sidebar] : [image]},
    location: {href: 'http://localhost:5800/cameras', origin: 'http://localhost:5800'}, URL, Date, Event, CustomEvent, AbortSignal, fetch,
    setTimeout: (callback: Function) => {timers.set(++timerId, callback); return timerId;}, clearTimeout: (id: number) => timers.delete(id), showToast() {}};
  runInNewContext(source, context);
  return {window, body, timers, image, sidebar, overlays, async retry() {const [id, callback] = [...timers][0]; timers.delete(id); callback(); await flush();}};
}

test('the base template loads the handler called by its Restart button', () => {
  const template = readFileSync(new URL('../iSpy/web/templates/base.html', import.meta.url), 'utf8');
  const scripts = [...template.matchAll(/<script\b[^>]*>[\s\S]*?<\/script>/g)]
    .map(match => match[0]).filter(script => script.includes('src=') && script.includes('js/connection.js'));
  expect(scripts.length).toBe(1);
  expect(template).toContain('onclick="restartISpy(this)"');
  const page = setup(() => new Promise(() => {}), scripts.length ? code : '');
  expect(typeof page.window.restartISpy).toBe('function');
});

test('detecting a supervisor hides the sidebar restart button', async () => {
  const s = setup(async (url: string) => {
    expect(url).toBe('/api/supervisor/detect');
    return response({managed: true, detected: true});
  });
  await s.window.ispyDetectSupervisor();
  expect(s.sidebar.hidden).toBe(true);
  expect(s.window.ispySupervisorState.detected).toBe(true);
});

test('an unsupervised process keeps the sidebar restart button visible', async () => {
  const s = setup(async () => response({managed: false, detected: false}));
  await s.window.ispyDetectSupervisor();
  expect(s.sidebar.hidden).toBe(false);
  expect(s.window.ispySupervisorState.detected).toBe(false);
});

test('failed supervisor detection leaves sidebar visibility unchanged', async () => {
  const s = setup(async () => response({error: 'Unavailable'}, false, 503));
  s.sidebar.hidden = true;
  await expect(s.window.ispyDetectSupervisor()).rejects.toThrow('HTTP 503');
  expect(s.sidebar.hidden).toBe(true);
});

test('a healthy tracker clears an overlay raised by another tracker', () => {
  const s = setup(() => new Promise(() => {}));
  const a = s.window.connTracker();
  const b = s.window.connTracker();
  a.fail(); a.fail();
  expect(s.body.classList.contains('connection-lost')).toBe(true);
  b.ok();
  expect(s.body.classList.contains('connection-lost')).toBe(false);
});

test('a healthy tracker does not hide a supervisor outage overlay', () => {
  const s = setup(() => new Promise(() => {}));
  s.window.connLost('iSpy is restarting', 'Waiting for the supervisor...', 'supervisor');
  const tracker = s.window.connTracker();
  tracker.fail(); tracker.fail();
  tracker.ok();
  expect(s.body.classList.contains('connection-lost')).toBe(true);
  s.window.connOk('supervisor');
  expect(s.body.classList.contains('connection-lost')).toBe(false);
});

test('server recovery clears the overlay and reconnects video without page activity', async () => {
  const s = setup(async () => response({runtime_id: 'running', restarting: false}));
  s.window.connLost();
  await flush();
  expect(s.body.classList.contains('connection-lost')).toBe(false);
  expect(s.image.src).toContain('_reconnect=');
  expect(s.timers.size).toBe(0);
  expect(s.overlays.length).toBe(0);
});

test('restart waits for a new runtime, rejecting old SSE successes and duplicate clicks', async () => {
  let runtime = 'old'; let posts = 0;
  const s = setup(async (url: string) => {
    if (url === '/api/restart') {posts++; return response({runtime_id: 'old'});}
    return response({runtime_id: runtime, restarting: false});
  });
  const button = {disabled: false, textContent: 'Restart iSpy'};
  await s.window.restartISpy(button); await flush();
  s.window.connOk();
  await s.window.restartISpy(button);
  expect(posts).toBe(1);
  expect(s.body.classList.contains('connection-lost')).toBe(true);
  runtime = 'new'; await s.retry();
  expect(s.body.classList.contains('connection-lost')).toBe(false);
  expect(button.disabled).toBe(false);
});

test('failed recovery retries once and malformed responses cannot clear the overlay', async () => {
  let calls = 0;
  const s = setup(async () => {calls++; return response({});});
  s.window.connLost(); s.window.connLost();
  await flush();
  expect(calls).toBe(1);
  expect(s.timers.size).toBe(1);
  expect(s.body.classList.contains('connection-lost')).toBe(true);
  await s.retry(); expect(calls).toBe(2);
});

test('rejected restart restores the button without claiming it is restarting', async () => {
  const s = setup(async () => response({error: 'Still starting'}, false));
  const button = {disabled: false, textContent: 'Restart iSpy'};
  await s.window.restartISpy(button);
  expect(button.disabled).toBe(false);
  expect(s.body.classList.contains('connection-lost')).toBe(false);
});
