import {test, expect} from 'bun:test';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';

const code = readFileSync(new URL('../iSpy/web/static/js/connection.js', import.meta.url), 'utf8');
const flush = () => new Promise(resolve => setTimeout(resolve, 0));
const response = (data: object, ok = true, status = ok ? 200 : 500) => ({ok, status, json: async () => data});

function setup(fetch: Function, source = code) {
  const timers = new Map<number, Function>();
  let timerId = 0;
  const overlays: any[] = [];
  const image = {src: 'http://localhost:5800/video/default_cam'};
  const noop = () => {};

  function makeClassList() {
    const values = new Set<string>();
    return {
      add: (s: string) => values.add(s),
      remove: (s: string) => values.delete(s),
      contains: (s: string) => values.has(s),
      toggle: (s: string) => {
        if (values.has(s)) { values.delete(s); return false; }
        values.add(s); return true;
      },
    };
  }

  const control = {
    id: 'ispy-control',
    dataset: {},
    classList: makeClassList(),
    setAttribute: noop,
    querySelectorAll: (sel: string) => (sel === '[data-ispy-control-action]' ? controlButtons : []),
    contains: () => false,
  };

  const controlButtons = ['stop', 'restart'].map((action) => {
    const attrs: Record<string, string> = {
      'data-ispy-control-action': action,
      'aria-label': action === 'stop' ? 'Stop iSpy' : 'Restart iSpy',
      title: action === 'stop' ? 'Stop iSpy' : 'Restart iSpy',
    };
    return {
      disabled: false,
      getAttribute: (a: string) => attrs[a] ?? null,
      setAttribute: (a: string, value: string) => { attrs[a] = String(value); },
      querySelector: () => null,
      addEventListener: noop,
    };
  });

  const toggle = {setAttribute: noop, addEventListener: noop};

  const window: any = {
    dispatchEvent: () => {},
    confirm: () => true,
    showToast: (message: string) => { window.__toasts.push(message); },
    __toasts: [],
  };

  const document: any = {
    readyState: 'complete',
    body: {classList: makeClassList(), appendChild: (node: any) => overlays.push(node)},
    createElement: () => {
      const title = {textContent: ''};
      const subtitle = {textContent: '', innerHTML: ''};
      const node: any = {
        classList: makeClassList(), setAttribute: noop, innerHTML: '', className: '', remove: noop,
        querySelector: (sel: string) => {
          if (sel === '.conn-overlay-title') return title;
          if (sel === '.conn-overlay-subtitle') return subtitle;
          return null;
        },
        __title: title,
        __subtitle: subtitle,
      };
      node.remove = function () {
        const index = overlays.indexOf(node);
        if (index >= 0) overlays.splice(index, 1);
      };
      return node;
    },
    querySelectorAll: (sel: string) => {
      if (sel === '.conn-overlay') return [...overlays];
      if (sel === '#ispy-control') return [control];
      if (sel === '[data-ispy-control-action]') return controlButtons;
      if (sel === 'img') return [image];
      return [];
    },
    querySelector: (sel: string) => {
      if (sel.startsWith('[data-ispy-control-action="')) {
        const action = sel.slice(sel.indexOf('"') + 1, sel.lastIndexOf('"'));
        return controlButtons.find(b => b.getAttribute('data-ispy-control-action') === action) || null;
      }
      return null;
    },
    getElementById: (id: string) => (id === 'ispy-control' ? control : id === 'ispy-control-toggle' ? toggle : null),
    addEventListener: () => {},
  };

  const context = {
    window,
    document,
    location: {href: 'http://localhost:5800/cameras', origin: 'http://localhost:5800'},
    URL,
    Date,
    Event,
    CustomEvent,
    AbortSignal,
    fetch,
    setTimeout: (callback: Function) => { timers.set(++timerId, callback); return timerId; },
    clearTimeout: (id: number) => timers.delete(id),
    console,
  };
  runInNewContext(source, context);
  return {
    window,
    document,
    control,
    controlButtons,
    toggle,
    image,
    overlays,
    timers,
    async retry() {
      const [id, callback] = [...timers][0];
      if (!id) return;
      timers.delete(id);
      callback();
      await flush();
    },
  };
}

test('the base template renders the circular control', () => {
  const template = readFileSync(new URL('../iSpy/web/templates/base.html', import.meta.url), 'utf8');
  expect(template).toContain('id="ispy-control"');
  expect(template).toContain('id="ispy-control-toggle"');
  expect(template).toContain('data-ispy-control-action="stop"');
  expect(template).toContain('data-ispy-control-action="restart"');
  expect(template).toContain('aria-label="Stop iSpy" title="Stop iSpy"');
  expect(template).toContain('aria-label="Restart iSpy" title="Restart iSpy"');
  expect(template).not.toContain('data-control-label');
  expect(template).not.toContain('restartISpy');
  expect(template).not.toContain('.sidebar-bottom');
});

test('connection.js wires the circular control handlers', () => {
  expect(code).toContain('window.ispyControlAction = controlAction');
  expect(code).toContain('async function controlAction(action)');
  expect(code).toContain('function resetControl()');
  expect(code).toContain('function initControl()');
  expect(code).toContain('function isSupervised()');
  expect(code).toContain('ispy:supervisor');
});

test('detecting a supervisor marks the control as supervised', async () => {
  const s = setup(async (url: string) => {
    expect(url).toBe('/api/supervisor/detect');
    return response({managed: true, detected: true});
  });
  await s.window.ispyDetectSupervisor();
  expect(s.control.dataset.supervised).toBe('true');
  expect(s.window.ispySupervisorState.detected).toBe(true);
});

test('an unsupervised process keeps the control unsupervised', async () => {
  const s = setup(async () => response({managed: false, detected: false}));
  await s.window.ispyDetectSupervisor();
  expect(s.control.dataset.supervised).toBe('false');
  expect(s.window.ispySupervisorState.detected).toBe(false);
});

test('failed supervisor detection leaves the control unchanged', async () => {
  const s = setup(async () => response({error: 'Unavailable'}, false, 503));
  await expect(s.window.ispyDetectSupervisor()).rejects.toThrow('HTTP 503');
  expect(s.control.dataset.supervised).toBeUndefined();
});

test('connection overlay title-cases every word and keeps iSpy casing', () => {
  const s = setup(() => new Promise(() => {}));
  s.window.connLost('iSpy is booting', 'loading vision pipelines', 'supervisor');
  expect(s.overlays[0].__title.textContent).toBe('iSpy Is Booting');
  expect(s.overlays[0].__subtitle.textContent).toBe('Loading Vision Pipelines');
  s.window.connLost('waiting for connection', 'the web ui will return shortly.', 'supervisor');
  expect(s.overlays[0].__title.textContent).toBe('Waiting For Connection');
  expect(s.overlays[0].__subtitle.textContent).toBe('The Web UI Will Return Shortly.');
});

test('a healthy tracker clears an overlay raised by another tracker', () => {
  const s = setup(() => new Promise(() => {}));
  const a = s.window.connTracker();
  const b = s.window.connTracker();
  a.fail(); a.fail();
  expect(s.document.body.classList.contains('connection-lost')).toBe(true);
  b.ok();
  expect(s.document.body.classList.contains('connection-lost')).toBe(false);
});

test('a healthy tracker does not hide a supervisor outage overlay', () => {
  const s = setup(() => new Promise(() => {}));
  s.window.connLost('iSpy is restarting', 'Waiting for the supervisor...', 'supervisor');
  const tracker = s.window.connTracker();
  tracker.fail(); tracker.fail();
  tracker.ok();
  expect(s.document.body.classList.contains('connection-lost')).toBe(true);
  s.window.connOk('supervisor');
  expect(s.document.body.classList.contains('connection-lost')).toBe(false);
});

test('server recovery clears the overlay and reconnects video without page activity', async () => {
  const s = setup(async () => response({runtime_id: 'running', restarting: false}));
  s.window.connLost();
  await flush();
  expect(s.document.body.classList.contains('connection-lost')).toBe(false);
  expect(s.image.src).toContain('_reconnect=');
  expect(s.timers.size).toBe(0);
  expect(s.overlays.length).toBe(0);
});

test('unsupervised stop posts to /api/stop and stays pending until a runtime returns', async () => {
  const urls: string[] = [];
  const s = setup(async (url: string) => {
    urls.push(url);
    if (url === '/api/runtime') return response({runtime_id: 'rt-1', restarting: false});
    return response({success: true});
  });
  await s.window.ispyControlAction('stop');
  expect(urls[0]).toBe('/api/stop');
  expect(s.controlButtons[0].disabled).toBe(true);
  const pending = s.controlButtons[0].getAttribute('title');
  expect(pending).toBe('Stopping...');
  expect(s.controlButtons[0].getAttribute('aria-label')).toBe('Stopping...');
  for (let i = 0; i < 5; i++) await flush();
  expect(s.controlButtons[0].disabled).toBe(false);
  expect(s.controlButtons[0].getAttribute('title')).toBe('Stop iSpy');
  expect(s.controlButtons[0].getAttribute('aria-label')).toBe('Stop iSpy');
});

test('a supervised stop posts to the supervisor control channel', async () => {
  const urls: string[] = [];
  const s = setup(async (url: string) => {
    urls.push(url);
    if (url === '/api/supervisor/detect') return response({managed: true, detected: true});
    if (url === '/api/runtime') return response({runtime_id: 'rt-1', restarting: false});
    return response({success: true});
  });
  await s.window.ispyDetectSupervisor();
  await s.window.ispyControlAction('stop');
  expect(urls[0]).toBe('/api/supervisor/detect');
  expect(urls).toContain('/api/supervisor/stop');
  expect(s.controlButtons[0].disabled).toBe(true);
});

test('unsupervised restart posts to /api/restart and waits for the new runtime', async () => {
  const urls: string[] = [];
  let runtime = 'old';
  const s = setup(async (url: string) => {
    urls.push(url);
    if (url === '/api/runtime') return response({runtime_id: runtime, restarting: false});
    return response({success: true, runtime_id: 'rt-9'});
  });
  await s.window.ispyControlAction('restart');
  expect(urls[0]).toBe('/api/restart');
  expect(s.controlButtons[1].disabled).toBe(true);
  expect(s.controlButtons[1].getAttribute('title')).toBe('Restarting...');
  expect(s.controlButtons[1].getAttribute('aria-label')).toBe('Restarting...');
  runtime = 'rt-10';
  for (let i = 0; i < 5; i++) await flush();
  expect(s.controlButtons[1].disabled).toBe(false);
  expect(s.controlButtons[1].getAttribute('title')).toBe('Restart iSpy');
  expect(s.controlButtons[1].getAttribute('aria-label')).toBe('Restart iSpy');
});

test('rejected control action restores the button and shows a toast', async () => {
  const s = setup(async () => response({error: 'Still starting'}, false));
  await s.window.ispyControlAction('stop');
  expect(s.controlButtons[0].disabled).toBe(false);
  expect(s.controlButtons[0].getAttribute('title')).toBe('Stop iSpy');
  expect(s.window.__toasts.length).toBe(1);
});

test('failed recovery retries once and malformed responses cannot clear the overlay', async () => {
  let calls = 0;
  const s = setup(async () => {calls++; return response({});});
  s.window.connLost(); s.window.connLost();
  await flush();
  expect(calls).toBe(1);
  expect(s.timers.size).toBe(1);
  expect(s.document.body.classList.contains('connection-lost')).toBe(true);
  await s.retry(); expect(calls).toBe(2);
});
