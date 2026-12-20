import projectAsset from './generated/project.bin' with {type: 'file'};
import uvAsset from './generated/uv.bin' with {type: 'file'};
import manifest from './generated/manifest.json';
import {spawn} from 'node:child_process';
import {mkdirSync, existsSync, readFileSync, writeFileSync, openSync, closeSync, unlinkSync, cpSync, chmodSync, appendFileSync} from 'node:fs';
import {join} from 'node:path';
import {homedir} from 'node:os';
import {createServer} from 'node:net';
import {dataDirectory, digest, extractProject, provisionProject, progressPage, parsePort} from './core';
import {openPopup} from './popup';
import {ensureEnvironment, needsEnvironmentSetup} from './environment';
import {requestShutdown, requestControl, processAlive, terminateChild, waitFor} from './runtime';

const args = process.argv.slice(2);
const option = (key: string) => args.includes(key) ? args[args.indexOf(key) + 1] : undefined;
const windows = process.platform === 'win32';
const data = option('--data-dir') || process.env.ISPY_LAUNCHER_DATA_DIR || dataDirectory();
mkdirSync(data, {recursive: true});
const preferences = join(data, 'launcher-settings.json');
let savedPort = 5800;
try {savedPort = parsePort(JSON.parse(readFileSync(preferences, 'utf8')).port);} catch {}
let port = parsePort(option('--port') || savedPort);
const source = join(data, 'source');
const uv = join(data, windows ? 'uv.exe' : 'uv');
const environment = join(data, 'environment');
const python = windows ? join(environment, 'Scripts', 'python.exe') : join(environment, 'bin', 'python');
const log = join(data, 'launcher.log');
let url = `http://127.0.0.1:${port}`;
const selfTest = args.includes('--self-test');
const smoke = args.includes('--smoke-test');
const headlessControl = args.includes('--headless-control');
const noBrowser = selfTest || smoke || headlessControl || args.includes('--no-browser');
const persistent = headlessControl || !noBrowser;
let popup: ReturnType<typeof openPopup> | undefined;
let setupChild: ReturnType<typeof spawn> | undefined;
let quitting = false;
let managedRuntime = false;
function openBrowser(target: string) {
  if (noBrowser) return;
  const child = windows ? spawn('cmd.exe', ['/d', '/c', 'start', '', target], {windowsHide: true, detached: true, stdio: 'ignore'}) : spawn('/usr/bin/open', [target], {detached: true, stdio: 'ignore'});
  child.on('error', error => appendFileSync(log, `${error}\n`));
  child.unref();
}
async function available() {
  try {
    const response = await fetch(url + '/api/version', {signal: AbortSignal.timeout(1000), cache: 'no-store'});
    return response.ok && typeof (await response.json()).version === 'string';
  } catch {return false;}
}
const lock = join(data, 'launch.lock');
let ownsLock = false;
for (let attempt = 0; attempt < 20 && !ownsLock; attempt++) {
  try {const fd = openSync(lock, 'wx'); writeFileSync(fd, JSON.stringify({pid: process.pid})); closeSync(fd); ownsLock = true;}
  catch {
    try {
      const previous = JSON.parse(readFileSync(lock, 'utf8'));
      try {process.kill(previous.pid, 0);} catch {unlinkSync(lock); continue;}
      if (previous.progress) {
        const endpoint = new URL(previous.progress);
        if (endpoint.protocol !== 'http:' || endpoint.hostname !== '127.0.0.1') throw Error('Invalid launcher address.');
        const response = await fetch(new URL('/show', endpoint), {method: 'POST', headers: {Origin: endpoint.origin, 'Content-Type': 'application/json'}, body: '{}', signal: AbortSignal.timeout(2000)});
        if (response.ok) process.exit(0);
      }
    } catch {}
    await Bun.sleep(500);
  }
}
if (!ownsLock) throw Error('Another iSpy setup is already starting.');
function releaseLock() {if (ownsLock) {try {unlinkSync(lock);} catch {} ownsLock = false;}}
process.on('exit', releaseLock);
let state: {stage: string; port: number; busy: boolean; running: boolean; detail?: string; error?: string; ready?: boolean; url?: string} = {stage: 'Choose your dashboard port.', port, busy: false, running: false};
let task: Promise<void> | null = null;
let vision: ReturnType<typeof spawn> | null = null;
const server = Bun.serve({hostname: '127.0.0.1', port: 0, async fetch(request) {
  const path = new URL(request.url).pathname;
  if (path === '/status') return Response.json({...state, minimized: popup?.isMinimized() ?? false}, {headers: {'Cache-Control': 'no-store'}});
  if (['/start', '/restart', '/stop', '/open', '/show', '/minimize'].includes(path) && request.method === 'POST') {
    if (request.headers.get('origin') !== server.url.origin || !request.headers.get('content-type')?.includes('application/json')) return new Response('Forbidden', {status: 403});
    if (path === '/show') {popup?.show(); return Response.json({ok: true});}
    if (path === '/minimize') {popup?.minimize(); return Response.json({ok: true});}
    if (path === '/open') {if (state.running) openBrowser(url); return Response.json({ok: true});}
    if (path === '/stop') {setTimeout(() => void stopApplication(), 100); return Response.json({ok: true});}
    if (task || quitting) return Response.json({error: 'An iSpy operation is already in progress.'}, {status: 409});
    try {
      if (path === '/restart') {
        if (!state.running) return Response.json({error: 'iSpy is not running.'}, {status: 409});
        start(true);
      } else {
        if (state.running) return Response.json({error: 'iSpy is already running.'}, {status: 409});
        const input = await request.json();
        port = parsePort(input.port);
        url = `http://127.0.0.1:${port}`;
        start();
      }
      return Response.json({ok: true});
    } catch (error) {return Response.json({error: String(error.message || error)}, {status: 400});}
  }
  return new Response(progressPage(), {headers: {'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store'}});
}});
writeFileSync(lock, JSON.stringify({pid: process.pid, progress: server.url.href}));
if (!noBrowser) popup = openPopup(server.url.href, () => void stopApplication());
function stage(message: string) {state = {...state, stage: message, port, busy: true, error: undefined, detail: undefined}; appendFileSync(log, `\n${new Date().toISOString()} ${message}\n`);}
function controlPort(): number | undefined {
  try {const value = JSON.parse(readFileSync(join(source, 'Outputs', 'service_state.json'), 'utf8')).control_port; return Number.isInteger(value) && value > 0 && value <= 65535 ? value : undefined;} catch {return undefined;}
}
function supervisorPort(): number | undefined {
  try {
    const state = JSON.parse(readFileSync(join(source, '.ispy-run', 'supervisor_state.json'), 'utf8'));
    if (vision && state.supervisor_pid !== vision.pid) return;
    if (!processAlive(state.supervisor_pid)) return;
    return Number.isInteger(state.control_port) && state.control_port > 0 && state.control_port <= 65535 ? state.control_port : undefined;
  } catch {return;}
}
async function stopRuntime() {
  if (!managedRuntime && !vision) return;
  const control = controlPort();
  const supervisor = supervisorPort();
  if (supervisor) {
    const pid = JSON.parse(readFileSync(join(source, '.ispy-run', 'supervisor_state.json'), 'utf8')).supervisor_pid;
    await requestShutdown(supervisor);
    if (!await waitFor(() => !processAlive(pid) && !controlPort(), 20000)) throw Error('iSpy has not stopped. Try Stop again.');
  } else if (control && (state.running || await available())) {
    try {await requestShutdown(control);} catch (error) {appendFileSync(log, `Shutdown: ${error}\n`);}
    if (await waitFor(async () => !await available() && !controlPort(), 15000)) {
      if (vision) await waitFor(() => vision?.exitCode !== null, 2500);
    }
  }
  await terminateChild(vision);
  if (await available()) throw Error('iSpy has not fully stopped. Try Stop again.');
  vision = null;
  managedRuntime = false;
  state = {...state, running: false, ready: false};
}
async function stopApplication() {
  if (quitting) return;
  quitting = true;
  stage('Stopping iSpy…');
  try {
    await terminateChild(setupChild);
    await stopRuntime();
    if (task) await Promise.race([task, Bun.sleep(5000)]);
    await terminateChild(setupChild);
    await terminateChild(vision);
    releaseLock();
    popup?.close();
    server.stop(true);
    process.exit(0);
  } catch (error) {
    quitting = false;
    state = {...state, busy: false, error: String(error.message || error)};
    popup?.show();
  }
}
process.on('SIGTERM', () => void stopApplication());
process.on('SIGINT', () => void stopApplication());
function environmentVariables() {return {...process.env, VIRTUAL_ENV: environment, ISPY_WEB_HOST: '127.0.0.1', ISPY_WEB_PORT: String(port), PYTHONUNBUFFERED: '1', UV_NO_PROGRESS: '1'};}
async function run(executable: string, arguments_: string[]) {
  if (quitting) throw Error('Setup was cancelled.');
  await new Promise<void>((resolve, reject) => {
    const child = setupChild = spawn(executable, arguments_, {cwd: source, env: environmentVariables(), detached: true, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe']});
    const output = (bytes: Buffer) => {appendFileSync(log, bytes); state.detail = bytes.toString('utf8').trim().split(/\r?\n/).filter(Boolean).at(-1)?.slice(-250);};
    child.stdout?.on('data', output);
    child.stderr?.on('data', output);
    child.on('error', reject);
    child.on('close', code => {setupChild = undefined; code === 0 ? resolve() : reject(Error(`Setup step exited with code ${code}. Details: ${log}`));});
  });
}
async function installAndStart() {
  if (!selfTest) {
    if (await available()) {
      writeFileSync(preferences, JSON.stringify({port}));
      savedPort = port;
      if (!controlPort()) throw Error('iSpy is running elsewhere. Stop it in its original launcher, then retry.');
      managedRuntime = true;
      state = {stage: 'iSpy is running.', port, busy: false, running: true, ready: true, url};
      openBrowser(url);
      console.log(JSON.stringify({ready: true, reused: true, url}));
      return;
    }
    if (savedPort !== port) {
      try {
        const previous = await fetch(`http://127.0.0.1:${savedPort}/api/version`, {signal: AbortSignal.timeout(700), cache: 'no-store'});
        if (previous.ok && typeof (await previous.json()).version === 'string') throw Error(`iSpy is already running on port ${savedPort}. Use that port, or stop the running iSpy before changing it.`);
      } catch (error) {if (String(error.message).startsWith('iSpy is already running')) throw error;}
    }
    await new Promise<void>((resolve, reject) => {
      const probe = createServer();
      probe.once('error', () => reject(Error(`Port ${port} is in use. Choose another dashboard port.`)));
      probe.listen(port, '127.0.0.1', () => probe.close(() => resolve()));
    });
    writeFileSync(preferences, JSON.stringify({port}));
    savedPort = port;
  }
  stage('Preparing iSpy…');
  const payload = new Uint8Array(await Bun.file(projectAsset).arrayBuffer());
  if (selfTest) extractProject(payload, manifest.projectSha256, source);
  else provisionProject(payload, manifest.projectSha256, source);
  const marker = join(data, 'installed-version');
  if (selfTest || needsEnvironmentSetup(python, marker)) {
    const uvBytes = new Uint8Array(await Bun.file(uvAsset).arrayBuffer());
    if (digest(uvBytes) !== manifest.uvSha256) throw Error('The bundled Python installer failed its integrity check.');
    writeFileSync(uv, uvBytes);
    if (!windows) chmodSync(uv, 0o755);
    await run(uv, ['--version']);
    if (selfTest) {console.log(JSON.stringify({selfTest: 'passed', platform: process.platform, arch: process.arch, sourceVersion: manifest.commit})); return;}
    stage('Setting up Python…');
    await ensureEnvironment(uv, environment, python, run);
    if (windows) {
      stage('Installing the vision runtime…');
      await run(uv, ['pip', 'install', '--python', python, 'torch', '--index-url', 'https://download.pytorch.org/whl/cpu']);
    }
    stage('Installing libraries. This may take several minutes…');
    await run(uv, ['pip', 'install', '--python', python, '-e', source]);
    writeFileSync(marker, manifest.projectSha256);
  }
  const config = join(source, 'Config', 'config.json');
  const previous = join(homedir(), 'Applications', 'iSpy-FRC');
  if (!existsSync(config) && !smoke && existsSync(join(previous, 'Config', 'config.json'))) {
    stage('Copying camera settings and models…');
    mkdirSync(join(source, 'Config'), {recursive: true});
    cpSync(join(previous, 'Config', 'config.json'), config, {force: false});
    if (existsSync(join(previous, 'YoloModels'))) cpSync(join(previous, 'YoloModels'), join(source, 'YoloModels'), {recursive: true, force: false});
  }
  if (!existsSync(config)) {
    stage('Setting up models and cameras…');
    await run(python, ['-m', 'iSpy.cli', 'setup']);
  }
  if (smoke || args.includes('--static-camera')) {
    const settings = JSON.parse(readFileSync(config, 'utf8'));
    for (const camera of Object.values(settings.camera_configs) as any[]) {
      camera.source = join(source, 'iSpy', 'assets', 'camera_not_found.png');
      camera.camera_type = 'opencv';
    }
    settings.rollback = {...settings.rollback, enabled: false};
    settings.debug_mode = false;
    writeFileSync(config, JSON.stringify(settings, null, 2));
  }
  stage('Starting iSpy…');
  if (quitting) throw Error('Setup was cancelled.');
  if (!existsSync(join(source, 'iSpy', 'supervisor', '__main__.py'))) throw Error('This installation lacks the supervisor. Install a compatible iSpy version.');
  const fd = openSync(log, 'a');
  vision = spawn(python, ['-m', 'iSpy.supervisor', '--start', '--host', '127.0.0.1', '--port', String(port)], {cwd: source, env: environmentVariables(), detached: true, windowsHide: true, stdio: ['ignore', fd, fd]});
  managedRuntime = true;
  closeSync(fd);
  let exited = false;
  let spawnError: Error | null = null;
  vision.on('error', error => {exited = true; spawnError = error;});
  vision.on('exit', () => {exited = true;});
  for (let attempt = 0; attempt < 120; attempt++) {
    if (exited) throw spawnError || Error(`iSpy stopped during startup. Details: ${log}`);
    if (await available() && controlPort()) {
      state = {stage: 'iSpy is running.', port, busy: false, running: true, ready: true, url};
      console.log(JSON.stringify({ready: true, url, dataDirectory: data}));
      if (smoke) await stopRuntime();
      else {openBrowser(url); if (!persistent) vision.unref();}
      return;
    }
    await Bun.sleep(1000);
  }
  vision.kill('SIGTERM');
  throw Error(`The dashboard did not start. Details: ${log}`);
}
function start(restart = false) {
  stage(restart ? 'Restarting iSpy…' : 'Starting…');
  task = (async () => {
    const supervisor = restart && supervisorPort();
    if (supervisor) {
      const previous = await (await fetch(url + '/api/runtime', {signal: AbortSignal.timeout(2000), cache: 'no-store'})).json();
      await requestControl(supervisor, 'RESTART');
      const ready = await waitFor(async () => {
        try {
          const response = await fetch(url + '/api/runtime', {signal: AbortSignal.timeout(1000), cache: 'no-store'});
          const runtime = await response.json();
          return response.ok && !!runtime.runtime_id && runtime.runtime_id !== previous.runtime_id && !!controlPort();
        } catch {return false;}
      }, 120000);
      if (!ready) throw Error('Restart timed out. Check the launcher log.');
      state = {stage: 'iSpy is running.', port, busy: false, running: true, ready: true, url};
    } else {
      if (restart) await stopRuntime();
      await installAndStart();
    }
  })().then(() => {
    task = null;
    if (!persistent) {releaseLock(); server.stop(true); process.exit(0);}
  }).catch(error => {
    if (quitting) {task = null; return;}
    appendFileSync(log, `\n${error.stack || error}\n`);
    state = {...state, stage: 'iSpy could not start.', port, busy: false, error: String(error.message || error)};
    task = null;
    if (!persistent) {console.error(error); releaseLock(); server.stop(true); process.exit(1);}
  });
}
let missedHealthChecks = 0;
let monitoring = false;
if (persistent) setInterval(async () => {
  if (monitoring || task || quitting || !state.running) return;
  monitoring = true;
  try {
    if (await available() || supervisorPort()) missedHealthChecks = 0;
    else if (++missedHealthChecks >= 10) {
      state = {...state, running: false, ready: false, busy: false, error: 'iSpy stopped. Click Start to run it again.'};
      missedHealthChecks = 0;
      popup?.show();
    }
  } finally {monitoring = false;}
}, 1500);
if (noBrowser) start();
