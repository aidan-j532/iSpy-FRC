import projectAsset from './generated/project.bin' with {type: 'file'};
import uvAsset from './generated/uv.bin' with {type: 'file'};
import manifest from './generated/manifest.json';
import {spawn} from 'node:child_process';
import {mkdirSync, existsSync, readFileSync, writeFileSync, openSync, closeSync, unlinkSync, cpSync, chmodSync, appendFileSync} from 'node:fs';
import {join} from 'node:path';
import {homedir} from 'node:os';
import {createServer} from 'node:net';
import {dataDirectory, digest, progressPage, parsePort} from './core';
import {openPopup} from './popup';
import {ensureEnvironment} from './environment';
import {requestShutdown, terminateChild, waitFor} from './runtime';
import {latestVersion, savedVersion, installVersion, type ProjectVersion} from './updates';
import {readPreferences, writePreferences} from './preferences';

const args = process.argv.slice(2);
const option = (key: string) => args.includes(key) ? args[args.indexOf(key) + 1] : undefined;
const windows = process.platform === 'win32';
const data = option('--data-dir') || process.env.ISPY_LAUNCHER_DATA_DIR || dataDirectory();
mkdirSync(data, {recursive: true});
const preferences = join(data, 'launcher-settings.json');
const savedPreferences = readPreferences(preferences);
let savedPort = savedPreferences.port;
let autoUpdate = savedPreferences.autoUpdate;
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
let selectedVersion: ProjectVersion | undefined;
let codeUpdate: ReturnType<typeof installVersion>;
function savePreferences() {writePreferences(preferences, {port, autoUpdate});}
async function prepareUpdates() {
  if (selectedVersion) return selectedVersion;
  stage(autoUpdate ? 'Checking GitHub for updates…' : 'Using local application files…');
  const bytes = new Uint8Array(await Bun.file(projectAsset).arrayBuffer());
  const bundled = {bytes, commit: manifest.commit, sha256: manifest.projectSha256};
  const localMode = !autoUpdate && !selfTest && !smoke;
  selectedVersion = localMode
    ? {...(savedVersion(data) || bundled), note: 'Automatic updates are off. Local source files will not be replaced.'}
    : selfTest || smoke ? bundled : await latestVersion(data, bundled);
  state = {...state, updateNote: selectedVersion.note, sourceVersion: localMode ? 'local' : selectedVersion.commit};
  appendFileSync(log, `Source ${selectedVersion.commit}: ${selectedVersion.note || 'bundled self-test'}\n`);
  return selectedVersion;
}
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
let state: {stage: string; port: number; busy: boolean; running: boolean; detail?: string; error?: string; ready?: boolean; url?: string; updateNote?: string; sourceVersion?: string} = {stage: 'Choose your dashboard port.', port, busy: false, running: false};
let task: Promise<void> | null = null;
let vision: ReturnType<typeof spawn> | null = null;
const server = Bun.serve({hostname: '127.0.0.1', port: 0, async fetch(request) {
  const path = new URL(request.url).pathname;
  if (path === '/status') return Response.json({...state, autoUpdate, sourcePath: source, minimized: popup?.isMinimized() ?? false}, {headers: {'Cache-Control': 'no-store'}});
  if (['/start', '/restart', '/stop', '/open', '/show', '/minimize', '/settings'].includes(path) && request.method === 'POST') {
    if (request.headers.get('origin') !== server.url.origin || !request.headers.get('content-type')?.includes('application/json')) return new Response('Forbidden', {status: 403});
    if (path === '/show') {popup?.show(); checkOnReopen(); return Response.json({ok: true});}
    if (path === '/minimize') {popup?.minimize(); return Response.json({ok: true});}
    if (path === '/open') {if (state.running) openBrowser(url); return Response.json({ok: true});}
    if (path === '/stop') {setTimeout(() => void stopApplication(), 100); return Response.json({ok: true});}
    if (task || quitting) return Response.json({error: 'An iSpy operation is already in progress.'}, {status: 409});
    try {
      if (path === '/settings') {
        const input = await request.json();
        if (typeof input.autoUpdate !== 'boolean') throw Error('Automatic updates must be on or off.');
        autoUpdate = input.autoUpdate;
        savePreferences(); selectedVersion = undefined;
        state = {...state, sourceVersion: autoUpdate ? undefined : 'local', updateNote: autoUpdate
          ? 'Automatic updates are on. GitHub will be checked on the next Start or Restart.'
          : 'Automatic updates are off. Local source files will not be replaced.'};
        return Response.json({ok: true});
      }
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
if (!noBrowser) popup = openPopup(server.url.href, () => void stopApplication(), () => {if (state.running) checkOnReopen();});
function checkOnReopen() {
  if (task || quitting) return;
  selectedVersion = undefined;
  if (state.running) {start(false, true); return;}
  task = prepareUpdates().then(() => {
    state = {...state, stage: 'Choose your dashboard port.', busy: false};
    task = null;
  }).catch(error => {
    state = {...state, busy: false, error: String(error.message || error)};
    task = null;
  });
}
function stage(message: string) {state = {...state, stage: message, port, busy: true, error: undefined, detail: undefined}; appendFileSync(log, `\n${new Date().toISOString()} ${message}\n`);}
function controlPort(): number | undefined {
  try {const value = JSON.parse(readFileSync(join(source, 'Outputs', 'service_state.json'), 'utf8')).control_port; return Number.isInteger(value) && value > 0 && value <= 65535 ? value : undefined;} catch {return undefined;}
}
async function stopRuntime() {
  if (!managedRuntime && !vision) return;
  const control = controlPort();
  if (control && (state.running || await available())) {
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
async function installAndStart(openDashboard = true) {
  const version = await prepareUpdates();
  if (!selfTest) {
    if (await available()) {
      savePreferences();
      savedPort = port;
      if (!controlPort()) throw Error('This iSpy is already running outside this launcher. Stop it in its original launcher, then try again.');
      managedRuntime = true;
      if (autoUpdate && savedVersion(data)?.commit !== version.commit) {
        stage('Applying the latest GitHub version…');
        await stopRuntime();
      } else {
        state = {...state, stage: 'iSpy is running.', port, busy: false, running: true, ready: true, url};
        if (openDashboard) openBrowser(url);
        console.log(JSON.stringify({ready: true, reused: true, url}));
        return;
      }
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
    savePreferences();
    savedPort = port;
  }
  stage('Preparing the application…');
  codeUpdate = installVersion(data, source, version, autoUpdate || selfTest || smoke);
  const uvBytes = new Uint8Array(await Bun.file(uvAsset).arrayBuffer());
  if (digest(uvBytes) !== manifest.uvSha256) throw Error('The bundled Python installer failed its integrity check.');
  writeFileSync(uv, uvBytes);
  if (!windows) chmodSync(uv, 0o755);
  await run(uv, ['--version']);
  if (selfTest) {codeUpdate?.commit(); codeUpdate = undefined; console.log(JSON.stringify({selfTest: 'passed', platform: process.platform, arch: process.arch, sourceVersion: version.commit})); return;}
  const marker = join(data, 'installed-version');
  const dependencyVersion = !autoUpdate && !selfTest && !smoke ? 'local:' + digest(readFileSync(join(source, 'pyproject.toml'))) : version.sha256;
  if (!existsSync(python) || !existsSync(marker) || readFileSync(marker, 'utf8') !== dependencyVersion) {
    stage('Downloading Python and preparing an isolated environment…');
    await ensureEnvironment(uv, environment, python, run);
    if (windows) {
      stage('Installing the CPU vision runtime…');
      await run(uv, ['pip', 'install', '--python', python, 'torch', '--index-url', 'https://download.pytorch.org/whl/cpu']);
    }
    stage('Installing iSpy vision libraries. This can take several minutes…');
    await run(uv, ['pip', 'install', '--python', python, '-e', source]);
  }
  const config = join(source, 'Config', 'config.json');
  const previous = join(homedir(), 'Applications', 'iSpy-FRC');
  if (!existsSync(config) && !smoke && existsSync(join(previous, 'Config', 'config.json'))) {
    stage('Keeping your existing camera settings and models…');
    mkdirSync(join(source, 'Config'), {recursive: true});
    cpSync(join(previous, 'Config', 'config.json'), config, {force: false});
    if (existsSync(join(previous, 'YoloModels'))) cpSync(join(previous, 'YoloModels'), join(source, 'YoloModels'), {recursive: true, force: false});
  }
  if (!existsSync(config)) {
    stage('Downloading default vision models and setting up cameras…');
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
  stage('Starting the camera pipeline and dashboard…');
  if (quitting) throw Error('Setup was cancelled.');
  const fd = openSync(log, 'a');
  vision = spawn(python, ['-m', 'iSpy.core.game_loop'], {cwd: source, env: environmentVariables(), detached: true, windowsHide: true, stdio: ['ignore', fd, fd]});
  managedRuntime = true;
  closeSync(fd);
  let exited = false;
  let spawnError: Error | null = null;
  vision.on('error', error => {exited = true; spawnError = error;});
  vision.on('exit', () => {exited = true;});
  for (let attempt = 0; attempt < 120; attempt++) {
    if (exited) throw spawnError || Error(`iSpy stopped during startup. Details: ${log}`);
    if (await available() && controlPort()) {
      codeUpdate?.commit(); codeUpdate = undefined;
      writeFileSync(marker, dependencyVersion);
      state = {...state, stage: 'iSpy is running.', port, busy: false, running: true, ready: true, url};
      console.log(JSON.stringify({ready: true, url, dataDirectory: data}));
      if (smoke) await stopRuntime();
      else {if (openDashboard) openBrowser(url); if (!persistent) vision.unref();}
      return;
    }
    await Bun.sleep(1000);
  }
  vision.kill('SIGTERM');
  throw Error(`The dashboard did not start. Details: ${log}`);
}
function start(restart = false, reopen = false) {
  stage(restart ? 'Restarting iSpy…' : 'Starting…');
  if (restart) selectedVersion = undefined;
  task = (async () => {if (restart) await stopRuntime(); await installAndStart(!reopen);})().then(() => {
    task = null;
    if (!persistent) {releaseLock(); server.stop(true); process.exit(0);}
  }).catch(async error => {
    if (codeUpdate) {
      try {
        await stopRuntime();
        codeUpdate.rollback(); codeUpdate = undefined;
        try {unlinkSync(join(data, 'installed-version'));} catch {}
      } catch (rollbackError) {appendFileSync(log, `Update rollback: ${rollbackError}\n`);}
    }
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
    if (await available()) missedHealthChecks = 0;
    else if (++missedHealthChecks >= 10) {
      state = {...state, running: false, ready: false, busy: false, error: 'iSpy stopped. Click Start to run it again.'};
      missedHealthChecks = 0;
      popup?.show();
    }
  } finally {monitoring = false;}
}, 1500);
if (noBrowser) start();
else checkOnReopen();
