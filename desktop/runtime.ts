import {connect} from 'node:net';
import {spawn, type ChildProcess} from 'node:child_process';
import {join} from 'node:path';

export function processAlive(pid: number | undefined) {
  if (!pid) return false;
  try {process.kill(pid, 0); return true;} catch {return false;}
}

/** iSpy's existing local control channel releases cameras and the web listener. */
export function requestShutdown(port: number) {
  return requestControl(port, 'SHUTDOWN');
}

export function requestControl(port: number, command: 'SHUTDOWN' | 'STOP' | 'RESTART' | 'PING') {
  if (!Number.isInteger(port) || port < 1 || port > 65535) return Promise.reject(Error('iSpy control channel is unavailable.'));
  return new Promise<void>((resolve, reject) => {
    const socket = connect({host: '127.0.0.1', port});
    let reply = '';
    let settled = false;
    const finish = (error?: Error) => {if (settled) return; settled = true; socket.destroy(); error ? reject(error) : resolve();};
    socket.setTimeout(3000, () => finish(Error('iSpy did not acknowledge shutdown.')));
    socket.once('connect', () => socket.write(command + '\n'));
    socket.on('data', bytes => {
      reply += bytes.toString();
      if (reply.length > 4096) finish(Error('Invalid iSpy control response.'));
      else if (reply.includes('\n')) finish(reply.trim() === 'OK' ? undefined : Error('iSpy refused shutdown.'));
    });
    socket.once('error', finish);
    socket.once('end', () => {if (!settled) finish(Error('iSpy closed its control channel without acknowledging shutdown.'));});
  });
}

export async function waitFor(check: () => boolean | Promise<boolean>, timeout = 15000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {if (await check()) return true; await Bun.sleep(150);}
  return check();
}

/** Force is confined to a child tree launched by this process, after graceful stop. */
export async function terminateChild(child: ChildProcess | undefined | null) {
  if (!child?.pid || child.exitCode !== null || !processAlive(child.pid)) return;
  if (process.platform === 'win32') {
    await new Promise<void>((resolve, reject) => {
      const killer = spawn(join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'taskkill.exe'), ['/PID', String(child.pid), '/T', '/F'], {windowsHide: true, stdio: 'ignore'});
      killer.once('error', reject);
      killer.once('close', () => resolve());
    });
  } else {
    try {process.kill(-child.pid, 'SIGTERM');} catch {try {child.kill('SIGTERM');} catch {}}
    if (!await waitFor(() => !processAlive(child.pid), 3000)) {
      try {process.kill(-child.pid, 'SIGKILL');} catch {try {child.kill('SIGKILL');} catch {}}
    }
  }
  if (!await waitFor(() => !processAlive(child.pid), 5000)) throw Error('iSpy has not fully stopped. Try Stop again.');
}
