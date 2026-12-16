import {test, expect} from 'bun:test';
import {createServer} from 'node:net';
import {spawn} from 'node:child_process';
import {mkdtempSync, readFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {requestShutdown, requestControl, terminateChild, processAlive, waitFor} from './runtime';

test('shutdown uses the existing control protocol and requires acknowledgement', async () => {
  let command = '';
  const server = createServer(socket => socket.on('data', data => {command += data; socket.end('OK\n');}));
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    await requestShutdown((server.address() as any).port);
    expect(command).toBe('SHUTDOWN\n');
  } finally {server.close();}
  await expect(requestShutdown(-1)).rejects.toThrow('unavailable');
});

test('Stop fallback waits for its own real child process to exit', async () => {
  const child = spawn(process.execPath, ['-e', 'setInterval(()=>{},1000)'], {detached: true, stdio: 'ignore'});
  try {
    expect(await waitFor(() => processAlive(child.pid), 2000)).toBe(true);
    await terminateChild(child);
    expect(processAlive(child.pid)).toBe(false);
  } finally {if (processAlive(child.pid)) child.kill('SIGKILL');}
});

test('supervisor restart uses its control protocol and refuses failed acknowledgements', async () => {
  const commands: string[] = [];
  const server = createServer(socket => socket.on('data', data => {
    commands.push(data.toString().trim());
    socket.end(commands.length === 1 ? 'OK\n' : 'ERR rejected\n');
  }));
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    const port = (server.address() as any).port;
    await requestControl(port, 'RESTART');
    await expect(requestControl(port, 'RESTART')).rejects.toThrow();
    expect(commands).toEqual(['RESTART', 'RESTART']);
  } finally {server.close();}
});

test('real supervisor acknowledges shutdown and exits instead of remaining idle', async () => {
  const directory = mkdtempSync(join(tmpdir(), 'ispy-supervisor-'));
  const child = spawn(process.env.ISPY_TEST_PYTHON || (process.platform === 'win32' ? 'python' : 'python3'),
    ['-m', 'iSpy.supervisor', '--host', '127.0.0.1', '--port', '0'], {
      cwd: directory, detached: true, stdio: 'ignore',
      env: {...process.env, PYTHONPATH: resolve(import.meta.dir, '..')},
    });
  let error: Error | undefined;
  child.on('error', value => {error = value;});
  try {
    let state: any;
    expect(await waitFor(() => {
      if (error) throw error;
      try {state = JSON.parse(readFileSync(join(directory, '.ispy-run/supervisor_state.json'), 'utf8'));}
      catch {return false;}
      return state.supervisor_pid === child.pid && !!state.control_port;
    }, 5000)).toBe(true);
    await requestShutdown(state.control_port);
    expect(await waitFor(() => child.exitCode !== null, 5000)).toBe(true);
    expect(child.exitCode).toBe(0);
    expect(processAlive(child.pid)).toBe(false);
  } finally {
    await terminateChild(child);
    rmSync(directory, {recursive: true, force: true});
  }
}, 15000);
