import {test, expect} from 'bun:test';
import {createServer} from 'node:net';
import {spawn} from 'node:child_process';
import {requestShutdown, terminateChild, processAlive, waitFor} from './runtime';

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
