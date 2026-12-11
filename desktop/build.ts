import {join, resolve, dirname} from 'node:path';
import {mkdirSync, readFileSync, writeFileSync, chmodSync, cpSync, symlinkSync} from 'node:fs';
import {createHash} from 'node:crypto';

const root = resolve(import.meta.dir, '..');
const generated = join(import.meta.dir, 'generated');
const build = join(import.meta.dir, 'build');
const outputs = process.env.ISPY_BUILD_OUTPUT || join(build, 'outputs');
for (const path of [generated, build, outputs]) mkdirSync(path, {recursive: true});
const bun = process.execPath;
function command(args: string[], cwd = root) {
  const result = Bun.spawnSync(args, {cwd, stdout: 'pipe', stderr: 'pipe'});
  if (result.exitCode) throw Error(`${args[0]} failed: ${result.stderr.toString()}`);
  return result.stdout.toString().trim();
}
const sha = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const commit = command(['git', 'rev-parse', 'HEAD']);
const files = command(['git', 'ls-files', 'iSpy', 'pyproject.toml', 'readme.md', 'LICENSE', 'THIRD_PARTY_LICENSES.md']).split('\n');
const project: Record<string, string> = {};
for (const path of files) project[path] = readFileSync(join(root, path)).toString('base64');
const payload = Bun.gzipSync(Buffer.from(JSON.stringify(project)));
writeFileSync(join(generated, 'project.bin'), payload);
const version = '0.13.14';
async function download(name: string) {
  const url = `https://github.com/astral-sh/uv/releases/download/${version}/${name}`;
  const [response, checksum] = await Promise.all([fetch(url), fetch(url + '.sha256')]);
  if (!response.ok || !checksum.ok) throw Error(`Could not download ${name}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  const expected = (await checksum.text()).trim().split(/\s+/)[0];
  if (sha(bytes) !== expected) throw Error(`${name} failed its published checksum`);
  const archive = join(build, name);
  writeFileSync(archive, bytes);
  const extracted = join(build, name.replace(/\.(tar\.gz|zip)$/, ''));
  mkdirSync(extracted, {recursive: true});
  command(['/usr/bin/tar', '-xf', archive, '-C', extracted]);
  return extracted;
}
async function compile(platform: 'mac' | 'windows') {
  const uiPackage = '@webviewjs/webview-' + (platform === 'mac' ? 'darwin-arm64' : 'win32-x64-msvc');
  const metadata = await (await fetch(`https://registry.npmjs.org/${uiPackage}/0.6.0`)).json();
  const archiveUrl = new URL(metadata.dist.tarball);
  if (archiveUrl.protocol !== 'https:' || archiveUrl.hostname !== 'registry.npmjs.org') throw Error('Invalid native window package URL.');
  const uiArchive = new Uint8Array(await (await fetch(archiveUrl)).arrayBuffer());
  if (metadata.dist.integrity !== 'sha512-' + createHash('sha512').update(uiArchive).digest('base64')) throw Error('Native window package failed its integrity check.');
  const uiFolder = join(build, platform + '-ui');
  mkdirSync(uiFolder, {recursive: true});
  const uiTar = join(uiFolder, 'ui.tgz');
  writeFileSync(uiTar, uiArchive);
  command(['/usr/bin/tar', '-xf', uiTar, '-C', uiFolder]);
  const nativeName = platform === 'mac' ? 'webview.darwin-arm64.node' : 'webview.win32-x64-msvc.node';
  cpSync(join(uiFolder, 'package', nativeName), join(generated, 'ui.node'));
  const uiWrapper = readFileSync(join(import.meta.dir, 'node_modules', '@webviewjs', 'webview', 'index.js'), 'utf8');
  writeFileSync(join(generated, 'ui.cjs'), uiWrapper.replace("require('./js-bindings.js')", "require('./ui.node')"));
  const name = platform === 'mac' ? 'uv-aarch64-apple-darwin.tar.gz' : 'uv-x86_64-pc-windows-msvc.zip';
  const extracted = await download(name);
  const uvPath = platform === 'mac' ? join(extracted, 'uv-aarch64-apple-darwin', 'uv') : join(extracted, 'uv.exe');
  const bytes = readFileSync(uvPath);
  writeFileSync(join(generated, 'uv.bin'), bytes);
  writeFileSync(join(generated, 'manifest.json'), JSON.stringify({commit, projectSha256: sha(payload), uvSha256: sha(bytes), uvVersion: version}));
  const binary = platform === 'mac' ? join(build, 'iSpy-launcher') : join(outputs, 'iSpy-FRC-Windows-x64.exe');
  const args = [bun, 'build', '--compile', '--no-compile-autoload-dotenv', '--no-compile-autoload-bunfig', '--target=' + (platform === 'mac' ? 'bun-darwin-arm64' : 'bun-windows-x64-baseline'), join(import.meta.dir, 'launcher.ts'), '--outfile', binary];
  if (platform === 'windows' && process.platform === 'win32') args.push('--windows-hide-console', '--windows-title=iSpy FRC', '--windows-description=iSpy FRC desktop launcher', '--windows-version=2.2.15.0');
  command(args);
  if (platform === 'windows' && process.platform !== 'win32') {
    // Bun's Windows resource flags require a Windows build host. The PE
    // subsystem field controls console allocation and is platform-independent.
    const executable = readFileSync(binary);
    const header = executable.readUInt32LE(0x3c);
    executable.writeUInt16LE(2, header + 24 + 68);
    executable.writeUInt32LE(0, header + 24 + 64);
    writeFileSync(binary, executable);
  }
  return binary;
}
console.log('Building Apple Silicon application…');
const mac = await compile('mac');
const imageRoot = join(build, 'dmg');
const app = join(imageRoot, 'iSpy FRC.app');
mkdirSync(join(app, 'Contents', 'MacOS'), {recursive: true});
mkdirSync(join(app, 'Contents', 'Resources'), {recursive: true});
cpSync(mac, join(app, 'Contents', 'MacOS', 'iSpy'));
chmodSync(join(app, 'Contents', 'MacOS', 'iSpy'), 0o755);
writeFileSync(join(app, 'Contents', 'Info.plist'), `<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd"><plist version="1.0"><dict><key>CFBundleName</key><string>iSpy FRC</string><key>CFBundleDisplayName</key><string>iSpy FRC</string><key>CFBundleIdentifier</key><string>org.ispyfrc.launcher</string><key>CFBundleExecutable</key><string>iSpy</string><key>CFBundlePackageType</key><string>APPL</string><key>CFBundleShortVersionString</key><string>2.2.15</string><key>CFBundleVersion</key><string>1</string><key>LSUIElement</key><false/><key>LSMinimumSystemVersion</key><string>13.0</string><key>NSCameraUsageDescription</key><string>iSpy uses your camera for object detection and pose previews.</string></dict></plist>`);
for (const name of ['LICENSE', 'THIRD_PARTY_LICENSES.md']) cpSync(join(root, name), join(app, 'Contents', 'Resources', name));
cpSync(join(import.meta.dir, 'node_modules', '@webviewjs', 'webview', 'LICENSE'), join(app, 'Contents', 'Resources', 'Native Window License.txt'));
writeFileSync(join(app, 'Contents', 'Resources', 'Launcher Notices.txt'), 'Launcher built with Bun (MIT): https://github.com/oven-sh/bun/blob/main/LICENSE.md\nNative window uses WebviewJS (MIT): https://github.com/webviewjs/webview\nIncludes uv (MIT OR Apache-2.0): https://github.com/astral-sh/uv\nFirst launch installs Python and third-party libraries under their respective licenses.\n');
try {symlinkSync('/Applications', join(imageRoot, 'Applications'));} catch {}
command(['/usr/bin/codesign', '--force', '--deep', '--sign', '-', app]);
const dmg = join(outputs, 'iSpy-FRC-macOS-Apple-Silicon.dmg');
command(['/usr/bin/hdiutil', 'create', '-ov', '-volname', 'iSpy FRC', '-srcfolder', imageRoot, '-format', 'UDZO', dmg]);
console.log('Building Windows x64 executable…');
const windows = await compile('windows');
const exe = readFileSync(windows);
const pe = exe.readUInt32LE(0x3c);
if (exe.toString('ascii', pe, pe + 4) !== 'PE\0\0' || exe.readUInt16LE(pe + 4) !== 0x8664 || exe.readUInt16LE(pe + 24 + 68) !== 2) throw Error('Windows artifact must be an x64 GUI executable.');
const artifacts = [dmg, windows].map(path => ({name: path.split('/').pop(), sha256: sha(readFileSync(path))}));
writeFileSync(join(outputs, 'checksums.json'), JSON.stringify(artifacts, null, 2));
console.log(JSON.stringify({app, artifacts, outputs}, null, 2));
