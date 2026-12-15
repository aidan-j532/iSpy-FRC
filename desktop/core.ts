import {homedir} from 'node:os';
import {join, isAbsolute} from 'node:path';
import {mkdirSync, writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';

export function dataDirectory(platform = process.platform, home = homedir(), local = process.env.LOCALAPPDATA) {
  return platform === 'win32' ? join(local || join(home, 'AppData', 'Local'), 'iSpy FRC') : join(home, 'Library', 'Application Support', 'iSpy FRC');
}
export const digest = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
export function extractProject(bytes: Uint8Array, expected: string, destination: string) {
  if (digest(bytes) !== expected) throw Error('The bundled project failed its integrity check.');
  const files = JSON.parse(Buffer.from(Bun.gunzipSync(bytes)).toString()) as Record<string, string>;
  for (const [relative, encoded] of Object.entries(files)) {
    if (isAbsolute(relative) || relative.includes('\\') || relative.includes(':') || relative.split('/').some(p => !p || p === '..' || p === '.')) throw Error('Unsafe bundled project path.');
    const file = join(destination, relative);
    mkdirSync(join(file, '..'), {recursive: true});
    writeFileSync(file, Buffer.from(encoded, 'base64'));
  }
}

export function parsePort(value: unknown): number {
  if (!/^[0-9]{1,5}$/.test(String(value))) throw Error('Enter a whole-number port from 1024 to 65535.');
  const port = Number(value);
  if (port < 1024 || port > 65535) throw Error('Choose a port from 1024 to 65535.');
  return port;
}

export function progressPage() {
  return `<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>iSpy FRC</title><style>
*{box-sizing:border-box}html{color-scheme:light}body{font:13px "Segoe UI",system-ui,sans-serif;color:#222;background:#f0f0f0;margin:0}header{padding:18px 22px 15px;background:white;border-bottom:1px solid #ccc}h1{font-size:17px;margin:0 0 5px}p{line-height:1.45;margin:0}header p{color:#555}main{padding:20px 22px;min-height:155px}label{display:block;margin-bottom:7px}input{font:13px system-ui;width:95px;padding:5px 7px;border:1px solid #888;background:white;color:#222}small{display:block;color:#555;margin-top:9px}.row{display:flex;align-items:center;gap:10px}button{font:13px "Segoe UI",system-ui;padding:5px 16px;min-height:28px;min-width:78px;border:1px solid #999;border-radius:2px;background:#fafafa;color:#222;cursor:pointer}button:hover{background:#e5edf6;border-color:#587da5}button:focus-visible,input:focus-visible{outline:2px solid #2869ab;outline-offset:2px}button:disabled{color:#888;cursor:default}footer{display:flex;justify-content:flex-end;gap:8px;padding:12px 18px;border-top:1px solid #ccc;background:#f0f0f0}progress{width:100%;height:15px;margin:12px 0 7px;accent-color:#27804a}#stage{margin-top:14px}#detail{font-size:11px;color:#666;max-height:34px;overflow:hidden;overflow-wrap:anywhere}#error{font-size:12px;color:#a32116;white-space:pre-wrap;overflow-wrap:anywhere;margin-top:12px;max-height:58px;overflow:auto}#address{margin-top:10px;color:#555}#running strong{color:#236b36}#running small{margin-top:16px}[hidden]{display:none!important}
</style></head><body><header><h1 id="title">iSpy FRC Setup</h1><p id="intro">Choose the dashboard port, then click Start.</p></header><main><form id="form"><label for="port">Dashboard port:</label><input id="port" name="port" type="number" min="1024" max="65535" step="1" required value="5800"><small>This setting is saved for the next launch.</small></form><div id="running" hidden><strong>iSpy is running.</strong><p id="address"></p><small>Minimize or close this window to keep iSpy running.<br>Click Stop to shut down iSpy and exit.</small></div><div id="status" hidden><p id="stage"></p><progress id="bar"></progress><div id="detail"></div></div><div id="error" role="alert"></div></main><footer><button id="minimize" hidden>Minimize</button><button id="open" hidden>Open Dashboard</button><button id="restart" hidden>Restart</button><button id="start" type="submit" form="form">Start</button><button id="stop" type="button">Cancel</button></footer><script>
const get=id=>document.getElementById(id),form=get('form'),port=get('port'),start=get('start'),status=get('status'),stage=get('stage'),detail=get('detail'),error=get('error'),bar=get('bar'),running=get('running'),open=get('open'),restart=get('restart'),stop=get('stop'),minimize=get('minimize');let initialized=false,busy=false,stopping=false;
const updateNote=document.createElement('small');updateNote.id='update-note';error.before(updateNote);
const updateSetting=document.createElement('label'),updates=document.createElement('input'),sourceNote=document.createElement('small');updates.type='checkbox';updates.checked=true;updates.style.width='auto';updates.style.marginRight='7px';updateSetting.append(updates,document.createTextNode('Automatically update from GitHub'));updateSetting.title='Turn off while editing local code. Turning on allows replacement on the next startup.';sourceNote.style.overflowWrap='anywhere';updateNote.before(updateSetting);updateNote.after(sourceNote);
async function action(path,body={}){if(busy&&path!=='stop')return;busy=true;error.textContent='';try{const r=await fetch('/'+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const result=await r.json();if(!r.ok)throw Error(result.error);if(path==='stop')stopping=true}catch(e){error.textContent=e.message;busy=false}}
const submitStart=e=>{e.preventDefault();if(form.reportValidity())action('start',{port:port.value})};form.onsubmit=submitStart;start.onclick=submitStart;restart.onclick=()=>action('restart');open.onclick=()=>action('open');stop.onclick=()=>action('stop');minimize.onclick=()=>action('minimize');
updates.onchange=()=>action('settings',{autoUpdate:updates.checked});
async function poll(){try{const s=await(await fetch('/status',{cache:'no-store'})).json();if(!initialized){port.value=s.port;initialized=true}busy=!!s.busy;const active=!!s.running;get('title').textContent=active?'iSpy FRC':'iSpy FRC Setup';get('intro').textContent=active?'Application controls':'Choose the dashboard port, then click Start.';form.hidden=active;running.hidden=!active;start.hidden=active;open.hidden=restart.hidden=minimize.hidden=!active;get('address').textContent=s.url||'';updates.checked=s.autoUpdate!==false;updates.disabled=busy;sourceNote.hidden=s.autoUpdate!==false;sourceNote.textContent=s.autoUpdate===false?'Working copy: '+s.sourcePath:'';updateNote.textContent=(s.updateNote||'')+(s.sourceVersion&&s.sourceVersion!=='local'?' Version '+s.sourceVersion.slice(0,7)+'.':'');stop.textContent=active||s.busy?'Stop':'Cancel';start.disabled=port.disabled=open.disabled=restart.disabled=busy;status.hidden=!s.busy&&!s.error;stage.textContent=s.stage;detail.textContent=s.detail||'';error.textContent=s.error||'';bar.hidden=!!s.error||!s.busy;start.textContent=s.error?'Retry':'Start'}catch{if(!stopping)error.textContent='The launcher stopped. Reopen iSpy to continue.'}if(!stopping)setTimeout(poll,500)}poll();
</script></body></html>`;
}
