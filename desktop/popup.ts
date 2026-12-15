import {Application} from './generated/ui.cjs';

/** Uses the OS webview inside a normal app window, without opening a browser. */
export function openPopup(url: string, onQuit: () => void, onActivate: () => void = () => {}) {
  const target = new URL(url);
  if (target.protocol !== 'http:' || target.hostname !== '127.0.0.1') throw Error('Invalid setup window address.');
  const app = new Application();
  const window = app.createBrowserWindow({title: 'iSpy FRC', width: 520, height: 420, logical: true, resizable: false, maximizable: false});
  const view = window.createWebview({url, enableDevtools: false, incognito: true, navigationHandler: (address: string) => address.startsWith(target.origin + '/')});
  let closing = false;
  window.on('close', (event: {preventDefault(): void}) => {
    if (!closing) {event.preventDefault(); setImmediate(() => window.setMinimized(true));}
  });
  app.on('application-close-requested', () => {if (!closing) setImmediate(onQuit);});
  window.on('focus', () => {if (!closing) setImmediate(onActivate);});
  app.run();
  return {
    show() {window.setMinimized(false); window.show(); window.focus();},
    minimize() {window.setMinimized(true);},
    isMinimized() {return window.isMinimized();},
    close() {closing = true; app.stop(); app.exit();},
  };
}
