'use strict';
const { app, BrowserWindow, dialog } = require('electron');
const { spawn } = require('node:child_process');
const net = require('node:net');
const fs = require('node:fs');
const path = require('node:path');
const { startLocalServer } = require('./local-server.cjs');

// The desktop shell is installed inside the existing SenseForge installation.
const root = path.resolve(__dirname, '..');
let daemon = null, server = null, quitting = false, windowRef = null;

function reservePort() {
  return new Promise((resolve, reject) => {
    const listener = net.createServer();
    listener.once('error', reject);
    listener.listen(0, '127.0.0.1', () => {
      const port = listener.address().port;
      listener.close(err => err ? reject(err) : resolve(port));
    });
  });
}
function startDaemon(python, script, port) {
  return new Promise((resolve, reject) => {
    let settled = false, started = false, output = '';
    const child = spawn(python, ['-u', script, '--backend', 'realsense', '--no-start', '--host', '127.0.0.1', '--port', String(port)], { cwd: root, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    daemon = child;
    const finish = error => {
      if (settled) return;
      settled = true; clearTimeout(timer);
      if (error) { child.kill(); reject(error); } else { started = true; resolve(); }
    };
    const timer = setTimeout(() => finish(new Error('Служба захвата не запустилась за 15 секунд.')), 15000);
    const onData = data => {
      output = (output + data.toString('utf8')).slice(-4000);
      if (output.includes(`SenseForge daemon listening on http://127.0.0.1:${port}`)) finish();
    };
    child.stdout.on('data', onData); child.stderr.on('data', onData);
    child.once('error', error => finish(error));
    child.once('exit', (code, signal) => {
      if (daemon === child) daemon = null;
      if (!settled) finish(new Error(`Служба завершилась (${code ?? signal}). ${output.slice(-1000)}`));
      else if (started && !quitting) dialog.showErrorBox('SenseForge · служба захвата', 'Служба неожиданно завершилась. Сохраните уже собранную модель и перезапустите приложение.');
    });
  });
}
async function start() {
  const preferred = path.join(root, '.venv39', 'Scripts', 'python.exe');
  const fallback = path.join(root, '.venv', 'Scripts', 'python.exe');
  const python = fs.existsSync(preferred) ? preferred : fallback;
  const script = path.join(root, 'daemon', 'senseforge_daemon.py');
  if (!fs.existsSync(python) || !fs.existsSync(script)) throw new Error('Не найдена установленная служба SenseForge. Сначала установите или восстановите SenseForge обычным способом.');
  if (!fs.existsSync(path.join(root, 'dist', 'index.html'))) throw new Error('Не найдены собранные файлы интерфейса. Повторите установку приложения.');
  const daemonPort = await reservePort();
  await startDaemon(python, script, daemonPort);
  // A stable origin preserves the application's local settings between launches.
  try { server = await startLocalServer({ root: path.join(root, 'dist'), daemonPort, port: 17653 }); }
  catch (error) { throw new Error(`Порт 17653 занят или недоступен: ${error.message}`); }
  const origin = `http://127.0.0.1:${server.port}`;
  windowRef = new BrowserWindow({
    width: 1440, height: 900, minWidth: 940, minHeight: 650, backgroundColor: '#05070c',
    title: 'SenseForge', icon: path.join(root, 'public', 'icons', 'icon-512.png'),
    webPreferences: { nodeIntegration: false, contextIsolation: true, sandbox: true, webSecurity: true },
  });
  windowRef.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  windowRef.webContents.on('will-navigate', (event, url) => {
    try { if (new URL(url).origin !== origin) event.preventDefault(); } catch { event.preventDefault(); }
  });
  windowRef.on('close', event => {
    if (quitting) return;
    const choice = dialog.showMessageBoxSync(windowRef, { type: 'question', buttons: ['Отмена', 'Закрыть'], defaultId: 0, cancelId: 0, title: 'Закрыть SenseForge?', message: 'Несохранённый скан будет потерян. Закрыть приложение?' });
    if (choice !== 1) event.preventDefault();
  });
  await windowRef.loadURL(origin + '/');
}

app.setName('SenseForge Desktop');
if (!app.requestSingleInstanceLock()) app.quit();
else {
  app.on('second-instance', () => { if (windowRef) { if (windowRef.isMinimized()) windowRef.restore(); windowRef.focus(); } });
  app.whenReady().then(start).catch(error => { dialog.showErrorBox('Не удалось запустить SenseForge', String(error?.message || error)); app.quit(); });
  app.on('window-all-closed', () => app.quit());
  app.on('before-quit', () => { quitting = true; if (server) server.close(); if (daemon) daemon.kill(); });
}
