/**
 * SenseForge — application controller.
 *
 * Owns the state machine, wires the DOM shell in index.html to the geometry
 * core and the WebGL viewport, and drives the scan session.
 */

import '@fontsource-variable/inter';
import '@fontsource-variable/jetbrains-mono';

import './styles.css';

import { Viewport, type MaterialPreset } from '@render/scene';
import {
  type Mesh, type PointCloud,
  analyzeMesh, bounds, cloneMesh, compactMesh, computeVertexNormals, flipWinding,
  keepLargestComponent, mergeMeshes, mergeVertices, removeDegenerateFaces, vertexCount,
} from '@core/mesh';
import {
  coverageMap, fillHoles, laplacianSmooth,
  meshToCloud, planeCut, quadricDecimate, statisticalOutliers, voxelDownsample, filterCloud,
} from '@core/processing';
import {
  cameraToYUp, depthStats, organizedMeshFromDepth,
  type DepthFrame,
} from '@core/reconstruction';
import {
  DaemonBackend, daemonUrlFromLocation,
  type ScannerBackend, type BackendState, type DeviceInfo,
} from '@core/scanner';
import {
  decodeMesh, downloadBytes, encodeMesh, extensionFor, formatBytes,
  type ExportFormat,
} from '@core/io';
import { icpRegister } from '@core/icp';
import { limitDepth } from '@core/depth-quality';
import { convertCoordinates, type LengthUnit } from '@core/units';
import { componentGroups, selectedComponents } from '@core/mesh-components';
import { ProjectStore, type SavedProject } from '@core/project-store';

/* ------------------------------------------------------------------ */
/* tiny DOM helpers                                                    */
/* ------------------------------------------------------------------ */

const $ = <T extends HTMLElement = HTMLElement>(sel: string): T => document.querySelector(sel) as T;
const $$ = <T extends HTMLElement = HTMLElement>(sel: string): T[] => Array.from(document.querySelectorAll(sel)) as T[];

type Mode = 'scan' | 'mesh' | 'repair' | 'align' | 'export' | 'settings';

interface Fragment { id: string; name: string; mesh: Mesh; }

const state = {
  mode: 'scan' as Mode,
  fragments: [] as Fragment[],
  activeId: null as string | null,
  accent: 'cyan',
  scanning: false,
  paused: false,
  exporting: false,
  history: [] as { fragId: string; label: string; mesh: Mesh | null }[],
  hIndex: -1,
};

const scan = {
  worker: null as Worker | null,
  inFlight: false,
  previewAt: 0,
  near: .2, far: 3,
  rms: null as number | null, pairs: 0,
  frames: 0,
  points: 0,
  minD: 0,
  maxD: 0,
  centred: false,
  cloud: null as PointCloud | null,
  startedAt: 0,
  busy: false,
  starting: false,
};

function setCaptureBusy(busy: boolean): void {
  scan.busy = busy;
  ($('#btnStartScan') as HTMLButtonElement).disabled = busy;
  ($('#btnConnect') as HTMLButtonElement).disabled = busy || state.scanning;
  ($('#btnStop') as HTMLButtonElement).disabled = busy;
  ($('#btnFinish') as HTMLButtonElement).disabled = busy || !scan.worker || scan.frames < 3;
}

let projectStore: ProjectStore | null = null;
let projectReady = false;
let recoveredDraft: Mesh | null = null;
let latestDepth: DepthFrame | null = null;
let lastDraftSave = 0;
let saveTimer: ReturnType<typeof setTimeout> | null = null;
let saveRevision = 0;

function persistProject(): void {
  if (!projectReady || !projectStore) return;
  const revision = ++saveRevision;
  const project: SavedProject = { version: 1, name: ($('#projectName') as HTMLInputElement).value, fragments: state.fragments, activeId: state.activeId, draft: recoveredDraft };
  $('#projectStorageStatus').textContent = 'Сохранение…';
  try {
    void projectStore.save(project).then(() => {
      if (revision === saveRevision) $('#projectStorageStatus').textContent = 'Проект сохранён на этом устройстве';
    }).catch(() => {
      if (revision === saveRevision) { $('#projectStorageStatus').textContent = 'Ошибка сохранения: экспортируйте модель вручную'; toast('Не удалось сохранить проект. Экспортируйте модель.', 'err', 7000); }
    });
  } catch {
    $('#projectStorageStatus').textContent = 'Ошибка сохранения: экспортируйте модель вручную';
  }
}
function scheduleProjectSave(): void {
  if (!projectReady) return;
  if (saveTimer) clearTimeout(saveTimer);
  saveTimer = setTimeout(() => { saveTimer = null; persistProject(); }, 350);
}

let components: { mesh: Mesh; groups: Uint32Array[]; enabled: boolean[] } | null = null;
let viewport: Viewport;
let backend: ScannerBackend | null = null;
let measureA: [number, number, number] | null = null;
let uid = 0;

/* ------------------------------------------------------------------ */
/* toasts + status                                                     */
/* ------------------------------------------------------------------ */

function toast(msg: string, kind: 'ok' | 'warn' | 'err' | '' = '', ms = 3200): void {
  const wrap = $('#toasts');
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.innerHTML = `<i></i><span>${escapeHtml(msg)}</span>`;
  wrap.appendChild(el);
  setTimeout(() => {
    el.classList.add('is-out');
    setTimeout(() => el.remove(), 260);
  }, ms);
}

function escapeHtml(s: string): string {
  return s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c] as string));
}

function setStage(text: string): void {
  $('#projectStage').textContent = text;
}

function setHint(text: string, kind: '' | 'is-busy' | 'is-error' = ''): void {
  const el = $('#bbHint');
  el.textContent = text;
  el.className = `bb-item ${kind}`;
}

function setPill(stateName: BackendState | 'off', text: string): void {
  const pill = $('#pillDevice');
  pill.dataset.state = stateName;
  $('#pillDeviceText').textContent = text;
}

/* ------------------------------------------------------------------ */
/* fragments / scene                                                   */
/* ------------------------------------------------------------------ */

function activeFragment(): Fragment | null {
  return state.fragments.find((f) => f.id === state.activeId) ?? null;
}

function activeMesh(): Mesh | null {
  return activeFragment()?.mesh ?? null;
}

function addFragment(mesh: Mesh, name: string, activate = true): Fragment {
  const frag: Fragment = { id: `f${++uid}`, name, mesh };
  state.fragments.push(frag);
  if (activate) state.activeId = frag.id;
  renderFragList();
  return frag;
}

function removeFragment(id: string): void {
  const i = state.fragments.findIndex((f) => f.id === id);
  if (i < 0) return;
  state.fragments.splice(i, 1);
  if (state.activeId === id) state.activeId = state.fragments[0]?.id ?? null;
  renderFragList();
  refreshScene();
}

function renderFragList(): void {
  const ul = $('#fragList');
  if (state.fragments.length === 0) {
    ul.innerHTML = '<li class="empty">Пусто — добавьте скан или импортируйте файл</li>';
    return;
  }
  ul.innerHTML = state.fragments
    .map((f) => {
      const t = (f.mesh.indices.length / 3).toLocaleString('ru-RU');
      const on = f.id === state.activeId ? ' is-active' : '';
      return `<li data-id="${f.id}" class="${on.trim()}">
        <span>${escapeHtml(f.name)}</span>
        <span class="mono">${t} △</span>
      </li>`;
    })
    .join('');
  $$('#fragList li[data-id]').forEach((li) => {
    li.addEventListener('click', () => {
      state.activeId = li.dataset.id!;
      renderFragList();
      refreshScene();
      viewport.frame();
    });
  });
}

function syncComponents(): void {
  const mesh = activeMesh();
  if (!mesh) { components = null; $('#componentList').textContent = 'Сначала постройте или откройте модель.'; return; }
  if (components?.mesh !== mesh) {
    const groups = componentGroups(mesh);
    components = { mesh, groups, enabled: groups.map(() => true) };
  }
  const current = components;
  const list = $('#componentList'); list.replaceChildren();
  current.groups.forEach((group, i) => {
    const label = document.createElement('label'); label.className = 'component-item';
    const checkbox = document.createElement('input'); checkbox.type = 'checkbox'; checkbox.checked = current.enabled[i];
    checkbox.addEventListener('change', () => { current.enabled[i] = checkbox.checked; showSelectedComponents(); });
    const text = document.createElement('span');
    text.textContent = `${i === 19 ? 'Часть 20 и остальные' : `Часть ${i + 1}`} · ${(group.length / 3).toLocaleString('ru-RU')} △`;
    label.append(checkbox, text); list.append(label);
  });
}
function visibleMesh(): Mesh | null {
  const mesh = activeMesh();
  if (!mesh || !components || components.mesh !== mesh) return mesh;
  if (components.enabled.every(Boolean)) return mesh;
  return selectedComponents(mesh, components.groups, components.enabled);
}
function showSelectedComponents(): void {
  const visible = visibleMesh();
  viewport.setMesh(visible);
  $('#expTris').textContent = ((visible?.indices.length ?? 0) / 3).toLocaleString('ru-RU');
  $('#componentSelectionInfo').textContent = components ? `Для экспорта выбрано частей: ${components.enabled.filter(Boolean).length} из ${components.enabled.length}` : '';
}
function refreshScene(): void {
  syncComponents();
  showSelectedComponents();
  updateMeshStats();
  updateHud();
  $('#expTris').textContent = ((visibleMesh()?.indices.length ?? 0) / 3).toLocaleString('ru-RU');
  persistProject();
}

function updateMeshStats(): void {
  const m = activeMesh();
  const set = (k: string, v: string) => {
    const el = document.querySelector(`#meshStats [data-k="${k}"]`);
    if (el) el.textContent = v;
  };
  if (!m || m.indices.length === 0) {
    set('vertices', '0'); set('triangles', '0'); set('size', '—');
    set('components', '0'); set('boundary', '0'); set('watertight', '—');
    $('#pillTris').textContent = '0 △';
    $('#pillMem').textContent = '0 KB';
    return;
  }
  const s = analyzeMesh(m);
  set('vertices', s.vertices.toLocaleString('ru-RU'));
  set('triangles', s.triangles.toLocaleString('ru-RU'));
  set('components', String(s.components));
  set('boundary', s.boundaryEdges.toLocaleString('ru-RU'));
  const wt = document.querySelector('#meshStats [data-k="watertight"]') as HTMLElement;
  wt.textContent = s.isWatertight ? 'да' : 'нет';
  wt.className = `mono ${s.isWatertight ? 'good' : 'bad'}`;
  const mm = 1000;
  set('size', `${(s.bounds.size[0] * mm).toFixed(0)}×${(s.bounds.size[1] * mm).toFixed(0)}×${(s.bounds.size[2] * mm).toFixed(0)} мм`);
  $('#pillTris').textContent = `${compact(s.triangles)} △`;
  $('#pillMem').textContent = formatBytes(m.positions.byteLength + m.indices.byteLength);
  $('#expTris').textContent = s.triangles.toLocaleString('ru-RU');
}

function compact(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(n);
}

function updateHud(): void {
  const n = state.fragments.length;
  $('#hudObjects').textContent = n === 0 ? 'пусто' : `${n} ${plural(n, 'объект', 'объекта', 'объектов')}`;
  const m = activeMesh();
  if (m && !state.scanning) {
    const cov = coverageMap(m.positions, bounds(m.positions, vertexCount(m)).center, 14, 28);
    $('#hudCoverage').textContent = `${cov.percent.toFixed(0)}%`;
    drawGlobe(cov.cells, cov.rings, cov.sectors);
  }
}

function plural(n: number, one: string, few: string, many: string): string {
  const m10 = n % 10, m100 = n % 100;
  if (m10 === 1 && m100 !== 11) return one;
  if (m10 >= 2 && m10 <= 4 && (m100 < 12 || m100 > 14)) return few;
  return many;
}

/* ------------------------------------------------------------------ */
/* history                                                             */
/* ------------------------------------------------------------------ */

function pushHistory(label: string): void {
  const frag = activeFragment();
  if (!frag) return;
  state.history = state.history.slice(0, state.hIndex + 1);
  state.history.push({ fragId: frag.id, label, mesh: cloneMesh(frag.mesh) });
  if (state.history.length > 10) state.history.shift();
  state.hIndex = state.history.length - 1;
}

function undo(): void {
  if (state.hIndex <= 0) { toast('Отменять нечего', 'warn', 1600); return; }
  state.hIndex--;
  const h = state.history[state.hIndex];
  const frag = state.fragments.find((f) => f.id === h.fragId);
  if (frag && h.mesh) { frag.mesh = cloneMesh(h.mesh); state.activeId = frag.id; }
  afterEdit(`Отменено: ${h.label}`);
}

function redo(): void {
  if (state.hIndex >= state.history.length - 1) { toast('Повторять нечего', 'warn', 1600); return; }
  state.hIndex++;
  const h = state.history[state.hIndex];
  const frag = state.fragments.find((f) => f.id === h.fragId);
  if (frag && h.mesh) { frag.mesh = cloneMesh(h.mesh); state.activeId = frag.id; }
  afterEdit(`Повторено: ${h.label}`);
}

function afterEdit(msg: string): void {
  renderFragList();
  refreshScene();
  viewport.frame();
  toast(msg, 'ok', 2000);
}

function standardize(m: Mesh): Mesh {
  // Centre on the origin and drop onto the Y=0 floor — what every slicer expects.
  const bb = bounds(m.positions, vertexCount(m));
  const dx = -bb.center[0], dy = -bb.min[1], dz = -bb.center[2];
  for (let i = 0; i < m.positions.length; i += 3) {
    m.positions[i] += dx;
    m.positions[i + 1] += dy;
    m.positions[i + 2] += dz;
  }
  return m;
}

/* ------------------------------------------------------------------ */
/* coverage globe                                                      */
/* ------------------------------------------------------------------ */

function drawGlobe(cells: Uint8Array, rings: number, sectors: number): void {
  const cv = $('#coverageGlobe') as HTMLCanvasElement;
  const ctx = cv.getContext('2d');
  if (!ctx) return;
  const S = cv.width;
  ctx.clearRect(0, 0, S, S);
  const c = S / 2, R = S / 2 - 6;

  const g = ctx.createRadialGradient(c - R * 0.3, c - R * 0.35, R * 0.1, c, c, R);
  g.addColorStop(0, 'rgba(56,120,160,.30)');
  g.addColorStop(1, 'rgba(6,12,20,.85)');
  ctx.beginPath(); ctx.arc(c, c, R, 0, Math.PI * 2); ctx.fillStyle = g; ctx.fill();
  ctx.strokeStyle = 'rgba(120,190,230,.28)'; ctx.lineWidth = 1; ctx.stroke();

  const t = performance.now() * 0.00022;
  ctx.beginPath();
  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < sectors; s++) {
      if (!cells[r * sectors + s]) continue;
      const theta = ((r + 0.5) / rings) * Math.PI;
      const phi = ((s + 0.5) / sectors) * Math.PI * 2 + t;
      const x = Math.sin(theta) * Math.cos(phi);
      const y = Math.cos(theta);
      const z = Math.sin(theta) * Math.sin(phi);
      if (z < -0.05) continue; // back hemisphere
      const px = c + x * R * 0.94;
      const py = c - y * R * 0.94;
      const a = 0.35 + 0.65 * (z * 0.5 + 0.5);
      ctx.moveTo(px + 1.7, py);
      ctx.arc(px, py, 1.7, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(103,232,249,${a.toFixed(2)})`;
      ctx.fill();
    }
  }
  ctx.beginPath();
  ctx.ellipse(c, c, R, R * 0.28, 0, 0, Math.PI * 2);
  ctx.strokeStyle = 'rgba(120,190,230,.14)';
  ctx.stroke();
}

/* ------------------------------------------------------------------ */
/* scan previews                                                       */
/* ------------------------------------------------------------------ */

function drawDepthPreview(frame: DepthFrame, selector = '#depthPreview'): void {
  const cv = $(selector) as HTMLCanvasElement;
  cv.width = frame.width; cv.height = frame.height;
  const ctx = cv.getContext('2d');
  if (!ctx) return;
  const img = ctx.createImageData(frame.width, frame.height);
  const st = depthStats(frame);
  const span = Math.max(st.maxDepth - st.minDepth, 1e-4);
  for (let i = 0; i < frame.depth.length; i++) {
    const z = frame.depth[i];
    if (!(z > 0)) { img.data[i * 4 + 3] = 255; continue; }
    const t = (z - st.minDepth) / span;
    const [r, g, b] = thermal(t);
    img.data[i * 4] = r * 255;
    img.data[i * 4 + 1] = g * 255;
    img.data[i * 4 + 2] = b * 255;
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function thermal(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  return [
    Math.max(0, Math.min(1, 1.7 * x - 0.25)),
    Math.max(0, Math.min(1, 1.6 * x - 0.85)),
    Math.max(0, Math.min(1, x < 0.4 ? 0.95 - x * 0.5 : 1.4 - x * 1.4)),
  ];
}

/* ------------------------------------------------------------------ */
/* scan session                                                        */
/* ------------------------------------------------------------------ */

function currentStreamCfg(): { width: number; height: number; fps: number } {
  const [w, h] = ($('#selResolution') as HTMLSelectElement).value.split('x').map(Number);
  return { width: w, height: h, fps: Number(($('#selFps') as HTMLSelectElement).value) };
}

async function ensureBackend(): Promise<ScannerBackend | null> {
  const url = ($('#daemonUrl') as HTMLInputElement).value.trim() || daemonUrlFromLocation();
  const db = new DaemonBackend(scannerEvents);
  const dev = await db.connect(url);
  backend?.dispose(); backend = db;
  if (!dev) {
    setPill('error', 'служба недоступна');
    toast('Служба захвата недоступна. Закройте SenseForge и запустите ярлык снова.', 'err', 6000);
    return null;
  }
  setPill('ready', dev.name);
  return db;
}

const scannerEvents = {
  onFrame: (frame: DepthFrame) => handleFrame(frame),
  onState: (s: BackendState, detail?: string) => {
    if (s === 'error') {
      const msg = detail ?? 'Ошибка устройства';
      if (state.scanning) stopScan(false);
      setPill('error', 'ошибка'); setHint(msg, 'is-error');
      $('#captureError').textContent = msg; $('#captureErrorBox').hidden = false;
    }
    else if (s === 'streaming') setPill('streaming', 'поток активен');
    else if (s === 'ready') setPill('ready', 'готов');
    else if (s === 'connecting') setPill('connecting', 'подключение…');
  },
  onDevice: (d: DeviceInfo | null) => { if (d) setPill('ready', d.name); },
  onTelemetry: (t: Record<string, number | string>) => {
    if (typeof t.fps === 'number') $('#pillFps').textContent = `${Math.round(t.fps)} fps`;
  },
};

async function startScan(): Promise<void> {
  if (scan.busy) return;
  if (state.scanning) { togglePause(); return; }
  if (scan.worker && scan.frames > 0 && !window.confirm('Новый скан заменит несобранные данные предыдущего. Продолжить?')) return;
  $('#captureErrorBox').hidden = true;
  const near = Number(($('#depthNear') as HTMLInputElement).value) / 1000;
  const far = Number(($('#depthFar') as HTMLInputElement).value) / 1000;
  if (!Number.isFinite(near) || !Number.isFinite(far) || near < .2 || far > 3 || far <= near) { toast('Укажите диапазон глубины от 200 до 3000 мм, ближняя граница должна быть меньше дальней.', 'err', 6000); return; }
  scan.near = near; scan.far = far;
  setCaptureBusy(true); scan.starting = true;
  try {
  const be = await ensureBackend();
  if (!be) return;

  const res = Number(($('#selTsdfRes') as HTMLSelectElement).value);
  const sizeValue = ($('#selTsdfSize') as HTMLSelectElement).value;
  const size = sizeValue === 'auto' ? 0 : Number(sizeValue);
  scan.worker?.terminate();
  scan.worker = new Worker(new URL('./scan-worker.ts', import.meta.url), { type: 'module' });
  scan.inFlight = false;
  scan.previewAt = 0;
  scan.frames = 0;
  const worker = scan.worker;
  worker.onmessage = (event: MessageEvent) => handleScanWorker(worker, event.data);
  worker.onerror = () => {
    if (scan.worker !== worker) return;
    scan.inFlight = false;
    worker.terminate(); scan.worker = null;
    stopScan(false); if (!scan.starting) setCaptureBusy(false);
    $('#captureError').textContent = 'Ошибка обработки кадров. Сканирование остановлено; данные текущего скана недоступны.';
    $('#captureErrorBox').hidden = false;
  };
  worker.postMessage({ type: 'init', res, size, near, far });
  $('#recoveryGuide').hidden = true;
  $('#trackingStatus').textContent = 'Ожидание первого кадра';
  $('#trackingCard').dataset.state = 'idle';
  ($('#btnRollback') as HTMLButtonElement).disabled = true;
  scan.points = 0; scan.rms = null; scan.pairs = 0;
  scan.centred = false;
  scan.cloud = null;
  scan.startedAt = performance.now();

  const cfg = currentStreamCfg();
  await be.start(cfg);
  if (be.state !== 'streaming') { scan.worker?.terminate(); scan.worker = null; toast('Не удалось запустить поток — подробности в панели сканирования.', 'err', 6000); return; }
  recoveredDraft = null; latestDepth = null; lastDraftSave = 0; scheduleProjectSave();
  ($('#btnDepthSnapshot') as HTMLButtonElement).disabled = true;
  scan.startedAt = performance.now();
  state.scanning = true;
  state.paused = false;
  ($('#selTracking') as HTMLSelectElement).disabled = true;
  ($('#rngTurntable') as HTMLInputElement).disabled = true;
  for (const id of ['depthNear', 'depthFar', 'selTsdfRes', 'selTsdfSize', 'btnFaceDetail']) ($('#' + id) as HTMLInputElement).disabled = true;
  setStage('идёт сканирование');
  setHint('Сканирование… вращайте объект или обходите его вокруг', 'is-busy');
  $('#scanBanner').classList.add('is-on');
  $('#scanPreview').classList.add('is-on');
  ($('#btnFinish') as HTMLButtonElement).disabled = true;
  $('#btnStartScan').innerHTML = '<svg viewBox="0 0 24 24"><path d="M8 5h3v14H8zM13 5h3v14h-3z" fill="currentColor"/></svg>Пауза';
  viewport.setBeam(true, 0.1);
  viewport.setCloud(null);
  viewport.setPreset('clay');
  toast('Захват запущен', 'ok', 2000);
  } catch (error) {
    scan.worker?.terminate(); scan.worker = null;
    backend?.stop();
    const message = `Не удалось запустить сканирование: ${error instanceof Error ? error.message : String(error)}`;
    $('#captureError').textContent = message; $('#captureErrorBox').hidden = false;
    setHint(message, 'is-error');
  } finally { scan.starting = false; setCaptureBusy(false); }
}

function togglePause(): void {
  if (!state.scanning) return;
  state.paused = !state.paused;
  if (!state.paused && ($('#selTracking') as HTMLSelectElement).value === 'icp') scan.worker?.postMessage({ type: 'pause-resume' });
  // Keep the stream alive for preview while paused; never integrate paused frames.
  if (state.paused && ($('#selTracking') as HTMLSelectElement).value === 'turntable') toast('На паузе стол должен продолжать вращаться с заданной скоростью; иначе завершите скан.', 'warn', 6000);
  $('#btnPause').textContent = state.paused ? 'Продолжить' : 'Пауза';
  $('#btnPauseScan').textContent = state.paused ? 'Продолжить' : 'Пауза';
  setHint(state.paused ? 'Пауза' : 'Сканирование…', state.paused ? '' : 'is-busy');
  toast(state.paused ? 'Пауза' : 'Продолжаем', '', 1400);
}

function stopScan(finish: boolean): void {
  if (finish && (scan.busy || !scan.worker)) return;
  backend?.stop();
  if (state.scanning && recoveredDraft) { if (saveTimer) { clearTimeout(saveTimer); saveTimer = null; } persistProject(); }
  state.scanning = false;
  state.paused = false;
  ($('#selTracking') as HTMLSelectElement).disabled = false;
  ($('#rngTurntable') as HTMLInputElement).disabled = false;
  for (const id of ['depthNear', 'depthFar', 'selTsdfRes', 'selTsdfSize', 'btnFaceDetail']) ($('#' + id) as HTMLInputElement).disabled = false;
  $('#scanBanner').classList.remove('is-on');
  $('#btnStartScan').innerHTML = '<svg viewBox="0 0 24 24"><path d="M8 5.5v13l11-6.5-11-6.5Z" fill="currentColor"/></svg>Начать сканирование';
  viewport.setBeam(false);
  setStage(finish ? 'сборка модели' : 'скан остановлен');
  setHint(finish ? 'Сборка модели…' : 'Готово к работе', finish ? 'is-busy' : '');
  if (finish && scan.worker) { setCaptureBusy(true); setHint('Сборка модели…', 'is-busy'); scan.worker.postMessage({ type: 'finish' }); }
  else if (!scan.busy) ($('#btnConnect') as HTMLButtonElement).disabled = false;
}

function handleFrame(frame: DepthFrame): void {
  const now = performance.now();
  if (now - scan.previewAt >= 100) {
    scan.previewAt = now;
    const clipped = limitDepth(frame, scan.near, scan.far);
    latestDepth = clipped;
    ($('#btnDepthSnapshot') as HTMLButtonElement).disabled = scan.busy;
    const st = depthStats(clipped);
    scan.points = st.validPixels; scan.minD = st.minDepth; scan.maxD = st.maxDepth;
    drawDepthPreview(clipped); updateScanStats();
    $('#scanBannerSub').textContent = `${scan.frames} кадров · ${(st.meanDepth * 1000).toFixed(0)} мм`;
  }
  if (!state.scanning || state.paused || !scan.worker || scan.inFlight) return;
  // At most one frame can be in flight. New frames are dropped rather than
  // queued, preventing memory growth when processing is slower than capture.
  scan.inFlight = true;
  const speed = Number(($('#rngTurntable') as HTMLInputElement).value);
  scan.worker.postMessage({ type: 'frame', frame, simulator: false,
    mode: ($('#selTracking') as HTMLSelectElement).value,
    theta: speed * Math.PI / 180 * ((now - scan.startedAt) / 1000) });
}

function handleScanWorker(worker: Worker, msg: any): void {
  if (scan.worker !== worker) return;
  if (msg.type === 'error') {
    scan.inFlight = false;
    $('#captureError').textContent = `Ошибка обработки: ${msg.message}`;
    $('#captureErrorBox').hidden = false;
    if (state.scanning) stopScan(false);
    worker.terminate(); scan.worker = null; if (!scan.starting) setCaptureBusy(false);
    ($('#btnFinish') as HTMLButtonElement).disabled = true;
    setHint('Ошибка обработки скана', 'is-error');
    return;
  }
  if (msg.type === 'frame') {
    scan.inFlight = false;
    scan.frames = msg.frames; scan.rms = msg.rms; scan.pairs = msg.pairs ?? 0;
    if (!scan.busy) ($('#btnFinish') as HTMLButtonElement).disabled = scan.frames < 3;
    if (msg.center && !scan.centred) {
      scan.centred = true;
      const half = msg.size / 2;
      const c = msg.center;
      viewport.camera.position.set(c[0] + half * 1.5, -c[1] + half * 1.1, -c[2] + half * 1.6);
      viewport.controls.target.set(c[0], -c[1], -c[2]); viewport.controls.update();
      $('#voxelHint').textContent = `Объём ${(msg.size * 1000).toFixed(0)} мм · воксель ${(msg.size * 1000 / Number(($('#selTsdfRes') as HTMLSelectElement).value)).toFixed(2)} мм. Воксель не является точностью.`;
      if (msg.outside > 0) toast(`Часть точек первого кадра вне объёма (${msg.outside} пробных точек). Для полной сцены увеличьте объём и начните заново.`, 'warn', 9000);
    }
    if (msg.outsideFraction !== null && msg.outsideFraction !== undefined) {
      $('#volumeCoverage').textContent = msg.outsideFraction > .01
        ? `Вне объёма около ${(msg.outsideFraction * 100).toFixed(1)}% пробных точек текущего кадра — они не попадут в модель. Увеличьте объём и начните заново.`
        : 'Текущий кадр: не более 1% пробных точек за границами объёма. Это не проверка полноты.';
    }
    ($('#btnRollback') as HTMLButtonElement).disabled = scan.busy || !msg.hasCheckpoint;
    $('#recoveryGuide').hidden = !(msg.lost && msg.reference);
    if (msg.lost && msg.reference) drawDepthPreview(msg.reference, '#referencePreview');
    $('#trackingStatus').textContent = msg.lost ? `ПАУЗА ЗАПИСИ · ${msg.reason || 'вернитесь к последнему виду'}` : msg.mode === 'icp' ? 'Положение принято · проверьте качество модели' : 'Режим без проверки трекинга';
    $('#trackingCard').dataset.state = msg.lost ? 'lost' : msg.mode === 'icp' ? 'tracking' : 'manual';
    if (msg.mesh?.indices.length) {
      const live: Mesh = msg.mesh; cameraToYUp(live); viewport.setMesh(live);
      recoveredDraft = live;
      if (!lastDraftSave || performance.now() - lastDraftSave >= 10000) {
        lastDraftSave = performance.now();
        if (saveTimer) { clearTimeout(saveTimer); saveTimer = null; }
        persistProject();
      }
      const cov = coverageMap(live.positions, bounds(live.positions).center, 14, 28);
      $('#hudCoverage').textContent = `${cov.percent.toFixed(0)}%`;
      drawGlobe(cov.cells, cov.rings, cov.sectors);
      $('#pillTris').textContent = `${compact(live.indices.length / 3)} △`;
    }
    updateScanStats();
  } else if (msg.type === 'rollback') {
    scan.frames = msg.frames; updateScanStats(); setCaptureBusy(false);
    ($('#btnFinish') as HTMLButtonElement).disabled = scan.frames < 3;
    ($('#btnRollback') as HTMLButtonElement).disabled = true;
    $('#recoveryGuide').hidden = true;
    $('#trackingStatus').textContent = 'Откат выполнен · соберите сохранённую модель';
    if (msg.mesh) { cameraToYUp(msg.mesh); viewport.setMesh(msg.mesh); recoveredDraft = msg.mesh; scheduleProjectSave(); }
    toast('Откат выполнен. Скан остановлен: можно собрать модель.', 'ok', 5000);
  } else if (msg.type === 'finish') {
    worker.terminate(); scan.worker = null;
    if (!msg.mesh) {
      setCaptureBusy(false); setStage('скан остановлен'); setHint('Недостаточно кадров для модели');
      toast('Слишком мало кадров — нужно минимум 3', 'warn'); return;
    }
    buildModelFromScan(msg.mesh);
  }
}

function updateScanStats(): void {
  const set = (k: string, v: string) => {
    const el = document.querySelector(`#scanStats [data-k="${k}"]`);
    if (el) el.textContent = v;
  };
  set('frames', String(scan.frames));
  set('rms', scan.rms === null ? '—' : `${(scan.rms * 1000).toFixed(2)} мм`);
  set('pairs', scan.pairs ? scan.pairs.toLocaleString('ru-RU') : '—');
  set('points', scan.points.toLocaleString('ru-RU'));
  set('min', scan.minD ? `${(scan.minD * 1000).toFixed(0)} мм` : '—');
  set('max', scan.maxD ? `${(scan.maxD * 1000).toFixed(0)} мм` : '—');
  $('#hudFrames').textContent = String(scan.frames);
}

function buildModelFromScan(raw: Mesh): void {
  setHint('Сборка модели…', 'is-busy');
  setTimeout(() => {
    try {
      let mesh = raw;
      if (mesh.indices.length === 0) { setHint('Пустой объём — проверьте дистанцию', 'is-error'); toast('Пустой объём — проверьте дистанцию', 'err'); return; }
      cameraToYUp(mesh);
      standardize(mesh);
      recoveredDraft = null;
      const frag = addFragment(mesh, `Скан ${new Date().toLocaleTimeString('ru-RU')}`);
      state.history = []; state.hIndex = -1;
      pushHistory('исходный скан');
      refreshScene();
      viewport.setCloud(null);
      viewport.frame();
      setMode('mesh');
      setStage('модель собрана'); setHint('Проверьте размеры и дефекты перед экспортом');
      const s = analyzeMesh(mesh);
      toast(`Готово: ${s.triangles.toLocaleString('ru-RU')} треугольников`, 'ok', 4000);
    } catch (e) {
      setHint('Ошибка сборки модели', 'is-error');
      toast(`Ошибка сборки: ${(e as Error).message}`, 'err', 6000);
    } finally { setCaptureBusy(false); }
  }, 60);
}

/* ------------------------------------------------------------------ */
/* import                                                              */
/* ------------------------------------------------------------------ */

async function importFiles(files: File[]): Promise<void> {
  for (const f of files) {
    try {
      setHint(`Чтение ${f.name}…`, 'is-busy');
      const buf = new Uint8Array(await f.arrayBuffer());
      let mesh = decodeMesh(buf, f.name);
      mesh = mergeVertices(mesh, 1e-6);
      mesh = removeDegenerateFaces(mesh);
      computeVertexNormals(mesh);
      mesh = compactMesh(mesh);
      // STL/OBJ/PLY carry no reliable length unit: use the explicit user choice.
      const unit = ($('#selImportUnit') as HTMLSelectElement).value as LengthUnit;
      convertCoordinates(mesh.positions, unit, 'meter');
      addFragment(mesh, f.name);
      toast(`Импортировано: ${f.name}`, 'ok');
    } catch (e) {
      toast(`Не удалось открыть ${f.name}: ${(e as Error).message}`, 'err', 5000);
    }
  }
  state.history = []; state.hIndex = -1;
  pushHistory('импорт');
  refreshScene();
  viewport.frame();
  setStage('файл загружен');
  setHint('Готово к работе');
}

/* ------------------------------------------------------------------ */
/* export                                                              */
/* ------------------------------------------------------------------ */

function currentFormat(): ExportFormat {
  const btn = document.querySelector('#formatGrid .fmt.is-active') as HTMLElement | null;
  return (btn?.dataset.format as ExportFormat) ?? 'stl-binary';
}

function updateExportSummary(): void {
  const m = activeMesh();
  if (!m) { $('#expSize').textContent = '—'; return; }
  const bytes = encodeMesh(m, currentFormat()).length;
  $('#expSize').textContent = formatBytes(bytes);
}

function doExport(): void {
  const m = visibleMesh();
  if (!m || m.indices.length === 0) { toast('Нечего экспортировать', 'warn'); return; }
  const fmt = currentFormat();
  const name = ($('#exportName') as HTMLInputElement).value.trim() || 'senseforge-scan';
  const unit = ($('#selExportUnit') as HTMLSelectElement).value as 'millimeter' | 'meter' | 'centimeter';
  // Scale to the requested unit so the file carries real-world size.
  const out = cloneMesh(m);
  convertCoordinates(out.positions, 'meter', unit);
  const bytes = encodeMesh(out, fmt, unit);
  downloadBytes(bytes, `${name}.${extensionFor(fmt)}`);
  toast(`Экспорт ${name}.${extensionFor(fmt)} · ${formatBytes(bytes.length)}`, 'ok', 4000);
}

function exportPng(): void {
  const url = viewport.snapshot();
  const a = document.createElement('a');
  a.href = url;
  a.download = `${($('#exportName') as HTMLInputElement).value || 'senseforge'}.png`;
  a.click();
  toast('Снимок сохранён', 'ok', 2000);
}

function copyReport(): void {
  const m = activeMesh();
  if (!m) { toast('Сцена пуста', 'warn'); return; }
  const s = analyzeMesh(m);
  const report = [
    `SenseForge — отчёт по модели`,
    `Проект: ${($('#projectName') as HTMLInputElement).value}`,
    `Фрагментов: ${state.fragments.length}`,
    `Вершин: ${s.vertices}`,
    `Треугольников: ${s.triangles}`,
    `Размеры (мм): ${(s.bounds.size[0] * 1000).toFixed(2)} × ${(s.bounds.size[1] * 1000).toFixed(2)} × ${(s.bounds.size[2] * 1000).toFixed(2)}`,
    `Площадь поверхности (мм²): ${(s.surfaceArea * 1e6).toFixed(1)}`,
    `Объём (мм³): ${(s.volume * 1e9).toFixed(1)}`,
    `Компонентов: ${s.components}`,
    `Граничных рёбер: ${s.boundaryEdges}`,
    `Немногообразных рёбер: ${s.nonManifoldEdges}`,
    `Замкнута: ${s.isWatertight ? 'да' : 'нет'}`,
  ].join('\n');
  void navigator.clipboard?.writeText(report);
  toast('Отчёт скопирован в буфер обмена', 'ok');
}

/* ------------------------------------------------------------------ */
/* mesh operations                                                     */
/* ------------------------------------------------------------------ */

function requireMesh(): Mesh | null {
  const m = activeMesh();
  if (!m || m.indices.length === 0) { toast('Сначала создайте или импортируйте модель', 'warn'); return null; }
  return m;
}

function run(label: string, fn: (m: Mesh) => Mesh): void {
  const frag = activeFragment();
  const m = requireMesh();
  if (!m || !frag) return;
  pushHistory(label);
  setHint(`${label}…`, 'is-busy');
  setTimeout(() => {
    try {
      frag.mesh = fn(m);
      components = null; // edits affect the full active mesh; rebuild the selectable groups
      afterEdit(label);
    } catch (e) {
      toast(`${label}: ${(e as Error).message}`, 'err', 5000);
    }
  }, 20);
}

function opSmooth(): void {
  const it = Number(($('#rngSmooth') as HTMLInputElement).value);
  const f = Number(($('#rngSmoothF') as HTMLInputElement).value) / 100;
  run(`Сглаживание ×${it}`, (m) => { laplacianSmooth(m, it, f); computeVertexNormals(m); return m; });
}

function opDecimate(): void {
  const pct = Number(($('#rngDecimate') as HTMLInputElement).value);
  run(`Упрощение до ${pct}%`, (m) => quadricDecimate(m, Math.max(64, Math.floor((m.indices.length / 3) * pct) / 100)));
}

function opWeld(): void {
  run('Сварка вершин', (m) => { const o = mergeVertices(m, 1e-6); computeVertexNormals(o); return o; });
}

function opIslands(): void {
  if (!window.confirm('Будет оставлена только самая большая связанная часть. Остальные, в том числе голова или мелкие детали, могут исчезнуть. Продолжить?')) return;
  run('Оставить крупнейшую часть', (m) => keepLargestComponent(m));
}

function opFill(): void {
  run('Закрытие дыр', (m) => { const o = fillHoles(m, 120); computeVertexNormals(o); return o; });
}

function opRecalcNormals(): void {
  run('Пересчёт нормалей', (m) => { computeVertexNormals(m); return m; });
}

function opCut(): void {
  const axis = (document.querySelector('#segAxis .is-active') as HTMLElement).dataset.axis as 'x' | 'y' | 'z';
  const m = requireMesh();
  if (!m) return;
  const bb = bounds(m.positions, vertexCount(m));
  const t = Number(($('#rngCut') as HTMLInputElement).value) / 100;
  const d = bb.min[axis === 'x' ? 0 : axis === 'y' ? 1 : 2] + (bb.max[axis === 'x' ? 0 : axis === 'y' ? 1 : 2] - bb.min[axis === 'x' ? 0 : axis === 'y' ? 1 : 2]) * t;
  const n: [number, number, number] = axis === 'x' ? [1, 0, 0] : axis === 'y' ? [0, 1, 0] : [0, 0, 1];
  const keep = ($('#swCutKeep') as HTMLElement).classList.contains('is-on');
  const cap = ($('#swCutCap') as HTMLElement).classList.contains('is-on');
  run(`Разрез по ${axis.toUpperCase()}`, (mm) => planeCut(mm, n, d, keep, cap));
}

function opOutlier(): void {
  const frag = activeFragment();
  const m = requireMesh();
  if (!m || !frag) return;
  const sigma = Number(($('#rngOutlier') as HTMLInputElement).value) / 10;
  pushHistory('удаление выбросов');
  setTimeout(() => {
    try {
      const cloud = meshToCloud(m);
      const keep = statisticalOutliers(cloud, 16, sigma);
      const kept = filterCloud(cloud, keep);
      const removed = (cloud.positions.length - kept.positions.length) / 3;
      // Deleting points means re-triangulating; rebuild a height-field mesh is not
      // possible, so keep the triangles whose vertices all survived.
      const remap = new Map<number, number>();
      const pos: number[] = [];
      for (let i = 0; i < keep.length; i++) {
        if (!keep[i]) continue;
        remap.set(i, pos.length / 3);
        pos.push(m.positions[i * 3], m.positions[i * 3 + 1], m.positions[i * 3 + 2]);
      }
      const idx: number[] = [];
      for (let i = 0; i < m.indices.length; i += 3) {
        const a = remap.get(m.indices[i]), b = remap.get(m.indices[i + 1]), c = remap.get(m.indices[i + 2]);
        if (a === undefined || b === undefined || c === undefined) continue;
        idx.push(a, b, c);
      }
      const out: Mesh = { positions: Float32Array.from(pos), indices: Uint32Array.from(idx) };
      computeVertexNormals(out);
      frag.mesh = out;
      afterEdit(`Удалено точек: ${removed.toLocaleString('ru-RU')}`);
    } catch (e) {
      toast(`Ошибка: ${(e as Error).message}`, 'err');
    }
  }, 20);
}

function opToYUp(): void {
  run('Камера → Y-вверх', (m) => { cameraToYUp(m); return m; });
}

function opGround(): void {
  run('Установка на плоскость', (m) => standardize(m));
}

function opCenterXY(): void {
  run('Центрирование XY', (m) => {
    const bb = bounds(m.positions, vertexCount(m));
    for (let i = 0; i < m.positions.length; i += 3) { m.positions[i] -= bb.center[0]; m.positions[i + 2] -= bb.center[2]; }
    return m;
  });
}

function opFlip(): void {
  run('Инвертирование', (m) => { flipWinding(m); return m; });
}

function opScale(): void {
  const k = Number(($('#selUnit') as HTMLSelectElement).value);
  run(`Масштаб ×${k}`, (m) => { for (let i = 0; i < m.positions.length; i++) m.positions[i] *= k; return m; });
}

/* ------------------------------------------------------------------ */
/* alignment                                                           */
/* ------------------------------------------------------------------ */

function opRotateFrag(axis: 'x' | 'y' | 'z', deg: number): void {
  const m = requireMesh();
  if (!m) return;
  const r = (deg * Math.PI) / 180;
  const c = Math.cos(r), s = Math.sin(r);
  pushHistory(`поворот ${axis.toUpperCase()} ${deg}°`);
  for (let i = 0; i < m.positions.length; i += 3) {
    const x = m.positions[i], y = m.positions[i + 1], z = m.positions[i + 2];
    if (axis === 'x') { m.positions[i + 1] = y * c - z * s; m.positions[i + 2] = y * s + z * c; }
    else if (axis === 'y') { m.positions[i] = x * c + z * s; m.positions[i + 2] = -x * s + z * c; }
    else { m.positions[i] = x * c - y * s; m.positions[i + 1] = x * s + y * c; }
  }
  computeVertexNormals(m);
  afterEdit(`Поворот ${deg}°`);
}

function opIcp(): void {
  const frag = activeFragment();
  const m = requireMesh();
  if (!m || !frag) return;
  const base = state.fragments[0];
  if (!base || base.id === frag.id) { toast('Нужен второй фрагмент как опора', 'warn'); return; }
  const maxDist = Number(($('#rngIcpDist') as HTMLInputElement).value) / 1000;
  pushHistory('ICP');
  setHint('Сведение ICP…', 'is-busy');
  ($('#btnIcp') as HTMLButtonElement).disabled = true;
  setTimeout(() => {
    try {
      const src = voxelDownsample(meshToCloud(m, false), 0.004);
      const dst = voxelDownsample(meshToCloud(base.mesh, false), 0.004);
      const res = icpRegister(src, dst, { iterations: 26, maxDistance: maxDist, trim: 0.72 });
      const M = res.matrix;
      for (let i = 0; i < m.positions.length; i += 3) {
        const x = m.positions[i], y = m.positions[i + 1], z = m.positions[i + 2];
        m.positions[i] = M[0] * x + M[1] * y + M[2] * z + M[3];
        m.positions[i + 1] = M[4] * x + M[5] * y + M[6] * z + M[7];
        m.positions[i + 2] = M[8] * x + M[9] * y + M[10] * z + M[11];
      }
      computeVertexNormals(m);
      $('#icpRms').textContent = `${(res.rms * 1000).toFixed(2)} мм`;
      $('#icpPairs').textContent = res.correspondences.toLocaleString('ru-RU');
      afterEdit(`ICP: RMS ${(res.rms * 1000).toFixed(2)} мм`);
    } catch (e) {
      toast(`ICP: ${(e as Error).message}`, 'err');
    } finally {
      ($('#btnIcp') as HTMLButtonElement).disabled = false;
    }
  }, 30);
}

function opMergeAll(): void {
  if (state.fragments.length < 2) { toast('Добавьте хотя бы два фрагмента', 'warn'); return; }
  const merged = mergeMeshes(state.fragments.map((f) => f.mesh));
  state.fragments = [];
  state.history = [];
  state.hIndex = -1;
  addFragment(merged, 'Объединённая модель');
  pushHistory('объединение');
  afterEdit('Фрагменты объединены');
  setStage('модель объединена');
}

/* ------------------------------------------------------------------ */
/* measurement                                                         */
/* ------------------------------------------------------------------ */

function toggleMeasure(): void {
  const btn = $('#btnMeasure');
  const on = !btn.classList.contains('is-on');
  btn.classList.toggle('is-on', on);
  viewport.setPicking(on);
  measureA = null;
  viewport.clearMeasurements();
  $('#measureReadout').innerHTML = '';
  $('#measureHint').classList.toggle('is-on', on);
  $('#measureHint').textContent = 'Кликните две точки на модели';
}

function onPick(p: [number, number, number]): void {
  if (!measureA) {
    measureA = p;
    $('#measureHint').textContent = 'Теперь вторая точка';
    return;
  }
  const g = viewport.addMeasurement(measureA, p);
  const d = (g as unknown as { userData: { distance: number } }).userData.distance;
  const el = document.createElement('div');
  el.className = 'mrow';
  el.textContent = `${(d * 1000).toFixed(2)} мм`;
  $('#measureReadout').appendChild(el);
  measureA = null;
  $('#measureHint').textContent = 'Кликните две точки на модели';
}

function setMode(mode: Mode): void {
  state.mode = mode;
  $$('.rail-btn[data-mode]').forEach((b) => b.classList.toggle('is-active', b.dataset.mode === mode));
  $$('.panel').forEach((p) => p.classList.toggle('is-active', p.dataset.panel === mode));
  const inspector = $('#inspector');
  if (window.innerWidth <= 1040) inspector.classList.toggle('is-open', mode !== 'settings');
  if (mode === 'export') updateExportSummary();
  if (mode === 'align') renderFragList();
  if (mode === 'mesh') updateMeshStats();
}

function bindRange(input: HTMLInputElement, out: HTMLElement, fmt: (v: number) => string): void {
  const sync = () => {
    const v = Number(input.value);
    out.textContent = fmt(v);
    const pct = ((v - Number(input.min)) / (Number(input.max) - Number(input.min))) * 100;
    input.style.setProperty('--fill', `${pct}%`);
  };
  input.addEventListener('input', sync);
  sync();
}

function setAccent(name: string): void {
  state.accent = name;
  document.documentElement.dataset.accent = name;
  $$('#swatches .swatch').forEach((s) => s.classList.toggle('is-active', s.dataset.accent === name));
  const map: Record<string, string> = {
    cyan: '#22d3ee', violet: '#a78bfa', emerald: '#34d399', amber: '#fbbf24', rose: '#fb7185',
  };
  viewport.setBeamColor(map[name] ?? '#22d3ee');
}

function restoreCaptureSettings(): void {
  const ids = ['depthNear', 'depthFar', 'selTsdfRes', 'selTsdfSize', 'selTracking', 'rngTurntable', 'selFps', 'selImportUnit', 'selExportUnit'];
  try {
    const saved = JSON.parse(localStorage.getItem('senseforge-capture-settings-v1') ?? '{}');
    for (const id of ids) {
      const el = document.getElementById(id) as HTMLInputElement | HTMLSelectElement | null;
      const value = saved[id];
      if (!el || typeof value !== 'string') continue;
      if (el instanceof HTMLSelectElement && !Array.from(el.options).some(o => o.value === value)) continue;
      if (el instanceof HTMLInputElement && !Number.isFinite(Number(value))) continue;
      el.value = value;
    }
  } catch { /* storage may be disabled */ }
  const save = () => {
    try { localStorage.setItem('senseforge-capture-settings-v1', JSON.stringify(Object.fromEntries(ids.map(id => [id, (document.getElementById(id) as HTMLInputElement | HTMLSelectElement).value])))); }
    catch { /* settings remain usable for this session */ }
  };
  for (const id of ids) document.getElementById(id)?.addEventListener('change', save);
}

function wire(): void {
  restoreCaptureSettings();
  ($('#projectName') as HTMLInputElement).addEventListener('input', scheduleProjectSave);
  $('#btnClearProject').addEventListener('click', () => {
    if (scan.busy) { toast('Дождитесь завершения текущей операции', 'warn'); return; }
    if (!window.confirm('Удалить весь проект и сохранённый черновик с этого устройства? Экспортированные файлы не удалятся.')) return;
    if (state.scanning) stopScan(false);
    scan.worker?.terminate(); scan.worker = null; scan.frames = 0; scan.inFlight = false;
    latestDepth = null; recoveredDraft = null; state.fragments = []; state.activeId = null;
    state.history = []; state.hIndex = -1; components = null;
    ($('#projectName') as HTMLInputElement).value = 'Без названия';
    ($('#btnFinish') as HTMLButtonElement).disabled = true;
    ($('#btnRollback') as HTMLButtonElement).disabled = true;
    ($('#btnDepthSnapshot') as HTMLButtonElement).disabled = true;
    viewport.setCloud(null); renderFragList(); refreshScene(); updateScanStats(); setStage('пустая сцена');
    if (saveTimer) { clearTimeout(saveTimer); saveTimer = null; }
    persistProject();
  });
  $('#btnSmallDebrisExport').addEventListener('click', () => $('#btnSmallDebris').click());
  $('#btnSmallDebris').addEventListener('click', () => {
    if (!components || !components.groups.length) { toast('Сначала постройте модель', 'warn'); return; }
    const threshold = Math.max(10, Math.floor(components.groups[0].length / 3 * .002));
    // The last group may combine many unrelated components when the UI limit is reached.
    const isSmall = (group: Uint32Array, i: number) => i > 0 && !(components!.groups.length === 20 && i === 19) && group.length / 3 < threshold;
    const count = components.groups.filter(isSmall).length;
    if (!count) { toast('Мелких отдельных групп не найдено', 'warn'); return; }
    if (!window.confirm(`Скрыть ${count} групп меньше ${threshold} треугольников? Мелкие детали могут исчезнуть. Их можно снова включить галочками.`)) return;
    components.enabled = components.groups.map((group, i) => components!.enabled[i] && !isSmall(group, i));
    syncComponents(); showSelectedComponents();
  });
  $('#btnDepthSnapshot').addEventListener('click', () => {
    if (!latestDepth || scan.busy) return;
    const mesh = organizedMeshFromDepth(latestDepth, .015);
    if (!mesh.indices.length) { toast('Недостаточно глубины для модели одного вида', 'warn'); return; }
    cameraToYUp(mesh); standardize(mesh); addFragment(mesh, 'Кадр глубины');
    state.history = []; state.hIndex = -1; pushHistory('кадр глубины');
    refreshScene(); viewport.frame(); setMode('mesh');
    toast('Создана модель одного вида. Невидимые участки остались открытыми.', 'ok', 5000);
  });
  for (const [id, enabled] of [['componentsAll', true], ['componentsNone', false]] as const) {
    $('#' + id).addEventListener('click', () => {
      if (!components) return;
      components.enabled.fill(enabled); syncComponents(); showSelectedComponents();
    });
  }
  $$('.rail-btn[data-mode]').forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode as Mode)));

  ($('#daemonUrl') as HTMLInputElement).value = daemonUrlFromLocation() || '';
  $('#btnConnect').addEventListener('click', async () => {
    if (scan.busy || state.scanning) return;
    setCaptureBusy(true);
    try {
      $('#captureErrorBox').hidden = true;
      setHint('Подключение к демону…', 'is-busy');
      const be = await ensureBackend();
      if (be) { toast('Служба доступна. Сканер проверяется при запуске потока.', 'ok'); setHint('Служба доступна'); }
    } finally { setCaptureBusy(false); }
  });

  $('#btnStartScan').addEventListener('click', () => void startScan());
  $('#btnPause').addEventListener('click', togglePause);
  $('#btnPauseScan').addEventListener('click', togglePause);
  $('#btnStop').addEventListener('click', () => stopScan(false));
  $('#btnRollback').addEventListener('click', () => {
    if (!scan.worker || scan.busy) return;
    stopScan(false); setCaptureBusy(true);
    ($('#btnRollback') as HTMLButtonElement).disabled = true;
    scan.worker.postMessage({ type: 'rollback' });
  });
  $('#btnFinish').addEventListener('click', () => stopScan(true));

  $('#btnAddFrag').addEventListener('click', () => $('#fileInput').click());
  $('#fileInput').addEventListener('change', (e) => {
    const files = Array.from((e.target as HTMLInputElement).files ?? []);
    void importFiles(files);
    (e.target as HTMLInputElement).value = '';
  });

  // drag & drop
  const stage = $('#stage');
  let dragDepth = 0;
  window.addEventListener('dragenter', (e) => {
    e.preventDefault();
    dragDepth++;
    $('#dropHint').classList.add('is-on');
  });
  window.addEventListener('dragleave', (e) => {
    e.preventDefault();
    if (--dragDepth <= 0) { dragDepth = 0; $('#dropHint').classList.remove('is-on'); }
  });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    $('#dropHint').classList.remove('is-on');
    const files = Array.from(e.dataTransfer?.files ?? []);
    if (files.length) void importFiles(files);
  });
  void stage;

  // viewport toolbar
  $('#segPreset').addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest('button[data-preset]') as HTMLElement | null;
    if (!btn) return;
    $$('#segPreset button').forEach((b) => b.classList.toggle('is-active', b === btn));
    viewport.setPreset(btn.dataset.preset as MaterialPreset);
  });
  $('#btnWire').addEventListener('click', (e) => {
    const on = !(e.currentTarget as HTMLElement).classList.contains('is-on');
    (e.currentTarget as HTMLElement).classList.toggle('is-on', on);
    viewport.setWireframe(on);
  });
  $('#btnFrame').addEventListener('click', () => viewport.frame());
  $('#btnSpin').addEventListener('click', (e) => {
    const el = e.currentTarget as HTMLElement;
    const on = !el.classList.contains('is-on');
    el.classList.toggle('is-on', on);
    viewport.setTurntable(on ? 0.5 : 0);
  });
  $('#btnMeasure').addEventListener('click', toggleMeasure);
  $('#btnShot').addEventListener('click', exportPng);

  // scan panel
  const updateVoxel = () => { const size = Number(($('#selTsdfSize') as HTMLSelectElement).value); const res = Number(($('#selTsdfRes') as HTMLSelectElement).value); $('#voxelHint').textContent = Number.isFinite(size) ? `Шаг сетки — ${(1000 * size / res).toFixed(2)} мм. Это не точность сканирования.` : 'Авто: размер определяется по первому принятому виду; шаг зависит от размера.'; };
  $('#btnFaceDetail').addEventListener('click', () => {
    if (state.scanning || scan.busy) return;
    for (const [id, value] of [['selTsdfSize', '0.4'], ['selTsdfRes', '176']] as const) {
      const select = $('#' + id) as HTMLSelectElement; select.value = value; select.dispatchEvent(new Event('change'));
    }
    toast('Настроена мелкая сетка. Вся голова и фон могут не поместиться в объём.', 'warn', 6000);
  });
  $('#selTsdfSize').addEventListener('change', updateVoxel);
  $('#selTsdfRes').addEventListener('change', updateVoxel); updateVoxel();
  bindRange($('#rngTurntable') as HTMLInputElement, $('#rngTurntableVal'), (v) => `${v > 0 ? '' : '−'}${Math.abs(v)}°/с`);
  const syncTracking = () => {
    const mode = ($('#selTracking') as HTMLSelectElement).value;
    ($('#rowTurntable') as HTMLElement).style.display = mode === 'turntable' ? '' : 'none';
  };
  $('#selTracking').addEventListener('change', syncTracking);
  syncTracking();
  bindRange($('#viewExposure') as HTMLInputElement, $('#viewExposureVal'), v => (v / 100).toFixed(2));
  bindRange($('#viewWireOpacity') as HTMLInputElement, $('#viewWireOpacityVal'), v => `${v}%`);
  $('#viewExposure').addEventListener('input', () => viewport.setExposure(Number(($('#viewExposure') as HTMLInputElement).value) / 100));
  $('#viewWireOpacity').addEventListener('input', () => viewport.setWireOpacity(Number(($('#viewWireOpacity') as HTMLInputElement).value) / 100));
  bindRange($('#rngSmooth') as HTMLInputElement, $('#rngSmoothVal'), (v) => String(v));
  bindRange($('#rngSmoothF') as HTMLInputElement, $('#rngSmoothFVal'), (v) => (v / 100).toFixed(1));
  bindRange($('#rngDecimate') as HTMLInputElement, $('#rngDecimateVal'), (v) => `${v}%`);
  bindRange($('#rngCut') as HTMLInputElement, $('#rngCutVal'), (v) => `${v}%`);
  bindRange($('#rngOutlier') as HTMLInputElement, $('#rngOutlierVal'), (v) => `${(v / 10).toFixed(1)}σ`);
  bindRange($('#rngIcpDist') as HTMLInputElement, $('#rngIcpDistVal'), (v) => `${v} мм`);

  for (const id of ['swCutKeep', 'swCutCap', 'swTurntable', 'swCloudDepth', 'swEco']) {
    const el = $(`#${id}`);
    el.addEventListener('click', () => {
      const on = !el.classList.contains('is-on');
      el.classList.toggle('is-on', on);
      el.setAttribute('aria-checked', String(on));
      if (id === 'swTurntable') viewport.setTurntable(on ? 0.35 : 0);
      if (id === 'swEco') viewport.setFpsCap(on ? 30 : 0);
      if (id === 'swCloudDepth' && scan.cloud) viewport.setCloud(scan.cloud, on ? 'depth' : 'rgb');
    });
  }

  // mesh panel
  $('#btnSmooth').addEventListener('click', opSmooth);
  $('#btnDecimate').addEventListener('click', opDecimate);
  $('#btnWeld').addEventListener('click', opWeld);
  $('#btnIslands').addEventListener('click', opIslands);
  $('#btnFill').addEventListener('click', opFill);
  $('#btnRecalcN').addEventListener('click', opRecalcNormals);
  $('#btnUndo').addEventListener('click', undo);
  $('#btnRedo').addEventListener('click', redo);

  // repair panel
  $('#segAxis').addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest('button[data-axis]') as HTMLElement | null;
    if (!btn) return;
    $$('#segAxis button').forEach((b) => b.classList.toggle('is-active', b === btn));
  });
  $('#btnCut').addEventListener('click', opCut);
  $('#btnToYUp').addEventListener('click', opToYUp);
  $('#btnGround').addEventListener('click', opGround);
  $('#btnCenterXY').addEventListener('click', opCenterXY);
  $('#btnFlip').addEventListener('click', opFlip);
  $('#btnScale').addEventListener('click', opScale);
  $('#btnOutlier').addEventListener('click', opOutlier);

  // align panel
  $$('[data-rot]').forEach((b) => b.addEventListener('click', () => {
    const v = b.dataset.rot!;
    if (v === 'y-90') opRotateFrag('y', -90);
    if (v === 'y+90') opRotateFrag('y', 90);
    if (v === 'x+90') opRotateFrag('x', 90);
    if (v === 'z+90') opRotateFrag('z', 90);
  }));
  $('#btnIcp').addEventListener('click', opIcp);
  $('#btnMergeAll').addEventListener('click', opMergeAll);

  // export panel
  $('#formatGrid').addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest('button[data-format]') as HTMLElement | null;
    if (!btn) return;
    $$('#formatGrid .fmt').forEach((b) => b.classList.toggle('is-active', b === btn));
    updateExportSummary();
  });
  $('#selExportUnit').addEventListener('change', updateExportSummary);
  $('#exportName').addEventListener('input', updateExportSummary);
  $('#btnExport').addEventListener('click', doExport);
  $('#btnExportPng').addEventListener('click', exportPng);
  $('#btnCopyStats').addEventListener('click', copyReport);

  // settings
  $('#swatches').addEventListener('click', (e) => {
    const b = (e.target as HTMLElement).closest('.swatch') as HTMLElement | null;
    if (b?.dataset.accent) setAccent(b.dataset.accent);
  });
  $('#btnTheme').addEventListener('click', () => {
    const order = ['cyan', 'violet', 'emerald', 'amber', 'rose'];
    setAccent(order[(order.indexOf(state.accent) + 1) % order.length]);
  });
  $('#btnProbeUsb').addEventListener('click', async () => {
    const list = $('#usbList');
    list.textContent = 'Проверяем службу…';
    const target = ($('#daemonUrl') as HTMLInputElement).value.trim() || daemonUrlFromLocation();
    const base = target ? target.replace(/^ws/, 'http').replace(/\/$/, '') : '/daemon';
    try {
      const res = await fetch(base + '/api/health', { signal: AbortSignal.timeout(2500) });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      list.textContent = data.backend ? `Служба отвечает · источник: ${data.backend}` : 'Служба отвечает. Сканер будет проверен при начале захвата.';
    } catch {
      list.textContent = 'Служба недоступна. Проверьте окно SenseForge capture и повторите запуск ярлыка.';
    }
  });

  // help
  $('#btnHelp').addEventListener('click', () => { $('#helpModal').hidden = false; });
  $('#btnHelpClose').addEventListener('click', () => { $('#helpModal').hidden = true; });
  $('#helpModal').addEventListener('click', (e) => { if (e.target === $('#helpModal')) $('#helpModal').hidden = true; });
  $('#helpBody').innerHTML = helpHtml();

  // keyboard
  window.addEventListener('keydown', (e) => {
    const tag = (e.target as HTMLElement).tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); return; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); setMode('export'); doExport(); return; }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const map: Record<string, Mode> = { '1': 'scan', '2': 'mesh', '3': 'repair', '4': 'align', '5': 'export', '6': 'settings' };
    if (map[e.key]) { setMode(map[e.key]); return; }
    switch (e.key.toLowerCase()) {
      case ' ': e.preventDefault(); void startScan(); break;
      case 'f': viewport.frame(); break;
      case 'w': ($('#btnWire') as HTMLElement).click(); break;
      case 't': ($('#btnSpin') as HTMLElement).click(); break;
      case 'm': toggleMeasure(); break;
      case 'escape': $('#helpModal').hidden = true; $('#inspector').classList.remove('is-open'); break;
    }
  });

  window.addEventListener('resize', () => viewport.resize());
}

function helpHtml(): string {
  return `
    <div class="callout">Sense 2 снят с поддержки 3D Systems в 2022 году. SenseForge не требует аккаунта, облака и интернета — всё считается локально.</div>
    <h4>Как отсканировать реально</h4>
    <ol>
      <li>На ПК с Windows 10/11 запустите <code>python daemon/senseforge_daemon.py</code>.</li>
      <li>Подключите Sense 2 в <b>USB 3.0</b> (синий порт). Демон попробует открыть поток через librealsense и pyrealsense2; совместимость устройства нужно проверить.</li>
      <li>Нажмите «Связать», затем «Начать сканирование». Убедитесь, что в поле глубины виден объект.</li>
      <li>При потере трекинга наведите сканер на последний надёжный вид. Ненадёжные кадры не добавляются; при ошибке можно откатиться к контрольной точке.</li>
    </ol>
    <h4>Горячие клавиши</h4>
    <p><kbd>Space</kbd> старт/пауза · <kbd>F</kbd> вписать · <kbd>W</kbd> каркас · <kbd>T</kbd> вращение · <kbd>M</kbd> линейка · <kbd>Ctrl</kbd>+<kbd>Z</kbd> отмена</p>
  `;
}

/* ------------------------------------------------------------------ */
/* boot                                                                */
/* ------------------------------------------------------------------ */

async function boot(): Promise<void> {
  const canvas = $('#gl') as HTMLCanvasElement;
  try {
    viewport = new Viewport(canvas, {
      onPick: (p) => onPick(p),
      onStats: (s) => {
        $('#pillFps').textContent = `${s.fps} fps`;
        $('#bbDraw').textContent = `${s.drawCalls} calls · ${compact(s.triangles)} tri`;
      },
    });
  } catch (e) {
    document.body.innerHTML = `<div style="padding:40px;font-family:system-ui;color:#e9eef8;background:#05070c">
      <h2>WebGL недоступен</h2><p>${escapeHtml((e as Error).message)}</p>
      <p>Включите аппаратное ускорение графики в браузере (Chrome: chrome://gpu).</p></div>`;
    return;
  }

  try {
    projectStore = new ProjectStore();
    const saved = await projectStore.load();
    if (saved?.version === 1 && Array.isArray(saved.fragments)) {
      state.fragments = saved.fragments;
      state.activeId = saved.activeId;
      uid = Math.max(0, ...state.fragments.map(f => /^f\d+$/.test(f.id) ? Number(f.id.slice(1)) : 0));
      ($('#projectName') as HTMLInputElement).value = saved.name || 'Без названия';
      if (saved.draft?.indices?.length) {
        state.fragments.push({ id: `f${++uid}`, name: 'Восстановленный черновик скана', mesh: saved.draft });
        state.activeId = state.fragments[state.fragments.length - 1].id;
        toast('Восстановлена последняя сохранённая сетка скана. Сам захват продолжить нельзя.', 'warn', 7000);
      }
      renderFragList();
      if (state.activeId) pushHistory('восстановленный проект');
    }
    projectReady = true;
    $('#projectStorageStatus').textContent = 'Локальное сохранение включено';
  } catch {
    projectStore = null; projectReady = true;
    $('#projectStorageStatus').textContent = 'Хранилище недоступно: экспортируйте модель вручную';
    toast('Локальное сохранение недоступно. Экспортируйте модели вручную.', 'err', 7000);
  }
  wire();
  if (state.fragments.length) { refreshScene(); viewport.frame(); }
  setAccent('cyan');
  setMode('scan');
  viewport.setPicking(false);
  viewport.frame();

  // Reveal an empty workspace: never fabricate a preview model.
  $('#app').classList.add('is-ready');
  $('#app').setAttribute('aria-hidden', 'false');
  setTimeout(() => $('#splash').classList.add('is-done'), 260);

  setHint('Подключите сканер Sense 2 и начните сканирование');
  viewport.frame();
  updateMeshStats();
}

// Offline shell for the installed PWA (Windows). Dev keeps hitting the
// Vite server directly so the preview always mirrors the source on disk.
if (import.meta.env.PROD && 'serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('/sw.js').catch(() => { /* offline is best-effort */ });
  });
}

void boot();
