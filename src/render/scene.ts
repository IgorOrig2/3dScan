/**
 * SenseForge — WebGL viewport.
 *
 * Everything visual lives here: the studio environment, the gradient backdrop,
 * the fade-out floor grid, the material presets, the point-cloud shaders and the
 * scanning beam. Deliberately free of any DOM/layout concerns.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

import type { Mesh, PointCloud } from '@core/mesh';
import { meshBounds } from '@core/mesh';

export type MaterialPreset = 'clay' | 'chrome' | 'normals' | 'xray' | 'depth' | 'wire';

export interface ViewportEvents {
  onPick?: (p: [number, number, number]) => void;
  onHover?: (p: [number, number, number] | null) => void;
  onStats?: (s: { fps: number; drawCalls: number; triangles: number }) => void;
}

const BG_TOP = '#080c15';
const BG_BOTTOM = '#04060b';

function gradientTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 4; c.height = 256;
  const ctx = c.getContext('2d')!;
  const g = ctx.createLinearGradient(0, 0, 0, 256);
  g.addColorStop(0, '#0b1220');
  g.addColorStop(0.45, BG_TOP);
  g.addColorStop(1, BG_BOTTOM);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 4, 256);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.needsUpdate = true;
  return t;
}

const FLOOR_VERT = /* glsl */`
  varying vec3 vWorld;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorld = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const FLOOR_FRAG = /* glsl */`
  varying vec3 vWorld;
  uniform vec3  uColor;
  uniform float uScale;
  uniform float uRadius;

  float gridLine(vec2 p) {
    vec2 g = abs(fract(p - 0.5) - 0.5) / fwidth(p);
    return 1.0 - min(min(g.x, g.y), 1.0);
  }

  void main() {
    float r = length(vWorld.xz) / uRadius;
    float fade = smoothstep(1.0, 0.15, r);
    float minor = gridLine(vWorld.xz * uScale) * 0.30;
    float major = gridLine(vWorld.xz * uScale * 0.1) * 0.75;
    float a = max(minor, major) * fade;
    if (a < 0.002) discard;
    gl_FragColor = vec4(uColor, a);
  }
`;

const CLOUD_VERT = /* glsl */`
  uniform float uSize;
  uniform float uScaleRef;
  varying vec3 vColor;
  varying float vDepth;
  void main() {
    vColor = color;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vDepth = -mv.z;
    gl_PointSize = clamp(uSize * (uScaleRef / max(-mv.z, 0.05)), 1.0, 14.0);
    gl_Position = projectionMatrix * mv;
  }
`;

export class Viewport {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;

  private objectGroup = new THREE.Group();
  private meshObject: THREE.Mesh | null = null;
  private wireObject: THREE.Mesh | null = null;
  private cloudObject: THREE.Points | null = null;
  private measureGroup = new THREE.Group();
  private beam: THREE.Mesh;
  private beamLight: THREE.PointLight;

  private preset: MaterialPreset = 'clay';
  private wireframeOn = true;
  private wireOpacity = .10;
  private turntable = 0;
  private raf = 0;
  private frames = 0;
  private fpsClock = performance.now();
  private fps = 0;
  private disposed = false;
  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2();
  private downAt = [0, 0];
  private picking = false;
  private envMap: THREE.Texture | null = null;
  private clock = new THREE.Clock();
  private fpsCap = 0;
  private lastFrameAt = 0;

  constructor(private canvas: HTMLCanvasElement, private events: ViewportEvents = {}) {
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;

    this.scene.background = gradientTexture();
    this.scene.fog = new THREE.Fog(BG_BOTTOM, 2.2, 7.5);

    this.camera = new THREE.PerspectiveCamera(42, 1, 0.01, 60);
    this.camera.position.set(0.62, 0.36, 0.72);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.075;
    this.controls.target.set(0, 0.08, 0);
    this.controls.minDistance = 0.08;
    this.controls.maxDistance = 8;
    this.controls.zoomSpeed = 0.9;

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.envMap = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environment = this.envMap;
    pmrem.dispose();

    // Lights: a key, a cool rim and a soft fill — the classic studio three-point.
    const key = new THREE.DirectionalLight(0xffffff, 2.1);
    key.position.set(1.6, 2.6, 1.9);
    const rim = new THREE.DirectionalLight(0x66d9ff, 2.6);
    rim.position.set(-2.2, 1.1, -2.0);
    const fill = new THREE.DirectionalLight(0xa78bfa, 0.75);
    fill.position.set(-1.2, -1.4, 1.6);
    this.scene.add(key, rim, fill, new THREE.AmbientLight(0x334155, 0.55));

    // Floor grid
    const floorGeo = new THREE.PlaneGeometry(14, 14);
    const floorMat = new THREE.ShaderMaterial({
      vertexShader: FLOOR_VERT,
      fragmentShader: FLOOR_FRAG,
      uniforms: {
        uColor: { value: new THREE.Color('#2b6f8f') },
        uScale: { value: 40.0 },
        uRadius: { value: 4.2 },
      },
      transparent: true,
      depthWrite: false,
    });
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -0.001;
    this.scene.add(floor);

    // Soft contact glow under the object
    const glowTex = makeRadialTexture();
    const glow = new THREE.Mesh(
      new THREE.PlaneGeometry(1.1, 1.1),
      new THREE.MeshBasicMaterial({ map: glowTex, transparent: true, opacity: 0.35, blending: THREE.AdditiveBlending, depthWrite: false, color: new THREE.Color('#1d7f9e') }),
    );
    glow.rotation.x = -Math.PI / 2;
    glow.position.y = 0.002;
    this.scene.add(glow);

    // Scan beam
    const beamMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color('#22d3ee'),
      transparent: true,
      opacity: 0.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.beam = new THREE.Mesh(new THREE.PlaneGeometry(2.2, 0.006), beamMat);
    this.beam.rotation.x = -Math.PI / 2;
    this.beam.visible = false;
    this.scene.add(this.beam);

    this.beamLight = new THREE.PointLight(0x22d3ee, 0, 1.6, 2);
    this.scene.add(this.beamLight);

    this.scene.add(this.objectGroup, this.measureGroup);

    canvas.addEventListener('pointerdown', this.onPointerDown);
    canvas.addEventListener('pointerup', this.onPointerUp);
    canvas.addEventListener('pointermove', this.onPointerMove);

    this.resize();
    this.loop();
  }

  /* ---------------- public API ---------------- */

  setPicking(on: boolean): void { this.picking = on; }

  setMesh(mesh: Mesh | null): void {
    if (this.meshObject) {
      this.objectGroup.remove(this.meshObject);
      this.meshObject.geometry.dispose();
      this.meshObject = null;
    }
    if (this.wireObject) {
      this.objectGroup.remove(this.wireObject);
      this.wireObject = null;
    }
    if (!mesh || mesh.indices.length === 0) return;

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(mesh.positions, 3));
    geo.setIndex(new THREE.BufferAttribute(mesh.indices, 1));
    if (mesh.normals && mesh.normals.length === mesh.positions.length) {
      geo.setAttribute('normal', new THREE.BufferAttribute(mesh.normals, 3));
    } else {
      geo.computeVertexNormals();
    }
    if (mesh.colors && mesh.colors.length === mesh.positions.length) {
      geo.setAttribute('color', new THREE.BufferAttribute(mesh.colors, 3));
    }
    geo.computeBoundingSphere();
    geo.computeBoundingBox();

    const obj = new THREE.Mesh(geo, this.makeMaterial(mesh));
    obj.castShadow = false;
    obj.receiveShadow = false;
    this.meshObject = obj;
    this.objectGroup.add(obj);

    const wireGeo = new THREE.BufferGeometry();
    wireGeo.setAttribute('position', geo.getAttribute('position'));
    wireGeo.setIndex(geo.getIndex());
    const wire = new THREE.Mesh(wireGeo, new THREE.MeshBasicMaterial({
      color: 0x38bdf8, wireframe: true, transparent: true, opacity: this.wireOpacity, depthWrite: false,
    }));
    wire.visible = this.wireframeOn && this.preset !== 'wire';
    this.wireObject = wire;
    this.objectGroup.add(wire);

    this.updateBeamHeight();
  }

  setCloud(cloud: PointCloud | null, mode: 'rgb' | 'depth' | 'normal' = 'depth'): void {
    if (this.cloudObject) {
      this.objectGroup.remove(this.cloudObject);
      this.cloudObject.geometry.dispose();
      (this.cloudObject.material as THREE.Material).dispose();
      this.cloudObject = null;
    }
    if (!cloud || cloud.positions.length === 0) return;

    const n = cloud.positions.length / 3;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(cloud.positions, 3));

    const colors = new Float32Array(n * 3);
    if (mode === 'rgb' && cloud.colors) {
      colors.set(cloud.colors);
    } else if (mode === 'normal' && cloud.normals) {
      for (let i = 0; i < n * 3; i++) colors[i] = cloud.normals[i] * 0.5 + 0.5;
    } else {
      // depth ramp: thermal palette by distance from the sensor origin
      let min = Infinity, max = -Infinity;
      for (let i = 0; i < n; i++) {
        const z = cloud.positions[i * 3 + 2];
        if (z < min) min = z;
        if (z > max) max = z;
      }
      const span = Math.max(max - min, 1e-6);
      for (let i = 0; i < n; i++) {
        const t = (cloud.positions[i * 3 + 2] - min) / span;
        const [r, g, b] = thermal(t);
        colors[i * 3] = r; colors[i * 3 + 1] = g; colors[i * 3 + 2] = b;
      }
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geo.computeBoundingSphere();

    const mat = new THREE.ShaderMaterial({
      vertexShader: CLOUD_VERT,
      fragmentShader: /* glsl */`
        varying vec3 vColor;
        void main() {
          vec2 c = gl_PointCoord - 0.5;
          float d = dot(c, c);
          if (d > 0.25) discard;
          float a = smoothstep(0.25, 0.02, d);
          gl_FragColor = vec4(vColor, a);
        }
      `,
      uniforms: { uSize: { value: 2.6 }, uScaleRef: { value: 1.0 } },
      transparent: true,
      depthWrite: false,
      vertexColors: true,
    });
    const pts = new THREE.Points(geo, mat);
    pts.frustumCulled = false;
    this.cloudObject = pts;
    this.objectGroup.add(pts);
  }

  setPreset(p: MaterialPreset): void {
    this.preset = p;
    if (!this.meshObject) return;
    const old = this.meshObject.material as THREE.Material;
    const geo = this.meshObject.geometry;
    this.meshObject.material = this.makeMaterial({
      positions: geo.getAttribute('position').array as Float32Array,
      indices: (geo.getIndex()?.array ?? new Uint32Array(0)) as Uint32Array,
      normals: (geo.getAttribute('normal')?.array ?? undefined) as Float32Array | undefined,
      colors: (geo.getAttribute('color')?.array ?? undefined) as Float32Array | undefined,
    });
    old.dispose();
    if (this.wireObject) this.wireObject.visible = this.wireframeOn && p !== 'wire';
    if (this.cloudObject) this.cloudObject.visible = p !== 'clay' && p !== 'chrome';
  }

  setWireframe(on: boolean): void {
    this.wireframeOn = on;
    if (this.wireObject) this.wireObject.visible = on && this.preset !== 'wire';
  }

  setExposure(value: number): void { this.renderer.toneMappingExposure = Math.max(.5, Math.min(2, value)); }
  setWireOpacity(value: number): void {
    this.wireOpacity = Math.max(0, Math.min(1, value));
    if (this.wireObject) (this.wireObject.material as THREE.MeshBasicMaterial).opacity = this.wireOpacity;
  }

  setTurntable(speed: number): void { this.turntable = speed; }

  /** 0 = uncapped. */
  setFpsCap(cap: number): void { this.fpsCap = cap; }

  setBeamColor(hex: string): void {
    (this.beam.material as THREE.MeshBasicMaterial).color.set(hex);
    this.beamLight.color.set(hex);
  }

  setBeam(active: boolean, y = 0.1): void {
    this.beam.visible = active;
    (this.beam.material as THREE.MeshBasicMaterial).opacity = active ? 0.55 : 0;
    this.beamLight.intensity = active ? 1.6 : 0;
    this.beam.position.y = y;
    this.beamLight.position.set(0, y, 0);
  }

  private updateBeamHeight(): void {
    if (!this.meshObject) return;
    this.meshObject.geometry.computeBoundingBox();
    const bb = this.meshObject.geometry.boundingBox;
    if (!bb) return;
    const cy = (bb.min.y + bb.max.y) / 2;
    this.setBeam(this.beam.visible, cy);
  }

  frame(bounds?: { min: [number, number, number]; max: [number, number, number] }): void {
    const bb = bounds ?? (this.meshObject ? threeBoxToTuple(this.meshObject.geometry.boundingBox!) : undefined);
    if (!bb) {
      this.camera.position.set(0.62, 0.36, 0.72);
      this.controls.target.set(0, 0.08, 0);
      this.controls.update();
      return;
    }
    const size = Math.max(bb.max[0] - bb.min[0], bb.max[1] - bb.min[1], bb.max[2] - bb.min[2]);
    const dist = (size * 1.35) / Math.tan((this.camera.fov * Math.PI) / 360);
    const center: [number, number, number] = [
      (bb.min[0] + bb.max[0]) / 2, (bb.min[1] + bb.max[1]) / 2, (bb.min[2] + bb.max[2]) / 2,
    ];
    const dir = new THREE.Vector3(0.72, 0.42, 0.86).normalize();
    this.camera.position.set(center[0] + dir.x * dist, center[1] + dir.y * dist, center[2] + dir.z * dist);
    this.controls.target.set(center[0], center[1], center[2]);
    this.controls.update();
  }

  resetView(): void {
    this.camera.position.set(0.62, 0.36, 0.72);
    this.controls.target.set(0, 0.08, 0);
    this.controls.update();
  }

  resize(): void {
    const parent = this.canvas.parentElement;
    const w = parent?.clientWidth ?? this.canvas.clientWidth;
    const h = parent?.clientHeight ?? this.canvas.clientHeight;
    if (w === 0 || h === 0) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  getFps(): number { return this.fps; }

  /* ---------------- measurement ---------------- */

  addMeasurement(a: [number, number, number], b: [number, number, number]): THREE.Group {
    const g = new THREE.Group();
    const va = new THREE.Vector3(...a), vb = new THREE.Vector3(...b);
    const geo = new THREE.BufferGeometry().setFromPoints([va, vb]);
    const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.95 }));
    g.add(line);
    for (const p of [va, vb]) {
      const dot = new THREE.Mesh(
        new THREE.SphereGeometry(0.0035, 16, 12),
        new THREE.MeshBasicMaterial({ color: 0x22d3ee }),
      );
      dot.position.copy(p);
      g.add(dot);
    }
    const dist = va.distanceTo(vb);
    const mid = va.clone().add(vb).multiplyScalar(0.5);
    const perp = new THREE.Vector3().subVectors(vb, va).cross(new THREE.Vector3(0, 1, 0));
    if (perp.lengthSq() < 1e-9) perp.set(1, 0, 0);
    perp.normalize().multiplyScalar(0.012);
    g.add(this.makeTick(va, perp), this.makeTick(vb, perp));
    (g as THREE.Group & { userData: { distance: number; mid: THREE.Vector3 } }).userData = { distance: dist, mid };
    this.measureGroup.add(g);
    return g;
  }

  private makeTick(at: THREE.Vector3, perp: THREE.Vector3): THREE.Line {
    const geo = new THREE.BufferGeometry().setFromPoints([at.clone().sub(perp), at.clone().add(perp)]);
    return new THREE.Line(geo, new THREE.LineBasicMaterial({ color: 0x22d3ee }));
  }

  clearMeasurements(): void {
    for (const child of [...this.measureGroup.children]) {
      this.measureGroup.remove(child);
      const c = child as THREE.Mesh;
      c.geometry?.dispose();
    }
  }

  /* ---------------- internals ---------------- */

  private makeMaterial(mesh: Mesh): THREE.Material {
    const hasColor = !!mesh.colors && mesh.colors.length === mesh.positions.length;
    switch (this.preset) {
      case 'normals':
        return new THREE.MeshNormalMaterial({ flatShading: false });
      case 'xray':
        return new THREE.MeshBasicMaterial({
          color: 0x38bdf8, transparent: true, opacity: 0.14,
          blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
        });
      case 'wire':
        return new THREE.MeshBasicMaterial({ color: 0x22d3ee, wireframe: true, transparent: true, opacity: 0.55 });
      case 'chrome':
        return new THREE.MeshStandardMaterial({
          color: hasColor ? 0xffffff : 0xdfe7f2,
          vertexColors: hasColor,
          metalness: 0.96, roughness: 0.12, envMapIntensity: 1.5,
        });
      case 'depth':
        return new THREE.MeshStandardMaterial({
          color: 0x9fb3c8, metalness: 0.15, roughness: 0.62,
          emissive: new THREE.Color(0x0b2a3a), emissiveIntensity: 0.7,
        });
      case 'clay':
      default:
        return new THREE.MeshPhysicalMaterial({
          color: hasColor ? 0xffffff : 0xe4ebf5,
          vertexColors: hasColor,
          metalness: 0.04,
          roughness: 0.52,
          clearcoat: 0.35,
          clearcoatRoughness: 0.42,
          sheen: 0.35,
          sheenColor: new THREE.Color(0x88b6d6),
          envMapIntensity: 1.05,
        });
    }
  }

  private onPointerDown = (e: PointerEvent): void => {
    this.downAt = [e.clientX, e.clientY];
  };

  private onPointerUp = (e: PointerEvent): void => {
    const dx = e.clientX - this.downAt[0], dy = e.clientY - this.downAt[1];
    if (dx * dx + dy * dy > 36) return; // it was a drag
    if (!this.picking) return;
    const hit = this.pick(e);
    if (hit) this.events.onPick?.(hit);
  };

  private onPointerMove = (e: PointerEvent): void => {
    if (!this.picking || !this.events.onHover) return;
    const hit = this.pick(e);
    this.events.onHover(hit);
    this.canvas.style.cursor = hit ? 'crosshair' : 'grab';
  };

  private pick(e: PointerEvent): [number, number, number] | null {
    if (!this.meshObject) return null;
    const rect = this.canvas.getBoundingClientRect();
    this.pointer.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObject(this.meshObject, false);
    if (hits.length === 0) return null;
    const p = hits[0].point;
    return [p.x, p.y, p.z];
  }

  private loop = (): void => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.loop);
    if (this.fpsCap > 0) {
      const now = performance.now();
      if (now - this.lastFrameAt < 1000 / this.fpsCap) return;
      this.lastFrameAt = now;
    }
    const dt = this.clock.getDelta();
    if (this.turntable !== 0) this.objectGroup.rotation.y += this.turntable * dt;
    if (this.beam.visible) {
      const bb = this.meshObject?.geometry.boundingBox;
      if (bb) {
        const span = bb.max.y - bb.min.y;
        const t = (Math.sin(performance.now() * 0.0016) * 0.5 + 0.5);
        const y = bb.min.y + span * t;
        this.beam.position.y = y;
        this.beamLight.position.y = y;
        this.beamLight.intensity = 1.2 + Math.sin(performance.now() * 0.006) * 0.5;
      }
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);

    this.frames++;
    const now = performance.now();
    if (now - this.fpsClock >= 500) {
      this.fps = Math.round((this.frames * 1000) / (now - this.fpsClock));
      this.frames = 0;
      this.fpsClock = now;
      this.events.onStats?.({
        fps: this.fps,
        drawCalls: this.renderer.info.render.calls,
        triangles: this.renderer.info.render.triangles,
      });
    }
  };

  snapshot(width = 1280, height = 800): string {
    const prevW = this.canvas.width, prevH = this.canvas.height;
    this.renderer.setSize(width, height, false);
    this.renderer.render(this.scene, this.camera);
    const url = this.canvas.toDataURL('image/png');
    this.renderer.setSize(prevW, prevH, false);
    return url;
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.canvas.removeEventListener('pointerdown', this.onPointerDown);
    this.canvas.removeEventListener('pointerup', this.onPointerUp);
    this.canvas.removeEventListener('pointermove', this.onPointerMove);
    this.controls.dispose();
    this.envMap?.dispose();
    this.renderer.dispose();
  }
}

/* ---------------- helpers ---------------- */

function makeRadialTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const ctx = c.getContext('2d')!;
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, 'rgba(255,255,255,0.9)');
  g.addColorStop(0.35, 'rgba(255,255,255,0.35)');
  g.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** Inferno-ish ramp used for the depth colouring. */
export function thermal(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  const r = Math.min(1, Math.max(0, 1.6 * x - 0.15));
  const g = Math.min(1, Math.max(0, 1.5 * x - 0.72));
  const b = Math.min(1, Math.max(0, 1.7 * x + 0.18)) * (x < 0.42 ? 1 : 1 - (x - 0.42) * 1.3);
  return [Math.max(0, r), Math.max(0, Math.min(1, g)), Math.max(0, Math.min(1, b))];
}

function threeBoxToTuple(bb: THREE.Box3): { min: [number, number, number]; max: [number, number, number] } {
  return { min: [bb.min.x, bb.min.y, bb.min.z], max: [bb.max.x, bb.max.y, bb.max.z] };
}

