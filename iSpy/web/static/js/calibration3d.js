// Lightweight 3D preview for the ground-plane calibration tab.
// Geometry is drawn in the native iSpy frame (inches): +X right, +Y forward,
// +Z up. Three.js uses +Y up, so the mapping below is (x, z, -y).

import * as THREE from "three";
import { OrbitControls } from "three/addons/OrbitControls.js";

const HEIGHT_COLORS = [0x36a3ff, 0xffb74d, 0x66d9a0, 0xd789ff, 0xff7a7a];
const PREVIEW_DISTANCE = 160;

let ctx = null;

function clearGroup(group) {
  for (const child of [...group.children]) {
    group.remove(child);
    child.traverse?.((node) => {
      node.geometry?.dispose?.();
      const mats = Array.isArray(node.material)
        ? node.material
        : node.material ? [node.material] : [];
      mats.forEach((mat) => {
        mat.map?.dispose?.(); // class labels use canvas textures
        mat.dispose?.();
      });
    });
  }
}

function makeLabel(text, color) {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 96;
  const g = canvas.getContext("2d");
  g.fillStyle = "rgba(8, 12, 18, 0.85)";
  g.fillRect(0, 0, canvas.width, canvas.height);
  g.strokeStyle = `#${color.toString(16).padStart(6, "0")}`;
  g.lineWidth = 4;
  g.strokeRect(2, 2, canvas.width - 4, canvas.height - 4);
  g.fillStyle = "#f5f7fa";
  g.font = "bold 40px sans-serif";
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.fillText(String(text), canvas.width / 2, canvas.height / 2, canvas.width - 24);
  const texture = new THREE.CanvasTexture(canvas);
  texture.needsUpdate = true;
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false }),
  );
  sprite.scale.set(64, 12, 1);
  return sprite;
}

function nativeToViewer(x, y, z) {
  // native (right, forward, up) -> three (right, up, -forward)
  return new THREE.Vector3(x, z, -y);
}

function cameraDirection(mount) {
  const yaw = THREE.MathUtils.degToRad(Number(mount.yaw) || 0);
  const pitch = THREE.MathUtils.degToRad(Number(mount.pitch) || 0);
  return new THREE.Vector3(
    Math.sin(yaw) * Math.cos(pitch),
    -Math.sin(pitch),
    -Math.cos(yaw) * Math.cos(pitch),
  ).normalize();
}

export function updateCalibration3D(state) {
  if (!ctx || !state) return;
  const mount = state.native_mount || { x: 0, y: 0, height: 0, yaw: 0, pitch: 0 };
  const position = nativeToViewer(mount.x, mount.y, mount.height);
  const direction = cameraDirection(mount);

  clearGroup(ctx.markers);
  clearGroup(ctx.planes);
  clearGroup(ctx.objects);

  const body = new THREE.Mesh(
    new THREE.SphereGeometry(4, 16, 12),
    new THREE.MeshBasicMaterial({ color: 0xffd166 }),
  );
  body.position.copy(position);
  ctx.markers.add(body);

  const helperCamera = new THREE.PerspectiveCamera(
    55,
    16 / 9,
    1,
    PREVIEW_DISTANCE,
  );
  helperCamera.position.copy(position);
  helperCamera.lookAt(position.clone().addScaledVector(direction, PREVIEW_DISTANCE));
  helperCamera.updateMatrixWorld();
  const helper = new THREE.CameraHelper(helperCamera);
  ctx.markers.add(helper);

  const heights = Array.isArray(state.object_heights) ? state.object_heights : [];
  heights.forEach((row, index) => {
    const height = Number(row.height_in);
    if (!(height > 0)) return;
    const className = String(row.class_name || "class");
    const color = HEIGHT_COLORS[index % HEIGHT_COLORS.length];

    // Faint plane at this class's height, plus a real-sized object sitting on
    // the floor so the height is readable at a glance.
    const plane = new THREE.Mesh(
      new THREE.PlaneGeometry(400, 400),
      new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity: 0.05,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    );
    plane.rotation.x = -Math.PI / 2;
    plane.position.y = height;
    ctx.planes.add(plane);

    const horizontal = new THREE.Vector3(direction.x, 0, direction.z);
    if (horizontal.lengthSq() < 1e-6) horizontal.set(0, 0, -1);
    horizontal.normalize();
    const point = position.clone().addScaledVector(horizontal, 90);
    point.y = 0;

    const material = new THREE.MeshStandardMaterial({
      color,
      transparent: true,
      opacity: 0.65,
      roughness: 0.55,
      metalness: 0.05,
    });
    const ball = /ball/i.test(className);
    const width = Math.max(8, height * 0.8);
    const geometry = ball
      ? new THREE.SphereGeometry(height / 2, 20, 14)
      : new THREE.BoxGeometry(width, height, width);
    const object = new THREE.Mesh(geometry, material);
    object.position.set(point.x, height / 2, point.z);
    ctx.objects.add(object);

    if (!ball) {
      const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(geometry),
        new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.6 }),
      );
      edges.position.copy(object.position);
      ctx.objects.add(edges);
    }

    const label = makeLabel(`${className} · ${height} in`, color);
    label.position.set(point.x, height + 16, point.z);
    ctx.objects.add(label);

    const post = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(point.x, 0, point.z),
        new THREE.Vector3(point.x, height, point.z),
      ]),
      new THREE.LineBasicMaterial({ color }),
    );
    ctx.planes.add(post);
  });

  ctx.renderer.render(ctx.scene, ctx.camera);
}

export function mountCalibration3D(container, state) {
  disposeCalibration3D();
  if (!container) return;

  const width = Math.max(1, container.clientWidth || 480);
  const height = Math.max(1, container.clientHeight || 280);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0d1016);

  const camera = new THREE.PerspectiveCamera(50, width / height, 0.5, 3000);
  camera.position.set(260, 200, 260);
  camera.lookAt(0, 30, -60);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(width, height);
  container.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.target.set(0, 30, -60);
  controls.update();

  scene.add(new THREE.AmbientLight(0xffffff, 0.8));
  const grid = new THREE.GridHelper(400, 20, 0x4a5568, 0x222b38);
  scene.add(grid);

  const markers = new THREE.Group();
  const planes = new THREE.Group();
  const objects = new THREE.Group();
  scene.add(planes);
  scene.add(objects);
  scene.add(markers);

  let raf = 0;
  const animate = () => {
    raf = requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  };
  animate();

  const resize = () => {
    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  };
  const observer = typeof ResizeObserver !== "undefined"
    ? new ResizeObserver(resize)
    : null;
  observer?.observe(container);

  ctx = { scene, camera, renderer, controls, markers, planes, objects, raf, observer };
  updateCalibration3D(state);
}

export function disposeCalibration3D() {
  if (!ctx) return;
  cancelAnimationFrame(ctx.raf);
  ctx.observer?.disconnect();
  ctx.controls.dispose();
  clearGroup(ctx.markers);
  clearGroup(ctx.planes);
  clearGroup(ctx.objects);
  ctx.renderer.dispose();
  ctx.renderer.domElement.remove();
  ctx = null;
}
