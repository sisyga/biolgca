// The cameras: a plane with zoom to the pointer, and an orbit around a box. They move smoothly towards
// where they are told to go; `advance(dt)` returns whether they still move. No DOM, no WebGL.

const EASE = 70;   // ms, time constant of a zoom

export class PlaneCamera {
  constructor() { this.x = 0; this.y = 0; this.scale = 10; this.width = 1; this.height = 1; this.goal = null; this.fitted = true; this.bounds = { x0: 0, x1: 1, y0: 0, y1: 1 }; this.pad = { left: 0, right: 0, top: 0, bottom: 0 }; }
  /** `pad`: room for the tools and the axes around the fitted lattice, CSS pixels. */
  resize(width, height) { this.width = Math.max(1, width); this.height = Math.max(1, height); if (this.fitted) this.fit(false); }
  fitState() {
    const { x0, x1, y0, y1 } = this.bounds, { left, right, top, bottom } = this.pad;
    const scale = Math.max(0.05, Math.min((this.width - left - right) / (x1 - x0), (this.height - top - bottom) / (y1 - y0), 90));
    return { scale, x: (x0 + x1) / 2 + (right - left) / 2 / scale, y: (y0 + y1) / 2 + (top - bottom) / 2 / scale };
  }
  fit(smooth = true) {
    const state = this.fitState(); this.fitted = true;
    if (smooth) this.goal = { ...state, anchor: null }; else { Object.assign(this, state); this.goal = null; }
  }
  limits() { const fit = this.fitState().scale; return [Math.min(fit * 0.5, 40), Math.max(160, fit * 4)]; }
  /** Zoom by a factor; the point under (px, py) stays where it is. */
  zoom(factor, px = this.width / 2, py = this.height / 2) {
    const [low, high] = this.limits(), scale = Math.max(low, Math.min(high, (this.goal?.anchor ? this.goal.scale : this.scale) * factor));
    const [wx, wy] = this.toWorld(px, py);
    this.goal = { scale, anchor: { wx, wy, px, py } }; this.fitted = false;
  }
  pan(dx, dy) { this.x -= dx / this.scale; this.y += dy / this.scale; this.goal = null; this.fitted = false; this.clamp(); }
  clamp() { const { x0, x1, y0, y1 } = this.bounds; this.x = Math.max(x0, Math.min(x1, this.x)); this.y = Math.max(y0, Math.min(y1, this.y)); }
  advance(dt) {
    const goal = this.goal; if (!goal) return false;
    const t = 1 - Math.exp(-dt / EASE), done = Math.abs(Math.log(goal.scale / this.scale)) < 0.002 && (goal.anchor || Math.hypot(goal.x - this.x, goal.y - this.y) * this.scale < 0.3);
    this.scale = done ? goal.scale : this.scale * (goal.scale / this.scale) ** t;
    if (goal.anchor) {
      const { wx, wy, px, py } = goal.anchor;
      this.x = wx - (px - this.width / 2) / this.scale; this.y = wy + (py - this.height / 2) / this.scale; this.clamp();
    } else { this.x = done ? goal.x : this.x + (goal.x - this.x) * t; this.y = done ? goal.y : this.y + (goal.y - this.y) * t; }
    if (done) this.goal = null;
    return !done;
  }
  toWorld(px, py) { return [this.x + (px - this.width / 2) / this.scale, this.y - (py - this.height / 2) / this.scale]; }
  toScreen(wx, wy) { return [this.width / 2 + (wx - this.x) * this.scale, this.height / 2 - (wy - this.y) * this.scale]; }
  view() { const [x0, y1] = this.toWorld(0, 0), [x1, y0] = this.toWorld(this.width, this.height); return { x0, x1, y0, y1 }; }
  /** Column-major matrix, world to clip space. */
  matrix(out) {
    out.fill(0); out[0] = (2 * this.scale) / this.width; out[5] = (2 * this.scale) / this.height; out[10] = 0; out[15] = 1;
    out[12] = -this.x * out[0]; out[13] = -this.y * out[5]; return out;
  }
  get pixelsPerUnit() { return this.scale; }
}

/** Looks at the middle of a box from `distance`; `yaw` around the vertical axis, `pitch` above the horizon. */
export class OrbitCamera {
  constructor() { this.yaw = -0.62; this.pitch = 0.42; this.zoomed = 1; this.goalZoom = 1; this.spin = [0, 0]; this.width = 1; this.height = 1; this.center = [0, 0, 0]; this.radius = 1; this.shift = [0, 0]; this.inset = 0; this.goalInset = 0; this.fitted = true; this.goal = null; }
  /** Room for the bounding box, without the `inset` at the lower edge that tools cover. */
  get size() { return Math.min(this.width, this.height - this.inset); }
  setBox({ x0, x1, y0, y1, z0, z1 }) { this.center = [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]; this.radius = 0.5 * Math.hypot(x1 - x0, y1 - y0, z1 - z0); }
  resize(width, height) { this.width = Math.max(1, width); this.height = Math.max(1, height); }
  fit() { this.goalZoom = 1; this.goal = { yaw: -0.62, pitch: 0.42 }; this.shift = [0, 0]; this.spin = [0, 0]; this.fitted = true; }
  zoom(factor) { this.goalZoom = Math.max(0.35, Math.min(12, this.goalZoom * factor)); this.fitted = false; }
  rotate(dx, dy) { this.yaw -= dx * 0.008; this.pitch = Math.max(-1.55, Math.min(1.55, this.pitch + dy * 0.008)); this.goal = null; this.fitted = false; }
  pan(dx, dy) { this.shift[0] += dx; this.shift[1] += dy; this.fitted = false; }
  /** Keeps turning after a flick, by a third of a turn at most. */
  fling(vx, vy) { const slower = Math.min(1, 1.5 / Math.hypot(vx, vy)); this.spin = [vx * slower, vy * slower]; }
  advance(dt, rotating = false) {
    let moving = false;
    if (this.inset !== this.goalInset) { const gap = this.goalInset - this.inset; this.inset = Math.abs(gap) < 0.5 ? this.goalInset : this.inset + gap * (1 - Math.exp(-dt / 90)); moving = true; }
    if (Math.abs(this.goalZoom / this.zoomed - 1) > 0.001) { this.zoomed *= (this.goalZoom / this.zoomed) ** (1 - Math.exp(-dt / EASE)); moving = true; } else this.zoomed = this.goalZoom;
    if (this.goal) { const t = 1 - Math.exp(-dt / 110); const turn = Math.atan2(Math.sin(this.goal.yaw - this.yaw), Math.cos(this.goal.yaw - this.yaw)); this.yaw += turn * t; this.pitch += (this.goal.pitch - this.pitch) * t; if (Math.abs(turn) + Math.abs(this.goal.pitch - this.pitch) < 0.002) this.goal = null; moving = true; }
    if (Math.hypot(...this.spin) > 0.01) { this.yaw -= this.spin[0] * 0.008 * dt; this.pitch = Math.max(-1.55, Math.min(1.55, this.pitch + this.spin[1] * 0.008 * dt)); const drag = Math.exp(-dt / 180); this.spin[0] *= drag; this.spin[1] *= drag; moving = true; }
    if (rotating) { this.yaw += dt * 0.00018; moving = true; }
    return moving;
  }
  /** Column-major matrix, world to clip space; z of the lattice points up. */
  matrix(out) {
    const f = 3.2, distance = f * 1.12 * this.radius, near = Math.max(0.05, distance - 1.6 * this.radius), far = distance + 1.6 * this.radius;
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    // axes of the view: right, up, towards the eye
    const right = [cy, sy, 0], back = [sy * cp, -cy * cp, sp], up = [-sy * sp, cy * sp, cp];
    const size = this.size, sx = (f * this.zoomed * size) / this.width, sv = (f * this.zoomed * size) / this.height;
    const e = [right, up, back].map((axis) => -(axis[0] * this.center[0] + axis[1] * this.center[1] + axis[2] * this.center[2]));
    const a = -(far + near) / (far - near), b = (-2 * far * near) / (far - near), px = (2 * this.shift[0]) / this.width, py = (-2 * this.shift[1] + this.inset) / this.height;
    for (let i = 0; i < 3; i += 1) { out[4 * i] = sx * right[i] - px * back[i]; out[4 * i + 1] = sv * up[i] - py * back[i]; out[4 * i + 2] = a * back[i]; out[4 * i + 3] = -back[i]; }
    const ez = e[2] - distance;
    out[12] = sx * e[0] - px * ez; out[13] = sv * e[1] - py * ez; out[14] = a * ez + b; out[15] = -ez;
    this.eye = this.center.map((v, i) => v + back[i] * distance); this.near = distance - this.radius; this.far = distance + this.radius; this.distance = distance; this.back = back; this.axes = [right, up, back]; this.m = Float32Array.from(out);
    return out;
  }
  /** Pixels per node spacing at distance 1. */
  get pixelsPerUnit() { return 0.5 * 3.2 * this.zoomed * this.size; }
  /** [x, y, depth] in CSS pixels, from the last matrix. */
  toScreen(x, y, z) {
    const m = this.m, w = m[3] * x + m[7] * y + m[11] * z + m[15];
    return [((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * this.width, (0.5 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5) * this.height, w];
  }
}
