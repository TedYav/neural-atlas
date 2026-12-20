import { panCamera, type Lens } from './navigate.ts'
import { clamp, lerp, smooth, type Point } from './math.ts'
import { home, projection, type Projection } from './view.ts'

export interface Angles {
  yaw: number
  pitch: number
}
export interface Position extends Point {
  z: number
}
export const initialAngle = { yaw: 0.74, pitch: -0.14 }
const origin = { yaw: 0, pitch: 0 }
const turn = Math.PI * 2
const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a))

/** A rigid rotation around the vertical, then around the screen's horizontal
 * axis. Positive z is closer to the viewer. */
export function rotation({ yaw, pitch }: Angles) {
  const cy = Math.cos(yaw),
    sy = Math.sin(yaw)
  const cp = Math.cos(pitch),
    sp = Math.sin(pitch)
  return (x: number, y: number, z: number): Position => {
    const depth = cy * z - sy * x
    return { x: cy * x + sy * z, y: cp * y - sp * depth, z: sp * y + cp * depth }
  }
}

export const orbitLimit = 1.12
export const faceOn = 2.5
const alignment = (zoom: number) => smooth(orbitLimit, faceOn, zoom)

/** Orthographic orbit. The overview rotates in a common coordinate system.
 * Fit the outer envelope once at whole-model scale so zoom and pan remain
 * independent of the viewing angle. As the lens closes in on a particular
 * stage, ease it back into the atlas' exact, invertible sheet coordinates. */
export function orbitView(lens: Lens, pose?: Angles): Projection {
  const { model: m, view, cam, p } = lens
  const amount = 1 - alignment(cam.zoom)
  if (!pose || !amount) return p
  const yaw = wrap(pose.yaw) * amount,
    pitch = pose.pitch * amount
  const rotate = rotation({ yaw, pitch })
  const base = projection(m, view, home(m))
  const half = (m.layers + 1) * 0.5
  const span = base.pitch * half
  const reach = span * (base.mobile ? (m.layers < 5 ? 1.35 : 1.18) : 1.29)
  const end = rotate(reach, base.slope * reach, 0)
  let rx = Math.abs(end.x),
    ry = Math.abs(end.y)
  for (const u of [-0.5, 0.5]) {
    for (const v of [-0.5, 0.5]) {
      const edge = rotate(
        span + u * base.width,
        span * base.slope + v * base.height + u * base.plate(1).skew,
        u * base.height * 0.82,
      )
      rx = Math.max(rx, Math.abs(edge.x))
      ry = Math.max(ry, Math.abs(edge.y))
    }
  }
  const fit = Math.min(
    1 + 0.52 * Math.sin(yaw) ** 2,
    (0.46 * view.w) / rx,
    ((base.mobile ? (view.playback ? 0.288 : 0.344) : 0.423) * view.h) / ry,
  )
  const scale = lerp(1, fit, smooth(0, 0.4, Math.hypot(yaw, pitch)))
  // When looking directly along the stack thousands of paths can share
  // a pixel. Expose the image according to the visible span of the axis.
  const spread = clamp(Math.hypot(end.x, end.y) / Math.hypot(reach, base.slope * reach))
  const center = p.project(half, 0.5, 0.5)
  function project(index: number, u: number, v: number, z = (u - 0.5) * 0.82) {
    const q = p.project(index, u, v)
    const depth = p.plate(index).h * z
    const r = rotate(q.x - center.x, q.y - center.y, depth)
    return {
      x: center.x + r.x * scale,
      y: center.y + r.y * scale,
      z: r.z / Math.max(p.height, Math.sin(yaw) ** 2 * span * 1.5),
    }
  }
  return { ...p, project, first: 0, last: m.layers + 1, rotated: true, spread }
}

/** Invert the two projected edges of a sheet. When looking at its edge,
 * let the closest point on its center line stand in for a very thin face. */
export function pickSheet(p: Projection, pos: Point, reach = 12) {
  let target: { index: number; u: number; v: number } | undefined
  let score = Infinity
  for (let i = p.first; i <= p.last; i++) {
    const a = p.project(i, 0, 0),
      b = p.project(i, 1, 0),
      c = p.project(i, 0, 1)
    const ux = b.x - a.x,
      uy = b.y - a.y,
      vx = c.x - a.x,
      vy = c.y - a.y
    const dx = pos.x - a.x,
      dy = pos.y - a.y
    const det = ux * vy - uy * vx
    const u = Math.abs(det) > 1e-7 ? clamp((dx * vy - dy * vx) / det) : 0.5
    const v = clamp(((dx - u * ux) * vx + (dy - u * uy) * vy) / Math.max(1e-8, vx * vx + vy * vy))
    const q = p.project(i, u, v)
    const distance = Math.hypot(q.x - pos.x, q.y - pos.y)
    if (distance > reach) continue
    const cost = distance + 8 * Math.abs(u - 0.5) - 2 * q.z
    if (cost < score) {
      target = { index: i, u, v }
      score = cost
    }
  }
  return target
}

export interface Anchor {
  index: number
  u: number
  v: number
  z?: number
}

/** A picked point keeps its screen coordinates until the layer faces
 * forward. In empty space, ease toward the nearest projected layer. */
export function zoomAnchor(lens: Lens, pose: Angles, at: Point, hit?: Anchor) {
  const p = orbitView(lens, pose)
  const start = lens.cam.zoom
  const point: Anchor = hit ?? pickSheet(p, at, Infinity)!
  const { index, u, v, z } = point
  const q = p.project(index, u, v, z)
  const dx = at.x - q.x,
    dy = at.y - q.y
  return {
    at,
    index,
    apply(lens: Lens, at: Point) {
      const current = orbitView(lens, pose)
      const pos = current.project(index, u, v, z)
      const gap = 1 - smooth(start, faceOn, lens.cam.zoom)
      lens.cam = panCamera(lens.cam, current, at.x - pos.x - dx * gap, at.y - pos.y - dy * gap)
    },
  }
}

export class Orbit {
  enabled = false
  spinning = false
  pose?: Angles
  private tween?: { start: Angles; end: Angles; began: number }

  set(enabled: boolean, now: number, reduced: boolean, angle = initialAngle) {
    this.enabled = enabled
    this.spinning = false
    const end = enabled ? angle : origin
    this.tween = reduced ? undefined : { start: this.pose ?? origin, end, began: now }
    this.pose = reduced ? (enabled ? end : undefined) : (this.pose ?? origin)
  }
  get moving() {
    return !!this.tween || this.spinning
  }
  stop() {
    this.spinning = false
    if (this.enabled) this.tween = undefined
  }
  rotate(dx: number, dy: number) {
    this.stop()
    const { yaw, pitch } = this.pose ?? origin
    this.pose = { yaw: wrap(yaw + dx), pitch: clamp(pitch - dy, -1.47, 1.47) }
  }
  tick(now: number, delta: number) {
    if (this.tween) {
      const { start, end, began } = this.tween
      const t = smooth(0, 670, now - began)
      this.pose = { yaw: lerp(start.yaw, end.yaw, t), pitch: lerp(start.pitch, end.pitch, t) }
      if (t === 1) {
        this.tween = undefined
        if (!this.enabled) this.pose = undefined
      }
      return true
    }
    if (this.spinning && this.pose && delta > 0) {
      this.pose = { ...this.pose, yaw: wrap(this.pose.yaw + (turn * delta) / 48) }
      return true
    }
    return false
  }
}
