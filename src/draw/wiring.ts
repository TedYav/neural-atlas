import { cell, type Packing, type Region } from '../atlas.ts'
import { center, clamp, noise, smooth, type Point, type Rect } from '../math.ts'
import type { Lens } from '../navigate.ts'
import type { Plate } from '../view.ts'
import type { Signal } from './activity.ts'
import { ink, tint, type RGB } from './color.ts'
import { dot, glow, light, type Pen } from './pens.ts'
import { shine } from './starfield.ts'

interface Wire {
  a: Point
  b: Point
  u: Point
  v: Point
  color: RGB
  seed: number
  plate: number
}

/** Keep the animated signal on the same cubic as the static wire. */
function point({ a, b, u, v }: Wire, t: number) {
  const k = 1 - t
  const x = k * k * k,
    y = 3 * t * k * k,
    z = 3 * t * t * k,
    w = t * t * t
  return { x: x * a.x + y * u.x + z * v.x + w * b.x, y: x * a.y + y * u.y + z * v.y + w * b.y }
}

/** The atlas rectangles still provide navigation and culling. In Starfield
 * only their contents, and a sample of the connections, are visible. */
export class Wiring {
  private paths: Wire[] = []

  wire(ctx: Pen, face: Plate, a: Point, b: Point, color: RGB, seed: number, alpha: number, vertical = false) {
    const bend = 0.35 + noise(seed + 34) * 0.39
    const dx = b.x - a.x,
      dy = b.y - a.y
    const u = vertical ? { x: a.x, y: a.y + dy * bend } : { x: a.x + dx * bend, y: a.y }
    const v = vertical ? { x: b.x, y: b.y - dy * bend } : { x: b.x - dx * bend, y: b.y }
    ctx.beginPath()
    ctx.moveTo(a.x, a.y)
    ctx.bezierCurveTo(u.x, u.y, v.x, v.y, b.x, b.y)
    ctx.lineWidth = 0.42 + 0.53 * noise(seed)
    ctx.strokeStyle = ink(color, alpha)
    ctx.stroke()
    // Cache only the glowing subset, transformed out of the local sheet.
    if (
      ctx.globalAlpha < 0.25 ||
      alpha < 0.1 ||
      (alpha < 0.6 && noise(seed + 321) > 0.69) ||
      this.paths.length >= 1500
    )
      return
    const project = ({ x, y }: Point) => ({ x, y: y + ((x - face.x) / face.w - 0.5) * face.skew })
    this.paths.push({
      a: project(a),
      b: project(b),
      u: project(u),
      v: project(v),
      color,
      seed,
      plate: face.index,
    })
  }

  connect(ctx: Pen, face: Plate, node: Region, color: RGB, route?: (i: number, j: number) => boolean) {
    const { children, role, start } = node
    const at = (n: Region, x = 0.5, y = 0.6) => ({
      x: face.x + face.w * (n.box.x + n.box.w * x),
      y: face.y + face.h * (n.box.y + n.box.h * y),
    })
    const stage = role === 'layer',
      attention = role === 'attention',
      feed = role === 'feed'
    if (stage) {
      const [left, right] = children
      const mix = left.children.at(-1)!,
        norm = right.children[0]
      for (let i = 0; i < 12; i++) {
        const seed = start + 729 * i
        const a = at(mix, 0.65 + noise(seed) * 0.32)
        const b = at(norm, 0.04 + noise(seed + 8) * 0.29)
        this.wire(ctx, face, a, b, color, seed, 0.12 + 0.15 * noise(seed + 4))
      }
      return
    }
    const router = children.find((c) => c.tensor?.kind === 'route')
    if (attention || router) {
      const source = children[0]
      if (router) this.wire(ctx, face, at(source), at(router), color, start, 0.52, true)
      const mixed = children.at(-1)!
      for (const child of children) {
        const routed = child.role === 'expert'
        if (!['expert', 'shared', 'head', 'kv'].includes(child.role)) continue
        const selected = routed && route?.(node.plate, child.index)
        // In very large banks sampled paths provide context, but every
        // active expert gets a path and every expert gets a star.
        if (routed && children.length > 160 && !selected && child.index % 13 !== 0) continue
        const from = routed ? router! : source
        const seed = child.start
        const a = at(from, 0.14 + 0.72 * noise(seed))
        const b = at(child)
        const alpha =
          selected || child.role === 'shared'
            ? 0.85
            : routed && route
              ? 0.049
              : children.length > 36
                ? 0.116
                : 0.27
        const active = selected || (child.role === 'shared' && !!route)
        this.wire(ctx, face, a, b, active ? mint : color, seed, alpha, true)
        if (active) {
          light(ctx, a.x, a.y, 8, mint)
          light(ctx, b.x, b.y, 13, mint)
        }
        if (attention)
          this.wire(ctx, face, b, at(mixed, 0.14 + 0.72 * noise(seed + 617)), color, seed + 912, alpha, true)
      }
      return
    }
    const down = children.find((c) => c.tensor?.kind === 'down')
    if (!down) return
    const n = clamp(Math.floor((node.box.w * face.w) / 15), 3, 32)
    for (const child of children) {
      const k = child.tensor?.kind
      if (k !== 'up' && k !== 'gate') continue
      if (feed) this.wire(ctx, face, at(children[0], 0.27), at(child), color, child.start, 0.22, true)
      for (let i = 0; i < n; i++) {
        const seed = child.start + 173 * i
        const a = at(child, 0.45 + noise(seed + 4) * 0.42, 0.25 + noise(seed + 192) * 0.6)
        const b = at(down, 0.21 + noise(seed + 15) * 0.35, 0.22 + noise(seed + 198) * 0.62)
        this.wire(ctx, face, a, b, color, seed, 0.15 + 0.22 * noise(seed + 5))
        light(ctx, a.x, a.y, 5, color, 0.9)
        light(ctx, b.x, b.y, 4, color, 0.9)
      }
    }
  }

  /** Each branch lands on a real input cell in this row. */
  fan(ctx: Pen, face: Plate, r: Rect, grid: Packing, color: RGB, seed: number) {
    const n = Math.min(48, grid.count)
    const to = { x: r.x + r.w * 0.5, y: r.y + r.h * 0.104 }
    for (let i = 0; i < n; i++) {
      const j = Math.floor(grid.count * ((i + noise(seed + i)) / n))
      const q = center(cell(grid, j))
      const a = { x: face.x + q.x * face.w, y: face.y + q.y * face.h }
      this.wire(ctx, face, a, to, color, seed + i, 0.11 + 0.18 * noise(seed + i + 373), true)
    }
    shine(ctx, to.x, to.y, Math.min(32, r.w * 0.24), color, 1)
  }

  animate(ctx: Pen, lens: Lens, seconds: number, motion?: Signal) {
    const { layers } = lens.model
    const mix = motion?.reverse ? pink : mint
    const progress = (motion?.pulse ?? 0) * (layers + 3)
    ctx.save()
    ctx.globalCompositeOperation = 'lighter'
    for (const path of this.paths) {
      const k = noise(path.seed + 981)
      const local = motion ? 1 - smooth(0.45, 1.8, Math.abs(progress - path.plate - 1.5)) : 0
      const phase = (seconds * (0.23 + 0.54 * k) + noise(path.seed + 18)) % 1
      const q = point(path, motion?.reverse ? 1 - phase : phase)
      const color = local > 0.15 ? mix : path.color
      const strength = motion ? 0.12 + 0.88 * local : 0.51 + 0.27 * k
      light(ctx, q.x, q.y, 4 + 8 * k, color, strength * Math.sin(phase * Math.PI))
    }
    ctx.restore()
  }
}

const mint: RGB = [113, 255, 229],
  pink: RGB = [255, 106, 162]

/** Unresolved rows look like a small galaxy. Stable arms trade places with
 * individually addressable neurons and weights as the camera approaches. */
export function nursery(ctx: Pen, r: Rect, color: RGB, seed: number, quick: boolean) {
  const { w, h } = r
  const size = Math.min(w, h)
  const { x, y } = center(r)
  if (size < 16 && Math.max(w, h) < 60) {
    const k = noise(seed) * 0.67 + 0.33
    if (size > 4) light(ctx, x, y, Math.min(11, size * 0.94), color, k)
    dot(ctx, x, y, clamp(size * 0.13, 0.55, 1.38), ink(tint(color, 0.28), k))
    return
  }
  const n = clamp(Math.floor((w * h) / (quick ? 128 : 49)), 6, quick ? 1150 : 4500)
  const angle = noise(seed + 18) * 6.28
  const curves = clamp(Math.round(Math.sqrt((w * h) / 60)), 3, 29)
  const opacity = ctx.globalAlpha
  const radius = clamp(Math.sqrt(size) * 1.34, 3, 31)
  glow(ctx, x, y, w * 0.7, h * 0.64, color, 0.14)
  ctx.beginPath()
  for (let i = 0; i < curves; i++) {
    const a = angle + Math.PI * 2 * (i / curves)
    const u = w * 0.46 * Math.cos(a),
      v = h * 0.46 * Math.sin(a)
    ctx.moveTo(x, y)
    ctx.quadraticCurveTo(x + u * 0.5 - (v * 0.4 * w) / h, y + v * 0.5 + (u * 0.4 * h) / w, x + u, y + v)
  }
  ctx.strokeStyle = ink(color, 0.23)
  ctx.lineWidth = 0.65
  ctx.stroke()
  ctx.fillStyle = ink(tint(color, 0.29))
  for (let i = 0; i < n; i++) {
    const s = seed + i * 137
    const t = Math.sqrt(noise(s + 4))
    const a = angle + (Math.PI * 2 * (i % curves)) / curves
    const u = Math.cos(a),
      v = Math.sin(a)
    const warp = t * (1 - t) * 0.8
    const px = x + w * (0.46 * (u * t - v * warp) + (noise(s + 14) - 0.5) * 0.068)
    const py = y + h * (0.46 * (v * t + u * warp) + (noise(s + 71) - 0.5) * 0.068)
    const k = noise(s + 81)
    ctx.globalAlpha = opacity * (0.13 + 0.85 * k)
    const side = 0.53 + k * k * 1.18
    ctx.fillRect(px - side / 2, py - side / 2, side, side)
    if (!quick && k > 0.946) light(ctx, px, py, 3 + noise(s + 93) * 7, color)
  }
  ctx.globalAlpha = opacity
  shine(ctx, x, y, radius, color, 0.77)
}
