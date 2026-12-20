import { center, clamp, lerp, noise, smooth, type Point } from '../math.ts'
import { blockAt, routedAt } from '../models.ts'
import type { Lens } from '../navigate.ts'
import type { Projection } from '../view.ts'
import { ink, rgb, tint, type RGB } from './color.ts'
import type { Contents } from './details.ts'
import { terminus } from './overview.ts'
import { dot, glow, light, line, type Pen } from './pens.ts'

export interface Signal {
  pulse: number
  reverse: boolean
  returning?: number
  repeat: number
  loops: number
  update: number
  token: string
  slots: number
  pin: boolean
  cache: boolean
}

const mint = rgb('#60ffdb')
const pink = rgb('#ff609e')
const gold = rgb('#ffcf77')
const blue = rgb('#7daeff')

function packet(ctx: Pen, p: Point, token: string, c: RGB, limit: number, small: boolean) {
  const size = small ? 11 : 14
  const h = size + 15
  ctx.font = `580 ${size}px Inter, sans-serif`
  const w = ctx.measureText(token).width + 22
  const x = clamp(p.x - w / 2, 4, limit - w - 4)
  const y = p.y - h - 23
  line(
    ctx,
    [
      { x: p.x, y: p.y - 6 },
      { x: p.x, y: y + h },
    ],
    ink(c, 0.8),
    1.2,
  )
  ctx.beginPath()
  ctx.roundRect(x, y, w, h, 8)
  ctx.fillStyle = '#080c17f5'
  ctx.fill()
  ctx.strokeStyle = ink(c, 0.82)
  ctx.lineWidth = 1.2
  ctx.stroke()
  ctx.fillStyle = ink(tint(c, 0.45))
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText(token, x + w / 2, y + h / 2)
}

function cache(ctx: Pen, lens: Lens, p: Projection, s: Signal) {
  const { model: m } = lens
  const k = s.pulse * (m.layers + 3)
  for (let i = Math.max(1, p.first); i <= Math.min(p.last, m.layers); i++) {
    const f = p.plate(i)
    const anchor = p.project(i, 0.65, 1)
    const x = anchor.x
    const y = anchor.y + (p.mobile ? 5 : 8)
    const w = clamp(f.w * 0.6, 2, 42 * s.loops)
    const h = p.mobile ? 2.4 : 3.5
    const slot = w / s.loops
    const recurrent = blockAt(m, i).a.method === 'kda'
    for (let visit = 1; visit <= s.loops; visit++) {
      const left = x - w / 2 + (visit - 1) * slot
      const slots = recurrent ? 1 : s.slots
      for (let j = 0; j < slots; j++) {
        const latest = j === slots - 1
        const saved = !latest || visit < s.repeat || (visit === s.repeat && k >= i + 1)
        ctx.fillStyle = recurrent
          ? saved
            ? '#ffcf77'
            : s.slots > 1
              ? '#a77d4c'
              : '#303c54'
          : saved
            ? latest
              ? '#77f8d9'
              : '#9d94dc'
            : '#303c54'
        ctx.fillRect(left, y + j * (h + 2), slot - (s.loops > 1 ? 3 : 0), h)
        if (saved && latest && visit === s.repeat && Math.abs(k - i - 1) < 1.5)
          light(ctx, left + slot / 2, y + j * (h + 2), 8, recurrent ? gold : mint, 0.8)
      }
    }
  }
}

function neighborhoods(ctx: Pen, lens: Lens, p: Projection, s: Signal, state: Contents) {
  const { model: m } = lens
  const c = s.reverse ? pink : mint
  for (let i = Math.max(1, p.first); i <= Math.min(p.last, m.layers); i++) {
    if (!routedAt(m, i)) continue
    const f = p.plate(i)
    const x = f.x + f.w * 0.55
    const w = f.w * 0.72
    const slots = m.experts
    const pitch = (f.h * 0.84) / slots
    const k = s.pulse * (m.layers + 3)
    const strength = 1 - smooth(0.2, Math.max(1.7, m.layers * 0.15), Math.abs(k - i - 1.5))
    ctx.save()
    if (p.rotated) {
      const a = p.project(i, 0.55, 0.08),
        u = p.project(i, 1, 0),
        b = p.project(i, 0, 0),
        v = p.project(i, 0, 1)
      ctx.transform((u.x - b.x) / f.w, (u.y - b.y) / f.w, (v.x - b.x) / f.h, (v.y - b.y) / f.h, a.x, a.y)
    } else {
      ctx.translate(x, f.y + f.h * 0.08 + f.skew * 0.05)
      ctx.transform(1, f.skew / f.w, 0, 1, 0, 0)
    }
    ctx.fillStyle = 'rgba(3,7,20,.68)'
    ctx.fillRect(-w * 0.56, 0, w * 1.12, pitch * slots)
    // When an expert would be smaller than a pixel, draw the live
    // choices over the dark bank instead of 896 nearly invisible outlines.
    const chosen = state.routes?.(i)
    const sparse = slots > 64 && chosen
    for (let entry = 0; entry < (sparse ? chosen.length : slots); entry++) {
      const j = sparse ? chosen[entry] : entry
      const selected = state.route!(i, j)
      const h = pitch * 0.86
      const y = j * pitch + pitch / 2
      if (selected) {
        const a = 0.62 + 0.38 * strength
        ctx.fillStyle = ink(c, a * 0.55)
        ctx.fillRect(-w * 0.5, y - h * 0.5, w, h)
        ctx.fillStyle = ink(tint(c, 0.55), a)
        ctx.fillRect(-w * 0.5, y - 0.6, w, 1.2)
        light(ctx, 0, y, 6 + strength * 8, c, a * 0.9)
        if (h > 8) {
          for (let row = 1; row < 5; row++)
            for (let col = 1; col < 4; col++) {
              ctx.fillStyle = ink(tint(c, 0.55), noise(1000 * i + 100 * j + row * 4 + col))
              ctx.fillRect((col / 4 - 0.5) * w, (row / 5 - 0.5) * h + y, 1.5, 1.5)
            }
        }
      } else {
        ctx.fillStyle = '#42507762'
        ctx.fillRect(-w * 0.5, y - h * 0.5, w, h)
      }
    }
    ctx.restore()
  }
}

/** A loop on the little model shows repeated visits to the same plates. */
export function loopback(ctx: Pen, lens: Lens, p: Projection, s: Signal) {
  const start = p.project(lens.model.layers, 0.5, 0.5)
  const end = p.project(1, 0.5, 0.5)
  const bottom = Math.max(start.y, end.y) + p.height * 0.64 + Math.min(35, lens.view.h * 0.05)
  const path = (t: number) => ({
    x: lerp(start.x, end.x, smooth(0, 1, t)),
    y: lerp(start.y, end.y, t) + Math.sin(t * Math.PI) * (bottom - lerp(start.y, end.y, t)),
  })
  const points = Array.from({ length: 60 }, (_, i) => path(i / 59))
  line(ctx, points, ink(blue, 0.5), 1.4)
  for (let i = 5; i <= 53; i += 12) {
    const a = points[i]
    const b = points[i + 1]
    const angle = Math.atan2(b.y - a.y, b.x - a.x)
    const side = (k: number) => ({ x: a.x - 6 * Math.cos(angle + k), y: a.y - 6 * Math.sin(angle + k) })
    line(ctx, [side(0.62), a, side(-0.62)], ink(blue, 0.84), 1.3)
  }
  if (s.returning !== undefined) {
    const q = path(s.returning)
    light(ctx, q.x, q.y, 26, s.reverse ? pink : mint)
  }
}

/** Draw the changing signal separately, leaving the parameter texture intact. */
export function wave(ctx: Pen, lens: Lens, state: Contents, s: Signal, seconds: number, p: Projection) {
  const m = lens.model
  const { w, h } = lens.view
  const gaps = m.layers + 3
  const a = terminus(p, m, false)
  const b = terminus(p, m, true)
  const n = Math.max(0, s.pulse) * gaps
  const c = s.reverse ? pink : s.update > 0 && s.update < 1 ? gold : mint
  ctx.save()
  ctx.fillStyle = 'rgba(2,5,14,.26)'
  ctx.fillRect(0, 0, w, h)
  if (state.route && m.experts > 1 && state.layout === 'sheets') neighborhoods(ctx, lens, p, s, state)
  if (s.cache) cache(ctx, lens, p, s)
  if (s.loops > 1) loopback(ctx, lens, p, s)
  if (s.returning !== undefined || s.pulse < 0) {
    if (s.update > 0 && s.update < 1) {
      glow(ctx, w * 0.5, h * 0.5, w * 0.65, h * 0.5, gold, 0.18 * Math.sin(s.update * Math.PI))
    }
    ctx.restore()
    return
  }
  const at = (k: number) => {
    if (k < 1) {
      const to = p.project(0, 0.5, 0.5)
      return { x: lerp(a.x, to.x, k), y: lerp(a.y, to.y, k) }
    }
    if (k > gaps - 1) {
      const from = p.project(m.layers + 1, 0.5, 0.5)
      return { x: lerp(b.x, from.x, gaps - k), y: lerp(b.y, from.y, gaps - k) }
    }
    return p.project(k - 1, 0.5, 0.5 + Math.sin((((k - 1) * Math.PI) / (gaps - 2)) * 2) * 0.034)
  }
  const head = at(n)
  const radius = p.mobile ? 33 : 54
  const sign = s.reverse ? 1 : -1
  ctx.save()
  ctx.globalCompositeOperation = 'lighter'
  glow(ctx, head.x, head.y, radius * 2.6, p.height * 0.72, c, 0.27)
  glow(ctx, head.x, head.y, radius * 0.43, p.height * 0.57, c, 0.28)
  // Related paths fold together at the front. A luminous trail leaves the direction legible when paused.
  const span = Math.max(1.2, gaps * 0.15)
  for (let i = 0; i < 31; i++) {
    const f = noise(i + 197)
    const spread = (f - 0.5) * p.height * 0.87 * smooth(0, span * 0.55, s.reverse ? gaps - n : n)
    const tail = at(clamp(n + sign * span * (0.45 + 0.55 * noise(i + 128)), 0, gaps))
    const y = tail.y + spread
    const dx = tail.x - head.x
    ctx.beginPath()
    ctx.moveTo(tail.x, y)
    ctx.bezierCurveTo(
      tail.x - dx * 0.3,
      y + Math.sin(i + seconds * 2) * 9,
      head.x + dx * 0.28,
      head.y,
      head.x,
      head.y,
    )
    ctx.strokeStyle = ink(c, 0.13 + 0.29 * noise(i + 763))
    ctx.lineWidth = 0.55 + f * 0.5
    ctx.stroke()
    const t = (seconds * 0.67 + noise(723 + i)) % 1
    const q = at(clamp(n + sign * span * t, 0, gaps))
    light(ctx, q.x, q.y + spread * t, 3 + f * 8, c, (1 - t) * 0.83)
  }
  light(ctx, head.x, head.y, radius, c, 0.95)
  light(ctx, head.x, head.y, radius * 0.55, tint(c, 0.47), 1)
  dot(ctx, head.x, head.y, 3, 'white')
  ctx.restore()
  if (state.labels && head.x > -4 && head.x < w + 4 && head.y > 56 && head.y < h) {
    packet(ctx, head, s.reverse ? '∇' : s.token, c, w, p.mobile)
  }
  ctx.restore()
}

/** Mark one address during the long flight so the same number can be
 * followed as it disappears into the crowd on the return trip. */
export function beacon(
  ctx: Pen,
  lens: Lens,
  p: Projection,
  c: RGB = gold,
  seconds = 0,
  star?: Point,
  detail = 1,
) {
  const r = lens.last.node!
  const { x: u, y: v } = center(r.box)
  const q = p.project(r.plate, u, v)
  const x = star ? lerp(star.x, q.x, detail) : q.x,
    y = star ? lerp(star.y, q.y, detail) : q.y
  if (x < 0 || x > lens.view.w || y < 0 || y > lens.view.h) return
  const size = Math.min(r.box.w * p.width, r.box.h * p.height)
  const rad = Math.max(9, 0.49 * size)
  const shift = seconds * 1.12
  ctx.save()
  ctx.globalCompositeOperation = 'lighter'
  if (size < 24) light(ctx, x, y, 19, c, 0.82)
  else glow(ctx, x, y, size * 0.75, size * 0.75, c, 0.12)
  ctx.strokeStyle = ink(c, 0.76)
  ctx.lineWidth = 1.3
  ctx.beginPath()
  ctx.arc(x, y, rad, 0, 2 * Math.PI)
  ctx.stroke()
  light(ctx, x + rad * Math.cos(shift), y + rad * Math.sin(shift), 8, c, 0.9)
  ctx.restore()
}

/** Connect an individual weight to the sum it participates in, even when
 * its incoming signals are too numerous to draw at the same time. */
export function contribution(ctx: Pen, lens: Lens, state: Contents, sec: number, s?: Signal) {
  const { p, view } = lens
  if (p.width < view.w * 1.2) return
  const point = state.highlight?.role === 'weight' ? state.highlight : lens.last.node!
  if (state.activeParameter && !state.activeParameter(point.start)) return
  const t = point.tensor!
  const b = point.box
  const value = state.value(t, point.start)
  const color = s?.reverse ? pink : value < 0 ? ([255, 137, 142] as RGB) : mint
  const size = Math.min(b.w * p.width, b.h * p.height)
  if (size < 4) return
  const pos = center(b)
  const a = p.project(point.plate, pos.x, pos.y)
  if (a.x < -size || a.x > view.w + size || a.y < -size || a.y > view.h + size) return
  ctx.save()
  ctx.globalCompositeOperation = 'lighter'
  if (
    size < 53 &&
    !['positions', 'tokens', 'final', 'norm1', 'norm2', 'vector', 'gain', 'table'].includes(t.kind)
  ) {
    const path = state.highlight?.role === 'weight' ? lens.pathUnder(a, p) : lens.path
    const unit = path.at(-2)!
    const r = unit.box
    const b = p.project(unit.plate, r.x + r.w * 0.5, r.y + r.h * 0.104)
    if (r.h * p.height > 100 && b.y > -180 && b.y < a.y) {
      const xa = a.x
      const ya = a.y
      const dy = b.y - ya
      const control = ya + dy * 0.82
      ctx.beginPath()
      ctx.moveTo(xa, ya)
      ctx.bezierCurveTo(xa, control, xa + 0.2 * (b.x - xa), b.y, b.x, b.y)
      const active = state.highlight?.role === 'weight' || !!s?.pin
      ctx.strokeStyle = ink(color, active ? 0.96 : 0.47)
      ctx.lineWidth = active ? 1.45 : 0.92
      ctx.stroke()
      const phase = (sec * 0.66) % 1
      const progress = s?.reverse ? 1 - phase : phase
      const u = 1 - progress
      const x = lerp(xa, b.x, progress ** 3 + 0.6 * u * progress ** 2)
      const y =
        ya * u ** 3 + 3 * control * u * u * progress + (3 * u * progress * progress + progress ** 3) * b.y
      light(ctx, x, y, active ? 12 : 8, color, active ? 0.93 : 0.66)
      light(ctx, b.x, b.y, 18, color, active ? 0.85 : 0.51)
    }
  } else if (size > 55) {
    const phase = sec * 1.33
    const orbit = size * 0.397
    const x = a.x + Math.cos(phase) * orbit,
      y = a.y + Math.sin(phase) * orbit
    light(ctx, x, y, 11 + 3 * Math.cos(sec * 2), color, 0.71)
    if (s && s.update > 0 && s.update < 1) {
      const k = Math.sin(Math.PI * s.update)
      glow(ctx, a.x, a.y, size * 2, size * 2, gold, 0.25 * k)
      ctx.lineWidth = 2
      ctx.strokeStyle = ink(gold, k * 0.73)
      ctx.beginPath()
      ctx.arc(a.x, a.y, orbit + 18 + size * 1.5 * s.update, 0, Math.PI * 2)
      ctx.stroke()
    }
  }
  ctx.restore()
}
