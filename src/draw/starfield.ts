import { into, type Region } from '../atlas.ts'
import { clamp, lerp, noise, smooth, type Point } from '../math.ts'
import { blockAt, routedAt, type Model } from '../models.ts'
import type { Lens } from '../navigate.ts'
import type { Projection } from '../view.ts'
import { loopback, type Signal } from './activity.ts'
import type { Contents } from './details.ts'
import { colorAt, ink, tint, type RGB } from './color.ts'
import { terminus } from './overview.ts'
import { dot, glow, light, type Pen } from './pens.ts'

const forward: RGB = [89, 255, 214]
const reverse: RGB = [255, 97, 159]
const update: RGB = [255, 198, 94]
const white: RGB = [241, 248, 255]
const tau = Math.PI * 2

export interface Star extends Point {
  anchor?: { index: number; u: number; v: number; z: number }
  slot: number
  stage: number
  seed: number
  power: number
  depth: number
}

interface Thread {
  a: Star
  b: Star
  dx: number
  dy: number
  bow: number
  seed: number
}

interface Band {
  stars: Star[]
  paths: Thread[]
  color: RGB
  center: Point
  index: number
}

/** A bounded cross-section of the model. Each routed star stands for a
 * contiguous range of experts. Shared experts get their own stars. */
export function section(m: Model, i: number, chosen?: number[]) {
  if (i === 0 || i === m.layers + 1) return { count: 18, routed: 0 }
  if (!routedAt(m, i)) return { count: m.data === 'live' ? m.hidden : clamp(m.heads * 3, 24, 44), routed: 0 }
  const routed = Math.min(64, m.experts)
  const count = routed + blockAt(m, i).shared
  const lit = chosen && new Set(chosen.map((id) => Math.floor((id * routed) / m.experts)))
  return { count, routed, lit }
}

// Distribute samples through a slowly twisting volume. The stars retain
// their identity and position when the token, camera or palette changes.
export function starPosition(p: Projection, m: Model, i: number, j: number, count: number) {
  const key = 997 * i + 47 * j + 122
  const t = i / (m.layers + 1)
  const theta = j * 2.39996323 + t * 5.7 + 0.47 * noise(key)
  const radius = 0.46 * Math.sqrt((j + 0.62) / count)
  const y = radius * Math.cos(theta)
  const z = radius * Math.sin(theta)
  const u = 0.5 + 0.56 * (noise(key + 1) - 0.5) + 0.26 * z
  const v = 0.5 + y + 0.074 * Math.sin(t * tau * 1.76 + 3.3 * z) + 0.051 * (noise(key + 2) - 0.5)
  return { ...p.project(i, u, v, z), anchor: { index: i, u, v, z } }
}

export function stars(lens: Lens, p: Projection, state: Contents, i: number): Star[] {
  const m = lens.model
  if (i === -1 || i === m.layers + 2) {
    return [{ ...terminus(p, m, i > 0), seed: 0, power: 1, slot: -1, stage: i, depth: 1 }]
  }
  const { count, routed, lit } = section(m, i, state.routes?.(i))
  // Pocket's 24 feedforward features are small enough to show individually.
  // Use the activation that enters the down projection for this token.
  const down =
    m.data === 'live' && i >= 1 && i <= m.layers
      ? lens.plate(i).children[1].children.find((n) => n.tensor?.kind === 'down')?.tensor
      : undefined
  const nodes: Star[] = []
  for (let j = 0; j < count; j++) {
    const point = starPosition(p, m, i, j, count)
    const seed = 8749 * i + j * 41 + 1584
    const live = down && state.inspect?.(down, down.start + j).signal
    const power =
      lit && j < routed && !lit.has(j)
        ? 0
        : !state.playback || routed
          ? 1
          : live === undefined
            ? 0.16 + 0.84 * noise(seed + state.token * 2027) ** 2
            : 0.05 + 0.95 * Math.tanh(Math.abs(live))
    nodes.push({ ...point, depth: point.z, slot: j, stage: i, seed, power })
  }
  return nodes
}

export function pickStar(bands: Band[], pos: Point, radius: number) {
  let closest: Star | undefined
  let score = radius ** 2
  for (const band of bands) {
    for (const q of band.stars) {
      const d = (q.x - pos.x) ** 2 + (q.y - pos.y) ** 2
      const cost = d / (1 + Math.max(-0.4, q.depth * 0.44)) + (q.power === 0 ? 4 : 0)
      if (cost < score) {
        closest = q
        score = cost
      }
    }
  }
  return closest
}

/** A feature in a live block or an individual expert has an exact map
 * address. For a group, expose its range and open the bank unless playback
 * has singled out exactly one expert within that range. */
export function starHit(
  lens: Lens,
  state: Contents,
  star: Star,
): { node: Region; star: Star; note?: string } {
  const { model: m } = lens
  const { stage, slot } = star
  const root = lens.plate(clamp(stage, 0, m.layers + 1))
  if (root.role !== 'layer') return { node: root, star }
  const feed = root.children[1]
  if (m.data === 'live') {
    const up = feed.children[1],
      down = feed.children[2].tensor!
    const value = state.inspect?.(down, down.start + slot).signal
    const note = value === undefined ? undefined : 'After GELU · ' + value.toFixed(5)
    return { node: into(up, slot)[1], star, note }
  }
  const { routed } = section(m, stage)
  if (!routed) return { node: root, star }
  if (slot >= routed) {
    const node = feed.children.find((n) => n.role === 'shared' && n.index === slot - routed)!
    return { node, star, note: 'Shared · always active' }
  }
  const from = Math.ceil((slot * m.experts) / routed),
    end = Math.ceil(((slot + 1) * m.experts) / routed)
  const active = state.routes?.(stage).filter((i) => i >= from && i < end)
  const index = end - from === 1 ? from : active?.length === 1 ? active[0] : undefined
  const node = index === undefined ? feed : feed.children[feed.children.length - m.experts + index]
  const status = active
    ? active.length
      ? active.length === 1
        ? 'Active for this token'
        : active.length + ' active for this token'
      : 'Idle for this token'
    : undefined
  const group = end - from > 1 ? 'Experts ' + (from + 1) + '–' + end : undefined
  return { node, star, note: [group, status].filter(Boolean).join(' · ') }
}

export function focusStar(lens: Lens, bands: Band[]) {
  const { path, model: m } = lens
  const stage = path[0].plate
  const band = bands.find((b) => b.index === stage)
  if (!band) return
  const expert = path.find((n) => n.role === 'expert' || n.role === 'shared')
  if (expert) {
    const { routed } = section(m, stage)
    return band.stars[
      expert.role === 'shared' ? routed + expert.index : Math.floor((expert.index * routed) / m.experts)
    ]
  }
  if (m.data === 'live' && path.at(-2)?.tensor?.kind === 'up') return band.stars[path.at(-2)!.index]
}

function trace(ctx: Pen, { a, b, dx, dy, bow }: Thread) {
  ctx.moveTo(a.x, a.y)
  ctx.bezierCurveTo(a.x + dx, a.y + dy + bow, b.x - dx, b.y - dy + bow, b.x, b.y)
}

function along({ a, b, dx, dy, bow }: Thread, t: number) {
  const k = t * t * (3 - 2 * t)
  const bend = 3 * t * (1 - t)
  const slope = bend * (1 - 2 * t)
  return {
    x: lerp(a.x, b.x, k) + dx * slope,
    y: lerp(a.y, b.y, k) + dy * slope + bend * bow,
  }
}

/** Only build a sample of the potential paths. Include a continuous path
 * through every selected node, even for two disjoint sparse routes. */
function connect(
  ctx: Pen,
  left: Star[],
  right: Star[],
  axis: Point,
  color: RGB,
  p: Projection,
  state: Contents,
  quick: boolean,
) {
  const start = left.length === 1
  const end = right.length === 1
  const edge = start || end
  const n = Math.max(left.length, right.length)
  const crowded = clamp((0.8 * p.pitch) / n, 0.2, 1)
  const branches = edge ? 5 : clamp(Math.floor(2 + 5 * crowded), 2, 7)
  const paths: Thread[] = []
  const seed = left[0].stage * 11701 + 5180
  const tx = axis.x * 0.39
  const ty = axis.y * 0.39
  const bridge = (a: Star, b: Star, id: number, lift: number) => ({
    a,
    b,
    dx: tx,
    dy: ty,
    bow: (noise(id + 5) - 0.5) * lift,
    seed: id,
  })
  const gap = Math.min(p.height, Math.hypot(tx, ty) * 2.7)
  for (let k = 0; k < branches; k++) {
    if (quick && ((k > 1 && k % 2) || (crowded < 0.4 && !edge && k > 0))) continue
    ctx.beginPath()
    for (let j = 0; j < n; j++) {
      const id = seed + j * 13 + k
      const a = left[Math.floor((j * left.length) / n)]
      const offset = k === 0 ? 0 : [0, 5, -3, 8, -8, 1, -5][k]
      const b = right[(Math.floor((j * right.length) / n) + right.length + offset) % right.length]
      const path = bridge(a, b, id, edge ? p.height * 0.45 : gap * (0.16 + 0.13 * k))
      trace(ctx, path)
      if (a.power && b.power && k < 2) paths.push(path)
      if (!quick && noise(id + 407) < 0.38 * crowded) {
        const pos = along(path, noise(id + 303))
        const size = 0.55 + noise(id + 111)
        ctx.fillStyle = ink(color, state.playback ? 0.19 : 0.69)
        ctx.fillRect(pos.x - size / 2, pos.y - size / 2, size, size)
      }
    }
    ctx.lineWidth = k ? 0.56 : 0.87
    const alpha = (edge ? 0.28 : (k ? 0.19 : 0.45) * crowded) * (0.24 + 0.76 * p.spread)
    ctx.strokeStyle = ink(color, alpha * (state.playback ? 0.34 : 1))
    ctx.stroke()
  }
  if (state.playback) {
    const a = left.filter((s) => s.power >= 0.42)
    const b = right.filter((s) => s.power >= 0.42)
    if (a.length && b.length) {
      ctx.beginPath()
      const count = Math.max(a.length, b.length)
      for (let j = 0; j < count; j++) {
        const link = bridge(a[j % a.length], b[j % b.length], seed + 831 + j, gap * 0.32)
        trace(ctx, link)
        paths.push(link)
      }
      ctx.lineWidth = 0.83
      ctx.strokeStyle = ink(color, 0.37)
      ctx.stroke()
    }
  }
  return paths
}

export function shine(ctx: Pen, x: number, y: number, r: number, c: RGB, alpha: number) {
  light(ctx, x, y, r, c, alpha)
  if (r < 12 || alpha < 0.46) return
  ctx.beginPath()
  ctx.moveTo(x - r * 0.7, y)
  ctx.lineTo(x, y - 0.64)
  ctx.lineTo(x + r * 0.7, y)
  ctx.lineTo(x, y + 0.64)
  ctx.moveTo(x, y - r * 0.47)
  ctx.lineTo(x - 0.54, y)
  ctx.lineTo(x, y + r * 0.47)
  ctx.lineTo(x + 0.54, y)
  ctx.fillStyle = ink(tint(c, 0.58), alpha * 0.66)
  ctx.fill()
}

/** A tight halo of smaller stars draws the eye to each junction. */
function cluster(ctx: Pen, star: Star, c: RGB, scale: number, quick: boolean, playback: boolean) {
  const { x, y, depth, seed, power } = star
  const brightness = noise(seed)
  const front = clamp(0.73 + depth * 0.58, 0.24, 1.1)
  const gain = playback ? (power ? 0.22 + 0.59 * power : 0.09) : 1
  const r = scale * (0.32 + 1.1 * brightness ** 3) * front
  const alpha = clamp((0.41 + brightness * 0.59) * gain * front)
  if (!power || r < 2.45 || (quick && r < 5)) {
    dot(ctx, x, y, clamp(r * 0.18, 0.57, 1.5), ink(c, Math.max(0.16, alpha)))
    return
  }
  if (!quick && scale > 5) {
    const n = Math.round(scale * 1.7)
    ctx.beginPath()
    for (let k = 0; k < n; k++) {
      const a = 2.39996 * k + seed
      const radius = r * (0.25 + 1.52 * noise(seed + k + 413))
      const dx = radius * Math.cos(a)
      const dy = radius * Math.sin(a) * 0.8
      if (k % 3 === 0) {
        ctx.moveTo(x, y)
        ctx.lineTo(x + dx, y + dy)
      }
      const s = 0.39 + noise(seed + k + 53) ** 3 * 1.21
      ctx.fillStyle = ink(c, alpha * 0.87)
      ctx.fillRect(x + dx - s / 2, y + dy - s / 2, s, s)
    }
    ctx.strokeStyle = ink(c, alpha * 0.26)
    ctx.lineWidth = 0.6
    ctx.stroke()
  }
  shine(ctx, x, y, r, c, alpha)
  dot(ctx, x, y, clamp(r * 0.108, 0.52, 2), ink(white, alpha))
}

export function starfield(ctx: Pen, lens: Lens, p: Projection, state: Contents, quick: boolean) {
  const { model: m, view } = lens
  const bands: Band[] = []
  let prev = stars(lens, p, state, p.first - 1)
  const center = (i: number) => (i < 0 || i > m.layers + 1 ? terminus(p, m, i > 0) : p.project(i, 0.5, 0.5))
  const scale = clamp(Math.sqrt(p.height * p.pitch) / 11, 3, 21)
  ctx.save()
  ctx.globalCompositeOperation = 'lighter'
  const exposure = 0.49 + 0.51 * smooth(0, 0.65, p.spread)
  ctx.globalAlpha *= exposure
  for (let i = p.first; i <= p.last + 1; i++) {
    const next = stars(lens, p, state, i)
    const a = center(i - 1),
      b = center(i)
    const c = colorAt(state.skin, (i - 0.5) / (m.layers + 1))
    const paths = connect(ctx, prev, next, { x: b.x - a.x, y: b.y - a.y }, c, p, state, quick)
    const color = colorAt(state.skin, i / (m.layers + 1))
    if (i <= p.last) {
      const r = Math.min(view.w * 0.32, p.pitch * 2.25)
      const mist =
        (state.playback ? 0.035 : 0.075) * (p.rotated ? clamp(Math.abs(a.x - b.x) / p.pitch, 0.025, 1) : 1)
      glow(ctx, b.x, b.y, r, p.height * 0.76, color, mist)
      const s = scale * clamp(Math.sqrt(36 / next.length), 0.9, 1.35)
      if (quick && s < 7.5) {
        // A moving overview can have thousands of stars. Batch the pinpoints
        // and reserve the multi-layer halos for brighter foreground stars.
        ctx.fillStyle = ink(color, state.playback ? 0.32 : 0.66)
        for (const q of next) {
          const k = noise(q.seed)
          const side = 0.58 + 0.93 * k
          ctx.fillRect(q.x - side * 0.5, q.y - side * 0.5, side, side)
          if (q.power && k > 0.83) light(ctx, q.x, q.y, 0.88 * s, color, q.power * 0.88)
        }
      } else for (const q of next) cluster(ctx, q, color, s, quick, state.playback)
    }
    if (i === 0) bands.push({ index: -1, stars: prev, color, center: a, paths: [] })
    bands.push({ index: i, stars: next, color, center: b, paths })
    prev = next
  }
  ctx.globalAlpha /= exposure
  for (const output of [false, true]) {
    const a = terminus(p, m, output),
      c = colorAt(state.skin, Number(output))
    glow(ctx, a.x, a.y, 83, 68, c, 0.23)
    shine(ctx, a.x, a.y, 44, c, state.playback ? 0.6 : 1)
  }
  ctx.restore()
  return bands
}

/** Travel along the same curves that were drawn. Time comes only from the
 * player when it is open, so a paused or rewound pulse stays on its path. */
// Saved context sits below the passing signal. A running state updates one
// dot in place, whereas a cache gets an extra dot on each token.
function memory(ctx: Pen, lens: Lens, p: Projection, s: Signal) {
  const { model: m } = lens
  const reached = s.pulse * (m.layers + 3)
  for (let i = Math.max(1, p.first); i <= Math.min(p.last, m.layers); i++) {
    const rolling = blockAt(m, i).a.method === 'kda'
    for (let visit = 1; visit <= s.loops; visit++) {
      const slots = rolling ? 1 : s.slots
      const q = p.project(i, 0.5 + (visit - (s.loops + 1) / 2) * 0.15, 1)
      const r = clamp(0.075 * p.pitch, 0.65, 1.75)
      for (let j = 0; j < slots; j++) {
        const current = j === slots - 1
        const saved = !current || visit < s.repeat || (visit === s.repeat && reached >= i + 1)
        const y = q.y + 9 + j * (2 * r + 2)
        const c: RGB = rolling ? update : current ? forward : [170, 147, 255]
        dot(ctx, q.x, y, r, ink(c, saved ? 0.91 : rolling && s.slots > 1 ? 0.48 : 0.12))
        if (saved && current && visit === s.repeat && Math.abs(reached - i - 1) < 1.3)
          light(ctx, q.x, y, 7, c, 0.84)
      }
    }
  }
}

export function starlight(
  ctx: Pen,
  lens: Lens,
  p: Projection,
  bands: Band[],
  seconds: number,
  labels: boolean,
  signal?: Signal,
) {
  const gaps = lens.model.layers + 3
  if (signal?.cache && labels) {
    ctx.save()
    ctx.globalAlpha *= smooth(0.03, 0.3, p.spread)
    memory(ctx, lens, p, signal)
    ctx.restore()
  }
  if (signal && signal.loops > 1) loopback(ctx, lens, p, signal)
  const small = clamp(lens.view.w / 900, 0.54, 1)
  const intensity = clamp(p.height / 260, 0.48, 1) * (0.55 + 0.45 * p.spread)
  const back = signal?.reverse
  const updating = signal && signal.pulse < 0
  const phase = signal ? signal.pulse : (seconds * 0.074) % 1
  const progress = phase * gaps
  const span = Math.max(1.38, gaps * (signal ? 0.105 : 0.21))
  const color = updating ? update : back ? reverse : forward
  ctx.save()
  ctx.globalCompositeOperation = 'lighter'
  for (const band of bands) {
    const { index, stars, paths, center } = band
    const d = (progress - index - 1) * (back ? -1 : 1)
    const strength = updating
      ? Math.sin(Math.PI * signal.update)
      : signal?.returning !== undefined
        ? 0
        : 1 - smooth(0.18, d > 0 ? span : Math.max(1, span * 0.31), Math.abs(d))
    const c = signal ? color : band.color
    const size = clamp(lens.view.w / gaps, 8, 58)
    if (strength > 0) {
      glow(
        ctx,
        center.x,
        center.y,
        size * 1.75 + 30 * (1 - p.spread),
        Math.min(260, p.height * 0.7),
        c,
        strength * (signal ? 0.14 : 0.08) * intensity * (updating ? 0.5 * p.spread : 1),
      )
      for (const q of stars) {
        if (q.power <= 0 || (!signal && noise(q.seed + 754) < 0.72)) continue
        const r = clamp(0.35 * size, 7, 18) * (0.68 + 0.62 * noise(q.seed + 35))
        const pulse = 0.76 + 0.24 * Math.sin(seconds * 3.1 + q.seed)
        shine(ctx, q.x, q.y, r * 1.25, c, strength * q.power * pulse * (signal ? 1 : 0.58) * intensity)
      }
    }
    if (updating || signal?.returning !== undefined) continue
    if (signal && strength === 0 && Math.abs(d) > 1.01) continue
    if (signal && strength > 0.03 && paths.length) {
      ctx.beginPath()
      for (const path of paths) if (path.a.power * path.b.power > 0.17) trace(ctx, path)
      ctx.lineWidth = 1.2
      ctx.strokeStyle = ink(c, strength * (paths.length > 26 ? 0.25 : 0.76) * intensity)
      ctx.stroke()
    }
    const skip = Math.max(1, Math.ceil((paths.length * gaps) / (signal ? 1700 : 530)))
    for (let j = 0; j < paths.length; j += skip) {
      const path = paths[j]
      const k = noise(path.seed + 319)
      const gain = Math.sqrt(path.a.power * path.b.power)
      const t = (seconds * (0.18 + 0.31 * k) + noise(path.seed)) % 1
      const q = along(path, back ? 1 - t : t)
      const energy = signal ? strength : 0.38 + 0.54 * strength
      light(ctx, q.x, q.y, 3 + 9 * k, c, gain * Math.sin(Math.PI * t) * energy)
      const f = progress - index
      if (signal && f >= 0 && f <= 1) {
        const a = along(path, f)
        shine(ctx, a.x, a.y, (8 + k * 13) * small, c, gain * 0.88 * small)
      }
    }
  }
  ctx.restore()
  if (signal && !updating && signal.returning === undefined && labels) {
    const i = Math.min(gaps - 1, Math.floor(progress))
    const from = bands.find((b) => b.index === i - 1),
      to = bands.find((b) => b.index === i)
    if (!from || !to) return
    const t = progress - i
    const x = clamp(lerp(from.center.x, to.center.x, t), 28, lens.view.w - 28)
    const y = lerp(from.center.y, to.center.y, t) - p.height * 0.54 - 13
    if (y < 57 || y > lens.view.h - 10 || Math.abs(to.center.x - x) > lens.view.w * 0.45) return
    const token = back ? '∇' : signal.token
    ctx.font = '600 ' + (p.mobile ? 12 : 15) + 'px Inter, sans-serif'
    ctx.textAlign = 'center'
    ctx.lineJoin = 'round'
    ctx.lineWidth = 4
    ctx.strokeStyle = '#080d19'
    ctx.strokeText(token, x, y)
    ctx.fillStyle = ink(tint(color, 0.61))
    ctx.fillText(token, x, y)
  }
}
