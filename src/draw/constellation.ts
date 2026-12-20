import { clamp, lerp, noise, smooth, type Point } from '../math.ts'
import { routedAt, type Model } from '../models.ts'
import type { Projection } from '../view.ts'
import type { Lens } from '../navigate.ts'
import type { Contents } from './details.ts'
import type { Signal } from './activity.ts'
import { colorAt, ink, tint, type RGB } from './color.ts'
import { terminus } from './overview.ts'
import { dot, glow, light, type Pen } from './pens.ts'

interface Cluster extends Point {
  scale: number
  active: boolean
}

interface Strand {
  a: Cluster
  b: Cluster
  bow: number
  light: number
}

function clusterCount(m: Model, i: number) {
  return !i || i === m.layers + 1
    ? 9
    : routedAt(m, i)
      ? Math.min(64, m.experts)
      : m.layers < 8
        ? 12
        : m.layers < 50
          ? 15
          : 20
}
export function starAt(p: Projection, m: Model, i: number, j: number) {
  const n = clusterCount(m, i)
  if (j < 0) j += n
  const id = 511 * i + j * 19
  const u = 0.5 + (noise(id + 19) - 0.5) * 0.46 + Math.sin(i + j * 0.8) * 0.13
  const v = 0.045 + (0.91 * (j + (noise(id + 28) - 0.5) * 0.29)) / (n - 1)
  return p.project(i, u, v)
}

function clusters(lens: Lens, state: Contents, p: Projection) {
  const { model: m } = lens
  const radius = clamp(p.pitch / 19, 1.15, 5.1)
  const groups: Cluster[][] = []
  const first = Math.max(0, p.first - 1)
  const last = Math.min(m.layers + 1, p.last + 1)
  for (let i = first; i <= last; i++) {
    const n = clusterCount(m, i)
    const lit =
      routedAt(m, i) && state.routes
        ? new Set(state.routes(i).map((j) => Math.floor((j * n) / m.experts)))
        : undefined
    const nodes: Cluster[] = []
    for (let j = 0; j < n; j++) {
      const id = 511 * i + j * 19
      const q = starAt(p, m, i, j)
      const active = !lit || lit.has(j)
      nodes.push({ ...q, active, scale: radius * (0.54 + 0.68 * noise(id + 77)) * (n > 32 ? 0.58 : 1) })
    }
    groups[i + 1] = nodes
  }
  groups[0] = [{ ...terminus(p, m, false), scale: 3.5, active: true }]
  groups[m.layers + 3] = [{ ...terminus(p, m, true), scale: 3.5, active: true }]
  return { groups, first: p.first, last: p.last }
}

function strands(left: Cluster[], right: Cluster[], seed: number) {
  const result: Strand[] = []
  const span = left.length + right.length
  const wide = span > 34 ? 2 : 7
  for (let i = 0; i < left.length; i++) {
    const n = left.length === 1 ? right.length : Math.min(wide, right.length)
    for (let j = 0; j < n; j++) {
      const id = seed * 1171 + i * 237 + j
      const d = (i * right.length) / left.length
      const step = j === 0 ? 0 : (j % 2 ? 1 : -1) * Math.ceil(j / 2)
      const k = left.length === 1 ? j : clamp(Math.round(d + step), 0, right.length - 1)
      const a = left[i],
        b = right[k]
      result.push({ a, b, bow: (noise(id + 36) - 0.5) * Math.abs(b.x - a.x) * 0.35, light: noise(id + 127) })
    }
  }
  return result
}

function filament(ctx: Pen, link: Strand) {
  const { a, b, bow } = link
  const dx = (b.x - a.x) * 0.41
  ctx.moveTo(a.x, a.y)
  ctx.bezierCurveTo(a.x + dx, a.y + bow, b.x - dx, b.y + bow, b.x, b.y)
}

function glowNode(ctx: Pen, node: Cluster, color: RGB, key: number, nearby: boolean) {
  const { x, y, scale: s, active } = node
  if (!active) {
    dot(ctx, x, y, s * 0.72, ink(color, 0.27))
    return
  }
  if (nearby) {
    const n = 20
    ctx.beginPath()
    for (let i = 0; i < n; i++) {
      const a = 2.39996 * i + key
      const r = noise(i * 13 + key) * s * 6
      const dx = Math.cos(a) * r
      const dy = Math.sin(a) * r * 0.66
      ctx.moveTo(x, y)
      ctx.quadraticCurveTo(x + dx * 0.71 - dy * 0.25, y + dy * 0.71 + dx * 0.25, x + dx, y + dy)
      ctx.fillStyle = ink(color, noise(i + key + 57) * 0.81)
      ctx.fillRect(x + dx - 0.6, y + dy - 0.6, 1.2, 1.2)
    }
    ctx.lineWidth = 0.47
    ctx.strokeStyle = ink(color, 0.41)
    ctx.stroke()
  }
  light(ctx, x, y, s * 7.8, color, 0.9)
  dot(ctx, x, y, s * 0.74, ink(tint(color, 0.56), 0.96))
  dot(ctx, x, y, s * 0.38, '#fff')
}

/** A sampled connectome view of the same sheets. Each cluster stands for
 * features in a dense block or a group of one or more routed experts. */
export function constellation(ctx: Pen, lens: Lens, state: Contents, quick: boolean, p: Projection) {
  const paths: Strand[][] = []
  const { groups, first, last } = clusters(lens, state, p)
  const { model: m, view: v } = lens
  const dense = p.pitch < 20
  const end = m.layers + 2
  ctx.save()
  ctx.globalCompositeOperation = 'lighter'
  ctx.globalAlpha *= 0.37 + 0.63 * p.spread
  for (let i = first; i <= last + 1; i++) {
    const a = groups[i],
      b = groups[i + 1]
    const c = colorAt(state.skin, (i - 0.5) / (m.layers + 1))
    const links = strands(a, b, i)
    paths[i] = links
    const alpha = i === 0 || i === end ? 0.65 : dense ? 0.17 : 0.32
    for (let k = 0; k < 3; k++) {
      ctx.beginPath()
      for (const link of links) {
        const band = link.a.active && link.b.active ? (link.light > 0.78 ? 2 : 1) : 0
        if (band === k) filament(ctx, link)
      }
      ctx.lineWidth = k === 2 ? 0.87 : 0.56
      ctx.strokeStyle = ink(c, k === 0 ? 0.045 : k === 1 ? alpha * 0.56 : alpha * 1.27)
      ctx.stroke()
    }
    if (state.route && i > 0 && i < end) {
      ctx.beginPath()
      for (const src of a.filter((p) => p.active))
        for (const dst of b.filter((p) => p.active)) {
          const link = { a: src, b: dst, bow: 0, light: 1 }
          links.unshift(link)
          filament(ctx, link)
        }
      ctx.strokeStyle = ink([132, 255, 226], 0.75)
      ctx.lineWidth = 0.8
      ctx.stroke()
    }
    if (i <= last) {
      const center = p.project(i, 0.5, 0.5)
      glow(
        ctx,
        center.x,
        center.y,
        Math.min(v.w * 0.32, p.pitch * 1.9),
        p.height * 0.87,
        c,
        (dense ? 0.058 : 0.09) * p.spread,
      )
    }
  }
  for (let i = first; i <= last; i++) {
    const c = colorAt(state.skin, i / (m.layers + 1))
    groups[i + 1].forEach((q, j) => {
      if (quick && q.scale < 2) {
        ctx.fillStyle = ink(c, q.active ? 0.96 : 0.23)
        ctx.fillRect(q.x - q.scale, q.y - q.scale, q.scale * 2, q.scale * 2)
        if (q.active && j % 4 === 0) light(ctx, q.x, q.y, 6, c, 0.9)
      } else glowNode(ctx, q, c, i * 937 + j * 513, !quick && !dense && q.scale > 1.6)
    })
  }
  for (const i of [0, end + 1]) glowNode(ctx, groups[i][0], colorAt(state.skin, i / end), 337 + i, true)
  ctx.restore()
  return paths
}

export function sparks(
  ctx: Pen,
  lens: Lens,
  state: Contents,
  paths: Strand[][],
  sec: number,
  p: Projection,
  signal?: Signal,
) {
  const { first, last } = p
  const m = lens.model
  const direction = signal?.reverse ? -1 : 1
  ctx.save()
  ctx.globalCompositeOperation = 'lighter'
  for (let i = first; i <= last + 1; i++) {
    const c = colorAt(state.skin, (i - 0.5) / (m.layers + 1))
    const links = paths[i]
    if (!links) continue
    const intensity = 1 - smooth(0, 0.24, Math.abs(i / (m.layers + 3) - (signal?.pulse ?? (sec * 0.081) % 1)))
    for (let j = 0; j < links.length; j += m.layers > 48 ? 21 : 6) {
      const { a, b, bow, light: k } = links[j]
      if (!a.active || !b.active) continue
      const phase = sec * (0.19 + 0.49 * k) + noise(349 * i + j)
      const t = direction === 1 ? phase % 1 : 1 - (phase % 1)
      const u = 1 - t
      const x = lerp(a.x, b.x, t * t * (3 - 2 * t) + 1.23 * u * t * (u - t))
      const y = lerp(a.y, b.y, t * t * (3 - 2 * t)) + 3 * t * u * bow
      light(ctx, x, y, 4 + (8 * k * c[1]) / 255, c, (0.4 + 0.6 * intensity) * Math.sin(Math.PI * t))
    }
  }
  ctx.restore()
}
