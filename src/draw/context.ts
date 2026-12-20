import type { AttentionSample } from '../experiment.ts'
import { clamp, full, lerp, noise, sub, type Rect } from '../math.ts'
import { blockAt, type Model } from '../models.ts'
import type { Lens } from '../navigate.ts'
import { blend, colorAt, ink, tint, type RGB } from './color.ts'
import { screen, type Contents } from './details.ts'
import { dot, light, type Pen } from './pens.ts'

function write(ctx: Pen, x: number, y: number, name: string, color: string, size: number, mono = false) {
  ctx.fillStyle = color
  ctx.font = mono ? `400 ${size}px "Plex Mono", monospace` : `530 ${size}px Inter, sans-serif`
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.strokeStyle = '#081023db'
  ctx.lineWidth = 3
  ctx.lineJoin = 'round'
  ctx.strokeText(name, x, y)
  ctx.fillText(name, x, y)
}

/** One query, one arc per visible key. Pulses run from the contributing
 * words back to the query. The self loop includes the current token. */
function arcs(
  ctx: Pen,
  r: Rect,
  head: number,
  sample: AttentionSample,
  c: RGB,
  sec: number,
  label: boolean,
  stars: boolean,
  detail = false,
) {
  const { tokens, shares, live } = sample
  const compact = r.w < 278 || r.h < 59
  const left = label && !compact ? Math.min(91, r.w * 0.23) : 0
  const size = compact ? 10 : clamp(Math.min(r.w / 31, r.h / 6.2), 11, 15)
  const chip = compact ? 16 : size + 9
  const cy = r.y + r.h * 0.57
  const base = cy - chip * 0.5
  const span = r.w - left
  if (left) {
    write(
      ctx,
      r.x + left * 0.48,
      cy - size * 0.81,
      detail ? 'Attention' : `Head ${head + 1}`,
      ink(tint(c, 0.69)),
      size - 1,
    )
    write(
      ctx,
      r.x + left * 0.48,
      cy + size * 0.56,
      live ? 'Live' : 'Example',
      ink(tint(c, 0.29), 0.91),
      size - 2,
      true,
    )
  }
  const pitch = span / tokens.length
  const xAt = (i: number) => r.x + left + pitch * (i + 0.5)
  const last = xAt(tokens.length - 1)
  for (let i = 0; i < tokens.length; i++) {
    const self = i === tokens.length - 1
    const opacity = 0.21 + 0.75 * Math.sqrt(shares[i])
    const color = tint(c, 0.24)
    const x = xAt(i)
    const dx = Math.min(32, pitch * 0.33)
    const top = base - Math.min(r.h * 0.42, 64) * (self ? 0.94 : 1.09 - (0.39 * i) / tokens.length)
    const x0 = self ? x + 5 : x
    const x1 = self ? last - 5 : last
    const u = self ? x + dx : x
    const v = self ? x - dx : last
    ctx.beginPath()
    ctx.moveTo(x0, base)
    ctx.bezierCurveTo(u, top, v, top, x1, base)
    ctx.strokeStyle = ink(color, opacity)
    ctx.lineWidth = 0.55 + (compact ? 1.55 : 2.6) * shares[i]
    ctx.stroke()
    const k = (sec * 0.53 + noise(i + 317)) % 1
    const j = 1 - k
    const px = x0 * j ** 3 + 3 * u * j * j * k + 3 * v * j * k * k + x1 * k ** 3
    const py = base + 3 * j * k * (top - base)
    light(ctx, px, py, 5 + shares[i] * 6, c, opacity)
    dot(ctx, px, py, 0.8 + shares[i] * 0.88, ink(tint(color, 0.6), opacity))
    const w = Math.min(pitch - 2, (compact ? 16 : 24) + tokens[i].length * size * 0.55)
    if (stars) light(ctx, x, base, 13, c, opacity)
    else {
      ctx.beginPath()
      ctx.roundRect(x - w / 2, base, w, chip, 5)
      ctx.fillStyle = ink(blend(c, [5, 12, 23], self ? 0.76 : 0.917))
      ctx.fill()
      ctx.strokeStyle = ink(c, self ? 0.98 : 0.37)
      ctx.lineWidth = 0.9
      ctx.stroke()
    }
    if (label) {
      const fs = Math.min(size, (pitch - 3) / Math.max(1, tokens[i].length * 0.58))
      write(ctx, x, cy, tokens[i], ink(tint(c, self ? 0.92 : 0.69)), fs)
      write(
        ctx,
        x,
        cy + chip / 2 + size * 0.9,
        shares[i] < 0.005 ? '<1%' : Math.round(shares[i] * 100) + '%',
        ink(tint(c, 0.48), 0.94),
        size - 1,
        true,
      )
    }
  }
}

/** A compact sample of the expansion and contraction, with real widths. */
function fan(ctx: Pen, r: Rect, m: Pick<Model, 'width' | 'hidden'>, c: RGB, sec: number, label: boolean) {
  const compact = r.w < 250 || r.h < 56
  const n = compact ? [3, 6, 3] : [5, 9, 5]
  const names = compact
    ? [full(m.width), full(m.hidden), full(m.width)]
    : [full(m.width) + ' in', full(m.hidden) + ' features', full(m.width) + ' out']
  const x = (i: number) => r.x + r.w * (0.14 + i * 0.36)
  const y = (i: number, j: number) => r.y + r.h * (0.407 + ((j + 0.5) / n[i] - 0.5) * (i === 1 ? 0.8 : 0.58))
  for (let i = 0; i < 2; i++) {
    for (let j = 0; j < n[i]; j++)
      for (let k = 0; k < n[i + 1]; k++) {
        const t = noise(j * 97 + k * 23 + i * 719 + 1523)
        const a = y(i, j),
          b = y(i + 1, k)
        ctx.beginPath()
        ctx.moveTo(x(i), a)
        ctx.lineTo(x(i + 1), b)
        ctx.strokeStyle = ink(c, 0.095 + 0.37 * t ** 2)
        ctx.lineWidth = 0.7
        ctx.stroke()
        if (t > 0.86) {
          const u = (sec * 0.67 + t * 10) % 1
          light(ctx, lerp(x(i), x(i + 1), u), lerp(a, b, u), 4, c, 0.79)
        }
      }
  }
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < n[i]; j++) {
      const px = x(i),
        py = y(i, j)
      dot(ctx, px, py, 1.7, ink(tint(c, 0.43)))
      light(ctx, px, py, i === 1 ? 7 : 5, c, 0.79)
    }
    if (label)
      write(ctx, x(i), r.y + r.h * 0.936, names[i], ink(tint(c, 0.51)), compact ? 9 : clamp(r.w / 34, 10, 13))
  }
}

function memory(ctx: Pen, box: Rect, c: RGB, sec: number, label: boolean) {
  const { x, y, w, h } = box
  const cy = y + h * 0.37
  const n = Math.min(36, Math.floor(w / 6))
  ctx.fillStyle = ink(c, 0.23)
  ctx.fillRect(x + w * 0.05, cy, w * 0.9, 1)
  for (let j = 0; j < n; j++) {
    const xx = x + w * (0.08 + (0.84 * j) / n)
    const hh = h * 0.38 * (0.52 + 0.48 * Math.sin(j * 7.73 + sec * 1.5))
    ctx.fillStyle = ink(c, 0.46 + 0.42 * noise(j + 7))
    ctx.fillRect(xx, cy - hh * 0.5, Math.max(1.2, (w / n) * 0.45), hh)
  }
  light(ctx, x + w * (0.06 + 0.88 * ((sec * 0.24) % 1)), cy, 9, c)
  if (label)
    write(
      ctx,
      x + w * 0.5,
      y + h * 0.8,
      w > 225 ? 'Update a running memory' : 'Running memory',
      ink(tint(c, 0.6)),
      w > 205 ? 12 : 9,
    )
}

export function contextDiagram(ctx: Pen, lens: Lens, state: Contents, sec: number) {
  if (!state.attention) return
  const { p, view, model: m } = lens
  if (p.width < 260 || p.width > view.w * 60) return
  const ratio = p.width / view.w
  const focused = lens.path.find((n) => n.role === 'head')
  for (let i = Math.max(1, p.first); i <= Math.min(m.layers, p.last); i++) {
    const face = p.plate(i)
    const config = blockAt(m, i)
    const kda = config.a.method === 'kda'
    const [attn, feed] = lens.plate(i).children
    const color = colorAt(state.skin, 0.11)
    const slope = face.skew / face.w
    ctx.save()
    ctx.transform(1, slope, 0, 1, 0, -(face.x + face.w / 2) * slope)
    if (ratio < 3) {
      const a = screen(face, sub(attn.box, 0.028, 0.174, 0.944, 0.232))
      const selected =
        state.highlight?.role === 'head' && state.highlight.plate === i ? state.highlight : focused
      const pair = lens.path.find((n) => n.role === 'kv')
      const h = selected?.index ?? (pair ? (pair.index * m.heads) / m.kv : Math.floor(m.heads * 0.38))
      if (a.h > (kda ? 24 : 37) && a.w > 105 && a.x + a.w > 0 && a.x < view.w) {
        if (kda) memory(ctx, a, color, sec, state.labels)
        else arcs(ctx, a, h, state.attention(i, h), color, sec, state.labels, state.layout === 'starfield')
      }
      const f = screen(face, sub(feed.box, 0.028, 0.177, 0.944, 0.232))
      if (!config.routed && f.h > 35 && f.w > 96 && f.x + f.w > 0 && f.x < view.w) {
        fan(ctx, f, { hidden: config.hidden, width: m.width }, colorAt(state.skin, 0.72), sec, state.labels)
      }
    }
    if (ratio > 1.5)
      for (const head of attn.children) {
        if (head.role !== 'head') continue
        const r = screen(face, head.box)
        if (
          r.w < 290 ||
          r.h < 190 ||
          r.w > view.w * 2 ||
          r.x + r.w < 0 ||
          r.x > view.w ||
          r.y > view.h ||
          r.y + r.h * 0.24 < 0
        )
          continue
        const a = sub(r, 0.2, 0.006, 0.6, 0.221)
        if (kda) memory(ctx, a, color, sec, state.labels)
        else
          arcs(
            ctx,
            a,
            head.index,
            state.attention(i, head.index),
            color,
            sec,
            state.labels,
            state.layout === 'starfield',
            true,
          )
      }
    ctx.restore()
  }
}
