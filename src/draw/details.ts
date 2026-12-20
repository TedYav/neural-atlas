import { groupCaption, matrixCaption, matrixColor, panelColor, sheetCaption } from './captions.ts'
import type { Model } from '../models.ts'
import {
  cell,
  isEmbedding,
  isNorm,
  units,
  virtualChild,
  visitCells,
  weights,
  type Region,
  type Tensor,
} from '../atlas.ts'
import { amount, center, clamp, full, inset, lerp, noise, smooth, type Rect } from '../math.ts'
import type { Lens } from '../navigate.ts'
import type { Plate, View } from '../view.ts'
import { blend, colorAt, ink, rgb, tint, type RGB } from './color.ts'
import { nursery, type Wiring } from './wiring.ts'
import { shine } from './starfield.ts'
import { edge, fibers, rosette } from './motifs.ts'
import { dot, glow, light, line, type Pen } from './pens.ts'

export const positive = rgb('#53e8cd')
export const negative = rgb('#ff898e')
const white = rgb('#edf4ff')

export type Layout = 'sheets' | 'stars' | 'starfield'

export interface Contents {
  orbit?: import('../orbit.ts').Angles
  layout: Layout
  playback: boolean
  token: number
  activeParameter?: (address: number) => boolean
  attention?: import('../experiment.ts').AttentionAt
  inspect?: import('../experiment.ts').Inspect
  value: (t: Tensor, i: number) => number
  labels: boolean
  skin: number
  route?: (layer: number, expert: number) => boolean
  routes?: (layer: number) => number[]
  highlight?: Region
  selectedStar?: import('../math.ts').Point
}

interface Context extends Contents {
  ctx: Pen
  model: Model
  depth: RGB
  v: View
  face: Plate
  clip: Rect
  focus: number
  quick: boolean
  wiring?: Wiring
}

function visible(a: Rect, b: Rect) {
  return a.x + a.w > b.x && a.x < b.x + b.w && a.y + a.h > b.y && a.y < b.y + b.h
}

export function screen(face: Plate, r: Rect): Rect {
  return { x: face.x + face.w * r.x, y: face.y + face.h * r.y, w: face.w * r.w, h: face.h * r.h }
}

function round(ctx: Pen, r: Rect, rad: number) {
  ctx.beginPath()
  ctx.roundRect(r.x, r.y, r.w, r.h, Math.min(rad, r.w / 2, r.h / 2))
}

function caption(
  ctx: Pen,
  x: number,
  y: number,
  text: string,
  size: number,
  col: string,
  align: CanvasTextAlign = 'left',
  mono = false,
  maxWidth = Infinity,
) {
  if (size < 8 || maxWidth < 8) return
  ctx.fillStyle = col
  ctx.textAlign = align
  ctx.textBaseline = 'middle'
  ctx.font = mono ? `400 ${size}px "Plex Mono", monospace` : `540 ${size}px Inter, sans-serif`
  if (Number.isFinite(maxWidth) && ctx.measureText(text).width > maxWidth) return
  ctx.fillText(text, x, y)
}

function frame(ctx: Pen, r: Rect, c: RGB, opacity: number, solid = 0.77) {
  round(ctx, r, Math.min(7, r.w * 0.04, r.h * 0.04))
  if (r.w > 90 && r.h > 75 && r.h * r.w < 1.5e6) {
    const g = ctx.createLinearGradient(r.x, r.y, r.x + r.w * 0.48, r.y + r.h)
    g.addColorStop(0, ink(blend(c, [4, 9, 20], 0.856), solid))
    g.addColorStop(0.53, ink(blend(c, [4, 9, 20], 0.967), solid))
    g.addColorStop(1, ink(blend(c, [4, 9, 20], 0.91), solid))
    ctx.fillStyle = g
  } else ctx.fillStyle = ink(blend(c, [4, 9, 20], 0.919), solid)
  ctx.fill()
  ctx.lineWidth = 0.9
  ctx.strokeStyle = ink(c, opacity)
  ctx.stroke()
}

/** A bounded sample used only below the resolution of the individual rows. */
function dust(ctx: Pen, r: Rect, color: RGB, seed: number, fine: boolean) {
  if (r.w < 1 || r.h < 1) return
  const nx = clamp(Math.ceil(r.w / (fine ? 4.1 : 6)), 1, 150)
  const ny = clamp(Math.ceil(r.h / (fine ? 4.6 : 6)), 1, 120)
  const w = r.w / nx,
    h = r.h / ny
  const s = Math.min(1.85, w * 0.57, h * 0.57)
  ctx.fillStyle = ink(tint(color, 0.16), 0.935)
  const alpha = ctx.globalAlpha
  for (let j = 0; j < ny; j++) {
    const y = r.y + (j + 0.5) * h
    const strength = 0.57 + 0.43 * noise(seed + j * 7919)
    for (let i = 0; i < nx; i++) {
      const x = r.x + (i + 0.5) * w
      const k = noise(seed + 331 * j + i)
      ctx.globalAlpha = alpha * (0.16 + 0.84 * k) * strength
      ctx.fillRect(x - s / 2, y - s / 2, s, s)
      if (k > (fine ? 0.972 : 0.99)) light(ctx, x, y, 4 + k * 6, color, 0.94)
    }
  }
  ctx.globalAlpha = alpha
}

function scalar(d: Context, r: Rect, unit: Region, i: number) {
  const { ctx, focus, highlight } = d
  const address = unit.start + i
  const t = unit.tensor!
  const sample = d.value(t, address)
  const size = Math.min(r.w, r.h)
  const color = sample < 0 ? negative : positive
  const { x, y } = center(r)
  const emphasis = highlight?.role === 'weight' ? highlight.start === address : address === focus
  const strength = clamp(Math.abs(sample) * Math.sqrt(t.cols) * 0.54)
  const detail = smooth(30, 75, size)
  const a = 0.31 + strength * 0.68
  const radius = size * lerp(0.16 + 0.13 * strength, 0.31, detail)

  if (d.wiring && (size < 4.8 || (d.quick && size < 9))) {
    const side = Math.max(1, size * (0.18 + strength * 0.23))
    ctx.fillStyle = sample < 0 ? '#ff898e' : '#53e8cd'
    const alpha = ctx.globalAlpha
    ctx.globalAlpha = alpha * a
    ctx.fillRect(x - side / 2, y - side / 2, side, side)
    ctx.globalAlpha = alpha
    return
  }
  if (d.wiring && size < 54) {
    const scale = smooth(3, 43, size)
    const value = a + (1 - a) * scale
    shine(ctx, x, y, size * (0.64 + 0.22 * strength), color, value)
    dot(ctx, x, y, Math.max(0.54, size * 0.09), ink(tint(color, 0.48), value))
    return
  }
  if (size < 5) {
    ctx.fillStyle = ink(color, a)
    const side = Math.max(1, size * 0.59)
    ctx.fillRect(x - side / 2, y - side / 2, side, side)
    return
  }

  if (size < 54) {
    const t = smooth(16, 52, size)
    dot(ctx, x, y, radius * (1 - 0.62 * t), ink(color, a))
    if (t > 0) {
      ctx.beginPath()
      ctx.arc(x, y, size * 0.385, 0, Math.PI * 2)
      ctx.strokeStyle = ink(color, 0.52 * t)
      ctx.lineWidth = 1
      ctx.stroke()
    }
    if (strength > 0.62 || size > 15) light(ctx, x, y, size * 0.68, color, a * 0.62)
  } else {
    ctx.save()
    const intensity = emphasis ? 1 : 0.44 + a * 0.4
    ctx.globalAlpha *= intensity
    glow(ctx, x, y, size * 0.66, size * 0.66, color, 0.1 + 0.13 * a)
    const orbit = size * 0.395
    dot(ctx, x, y, orbit, ink(color, emphasis ? 0.13 : 0.047))
    ctx.lineWidth = emphasis ? 1.6 : 0.9
    ctx.strokeStyle = ink(color, emphasis ? 0.96 : 0.31 + 0.25 * strength)
    ctx.stroke()
    if (size > 90) {
      ctx.beginPath()
      ctx.arc(x, y, orbit - 4, -Math.PI / 2, (strength * 1.92 - 0.5) * Math.PI)
      ctx.strokeStyle = ink(color, 0.63)
      ctx.lineWidth = 1.75
      ctx.stroke()
    }
    const bias = t.bias && i + 1 === t.cols
    const digits = size >= 130 ? 5 : size >= 92 ? 4 : 3
    const font = clamp(size * 0.115, 9, 26)
    caption(
      ctx,
      x,
      y,
      signed(sample, digits),
      font,
      ink(emphasis ? white : tint(color, 0.56)),
      'center',
      true,
    )
    if (size > 68 && d.labels) {
      caption(
        ctx,
        x,
        y - Math.max(14, font * 1.6),
        bias ? 'BIAS' : `#${i + 1}`,
        clamp(font * 0.72, 8, 12),
        ink(tint(color, 0.3), 0.85),
        'center',
        true,
      )
    }
    if (emphasis) {
      ctx.strokeStyle = ink(color, 0.7)
      ctx.lineWidth = 1
      for (let j = 0; j < 4; j++) {
        ctx.beginPath()
        ctx.arc(x, y, orbit + 6, (j * Math.PI) / 2 - 0.17, (j * Math.PI) / 2 + 0.17)
        ctx.stroke()
      }
      light(ctx, x, y + orbit, 14, color, 0.75)
    }
    ctx.restore()
  }
  if (emphasis && size < 54 && size > 7) {
    ctx.beginPath()
    ctx.arc(x, y, size * 0.46, 0, Math.PI * 2)
    ctx.strokeStyle = '#fff'
    ctx.lineWidth = 1.2
    ctx.stroke()
  }
}

export function signed(x: number, digits = 5) {
  return (x < 0 ? '−' : '+') + Math.abs(x).toFixed(digits)
}

function drawFan(ctx: Pen, r: Rect, c: RGB, count: number, seed: number) {
  const top = r.y + r.h * 0.104
  const cx = r.x + r.w * 0.5
  const bottom = r.y + r.h * 0.21
  const n = Math.min(35, count)
  for (let i = 0; i < n; i++) {
    const x = r.x + (0.05 + (0.9 * (i + 0.5)) / n) * r.w
    ctx.beginPath()
    ctx.moveTo(cx, top)
    ctx.bezierCurveTo(cx + (x - cx) * 0.46, top, x, lerp(top, bottom, 0.48), x, bottom)
    ctx.strokeStyle = ink(c, 0.12 + noise(seed + 3 * i) * 0.32)
    ctx.lineWidth = 0.7
    ctx.stroke()
  }
  light(ctx, cx, top, Math.min(27, r.w * 0.13), c)
  dot(ctx, cx, top, Math.min(3, r.w * 0.015), ink(white))
}

function neuron(d: Context, r: Rect, matrix: Region, i: number, box: Rect, c: RGB) {
  const { ctx, face, clip, v, quick } = d
  const size = Math.min(r.w, r.h)
  const seed = matrix.start + i * matrix.tensor!.cols
  const k = noise(seed)
  const { x, y } = center(r)
  const a = ctx.globalAlpha
  if (size < 86) {
    const s = Math.min(size * 0.27, 7.5)
    const strength = 0.42 + 0.58 * noise(seed + 15983)
    ctx.globalAlpha = a * (1 - smooth(42, 86, size))
    if (d.wiring) {
      const weight =
        d.playback && matrix.tensor && d.model.data === 'live' && !isEmbedding(matrix.tensor.kind)
          ? d.inspect?.(matrix.tensor, seed).output
          : undefined
      const alpha = weight === undefined ? strength : 0.15 + 0.85 * Math.tanh(Math.abs(weight))
      const rad = clamp(size * (0.35 + 0.53 * k), 3, 30)
      if (size < 7) {
        const side = 1.24 + k * 0.72
        ctx.fillStyle = ink(c, alpha)
        ctx.fillRect(x - side / 2, y - side / 2, side, side)
        if (k > 0.96) light(ctx, x, y, 5, c, alpha)
      } else {
        if (k > 0.28 || size > 9) shine(ctx, x, y, rad, c, alpha)
        dot(ctx, x, y, Math.min(2, 0.23 * s + 0.36), ink(tint(c, 0.36), alpha))
      }
    } else if (size > 14) {
      const t = smooth(14, 28, size)
      ctx.globalAlpha *= 0.51 + 0.45 * strength
      rosette(ctx, x, y, size * 0.98, c, seed)
      light(ctx, x, y, size * (0.83 - 0.45 * t), c, strength * 0.72)
    } else {
      dot(ctx, x, y, Math.max(0.65, s * (0.35 + k * 0.55)), ink(c, strength))
      if (k > 0.68) light(ctx, x, y, Math.min(size * 0.9, 21), c, strength)
    }
    ctx.globalAlpha = a
    if (size <= 42) return
  }
  ctx.globalAlpha *= smooth(42, 86, size)
  const row = virtualChild(matrix, i, box)
  const g = weights(row)
  const field = screen(face, g.box)
  const density = Math.min(field.h / g.rows, (field.w * g.rows) / g.count)
  const within = r.w < v.w * 4 && r.h < v.h * 4
  if (within) {
    if (!d.wiring) frame(ctx, inset(r, Math.min(6, size * 0.033)), blend(c, d.depth, 0.38), 0.33, 0.9)
    if (r.w > 85 && r.h > 100) {
      const kind = matrix.tensor!.kind
      if (isNorm(kind) || isEmbedding(kind) || kind === 'logits' || kind === 'vector') {
        line(
          ctx,
          [
            { x: r.x + r.w * 0.06, y: r.y + r.h * 0.16 },
            { x: r.x + r.w * 0.94, y: r.y + r.h * 0.16 },
          ],
          ink(c, 0.34),
        )
      } else if (d.wiring) d.wiring.fan(ctx, face, r, g, c, seed)
      else drawFan(ctx, r, c, g.count, seed)
    }
    if (d.labels && r.w > 115 && r.h > 80) {
      const side = r.w * 0.054
      const font = clamp(size * 0.05, 10, 15)
      const bias = matrix.tensor!.bias
      const label =
        isEmbedding(matrix.tensor!.kind) || matrix.tensor!.kind === 'logits' ? 'entries' : 'weights'
      caption(
        ctx,
        r.x + side,
        r.y + r.h * 0.083,
        r.w > 184 ? row.title : '#' + (i + 1),
        font,
        ink(tint(c, 0.7)),
        'left',
        false,
        r.w * 0.35,
      )
      const long = bias ? `${full(row.count)} incl. bias` : `${full(row.count)} ${label}`
      const right = long.length * (font - 2) * 0.6 < r.w * 0.34 ? long : amount(row.count)
      caption(
        ctx,
        r.x + r.w - side,
        r.y + r.h * 0.083,
        right,
        font - 2,
        ink(tint(c, 0.38)),
        'right',
        true,
        r.w * 0.35,
      )
    }
  }
  if (density < (d.wiring ? 2.75 : quick ? 3.4 : 2.15)) {
    if (d.wiring) nursery(ctx, field, c, seed, quick)
    else dust(ctx, field, c, seed, !quick)
  } else {
    visitCells(g, clip, (j, child) => scalar(d, screen(face, child), row, j))
  }
  ctx.globalAlpha = a
}

function matrixField(d: Context, node: Region, r: Rect, c: RGB) {
  const { ctx, face, clip, v, quick } = d
  const g = units(node)
  const area = screen(face, g.box)
  const min = Math.min((area.w * g.rows) / g.count, area.h / g.rows)
  const within = r.w < v.w * 4 && r.h < v.h * 4
  if (!d.wiring && within) frame(ctx, r, c, 0.46)
  const norm = isNorm(node.tensor!.kind) && r.h < 90
  if (norm || min < (quick ? 4.3 : 3.2)) {
    if (d.wiring) nursery(ctx, area, c, node.start, quick)
    else dust(ctx, area, c, node.start, !quick && !norm)
  } else {
    if (
      d.wiring &&
      within &&
      min < 78 &&
      !isNorm(node.tensor!.kind) &&
      !isEmbedding(node.tensor!.kind) &&
      node.tensor!.kind !== 'vector'
    ) {
      const n = Math.min(125, g.count)
      for (let j = 0; j < n; j++) {
        const index = Math.floor(((j + 0.5) * g.count) / n)
        const a = center(screen(face, cell(g, index)))
        const b = { x: area.x + area.w * (0.25 + 0.5 * noise(node.start + j)), y: area.y - 0.04 * area.h }
        d.wiring.wire(ctx, face, b, a, c, node.start + j, 0.13, true)
      }
    }
    visitCells(g, clip, (i, box) => {
      neuron(d, screen(face, box), node, i, box, c)
    })
  }
  if (d.labels && within) matrixCaption(ctx, r, node, c, area.y, !!d.wiring)
}

function residual(ctx: Pen, r: Rect, c: RGB, labels: boolean, stars: boolean) {
  const a = r.x + r.w * 0.06
  const b = r.x + r.w * 0.94
  const y = r.y + r.h * 0.88
  const track = r.y + r.h * 0.939
  const corner = Math.min(10, (track - y) * 0.6)
  const mid = (a + b) / 2
  ctx.beginPath()
  ctx.moveTo(a, y)
  if (stars) ctx.bezierCurveTo(a, track + r.h * 0.018, b, track + r.h * 0.018, b, y)
  else {
    ctx.arcTo(a, track, mid, track, corner)
    ctx.arcTo(b, track, b, y, corner)
    ctx.lineTo(b, y)
  }
  ctx.strokeStyle = ink(c, 0.67)
  ctx.lineWidth = 1
  ctx.stroke()
  dot(ctx, a, y, 2, ink(c))
  if (r.w > 95) {
    dot(ctx, b, y, 6, ink(blend(c, [9, 13, 22], 0.88)))
    ctx.strokeStyle = ink(c, 0.76)
    ctx.stroke()
    line(
      ctx,
      [
        { x: b - 3, y },
        { x: b + 3, y },
      ],
      ink(c),
    )
    line(
      ctx,
      [
        { x: b, y: y - 3 },
        { x: b, y: y + 3 },
      ],
      ink(c),
    )
  }
  if (labels && r.w > 170 && r.h > 230) {
    ctx.fillStyle = '#0c1220'
    const wide = r.w > 300
    const width = wide ? 180 : 104
    if (!stars) ctx.fillRect(mid - width / 2, track - 8, width, 16)
    caption(
      ctx,
      mid,
      track + (stars ? 10 : 0),
      wide ? 'Residual · add the original signal' : 'Residual path',
      11,
      ink(tint(c, 0.34)),
      'center',
    )
  }
}

/** At a distance each expert is only a few pixels high. Keep the exact
 * grid, address and highlighted routes, but skip thousands of tiny frames. */
function tinyBank(d: Context, node: Region, c: RGB) {
  const tile = node.children.at(-1)!
  if (tile.role !== 'expert' || d.model.experts <= 64) return false
  const { ctx, face, clip } = d
  const w = tile.box.w * face.w,
    h = tile.box.h * face.h
  if (Math.min(w, h) >= (d.quick ? 14 : 7)) return false
  const first = node.children.length - d.model.experts
  for (let i = 0; i < first; i++) group(d, node.children[i], c)
  const alpha = ctx.globalAlpha
  const active = d.routes?.(node.plate)
  const gap = Math.min(0.7, w * 0.12, h * 0.12)
  ctx.fillStyle = ink(c)
  for (let i = first; i < node.children.length; i++) {
    const child = node.children[i],
      b = child.box
    if (!visible(b, clip)) continue
    const x = face.x + face.w * b.x,
      y = face.y + face.h * b.y
    const strength = noise(child.start)
    ctx.globalAlpha = alpha * (active?.length ? 0.09 : 0.33) * (0.48 + strength)
    ctx.fillRect(x + gap, y + gap, w - gap * 2, h - gap * 2)
    if (!active && w > 5 && strength > 0.979) light(ctx, x + w / 2, y + h / 2, Math.min(9, w), c)
  }
  ctx.globalAlpha = alpha
  if (active) {
    ctx.fillStyle = ink(positive)
    for (const choice of active) {
      const b = node.children[first + choice].box
      const x = face.x + face.w * b.x,
        y = face.y + face.h * b.y
      ctx.fillRect(x, y, w, h)
      light(ctx, x + w / 2, y + h / 2, Math.min(12, w), positive, 0.9)
    }
  }
  return true
}

function group(d: Context, node: Region, c: RGB) {
  const { ctx, face, v, clip } = d
  if (!visible(node.box, clip)) return
  const r = screen(face, node.box)
  const { x, y, w, h } = r
  const small = Math.min(w, h)
  const alpha = ctx.globalAlpha
  const { role, start } = node
  const expert = role === 'expert' || role === 'shared'
  const routed = role === 'expert' && d.route
  const selected = routed && d.route!(node.plate, node.index)
  if (routed && !selected) ctx.globalAlpha *= d.wiring ? 0.2 : 0.24
  if (d.wiring && d.playback && node.address === 'IN:IMG') ctx.globalAlpha *= 0.2
  if (selected) c = positive
  const within = w < v.w * 4 && h < v.h * 4
  if (d.wiring && within && role !== 'matrix' && w > 55 && h > 45)
    d.wiring.connect(ctx, face, node, c, d.route)
  if (role === 'matrix') {
    const hue = matrixColor(c, node, d.skin)
    matrixField(d, node, r, hue)
  } else if (role === 'layer' || role === 'input' || role === 'output') {
    if (within) {
      if (!d.quick && w < v.w * 1.3) glow(ctx, x + w * 0.5, y + h * 0.5, w * 0.75, h * 0.82, c, 0.13)
      if (!d.wiring) {
        frame(ctx, r, c, 0.74, 0.87)
        edge(ctx, r, c)
      }
      if (d.labels) sheetCaption(ctx, r, node, c, d.skin, !!d.wiring)
      if (!d.wiring && role === 'layer')
        fibers(ctx, { x: x + w * 0.47, y: y + 0.25 * h, w: w * 0.06, h: h * 0.54 }, c, start, w / 17)
    }
    node.children.forEach((child, i) => {
      const color = panelColor(c, d.skin, i === 1)
      group(d, child, color)
      if (within && role === 'layer') {
        const panel = screen(face, child.box)
        residual(ctx, { x: panel.x, y, w: panel.w, h }, color, d.labels, !!d.wiring)
      }
    })
  } else {
    const module = role === 'attention' || role === 'feed'
    if (within) {
      if (!d.wiring) {
        frame(ctx, r, c, selected ? 0.97 : 0.38, 0.76)
        if (w > 150 && h > 90 && (!d.quick || module)) edge(ctx, r, c)
      } else if (selected || (role === 'shared' && d.playback)) {
        glow(ctx, x + w * 0.5, y + h * 0.6, Math.min(w, 260), Math.min(h, 165), positive, 0.24)
        shine(ctx, x + w * 0.5, y + h * 0.6, clamp(small * 0.85, 9, 24), positive, 1)
      }
      if (d.labels && (!d.wiring || module || small >= 42)) groupCaption(ctx, r, node, c, d.model)
      if (
        !d.wiring &&
        ((expert && small > 40) || (role === 'feed' && node.children[1].tensor?.kind === 'up'))
      ) {
        const up = screen(face, node.children[expert ? 0 : 1].box)
        const down = screen(face, node.children.find((n) => n.tensor?.kind === 'down')!.box)
        fibers(ctx, { x: up.x + up.w, y: down.y, w: down.x - up.x - up.w, h: down.h }, c, start, w / 6)
      }
    }
    if (d.wiring && !module && small < 42) {
      nursery(ctx, r, c, start, d.quick)
      if (d.labels && selected && w > 20 && h > 16) {
        const label = String(node.index + 1)
        ctx.font = '520 10px "Plex Mono", monospace'
        ctx.textAlign = 'center'
        ctx.lineWidth = 3
        ctx.strokeStyle = '#081620'
        ctx.strokeText(label, x + w * 0.5, y + h * 0.46)
        ctx.fillStyle = 'white'
        ctx.fillText(label, x + w * 0.5, y + h * 0.46)
      }
    } else if (small < 23 && !module) {
      dust(ctx, inset(r, small * 0.08), c, start, false)
    } else if (d.wiring || role !== 'feed' || !tinyBank(d, node, c)) {
      for (const child of node.children) group(d, child, c)
    }
  }
  ctx.globalAlpha = alpha
  if (!d.wiring && within && node === d.highlight) {
    round(ctx, inset(r, 0.5), 5)
    ctx.lineWidth = 1.4
    ctx.strokeStyle = ink(tint(c, 0.6))
    ctx.stroke()
    ctx.fillStyle = ink(c, 0.08)
    ctx.fill()
  }
}

export function details(
  ctx: Pen,
  lens: Lens,
  state: Contents,
  opacity: number,
  quick: boolean,
  wiring?: Wiring,
) {
  const p = lens.p
  const v = lens.view
  const active = lens.path.at(-1)!.start
  for (let i = p.first; i <= p.last; i++) {
    const face = p.plate(i)
    const slope = face.skew / face.w
    const clip = {
      x: -face.x / face.w,
      y: (-face.y - face.skew / 2) / face.h,
      w: v.w / face.w,
      h: (v.h + face.skew) / face.h,
    }
    const plateColor = colorAt(state.skin, i / (lens.model.layers + 1))
    const d: Context = {
      ctx,
      v,
      face,
      clip,
      focus: active,
      quick,
      wiring,
      ...state,
      model: lens.model,
      depth: plateColor,
    }
    ctx.save()
    ctx.globalAlpha = opacity
    ctx.transform(1, slope, 0, 1, 0, -(face.x + face.w / 2) * slope)
    // Borrow the sheet's overview hue even after its frame has left
    // the screen. Fade in across the zoom so no hard stripe appears.
    if (i === lens.path[0].plate && p.detail === 1) {
      const wash = smooth(0.95, 2.3, face.w / v.w)
      ctx.fillStyle = ink(plateColor, 0.075 * wash)
      ctx.fillRect(0, 0, v.w, v.h)
    }
    group(d, lens.plate(i), plateColor)
    ctx.restore()
  }
}
