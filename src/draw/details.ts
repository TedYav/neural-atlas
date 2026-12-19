import { isEmbedding, isNorm, units, virtualChild, visitCells, weights, type Region, type Tensor } from '../atlas.ts'
import { center, clamp, full, inset, lerp, noise, short, smooth, type Rect } from '../math.ts'
import type { Lens } from '../navigate.ts'
import type { Plate, View } from '../view.ts'
import { blend, colorAt, ink, rgb, tint, type RGB } from './color.ts'
import { edge, fibers, rosette } from './motifs.ts'
import { dot, glow, light, line, type Pen } from './pens.ts'

export const positive = rgb('#53e8cd')
export const negative = rgb('#ff898e')
const white = rgb('#edf4ff')

export interface Contents {
  attention?: import('../experiment.ts').AttentionAt
  inspect?: import('../experiment.ts').Inspect
  value: (t: Tensor, i: number) => number
  labels: boolean
  skin: number
  route?: (layer: number, expert: number) => boolean
  highlight?: Region
}

interface Context extends Contents {
  ctx: Pen
  v: View
  face: Plate
  clip: Rect
  focus: number
  quick: boolean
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

function caption(ctx: Pen, x: number, y: number, text: string, size: number, col: string,
                 align: CanvasTextAlign = 'left', mono = false, maxWidth = Infinity) {
  if (size < 8 || maxWidth < 8) return
  ctx.fillStyle = col
  ctx.textAlign = align
  ctx.textBaseline = 'middle'
  ctx.font = mono ? `400 ${size}px "Plex Mono", monospace` : `540 ${size}px Inter, sans-serif`
  if (Number.isFinite(maxWidth) && ctx.measureText(text).width > maxWidth) return
  ctx.fillText(text, x, y)
}

function frame(ctx: Pen, r: Rect, c: RGB, opacity: number, solid = .77) {
  round(ctx, r, Math.min(7, r.w * .04, r.h * .04))
  if (r.w>90 && r.h>75 && r.h*r.w<1.5e6) {
    const g = ctx.createLinearGradient(r.x,r.y,r.x+r.w*.48,r.y+r.h)
    g.addColorStop(0,ink(blend(c, [4,9,20],.856),solid))
    g.addColorStop(.53,ink(blend(c, [4,9,20],.967),solid))
    g.addColorStop(1,ink(blend(c, [4,9,20],.91),solid))
    ctx.fillStyle = g
  } else ctx.fillStyle = ink(blend(c, [4, 9, 20], .919), solid)
  ctx.fill()
  ctx.lineWidth = .9
  ctx.strokeStyle = ink(c, opacity)
  ctx.stroke()
}

/** A bounded sample used only below the resolution of the individual rows. */
function dust(ctx: Pen, r: Rect, color: RGB, seed: number, fine: boolean) {
  if (r.w < 1 || r.h < 1) return
  const nx = clamp(Math.ceil(r.w / (fine ? 4.1 : 6)), 1, 150)
  const ny = clamp(Math.ceil(r.h / (fine ? 4.6 : 6)), 1, 120)
  const w = r.w / nx, h = r.h / ny
  const s = Math.min(1.85, w * .57, h * .57)
  ctx.fillStyle = ink(tint(color,.16), .935)
  const alpha = ctx.globalAlpha
  for (let j = 0; j < ny; j++) {
    const y = r.y + (j + .5) * h
    const strength = .57 + .43 * noise(seed + j * 7919)
    for (let i = 0; i < nx; i++) {
      const x = r.x + (i + .5) * w
      const k = noise(seed + 331 * j + i)
      ctx.globalAlpha = alpha * (.16 + .84 * k) * strength
      ctx.fillRect(x - s / 2, y - s / 2, s, s)
      if (k > (fine ? .972 : .99)) light(ctx, x, y, 4+k*6, color, .94)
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
  const strength = clamp(Math.abs(sample) * Math.sqrt(t.cols) * .54)
  const detail = smooth(30, 75, size)
  const a = .31 + strength * .68
  const radius = size * lerp(.16 + .13 * strength, .31, detail)

  if (size < 5) {
    ctx.fillStyle = ink(color, a)
    const side = Math.max(1, size * .59)
    ctx.fillRect(x - side/2, y - side/2, side, side)
    return
  }

  if (size < 54) {
    const t = smooth(16,52,size)
    dot(ctx, x, y, radius*(1-.62*t), ink(color, a))
    if (t>0) {
      ctx.beginPath()
      ctx.arc(x,y,size*.385,0,Math.PI*2)
      ctx.strokeStyle=ink(color,.52*t)
      ctx.lineWidth=1
      ctx.stroke()
    }
    if (strength > .62 || size > 15) light(ctx, x, y, size * .68, color, a * .62)
  } else {
    ctx.save()
    const intensity = emphasis ? 1 : .44 + a * .4
    ctx.globalAlpha *= intensity
    glow(ctx, x, y, size * .66, size * .66, color, .10 + .13 * a)
    const orbit = size * .395
    dot(ctx, x, y, orbit, ink(color, emphasis ? .13 : .047))
    ctx.lineWidth = emphasis ? 1.6 : .9
    ctx.strokeStyle = ink(color, emphasis ? .96 : .31 + .25 * strength)
    ctx.stroke()
    if (size > 90) {
      ctx.beginPath()
      ctx.arc(x, y, orbit - 4, -Math.PI / 2, (strength * 1.92 - .5) * Math.PI)
      ctx.strokeStyle = ink(color, .63)
      ctx.lineWidth = 1.75
      ctx.stroke()
    }
    const bias = t.bias && i + 1 === t.cols
    const digits = size >= 130 ? 5 : size >= 92 ? 4 : 3
    const font = clamp(size * .115, 9, 26)
    caption(ctx, x, y, signed(sample, digits), font, ink(emphasis ? white : tint(color, .56)), 'center', true)
    if (size > 102 && d.labels) {
      caption(ctx, x, y - font * 1.6, bias ? 'BIAS' : `#${i + 1}`, Math.min(12, font * .72), ink(tint(color,.3), .85), 'center', true)
    }
    if (emphasis) {
      ctx.strokeStyle = ink(color, .7)
      ctx.lineWidth = 1
      for (let j = 0; j < 4; j++) {
        ctx.beginPath()
        ctx.arc(x, y, orbit + 6, j * Math.PI/2 - .17, j * Math.PI/2 + .17)
        ctx.stroke()
      }
      light(ctx, x, y + orbit, 14, color, .75)
    }
    ctx.restore()
  }
  if (emphasis && size < 54 && size > 7) {
    ctx.beginPath()
    ctx.arc(x, y, size * .46, 0, Math.PI * 2)
    ctx.strokeStyle = '#fff'
    ctx.lineWidth = 1.2
    ctx.stroke()
  }
}

export function signed(x: number, digits = 5) {
  return (x < 0 ? '−' : '+') + Math.abs(x).toFixed(digits)
}

function drawFan(ctx: Pen, r: Rect, c: RGB, count: number, seed: number) {
  const top = r.y + r.h * .104
  const cx = r.x + r.w * .5
  const bottom = r.y + r.h * .21
  const n = Math.min(35, count)
  for (let i = 0; i < n; i++) {
    const x = r.x + (.05 + .9 * (i + .5) / n) * r.w
    ctx.beginPath()
    ctx.moveTo(cx, top)
    ctx.bezierCurveTo(cx + (x - cx) * .46, top, x, lerp(top, bottom, .48), x, bottom)
    ctx.strokeStyle = ink(c, .12 + noise(seed + 3*i) * .32)
    ctx.lineWidth = .7
    ctx.stroke()
  }
  light(ctx, cx, top, Math.min(27, r.w * .13), c)
  dot(ctx, cx, top, Math.min(3, r.w * .015), ink(white))
}

function neuron(d: Context, r: Rect, matrix: Region, i: number, box: Rect, c: RGB) {
  const { ctx, face, clip, v, quick } = d
  const size = Math.min(r.w, r.h)
  const seed = matrix.start + i * matrix.tensor!.cols
  const k = noise(seed)
  const { x, y } = center(r)
  const a = ctx.globalAlpha
  if (size < 86) {
    const s = Math.min(size * .27, 7.5)
    const strength = .42 + .58 * noise(seed + 15983)
    ctx.globalAlpha = a * (1 - smooth(42, 86, size))
    if (size>14) {
      const t = smooth(14,28,size)
      ctx.globalAlpha *= (.51+.45*strength)
      rosette(ctx,x,y,size*.98,c,seed)
      light(ctx,x,y,size*(.83-.45*t),c,strength*.72)
    } else {
      dot(ctx,x,y,Math.max(.65,s*(.35+k*.55)),ink(c,strength))
      if (k>.68) light(ctx,x,y,Math.min(size*.9,21),c,strength)
    }
    ctx.globalAlpha = a
    if (size <= 42) return
  }
  ctx.globalAlpha *= smooth(42,86,size)
  const row = virtualChild(matrix, i, box)
  const g = weights(row)
  const field = screen(face, g.box)
  const density = Math.min(field.h / g.rows, field.w * g.rows / g.count)
  const within = r.w < v.w * 4 && r.h < v.h * 4
  if (within) {
    frame(ctx, inset(r, Math.min(6, size * .033)), c, .28, .9)
    if (r.w > 85 && r.h > 100) {
      const kind = matrix.tensor!.kind
      if (isNorm(kind) || isEmbedding(kind) || kind === 'logits') {
        line(ctx, [{x: r.x + r.w*.06, y: r.y + r.h*.16}, {x: r.x + r.w*.94, y: r.y + r.h*.16}], ink(c,.34))
      } else drawFan(ctx, r, c, g.count, seed)
    }
    if (d.labels && r.w > 115 && r.h > 80) {
      const side = r.w * .054
      const font = clamp(size * .05, 10, 15)
      const bias = matrix.tensor!.bias
      const label = isEmbedding(matrix.tensor!.kind) || matrix.tensor!.kind === 'logits' ? 'entries' : 'weights'
      caption(ctx, r.x + side, r.y + r.h * .083, row.title, font, ink(tint(c, .7)), 'left', false, r.w*.35)
      const right = bias ? `${full(row.count - 1)} + bias` : `${full(row.count)} ${label}`
      caption(ctx, r.x + r.w - side, r.y + r.h * .083, right, font - 2, ink(tint(c, .38)), 'right', true, r.w*.35)
    }
  }
  if (density < (quick ? 3.4 : 2.15)) {
    dust(ctx, field, c, seed, !quick)
  } else {
    visitCells(g, clip, (j, child) => scalar(d, screen(face, child), row, j))
  }
  ctx.globalAlpha = a
}

function matrixField(d: Context, node: Region, r: Rect, c: RGB) {
  const { ctx, face, clip, v, quick } = d
  const g = units(node)
  const area = screen(face, g.box)
  const min = Math.min(area.w * g.rows / g.count, area.h / g.rows)
  if (r.w < v.w * 4 && r.h < v.h * 4) {
    frame(ctx, r, c, .46)
    if (d.labels && r.w > 34 && r.h > 48 && !(r.h<76 && r.w>100)) {
      const font = clamp(r.h * .065, 10, 16)
      const t = node.tensor!
      const name = r.w < 65 ? node.title[0] : node.title
      const pad = Math.max(5, r.w * .042)
      const ty = (r.y + area.y) / 2
      if (area.y - r.y > 13) {
        caption(ctx, r.x + pad, ty, name, font, ink(tint(c, .68)), 'left', false, r.w - pad * 2)
        if (r.w > Math.max(220, name.length * font * .65 + 145)) {
          const label = `${full(t.rows)} × ${full(t.cols - Number(t.bias))}${t.bias ? ' + b' : ''}`
          caption(ctx, r.x + r.w - pad, ty, label, font - 2, ink(tint(c, .44)), 'right', true, r.w * .45)
        }
      }
    }
  }
  if (isNorm(node.tensor!.kind) && r.h<90) {
    dust(ctx,area,c,node.start,false)
  } else if (min < (quick ? 4.3 : 3.2)) {
    dust(ctx, area, c, node.start, !quick)
  } else {
    visitCells(g, clip, (i, box) => {
      neuron(d, screen(face, box), node, i, box, c)
    })
  }
  if (d.labels && r.h < 76 && r.w > 100 && r.h >= 16) {
    const font = clamp(r.h * .45, 9, 12)
    const label = node.title
    const width = font * .61 * label.length + 14
    if (width < r.w - 2) {
      ctx.fillStyle = '#080e1be6'
      round(ctx, { x: r.x + 2, y: r.y + 1, h: r.h - 2, w: width }, 2)
      ctx.fill()
      caption(ctx, r.x + 8, r.y + r.h / 2, label, font, ink(tint(c, .66)))
    }
  }
}

function residual(ctx: Pen, r: Rect, c: RGB, labels: boolean) {
  const a = r.x + r.w * .06
  const b = r.x + r.w * .94
  const y = r.y + r.h * .88
  const track = r.y + r.h * .939
  const corner = Math.min(10, (track - y) * .6)
  const mid = (a + b) / 2
  ctx.beginPath()
  ctx.moveTo(a, y)
  ctx.arcTo(a, track, mid, track, corner)
  ctx.arcTo(b, track, b, y, corner)
  ctx.lineTo(b, y)
  ctx.strokeStyle = ink(c, .67)
  ctx.lineWidth = 1
  ctx.stroke()
  dot(ctx, a, y, 2, ink(c))
  if (r.w > 95) {
    dot(ctx, b, y, 6, ink(blend(c, [9,13,22], .88)))
    ctx.strokeStyle = ink(c, .76)
    ctx.stroke()
    line(ctx, [{x:b-3,y},{x:b+3,y}], ink(c))
    line(ctx, [{x:b,y:y-3},{x:b,y:y+3}], ink(c))
  }
  if (labels && r.w > 170 && r.h > 230) {
    ctx.fillStyle = '#0c1220'
    const wide = r.w > 300
    const width = wide ? 180 : 104
    ctx.fillRect(mid - width/2, track - 8, width, 16)
    caption(ctx, mid, track, wide ? 'Residual · add the original signal' : 'Residual path', 11, ink(tint(c,.34)), 'center')
  }
}

function group(d: Context, node: Region, c: RGB) {
  const { ctx, face, v, clip } = d
  if (!visible(node.box, clip)) return
  const r = screen(face, node.box)
  const { x, y, w, h } = r
  const small = Math.min(w, h)
  const alpha = ctx.globalAlpha
  const { role, start, title } = node
  const expert = role === 'expert'
  const routed = expert && d.route
  const selected = routed && d.route!(node.plate, node.index)
  if (routed && !selected) ctx.globalAlpha *= .24
  if (selected) c = positive
  const within = w < v.w * 4 && h < v.h * 4
  if (role === 'matrix') {
    const accent: Partial<Record<Tensor['kind'], number>> = {
      query:.025, key:.34, value:.56, up:.61, gate:.96, down:.82, route:.93, mix:.22,
    }
    const target = accent[node.tensor!.kind]
    const hue = target === undefined || c===positive ? c : blend(c,colorAt(d.skin,target),.81)
    matrixField(d, node, r, hue)
  } else if (role === 'layer' || role === 'input' || role === 'output') {
    if (within) {
      if (!d.quick && w<v.w*1.3) glow(ctx,x+w*.5,y+h*.5,w*.75,h*.82,c,.13)
      frame(ctx, r, c, .74, .87)
      edge(ctx,r,c)
      const pad = w * .027
      if (d.labels && h > 160) {
        const size = clamp(w * .032, 11, 17)
        caption(ctx, x + pad, y + h * .056, title, size, ink(tint(c, .8)), 'left', false, w * .84)
        if (w > 290) {
          const label = `${w > 480 ? full(node.count) : short(node.count)} ${role === 'output' && node.children[1].tensor?.shared ? 'unique ' : ''}parameters`
          caption(ctx, x + w - pad, y + h * .056, label, 12, ink(tint(c,.55)), 'right', true, w * .59)
        }
      }
      if (role === 'layer') fibers(ctx, {x: x + w*.47, y: y + .25*h, w:w*.06, h:h*.54}, c, start, w / 17)
    }
    node.children.forEach((child, i) => {
      const color = blend(c, colorAt(d.skin, i ? .73 : .14), .79)
      group(d, child, color)
      if (within && role === 'layer') {
        const panel = screen(face, child.box)
        residual(ctx, { x:panel.x, y, w: panel.w, h }, color, d.labels)
      }
    })
  } else {
    const module = role === 'attention' || role === 'feed'
    if (within) {
      frame(ctx, r, c, selected ? .97 : .38, .76)
      if (w>150 && h>90 && (!d.quick || module)) edge(ctx,r,c)
      if (d.labels && w > 20 && h > 25) {
        const size = module ? clamp(w / 14, 10, 15) : clamp(h / 9, 9, 16)
        const text = module ? (w > 142 ? title : role === 'attention' ? 'Attn' : node.children.length > 4 ? 'MoE' : 'FFN') :
          (w < 65 ? (role === 'kv' ? 'KV' : expert ? 'E' : 'H') + (node.index+1) : title)
        const pad = Math.max(4, w * .04)
        const ty = y + h * (module ? .055 : .124)
        const metric = module ? (role === 'attention' ? `${node.children.filter(b => b.role === 'head').length} heads` :
          node.children.length > 4 ? `${node.children.length-2} experts` : `${full(node.children[1].tensor!.rows)} units`) : short(node.count)
        if (ty - y >= size * .45) {
          caption(ctx, x + pad, ty, text, size, ink(tint(c,.56)), 'left', false, w - pad * 2)
          if (w > (module ? 239 : 174)) {
            caption(ctx, x + w - pad, ty, metric, size - 2, ink(tint(c,.18)), 'right', true, w * .36)
          }
        }
      }
      if (expert || (role === 'feed' && node.children.length <= 4)) {
        const up = screen(face, node.children[expert ? 0 : 1].box)
        const down = screen(face, node.children.at(-1)!.box)
        fibers(ctx, { x:up.x + up.w, y:down.y, w: down.x - up.x - up.w, h:down.h }, c, start, w / 6)
      }
    }
    if (small < 23 && !module) {
      dust(ctx, inset(r, small * .08), c, start, false)
    } else {
      for (const child of node.children) group(d, child, c)
    }
  }
  ctx.globalAlpha = alpha
  if (within && node === d.highlight) {
    round(ctx, inset(r, .5), 5)
    ctx.lineWidth = 1.4
    ctx.strokeStyle = ink(tint(c, .6))
    ctx.stroke()
    ctx.fillStyle = ink(c, .08)
    ctx.fill()
  }
}

export function details(ctx: Pen, lens: Lens, state: Contents, opacity: number, quick: boolean) {
  const p = lens.p
  const v = lens.view
  const active = lens.path.at(-1)!.start
  for (let i = p.first; i <= p.last; i++) {
    const face = p.plate(i)
    const slope = face.skew / face.w
    const clip = { x: -face.x / face.w, y: (-face.y - face.skew / 2) / face.h,
      w: v.w / face.w, h: (v.h + face.skew) / face.h }
    const plateColor = colorAt(state.skin, i / (lens.model.layers + 1))
    const d: Context = { ctx, v, face, clip, focus: active, quick, ...state }
    ctx.save()
    ctx.globalAlpha = opacity
    ctx.transform(1, slope, 0, 1, 0, -(face.x + face.w/2)*slope)
    group(d, lens.plate(i), plateColor)
    ctx.restore()
  }
}
