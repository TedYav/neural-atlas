import { clamp, lerp, noise, random, smooth, type Point } from '../math.ts'
import type { Model } from '../models.ts'
import { home, onPlate, projection, type Plate, type Projection, type View } from '../view.ts'
import { blend, colorAt, ink, tint, type RGB } from './color.ts'
import { dot, glow, light, surface, type Pen } from './pens.ts'

export function space(ctx: Pen, v: View, skin: number) {
  const { w, h } = v
  ctx.fillStyle = '#060911'
  ctx.fillRect(0, 0, w, h)
  glow(ctx, w * .53, h * .52, w * .73, h * .8, [19, 32, 64], .52)
  const rng = random(6130)
  for (let i = 0; i < w * h / 530; i++) {
    const x = rng() * w
    const y = rng() * h
    const k = rng() ** 7
    const r = (rng() + .25) * .73
    dot(ctx, x, y, r, ink([170, 199, 236], .07 + k * .54))
    if (k > .94 && r > .5) light(ctx, x, y, 5, colorAt(skin, Math.round(x / w * 6) / 6), .42)
  }
}

export function terminus(p: Projection, m: Model, output: boolean): Point {
  const side = output ? 1 : -1
  const plate = p.plate(output ? m.layers + 1 : 0)
  const dx = p.pitch * (m.layers + 1) * (p.mobile ? (m.layers<5 ? .175 : .09) : .145)
  return { x: plate.x + plate.w / 2 + side * dx, y: plate.y + plate.h / 2 + side * dx * p.slope }
}

function film(ctx: Pen, p: Plate, c: RGB, seed: number, detail: boolean, end: boolean) {
  const rng = random(seed)
  const w = p.w
  const h = p.h
  const center = onPlate(p, .5, .5)
  const bright = tint(c, .45)
  const dim = blend(c, [4, 9, 22], .66)
  glow(ctx, center.x, center.y, w * 1.55, h * .84, c, .11)
  ctx.save()
  ctx.translate(p.x, p.y - p.skew / 2)
  ctx.transform(1, p.skew / w, 0, 1, 0, 0)
  const tinting = ctx.createLinearGradient(0, 0, w, 0)
  tinting.addColorStop(0, ink(dim, .8))
  tinting.addColorStop(.25, ink(dim, .59))
  tinting.addColorStop(.72, ink(dim, .46))
  tinting.addColorStop(1, ink(c, .18))
  ctx.fillStyle = tinting
  ctx.fillRect(0, 0, w, h)
  ctx.strokeStyle = ink(c, .42)
  ctx.lineWidth = .7
  ctx.strokeRect(0, 0, w, h)
  const n = clamp(Math.round(w / 4.25), 2, 42)
  const rows = clamp(Math.round(h / 5.2), 18, 100)
  const groups = end ? 4 : 6
  ctx.globalCompositeOperation = 'lighter'
  for (let i = 0; i <= n; i++) {
    const x = i * w / n
    const border = !i || i === n
    ctx.fillStyle = ink(c, border ? .26 : .035 + rng() * .08)
    ctx.fillRect(x - .45, 0, .9, h)
    if (border && w > 14) {
      glow(ctx, x, h * .5, 4, h * .61, c, .26)
      ctx.fillStyle = ink(c, .18)
      ctx.fillRect(x - 1.7, 0, .55, h)
    }
    for (let j = 0; j <= rows; j++) {
      const y = j * h / rows
      const panel = Math.floor(j * groups / rows)
      const gain = .52 + .48 * Math.sin(i * .32 + panel * 5.3 + seed) ** 2
      const edge = border || !j || j === rows
      const k = rng()
      const strength = (edge ? .26 : .08) + (k ** 2) * gain * .7
      const r = (.5 + rng() * .63 + (k > .97 ? .57 : 0)) * (w < 10 ? .68 : 1)
      if (k > .97 && w > 23) {
        light(ctx, x, y, rng() * 9 + 4, c, strength)
      }
      ctx.fillStyle = ink(k > .86 ? bright : c, strength)
      ctx.fillRect(x - r / 2, y - r / 2, r, r)
    }
  }
  for (let j = 0; j <= rows; j++) {
    const strong = j % Math.max(1, Math.floor(rows / groups)) === 0
    ctx.fillStyle = ink(c, strong ? .28 : .03 + rng() * .05)
    ctx.fillRect(0, h * j / rows - .4, w, .8)
  }
  ctx.restore()
  if (!detail || w < 12) return
  // A few off-grid glints let the fine lattice survive at normal browser resolutions.
  ctx.save()
  ctx.globalCompositeOperation = 'lighter'
  for (let i = 0; i < 17; i++) {
    const q = onPlate(p, rng() < .72 ? (rng() < .5 ? 0 : 1) : rng(), rng())
    light(ctx, q.x, q.y, rng() * Math.min(15, w * .34) + 3, c, rng() * .74 + .18)
  }
  ctx.restore()
}

interface Filament {
  a: Point
  b: Point
  dx: number
  bow: number
}
function strand(a: Point, b: Point, bow: number): Filament {
  return { a, b, dx: (b.x - a.x) * .43, bow }
}
function trace(ctx: Pen, f: Filament) {
  const { a, b, dx, bow } = f
  ctx.beginPath()
  ctx.moveTo(a.x, a.y)
  ctx.bezierCurveTo(a.x + dx, a.y + bow, b.x - dx, b.y + bow, b.x, b.y)
  ctx.stroke()
}
function along(f: Filament, t: number) {
  const { a, b, dx, bow } = f
  const u = 1 - t
  const k = t * t * (3 - 2 * t)
  return {
    x: lerp(a.x, b.x, k) + 3 * t * u * dx * (u - t),
    y: lerp(a.y, b.y, k) + 3 * u * t * bow,
  }
}

function filament(p: Projection, m: Model, gap: number, i: number) {
  const rng = random(673 * i + 23771 * gap + 32)
  const edge = gap === 0 || gap === m.layers + 2
  const z = rng()
  const y = .5 + Math.sign(z - .5) * Math.abs(2 * z - 1) ** 1.25 * .5
  const u = rng()
  const a = gap === 0 ? terminus(p, m, false) : p.project(gap - 1, u * .65 + .35, y)
  const b = gap === m.layers + 2 ? terminus(p, m, true) :
    p.project(gap, rng() * .65, clamp(y + (rng() - .5) * .55))
  const bow = edge ? (rng() - .5) * p.height * .26 : (a.x - b.x) * p.slope * .37
  return strand(a, b, bow)
}

interface Sheet {
  canvas: HTMLCanvasElement
  bleedX: number
  bleedY: number
}

/** Rasterize a sheet once, then project it with a single affine transform per frame.
 * The surface budget depends on the viewport, not the model's parameter count. */
export class Crystals {
  private sheets = new Map<number, Sheet>()
  private key = ''
  private base?: Projection

  draw(ctx: Pen, v: View, m: Model, face: Plate, c: RGB, skin: number) {
    const key = [v.w, v.h, v.dpr, skin, m.id].join(',')
    if (key !== this.key) {
      this.key = key
      this.sheets.clear()
      this.base = projection(m, v, home(m))
    }
    const { index, w, h } = face
    let sheet = this.sheets.get(index)
    if (!sheet) {
      const original = this.base!.plate(index)
      const width = clamp(original.w, 18, 186)
      const height = clamp(original.h, 115, 490)
      const x = Math.max(width * .7, 10)
      const y = height * .20
      const canvas = document.createElement('canvas')
      const dpr = Math.min(2.1, v.dpr * 1.35, Math.sqrt(7e6 / ((width+2*x)*(height+2*y)*(m.layers+2))))
      const pen = surface(canvas, { w:width+2*x, h:height+2*y, dpr })
      film(pen, {x,y,w:width,h:height,skew:0,index}, c, index * 99371, true, !index || index > m.layers)
      sheet = {canvas,bleedX:x/width,bleedY:y/height}
      this.sheets.set(index, sheet)
    }
    const x = sheet.bleedX * w
    const y = sheet.bleedY * h
    ctx.save()
    ctx.transform(1, face.skew/w, 0, 1, face.x, face.y - face.skew/2)
    ctx.drawImage(sheet.canvas, -x, -y, w + 2 * x, h + 2 * y)
    ctx.restore()
  }
}

/** Static optical fibers and crystalline sheets are cached between camera changes. */
export function overview(ctx: Pen, v: View, m: Model, p: Projection, skin: number, quick = false, cache = new Crystals()) {
  const { w, h } = v
  for (let i = 0; i < 5; i++) {
    const t = i / 4
    const a = p.project(t * (m.layers + 1), .5, .5)
    if (a.x < -w * .3 || a.x > w * 1.3) continue
    glow(ctx, a.x, a.y, w * .25, h * .55, colorAt(skin, t), .058)
  }
  const n = m.layers + 1
  const high = !quick
  const detail = p.pitch > 20
  const qty = p.mobile ? 36 : high ? (detail ? 175 : 18) : (detail ? 42 : 3)
  for (let i = p.first; i <= p.last + 1; i++) {
    const end = i === 0 || i === n + 1
    const c = colorAt(skin, (i - .5) / n)
    ctx.save()
    if (high) ctx.globalCompositeOperation = 'lighter'
    for (let j = 0; j < (end ? (p.mobile ? 58 : high ? 235 : 80) : qty); j++) {
      const f = filament(p, m, i, j)
      const intensity = noise(i * 13313 + j + 66)
      ctx.lineWidth = .34 + .55 * intensity
      ctx.strokeStyle = ink(c, (.04 + .32 * intensity ** 4) * (end ? .86 : 1))
      trace(ctx, f)
      if (intensity > .83) {
        const a = along(f, noise(i * 10 + j))
        dot(ctx, a.x, a.y, intensity ** 2 * .97, ink(tint(c, .48), .78))
      }
    }
    ctx.restore()
    if (i <= p.last) cache.draw(ctx,v,m,p.plate(i),colorAt(skin,i/n),skin)
  }
  for (const output of [false, true]) {
    const a = terminus(p, m, output)
    const c = colorAt(skin, Number(output))
    glow(ctx, a.x, a.y, 80, 72, c, .17)
    light(ctx, a.x, a.y, 29, c)
    dot(ctx, a.x, a.y, 2.2, '#ffffff')
  }
}

/** A pulse travels across all gaps in order. In idle mode the field just shimmers. */
export function energy(ctx: Pen, m: Model, p: Projection, skin: number, seconds: number,
                       pulse?: number, reverse = false) {
  const gaps = m.layers + 3
  ctx.save()
  ctx.globalCompositeOperation = 'lighter'
  const phase = (seconds * .087) % 1
  for (let i = p.first; i <= p.last + 1; i++) {
    const t = i / gaps
    const col = reverse ? [255, 127, 163] as RGB : colorAt(skin, (i - .5) / (gaps - 2))
    const d = pulse === undefined ? Math.abs(phase - t) : Math.abs(pulse - t)
    const strength = 1 - smooth(0, .19, d)
    const count = p.pitch > 19 || i === 0 || i + 1 === gaps ? 13 : 2
    const n = count + Math.floor(strength * count * (pulse === undefined ? .6 : 3))
    if (strength > 0 && i <= p.last) {
      const center = p.project(i, .5, .5)
      glow(ctx, center.x, center.y, p.pitch * 1.4, p.height * .72, col, strength * (pulse === undefined ? .09 : .29))
    }
    for (let j = 0; j < n; j++) {
      const seed = i * 357 + j * 5
      const path = filament(p, m, i, (j + 1) * 7)
      const s = (seconds * (.25 + noise(seed + 4) * .54) + noise(seed + 11)) % 1
      const q = along(path, reverse ? 1 - s : s)
      const size = (3 + noise(seed + 2) ** 3 * 12) * (.9 + strength * .5)
      const alpha = (pulse === undefined ? .64 + strength * .34 : .06 + strength * .93) * Math.sin(s * Math.PI)
      light(ctx, q.x, q.y, size, col, alpha)
    }
  }
  ctx.restore()
}
