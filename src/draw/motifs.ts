import { clamp, noise, random, type Rect } from '../math.ts'
import { ink, tint, type RGB } from './color.ts'
import { dot, glow, light, type Pen } from './pens.ts'

const glyphs = new Map<string, HTMLCanvasElement>()

/** A distant neuron is a miniature fan-in, with sample inputs around its rim.
 * Reuse sprites so thousands of subpixel filaments need only a few draw calls. */
export function rosette(ctx: Pen, x: number, y: number, side: number, c: RGB, seed: number) {
  const variant = Math.floor(5 * noise(seed + 462))
  const key = c.join() + ':' + variant
  let sprite = glyphs.get(key)
  if (!sprite) {
    sprite = document.createElement('canvas')
    sprite.width = sprite.height = 128
    const pen = sprite.getContext('2d')!
    const rng = random(111 * variant)
    const n = 10 + 2 * variant
    const bright = tint(c, 0.42)
    glow(pen, 64, 64, 64, 64, c, 0.25)
    pen.globalCompositeOperation = 'lighter'
    for (let i = 0; i < n; i++) {
      const angle = 2 * Math.PI * (i / n + variant * 0.05)
      const end = 38 + 10 * rng()
      const start = angle + (variant % 2 ? 1 : -1) * 0.58
      const ex = 64 + Math.cos(angle) * end
      const ey = 64 + Math.sin(angle) * end
      pen.strokeStyle = ink(c, 0.24 + rng() * 0.46)
      pen.lineWidth = 1.45
      pen.beginPath()
      pen.moveTo(64, 64)
      pen.quadraticCurveTo(64 + Math.cos(start) * 30, 64 + Math.sin(start) * 30, ex, ey)
      pen.stroke()
      dot(pen, ex, ey, 1.2 + rng() * 2.2, ink(bright, 0.42 + 0.55 * rng()))
      if (i % 5 === 0) light(pen, ex, ey, 9, c, 0.81)
    }
    pen.lineWidth = 1
    pen.strokeStyle = ink(c, 0.29)
    pen.beginPath()
    pen.arc(64, 64, 51, 0, Math.PI * 2)
    pen.stroke()
    light(pen, 64, 64, 30, c, 0.9)
    dot(pen, 64, 64, 4, ink(bright, 0.96))
    if (glyphs.size > 160) glyphs.clear()
    glyphs.set(key, sprite)
  }
  ctx.drawImage(sprite, x - side / 2, y - side / 2, side, side)
}

/** Guide a bundle from one stage into the next. Only the illustrated
 * fan-out is sampled. Real tensor dimensions determine the tiles it joins. */
export function fibers(ctx: Pen, r: Rect, c: RGB, seed: number, channels: number) {
  const n = clamp(channels, 3, 52)
  if (r.h < 20 || r.w < 2) return
  const center = r.x + r.w * 0.5
  const bands = r.h > 130 ? 4 : 2
  ctx.save()
  ctx.globalCompositeOperation = 'lighter'
  glow(ctx, center, r.y + r.h * 0.5, r.w * 0.88, r.h * 0.62, c, 0.065)
  for (let j = 0; j < n; j++) {
    const s = noise(seed + j)
    const group = Math.floor(s * bands)
    const t = 0.065 + (0.87 * (group + 0.5)) / bands
    const y = r.y + s * r.h
    const target = r.y + (t + ((noise(seed + j + 45) - 0.5) * 0.49) / bands) * r.h
    ctx.beginPath()
    ctx.moveTo(r.x, y)
    ctx.bezierCurveTo(r.x + r.w * 0.57, y, center, target, r.x + r.w, target)
    ctx.strokeStyle = ink(c, 0.085 + 0.45 * noise(seed + 1183 + j))
    ctx.lineWidth = 0.7
    ctx.stroke()
    if (j % 3 === 0) light(ctx, r.x, y, 5, c, 0.84)
    if (j % 4 === 0) light(ctx, r.x + r.w, target, 5, c, 0.84)
  }
  ctx.restore()
}

export function edge(ctx: Pen, box: Rect, c: RGB) {
  const { x, y, w, h } = box
  ctx.save()
  ctx.globalCompositeOperation = 'lighter'
  const rad = clamp(w * 0.04, 4, 15)
  for (let i = 0; i < 4; i++) {
    const dx = i % 2 ? 1 : 0
    const dy = i >= 2 ? 1 : 0
    const ax = x + dx * w
    const ay = y + dy * h
    light(ctx, ax + (dx ? -2 : 2), ay + (dy ? -2 : 2), rad, c, 0.54)
    ctx.beginPath()
    ctx.moveTo(ax + (dx ? -1 : 1) * rad * 1.8, ay)
    ctx.arcTo(ax, ay, ax, ay + (dy ? -1 : 1) * rad * 1.8, Math.min(rad, 6))
    ctx.lineTo(ax, ay + (dy ? -1 : 1) * rad * 1.8)
    ctx.strokeStyle = ink(c, 0.55)
    ctx.lineWidth = 1.15
    ctx.stroke()
  }
  ctx.restore()
}
