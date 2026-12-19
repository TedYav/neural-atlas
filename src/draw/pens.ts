import { ink, type RGB } from './color.ts'
import type { Point } from '../math.ts'
import type { View } from '../view.ts'

export type Pen = CanvasRenderingContext2D

export function surface(canvas: HTMLCanvasElement, { w, h, dpr }: View, alpha = true) {
  canvas.width = Math.round(w * dpr)
  canvas.height = Math.round(h * dpr)
  const ctx = canvas.getContext('2d', { alpha })!
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  return ctx
}

const halos = new Map<string, HTMLCanvasElement>()
export function glow(ctx: Pen, x: number, y: number, w: number, h: number, c: RGB, a: number) {
  const k = c.join()
  let sprite = halos.get(k)
  if (!sprite) {
    sprite = document.createElement('canvas')
    sprite.width = sprite.height = 112
    const pen = sprite.getContext('2d')!
    const g = pen.createRadialGradient(56, 56, 0, 56, 56, 56)
    g.addColorStop(0, ink(c))
    g.addColorStop(0.26, ink(c, 0.55))
    g.addColorStop(0.65, ink(c, 0.12))
    g.addColorStop(1, ink(c, 0))
    pen.fillStyle = g
    pen.fillRect(0, 0, 112, 112)
    if (halos.size >= 225) halos.clear()
    halos.set(k, sprite)
  }
  const opacity = ctx.globalAlpha
  ctx.globalAlpha = a * opacity
  ctx.drawImage(sprite, x - w, y - h, w * 2, h * 2)
  ctx.globalAlpha = opacity
}

export function line(ctx: Pen, points: Point[], color: string, width = 1) {
  ctx.strokeStyle = color
  ctx.lineWidth = width
  ctx.beginPath()
  for (const p of points) ctx.lineTo(p.x, p.y)
  ctx.stroke()
}

export function dot(ctx: Pen, x: number, y: number, r: number, color: string) {
  ctx.fillStyle = color
  ctx.beginPath()
  ctx.arc(x, y, r, 0, Math.PI * 2)
  ctx.fill()
}

const lights = new Map<string, HTMLCanvasElement>()
/** Small reusable additive sprite with a hot core and a wide, soft corona. */
export function light(ctx: Pen, x: number, y: number, r: number, c: RGB, a = 1) {
  const k = c.join()
  let sprite = lights.get(k)
  if (!sprite) {
    sprite = document.createElement('canvas')
    sprite.width = sprite.height = 96
    const pen = sprite.getContext('2d')!
    const g = pen.createRadialGradient(48, 48, 0, 48, 48, 48)
    g.addColorStop(0, '#ffffff')
    g.addColorStop(0.055, '#ffffff')
    g.addColorStop(0.11, ink(c, 0.95))
    g.addColorStop(0.24, ink(c, 0.44))
    g.addColorStop(0.48, ink(c, 0.09))
    g.addColorStop(1, ink(c, 0))
    pen.fillStyle = g
    pen.fillRect(0, 0, 96, 96)
    if (lights.size > 200) lights.clear()
    lights.set(k, sprite)
  }
  const opacity = ctx.globalAlpha
  ctx.globalAlpha = a * opacity
  ctx.drawImage(sprite, x - r, y - r, 2 * r, 2 * r)
  ctx.globalAlpha = opacity
}
