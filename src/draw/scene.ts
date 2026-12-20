import { beacon, contribution, wave, type Signal } from './activity.ts'
import type { Region } from '../atlas.ts'
import { clamp, noise, smooth, type Point } from '../math.ts'
import { plateLimit, type Lens } from '../navigate.ts'
import { faceOn, orbitView, pickSheet } from '../orbit.ts'
import { FACE, type Projection, type View } from '../view.ts'
import { colorAt, ink, type RGB } from './color.ts'
import { constellation, sparks } from './constellation.ts'
import { Wiring } from './wiring.ts'
import { focusStar, pickStar, starfield, starHit, starlight, type Star } from './starfield.ts'
import { contextDiagram } from './context.ts'
import { details, screen, type Contents } from './details.ts'
import { Crystals, energy, overview, space } from './overview.ts'
import { glow, light, surface, type Pen } from './pens.ts'

export function detailOpacity(lens: Lens, orbiting = false) {
  const p = lens.p
  const atHome = p.width / lens.cam.zoom
  // Wait until all visible interiors fit in the sheet cache. Otherwise a
  // wide screen could evict every expert bank before the very next frame.
  const fitCache = (lens.view.w * FACE) / (plateLimit - 2)
  // The smallest models can fit several complete layers on screen even
  // before the orbit finishes. Never draw a flat interior over a tilted face.
  const start = Math.max((orbiting ? faceOn : 1.2) * atHome, Math.min(100, lens.view.w * 0.2), fitCache)
  const end = Math.min(p.layerZoom * atHome, Math.max(start * 1.8, Math.min(385, lens.view.w * 0.53)))
  return smooth(start, end, p.width)
}

export class Scene {
  private view?: Projection
  private model?: Lens['model']
  private wiring?: Wiring
  private crystals = new Crystals()
  private paths: ReturnType<typeof constellation> = []
  private bands: ReturnType<typeof starfield> = []
  sky: Pen
  network: Pen
  flow: Pen

  constructor(v: View, skin: number) {
    const setup = (id: string) =>
      surface(document.getElementById(id) as HTMLCanvasElement, v, id !== 'universe')
    this.sky = setup('universe')
    this.network = setup('network')
    this.flow = setup('flow')
    space(this.sky, v, skin)
  }

  /** A new lens can already have the latest dimensions before the resize
   * observer fires. The static sky and moving overlay must also match. */
  fits(v: View) {
    const w = Math.round(v.w * v.dpr),
      h = Math.round(v.h * v.dpr)
    return (
      this.flow.canvas.width === w &&
      this.flow.canvas.height === h &&
      this.sky.canvas.width === w &&
      this.sky.canvas.height === h
    )
  }

  private pick(lens: Lens, state: Contents, pos: Point) {
    const p = this.view
    if (!p || this.model !== lens.model || detailOpacity(lens, !!state.orbit) > 0.45) return
    if (state.layout === 'starfield') {
      const star = pickStar(this.bands, pos, p.mobile ? 23 : 15)
      if (star)
        return {
          star,
          anchor: star.anchor ?? { index: clamp(star.stage, 0, lens.model.layers + 1), u: 0.5, v: 0.5 },
        }
    }
    if (p.rotated) return { anchor: pickSheet(p, pos) }
  }

  anchor(lens: Lens, state: Contents, pos: Point) {
    return this.pick(lens, state, pos)?.anchor
  }

  target(lens: Lens, state: Contents, pos: Point): { node: Region; star?: Star; note?: string } | undefined {
    const hit = this.pick(lens, state, pos)
    if (hit?.star) return starHit(lens, state, hit.star)
    if (hit?.anchor) return { node: lens.plate(hit.anchor.index) }
    if (hit) return
    const node = targetAt(lens, pos)
    if (node) return { node }
  }

  draw(lens: Lens, state: Contents, quick: boolean) {
    const { model: m, view: v } = lens
    const p = orbitView(lens, state.orbit)
    this.model = m
    this.view = p
    const t = detailOpacity(lens, !!state.orbit)
    const dpr = quick ? 1 : v.dpr
    if (
      this.network.canvas.width !== Math.round(v.w * dpr) ||
      this.network.canvas.height !== Math.round(v.h * dpr)
    ) {
      this.network = surface(this.network.canvas, { ...v, dpr })
    }
    const ctx = this.network
    ctx.clearRect(0, 0, v.w, v.h)
    if (t < 1) {
      ctx.globalAlpha = 1 - t * t
      if (state.layout === 'starfield') this.bands = starfield(ctx, lens, p, state, quick)
      else if (state.layout === 'stars') this.paths = constellation(ctx, lens, state, quick, p)
      else overview(ctx, v, m, p, state.skin, quick, this.crystals)
      ctx.globalAlpha = 1
    }
    this.wiring = state.layout === 'starfield' && t > 0 ? new Wiring() : undefined
    if (t > 0) details(ctx, lens, state, t, quick, this.wiring)
  }

  animate(lens: Lens, state: Contents, seconds: number, motion?: Signal) {
    const { view: v, model: m } = lens
    const p = this.view ?? lens.p
    const ctx = this.flow
    ctx.clearRect(0, 0, v.w, v.h)
    const t = detailOpacity(lens, !!state.orbit)
    if (t < 1) {
      ctx.globalAlpha = 1 - t
      if (state.layout === 'starfield') starlight(ctx, lens, p, this.bands, seconds, state.labels, motion)
      else {
        if (state.layout === 'stars') sparks(ctx, lens, state, this.paths, seconds, p, motion)
        else energy(ctx, m, p, state.skin, seconds, motion?.pulse, motion?.reverse)
        if (motion) wave(ctx, lens, state, motion, seconds, p)
      }
      ctx.globalAlpha = 1
    }
    if (t > 0) {
      ctx.globalAlpha = t
      if (this.wiring) this.wiring.animate(ctx, lens, seconds, motion)
      else this.inner(lens, state, seconds, motion)
      contextDiagram(ctx, lens, state, seconds)
      contribution(ctx, lens, state, seconds, motion)
      ctx.globalAlpha = 1
    }
    if (lens.flight?.auto || motion?.pin)
      beacon(
        ctx,
        lens,
        p,
        motion?.reverse ? [255, 104, 151] : undefined,
        lens.flight?.auto && lens.flight.pause !== undefined ? lens.flight.pause * 0.001 : seconds,
        state.layout === 'starfield' && t < 1 ? focusStar(lens, this.bands) : undefined,
        t,
      )
    if (state.selectedStar) {
      const q = state.selectedStar
      ctx.beginPath()
      ctx.arc(q.x, q.y, 9, 0, Math.PI * 2)
      ctx.strokeStyle = '#defaffa6'
      ctx.lineWidth = 1.4
      ctx.stroke()
    } else if (state.highlight)
      outline(ctx, lens, state.highlight, state.skin, state.layout === 'starfield', p)
  }

  private inner(lens: Lens, state: Contents, seconds: number, motion?: Signal) {
    const { pulse, reverse } = motion ?? {}
    const { p, model: m, view: v } = lens
    const ctx = this.flow
    ctx.save()
    ctx.globalCompositeOperation = 'lighter'
    for (let i = p.first; i <= p.last; i++) {
      const r = p.plate(i)
      const col = reverse ? ([255, 112, 157] as RGB) : colorAt(state.skin, i / (m.layers + 1))
      const progress = pulse === undefined ? 0 : pulse * (m.layers + 3) - 1 - i
      if (pulse !== undefined && (progress < -0.35 || progress > 1.35)) continue
      if (r.w / v.w > 3.4) continue
      if (pulse !== undefined) {
        const x = r.x + clamp(progress) * r.w
        glow(ctx, x, r.y + r.h / 2, r.w * 0.32, r.h * 0.76, col, 0.35)
      }
      const n = pulse === undefined ? 25 : 64
      for (let j = 0; j < n; j++) {
        const seed = i * 3189 + j
        const k =
          pulse === undefined
            ? (seconds * (0.06 + 0.06 * noise(seed)) + noise(seed + 1243)) % 1
            : progress + noise(seed) * 0.12 - 0.06
        if (k < 0 || k > 1) continue
        const y = 0.26 + 0.52 * noise(seed + 41)
        const x = k + Math.sin(k * Math.PI * 2) * 0.015
        const q = p.project(i, x, y + 0.05 * Math.sin(18 * k + j))
        const radius = 4 + noise(seed + 379) * 10
        light(ctx, q.x, q.y, radius, col, pulse === undefined ? 0.32 : 0.74)
      }
    }
    ctx.restore()
  }
}

function outline(ctx: Pen, lens: Lens, r: Region, skin: number, stars: boolean, p: Projection) {
  const face = p.plate(r.plate)
  const b = screen(face, r.box)
  if (b.w > lens.view.w * 2 || b.h > lens.view.h * 2) return
  const c = colorAt(skin, r.plate / (lens.model.layers + 1))
  ctx.save()
  if (p.rotated) {
    const at = (u: number, v: number) => p.project(r.plate, u, v)
    const q = at(0.5, 0.5)
    if (stars) glow(ctx, q.x, q.y, Math.max(p.width, 32), p.height * 0.71, c, 0.34)
    else {
      ctx.beginPath()
      for (const { x, y } of [at(0, 0), at(1, 0), at(1, 1), at(0, 1)]) ctx.lineTo(x, y)
      ctx.closePath()
      ctx.strokeStyle = ink([223, 236, 255], 0.86)
      ctx.fillStyle = ink(c, 0.17)
      ctx.stroke()
      ctx.fill()
    }
    ctx.restore()
    return
  }
  const slope = face.skew / face.w
  ctx.transform(1, slope, 0, 1, 0, -(face.x + face.w / 2) * slope)
  if (stars && r.role !== 'weight') {
    glow(ctx, b.x + b.w * 0.5, b.y + b.h * 0.5, Math.max(15, b.w * 0.76), Math.max(15, b.h * 0.77), c, 0.34)
    ctx.restore()
    return
  }
  ctx.lineWidth = 1.2
  ctx.strokeStyle = ink([236, 248, 255], 0.76)
  ctx.fillStyle = ink(c, 0.135)
  ctx.beginPath()
  if (r.role === 'weight') {
    ctx.arc(b.x + b.w / 2, b.y + b.h / 2, Math.min(b.w, b.h) * 0.468, 0, 2 * Math.PI)
  } else {
    ctx.roundRect(b.x, b.y, b.w, b.h, r.role === 'layer' ? 1 : 3)
  }
  ctx.stroke()
  ctx.fill()
  ctx.restore()
}

export function targetAt(lens: Lens, pos: Point) {
  const p = lens.p
  const { index, u, v } = p.at(pos.x, pos.y)
  const root = lens.plate(index)
  if (v < 0 || v > 1) return
  if (lens.cam.zoom < p.layerZoom * 0.52 && u >= -0.09 && u <= 1.09) return root
  if (u < 0 || u > 1) return
  const path = lens.pathUnder(pos, p)
  const focused = lens.stops[lens.level].node
  let target = root
  for (const node of path.slice(1)) {
    const b = node.box
    const size = Math.min(b.w * p.width, b.h * p.height)
    const tile =
      node.role === 'head' || node.role === 'expert' || node.role === 'shared' || node.role === 'kv'
    // The first tap opens a crowded panel. At that stop, include the
    // narrow gutters in the nearest tile's hit area so a second tap
    // can enter even the 28-row expert bank on a small phone.
    const mosaic = tile && size < 12 && target.address === focused?.address
    const dx = mosaic ? b.w * 0.08 : 0,
      dy = mosaic ? b.h * 0.09 : 0
    if (u < b.x - dx || u > b.x + b.w + dx || v < b.y - dy || v > b.y + b.h + dy) break
    if (!mosaic && size < (node.role === 'weight' ? 5 : tile ? 6 : node.role === 'unit' ? 9 : 16)) break
    if (
      target.role === 'expert' ||
      target.role === 'shared' ||
      target.role === 'head' ||
      target.role === 'kv'
    ) {
      if (target.box.w * p.width < 175) break
    }
    target = node
  }
  return target
}
