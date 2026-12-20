import { into, isEmbedding, isNorm, makePlate, pathAt, type Path, type Region } from './atlas.ts'
import { center, clamp, lerp, mixLog, smooth, type Point } from './math.ts'
import { countInView } from './scope.ts'
import type { Model } from './models.ts'
import { FACE, home, projection, type Camera, type Projection, type View } from './view.ts'

export interface Stop {
  label: string
  node?: Region
  cam: Camera
}

export function classify(r: Region) {
  switch (r.role) {
    case 'input':
      return 'Input'
    case 'output':
      return 'Output'
    case 'layer':
      return 'Layer'
    case 'attention':
      return 'Attention'
    case 'feed':
      return r.children.some((c) => c.role === 'expert') ? 'MoE' : 'Feedforward'
    case 'head':
      return 'Head'
    case 'kv':
      return 'Pair'
    case 'group':
      return r.address === 'IN:IMG' ? 'Vision' : r.address.includes('IMG') ? 'Block' : 'Parts'
    case 'shared':
      return 'Shared'
    case 'expert':
      return 'Expert'
    case 'matrix':
      return isNorm(r.tensor!.kind) ? 'Norm' : 'Matrix'
    case 'unit':
      return isNorm(r.tensor!.kind) || r.tensor!.kind === 'vector'
        ? 'Vector'
        : isEmbedding(r.tensor!.kind) || r.tensor!.kind === 'logits'
          ? 'Row'
          : 'Neuron'
    case 'weight':
      return r.title === 'Bias' ? 'Bias' : 'Weight'
  }
}

export function focusOn(node: Region, zoom: number): Camera {
  const c = center(node.box)
  return { zoom, x: node.plate + (c.x - 0.5) * FACE, y: c.y - 0.5 }
}

/** Stops are framing choices. The readout always uses actual horizontal magnification. */
export function scaleStops(m: Model, v: View, path: Path): Stop[] {
  const origin = home(m)
  const base = projection(m, v, origin)
  const { layerZoom } = base
  const plate = projection(m, v, { ...origin, zoom: layerZoom })
  const stops: Stop[] = [{ label: 'Model', cam: origin }]
  for (const node of path) {
    const { w, h } = node.box
    const last = stops[stops.length - 1].cam.zoom
    const sx = plate.width * w
    const sy = plate.height * h
    const fit = Math.min(plate.width / sx, plate.height / sy)
    let zoom = layerZoom
    if (node.role === 'weight') {
      // The scalar needs room for its digits even above a landscape playback strip.
      const height = clamp(v.h * 0.26, 70, 160)
      zoom *= Math.max(60 / Math.min(sx, sy), Math.min(Math.min(v.w * 0.37, 210) / sx, height / sy))
      zoom = Math.max(last * 1.32, zoom)
    } else if (stops.length > 1) {
      // Keep a panel between the address and the size comparison at its
      // own stop. Pinching and free zoom are still unconstrained.
      if (node.role === 'attention' || node.role === 'feed') {
        const bottom = v.w <= 750 ? 60 : 82
        const clearance = Math.min(plate.cy - 98, v.h - plate.cy - bottom)
        zoom *= clamp((2 * clearance) / sy, 1.32, 1.68)
      } else zoom *= fit
      if (node.role === 'matrix' && w / h > 2.8) zoom *= 1.5
      // Gain and offset vectors span a very thin strip across a block.
      // At their own stops, frame enough rows to remain readable.
      if (node.tensor && isNorm(node.tensor.kind)) {
        const height = node.role === 'unit' ? 0.8 : 0.32
        zoom = Math.max(zoom, (layerZoom * height) / h)
      }
      zoom = Math.max(last * 1.32, zoom)
    }
    stops.push({ label: classify(node), node, cam: focusOn(node, zoom) })
  }
  return stops
}

export function activeStop(stops: Stop[], z: number) {
  let i = 0
  while (i < stops.length - 1 && z >= Math.sqrt(stops[i].cam.zoom * stops[i + 1].cam.zoom)) i++
  return i
}

export function interpolate(a: Camera, b: Camera, t: number): Camera {
  if (t <= 0) return a
  if (t >= 1) return b
  const zoom = mixLog(a.zoom, b.zoom, t)
  // Interpolate in inverse zoom so that a speck at the destination stays in frame.
  const k = Math.abs(a.zoom - b.zoom) < 0.00001 ? t : (1 / zoom - 1 / a.zoom) / (1 / b.zoom - 1 / a.zoom)
  return { zoom, x: lerp(a.x, b.x, k), y: lerp(a.y, b.y, k) }
}

export function panCamera(cam: Camera, p: Projection, dx: number, dy: number): Camera {
  return { zoom: cam.zoom, x: cam.x - dx / p.pitch, y: cam.y - (dy - dx * p.slope) / p.height }
}

/** Preserve the same local address under the wheel or pinch center while each
 * sheet turns from oblique to front-facing. This includes input/output sheets. */
export function anchoredZoom(
  m: Model,
  v: View,
  cam: Camera,
  zoom: number,
  pos: Point,
  anchor?: { index: number; u: number; v: number },
): Camera {
  const from = projection(m, v, cam)
  const { index, u, v: y } = anchor ?? from.at(pos.x, pos.y)
  const next = { ...cam, zoom }
  const to = projection(m, v, next)
  const after = to.project(index, u, y)
  return panCamera(next, to, pos.x - after.x, pos.y - after.y)
}

export interface Flight {
  start: Camera
  end: Camera
  began: number
  duration: number
  auto: boolean
  pause?: number
}

/** Leave room for partly visible sheets at both sides of the frame. */
export const plateLimit = 12

export class Lens {
  model: Model
  view: View
  cam: Camera
  path: Path
  stops: Stop[]
  flight?: Flight
  private plates = new Map<number, Region>()

  constructor(model: Model, view: View) {
    this.model = model
    this.view = view
    this.cam = home(model)
    const root = this.plate(Math.ceil(model.layers / 2))
    this.path = model.experts > 1 ? [root, ...into(root.children[1])] : into(root)
    this.stops = scaleStops(model, view, this.path)
  }

  get p() {
    return projection(this.model, this.view, this.cam)
  }
  get level() {
    return activeStop(this.stops, this.cam.zoom)
  }
  get last() {
    return this.stops[this.stops.length - 1]
  }

  plate(n: number) {
    if (!this.plates.has(n)) {
      // A long sideways trip need not retain every expert in every layer.
      if (this.plates.size >= plateLimit) this.plates.delete(this.plates.keys().next().value!)
      this.plates.set(n, makePlate(this.model, n))
    }
    return this.plates.get(n)!
  }
  select(path: Path) {
    this.path = path
    this.stops = scaleStops(this.model, this.view, path)
  }
  resize(view: View) {
    const index = this.level
    const was = this.stops[index].cam.zoom
    this.view = view
    this.select(this.path)
    this.cam = {
      ...this.cam,
      zoom: clamp((this.cam.zoom / was) * this.stops[index].cam.zoom, 1, this.last.cam.zoom * 1.8),
    }
    this.flight = undefined
  }
  pathUnder(pos: Point, p = this.p) {
    const q = p.at(pos.x, pos.y)
    return pathAt(this.plate(q.index), q.u, q.v)
  }
  centerPath() {
    const p = this.p
    return this.pathUnder({ x: p.cx, y: p.cy }, p)
  }
  pan(dx: number, dy: number) {
    this.flight = undefined
    this.cam = this.bounded(panCamera(this.cam, this.p, dx, dy))
    this.select(this.centerPath())
    this.keepInFrame()
  }

  // At extreme magnification the space between two rows can span several
  // screens. Keep at least one address within reach when panning into a gap.
  private keepInFrame() {
    if (countInView(this) !== 0) return
    const { p, view } = this
    const w = this.last.node!
    const pos = center(w.box)
    const q = p.project(w.plate, pos.x, pos.y)
    const dx = clamp(q.x, view.w * 0.25, view.w * 0.75) - q.x
    const dy = clamp(q.y, view.h * 0.27, view.h * 0.73) - q.y
    this.cam = panCamera(this.cam, p, dx, dy)
  }

  private bounded(cam: Camera) {
    const limit = this.model.layers + 1
    // A point near the edge of a reversed 3D view can only stay under
    // the pointer if the camera center temporarily lies beyond the model.
    // Let it move back in continuously. A hard clamp on the first flat
    // frame would move the target by several blocks in one tick.
    return {
      x: clamp(cam.x, Math.min(this.cam.x, -FACE / 2), Math.max(this.cam.x, limit + FACE / 2)),
      y: clamp(cam.y, Math.min(this.cam.y, -0.5), Math.max(this.cam.y, 0.5)),
      zoom: cam.zoom,
    }
  }

  /** Keep the chosen sheet under the pointer. When the pointer falls on a label
   * or gutter, steer toward nearby data before the gap fills the screen.
   * Use the size of the parent, since a field may have thousands of children. */
  private guideAnchor(pos: Point, factor: number, p: Projection) {
    const q = p.at(pos.x, pos.y)
    if (factor <= 1) return q
    let w = p.width / this.view.w
    let h = p.height / this.view.h
    const path = pathAt(this.plate(q.index), q.u, q.v)
    const rate = 1 - factor ** -5
    let u = q.u
    let v = q.v
    for (const r of path) {
      const b = r.box
      const k =
        r.role === 'layer' || r.role === 'input' || r.role === 'output'
          ? smooth(0.03, 0.58, w)
          : smooth(0.28, 1.2, Math.max(w, h))
      if (k === 0) break
      const pull = (x: number, lo: number, width: number) =>
        x >= lo && x <= lo + width ? x : lerp(x, clamp(x, lo + width * 0.105, lo + width * 0.895), k * rate)
      u = pull(u, b.x, b.w)
      v = pull(v, b.y, b.h)
      w = (p.width * b.w) / this.view.w
      h = (p.height * b.h) / this.view.h
    }
    return { index: q.index, u, v }
  }

  zoomAt(factor: number, pos: Point, useCenter = false) {
    this.flight = undefined
    const p = this.p
    const target = this.pathUnder(pos, p)
    const maxZoom = scaleStops(this.model, this.view, target).at(-1)!.cam.zoom * 1.8
    const zoom = clamp(this.cam.zoom * factor, 1, Math.max(maxZoom, this.cam.zoom))
    if (zoom === 1 && factor < 1) {
      this.cam = home(this.model)
      return
    }
    let next = anchoredZoom(this.model, this.view, this.cam, zoom, pos, this.guideAnchor(pos, factor, p))
    if (useCenter && factor > 1) {
      const to = this.stops.find((stop) => stop.cam.zoom > this.cam.zoom * 1.001) ?? this.last
      if (to.cam.zoom > this.cam.zoom) {
        const t = clamp(Math.log(zoom / this.cam.zoom) / Math.log(to.cam.zoom / this.cam.zoom))
        next = interpolate(this.cam, to.cam, t)
        next = { ...next, zoom }
      }
    }
    if (factor < 1 && zoom < 2.5) {
      const k = clamp((zoom - 1) / (this.cam.zoom - 1))
      const origin = home(this.model)
      next = { x: lerp(origin.x, next.x, k), y: next.y * k, zoom }
    }
    this.cam = this.bounded(next)
    if (!useCenter && zoom > 1.06) this.select(this.pathUnder(pos))
    this.keepInFrame()
  }

  fly(end: Camera, now: number, duration: number, auto = false) {
    if (!duration) {
      this.cam = end
      this.flight = undefined
      return
    }
    this.flight = { start: this.cam, end, began: now, duration, auto }
  }

  go(level: number, now: number, reduced = false, auto = false) {
    const end = this.stops[clamp(level, 0, this.stops.length - 1)].cam
    const distance = Math.abs(Math.log2(end.zoom / this.cam.zoom))
    const duration = auto
      ? Math.max(2600, distance * 1120)
      : reduced
        ? 0
        : clamp(360 + distance * 98, 380, 1900)
    this.fly(end, now, duration, auto)
  }

  tick(now: number) {
    const f = this.flight
    if (!f || f.pause !== undefined) return false
    const t = clamp((now - f.began) / f.duration)
    const k = f.auto ? lerp(t, smooth(0, 1, t), 0.39) : smooth(0, 1, t)
    this.cam = interpolate(f.start, f.end, k)
    if (t >= 1) this.flight = undefined
    return true
  }
}
