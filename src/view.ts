import { clamp, lerp, smooth, type Point, type Rect } from './math.ts'
import type { Model } from './models.ts'

export interface View {
  w: number
  h: number
  dpr: number
  playback?: boolean
}
export interface Camera extends Point {
  zoom: number
}

export type Plate = Rect & { skew: number; index: number }

export const home = (m: Model): Camera => ({ x: (m.layers + 1) / 2, y: 0, zoom: 1 })
export const FACE = 0.86

/** One horizontal world unit between consecutive blocks. The camera looks at their
 * edges from afar and turns to face a sheet as its internal structure resolves. */
export function projection(m: Model, v: View, cam: Camera) {
  const { w, h } = v
  const mobile = w <= 750 && h > w * 0.88
  const playingSmall = !!v.playback && mobile
  const padding = playingSmall ? Math.min(h * 0.57, 220) : 0
  const drawable = h - padding
  const span = (mobile ? (m.layers < 5 ? 0.63 : 0.74) : 0.68) * w
  const step = span / (m.layers + 1)
  const layerZoom = Math.max(2, ((mobile ? 0.88 : 0.69) * w) / (FACE * step))
  const pitch = step * cam.zoom
  const detail = smooth(1, layerZoom, cam.zoom)
  const turn = smooth(1, Math.min(4.5, layerZoom), cam.zoom)
  const cy = h * (playingSmall ? 0.48 : mobile ? lerp(0.59, 0.53, turn) : lerp(0.52, 0.53, turn))
  const wide = mobile
    ? Math.min(0.41 * w, (playingSmall ? 0.45 : 0.32) * drawable)
    : Math.min(0.31 * w, 0.45 * h)
  const roomForLabel =
    mobile && !playingSmall ? (0.41 * h - 0.39 * wide - 38) / (m.layers < 5 ? 0.675 : 0.59) : Infinity
  const rise = Math.min(
    w * (mobile ? 0.6 : 0.22),
    drawable * (mobile ? (playingSmall ? 0.44 : 0.39) : 0.32),
    roomForLabel,
  )
  const slope = (-(1 - detail) * rise) / span
  const high = mobile ? Math.min((playingSmall ? 0.83 : 0.55) * drawable, w * 1.02) : 0.62 * h
  const height =
    cam.zoom >= layerZoom
      ? (high * cam.zoom) / layerZoom
      : lerp(wide, high, Math.log(cam.zoom) / Math.log(layerZoom))
  const width = pitch * FACE
  const skew = (1 - detail) * Math.min(width * (mobile ? 1.2 : 0.65), height * 0.28)
  const cx = w / 2
  function plate(index: number): Plate {
    const dx = (index - cam.x) * pitch
    const edge = index === 0 || index === m.layers + 1
    const ratio = edge ? lerp(0.78, 1, turn) : 1
    return {
      index,
      x: cx + dx - (width * ratio) / 2,
      y: cy + dx * slope - (cam.y + 0.5 * ratio) * height,
      w: width * ratio,
      h: height * ratio,
      skew: skew * ratio,
    }
  }
  function project(index: number, u: number, v: number, z = 0) {
    return { ...onPlate(plate(index), u, v), z }
  }
  function at(x: number, y: number, index = clamp(Math.round((x - cx) / pitch + cam.x), 0, m.layers + 1)) {
    const face = plate(index)
    const u = (x - face.x) / face.w
    const v = (y - face.y - (u - 0.5) * face.skew) / face.h
    return { index, u, v }
  }
  const first = Math.max(0, Math.ceil(cam.x - cx / pitch - 0.6))
  const last = Math.min(m.layers + 1, Math.floor(cam.x + cx / pitch + 0.6))
  return {
    plate,
    rotated: false,
    spread: 1,
    project,
    at,
    first,
    last,
    cx,
    cy,
    slope,
    pitch,
    layerZoom,
    height,
    width,
    detail,
    turn,
    mobile,
  }
}
export type Projection = ReturnType<typeof projection>

export function onPlate(p: Plate, u: number, v: number): Point {
  return { x: p.x + u * p.w, y: p.y + v * p.h + (u - 0.5) * p.skew }
}
