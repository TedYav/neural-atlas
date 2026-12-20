export type Point = { x: number; y: number }
export type Rect = Point & { w: number; h: number }

export const clamp = (x: number, min = 0, max = 1) => Math.max(min, Math.min(x, max))
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t
export const mixLog = (a: number, b: number, t: number) => a * (b / a) ** t
export const smooth = (a: number, b: number, x: number) => {
  const t = clamp((x - a) / (b - a))
  return t * t * (3 - 2 * t)
}
export const center = (r: Rect) => ({ x: r.x + r.w / 2, y: r.y + r.h / 2 })
export const inset = (r: Rect, x: number, y = x): Rect => ({
  x: r.x + x,
  y: r.y + y,
  w: r.w - 2 * x,
  h: r.h - 2 * y,
})
export const sub = (r: Rect, x: number, y: number, w: number, h: number): Rect => ({
  x: r.x + r.w * x,
  y: r.y + r.h * y,
  w: r.w * w,
  h: r.h * h,
})

export function distanceToRect(x: number, y: number, r: Rect) {
  return Math.hypot(Math.max(r.x - x, 0, x - r.x - r.w), Math.max(r.y - y, 0, y - r.y - r.h))
}

const integers = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 })
export const full = (n: number) => integers.format(n)
export function short(n: number, precision = 1) {
  const scale = Math.min(4, Math.floor(Math.log10(Math.max(1, n)) / 3))
  return Number((n / 1000 ** scale).toFixed(precision)) + ['', 'K', 'M', 'B', 'T'][scale]
}

/** Compact, count-first labels. Keep the difference between 1.03T and 1T. */
export function amount(n: number) {
  if (n < 1000) return full(n)
  const power = 1000 ** Math.min(4, Math.floor(Math.log10(n) / 3))
  return short(n, n / power < 10 ? 2 : 1)
}

export function magnification(z: number) {
  return (z < 10 ? z.toFixed(1) : z < 1e6 ? full(z) : short(z, 2)) + '×'
}

// Fold in the high word before Chris Wellons's public-domain lowbias32 mixer
// so the 10T atlas doesn't repeat every 2^32 addresses. See CREDITS.md.
export function hash32(n: number) {
  n = (n | 0) ^ Math.imul(Math.floor(n / 4294967296), 0x9e3779b1)
  n = Math.imul(n ^ (n >>> 16), 0x7feb352d)
  n = Math.imul(n ^ (n >>> 15), 0x846ca68b)
  return (n ^ (n >>> 16)) >>> 0
}
export const noise = (n: number) => hash32(n) / 4294967296

export function random(seed: number) {
  return () => noise(++seed)
}
