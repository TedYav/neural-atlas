import { clamp, lerp } from '../math.ts'

export type RGB = [number, number, number]
export const palettes = [
  { name: 'Aurora', colors: ['#4df3cc', '#38d7fa', '#549fff', '#8874ff', '#c17afa', '#fc8fc7', '#ffba78'] },
  { name: 'Glacier', colors: ['#49ecbc', '#45ddfd', '#50b3fa', '#85d9fd', '#bafbf3'] },
  { name: 'Ember', colors: ['#d483ff', '#ff739f', '#ff8073', '#ffa047', '#ffdf8a'] },
]

export const rgb = (hex: string): RGB => {
  const n = parseInt(hex.slice(1), 16)
  return [n >> 16, (n >> 8) & 255, n & 255]
}

export function blend(a: RGB, b: RGB, t: number): RGB {
  return [Math.round(lerp(a[0], b[0], t)), Math.round(lerp(a[1], b[1], t)), Math.round(lerp(a[2], b[2], t))]
}
export const tint = (a: RGB, t: number) => blend(a, [255, 255, 255], t)
export const ink = (c: RGB, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`
export function colorAt(skin: number, t: number) {
  const stops = palettes[skin].colors
  const x = clamp(t) * (stops.length - 1)
  const i = Math.min(stops.length - 2, Math.floor(x))
  return blend(rgb(stops[i]), rgb(stops[i + 1]), x - i)
}
