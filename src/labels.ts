import { colorAt, ink } from './draw/color.ts'
import { section, starPosition } from './draw/starfield.ts'
import type { Layout } from './draw/details.ts'
import { starAt } from './draw/constellation.ts'
import { terminus } from './draw/overview.ts'
import type { Point } from './math.ts'
import type { Model } from './models.ts'
import type { Projection, View } from './view.ts'

export function overviewLabels(m: Model, v: View, p: Projection, skin: number, layout: Layout) {
  const n = m.layers + 1
  const first = terminus(p, m, false)
  const last = terminus(p, m, true)
  const color = (i: number) => ink(colorAt(skin, i / n))
  const labels: string[] = []
  const paths: string[] = []

  function leader(i: number, point: Point, dx: number, dy: number, name: string) {
    let location = layout === 'stars' ? starAt(p, m, i, dy < 0 ? 0 : -1) : point
    if (layout === 'starfield') {
      const { count } = section(m, i)
      location = starPosition(p, m, i, 0, count)
      for (let j = 1; j < count; j++) {
        const q = starPosition(p, m, i, j, count)
        if (dy * (q.y - location.y) > 0) location = q
      }
    }
    const { x, y } = location
    const tx =
      i === 0
        ? Math.max(x + dx, v.w > 1070 && m.layers >= 5 ? 151 : 91)
        : i === n
          ? Math.min(x + dx, v.w - 112)
          : x + dx
    const ty = y + dy
    const left = dx < 0
    const c = color(i)
    paths.push(`<path d="M${x} ${y} V${ty + Math.sign(-dy) * 13} l${Math.sign(dx) * 13} ${Math.sign(dy) * 13} H${tx}" stroke="${c}"/>
    <circle cx="${x}" cy="${y}" r="5" fill="${c}" opacity=".26"/>
    <circle cx="${x}" cy="${y}" r="2.6" fill="${c}"/>`)
    labels.push(
      `<button class="leader ${left ? 'left' : ''}" data-plate="${i}" style="left:${tx}px;top:${ty}px;--c:${c}">${name}</button>`,
    )
  }
  const block = Math.ceil(m.layers / 2)
  if (!p.mobile) {
    const h = Math.max(40, Math.min(75, v.h * 0.105))
    const small = v.w < 1070
    if (v.h > 430 && v.w > 766)
      leader(
        0,
        p.project(0, m.layers < 5 ? 0.47 : 0.27, 0.06),
        small ? -20 : -36,
        -h,
        m.kimi?.hybrid ? 'Input tables' : small || m.layers < 5 ? 'Embedding' : 'Token embedding',
      )
    if (v.h > 440) {
      const i = v.w < 1380 || m.layers < 5 ? Math.ceil(m.layers * 0.62) : block
      leader(i, p.project(i, 0.28, 0.045), -26, -h, `Transformer blocks <b>×${m.layers}</b>`)
    }
    if (v.w > 810) leader(n, p.project(n, m.layers < 5 ? 0.45 : 0.63, 0.95), 29, h, 'Output layer')
    if (p.pitch > 31 && v.h > 355) {
      for (let i = 1; i < n; i++) {
        const a = p.project(i, 0.72, 1)
        labels.push(
          `<button class="index" data-plate="${i}" aria-label="Block ${i}" style="left:${a.x}px;top:${a.y + 22}px">${String(i).padStart(2, '0')}</button>`,
        )
      }
    }
  }
  if (p.mobile && v.h > 480) {
    leader(block, p.project(block, 0.78, 0.96), 21, 48, `Blocks <b>×${m.layers}</b>`)
  }
  if (v.h > 270 || p.mobile)
    for (const [q, output] of [
      [first, false],
      [last, true],
    ] as const) {
      labels.push(
        `<button class="tip-node" data-plate="${output ? n : 0}" style="left:${Math.max(34, Math.min(v.w - 34, q.x))}px;top:${q.y + (p.mobile ? (output ? -1 : 1) * (p.height * 0.39 + 20) : output ? 30 : -30)}px;--c:${color(output ? n : 0)}">${output ? 'Output' : 'Input'}</button>`,
      )
    }
  return (
    `<svg width="100%" height="100%" fill="none" aria-hidden="true">${paths.join('')}</svg>` + labels.join('')
  )
}
