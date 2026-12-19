import { cell, rowStart, units, virtualChild, weights, type Packing, type Region } from './atlas.ts'
import { clamp } from './math.ts'
import type { Lens } from './navigate.ts'

interface Bounds {
  left: number
  right: number
  top: number
  bottom: number
}

/** Count centers, with a half-open convention along the right and bottom edges. */
function centers(g: Packing, b: Bounds) {
  const r = g.box
  const first = clamp(Math.ceil(((b.top - r.y) * g.rows) / r.h - 0.5), 0, g.rows)
  const end = clamp(Math.ceil(((b.bottom - r.y) * g.rows) / r.h - 0.5), 0, g.rows)
  if (b.left <= r.x && b.right >= r.x + r.w) return rowStart(g, end) - rowStart(g, first)
  let count = 0
  for (let j = first; j < end; j++) {
    const cols = rowStart(g, j + 1) - rowStart(g, j)
    const x0 = clamp(Math.ceil(((b.left - r.x) * cols) / r.w - 0.5), 0, cols)
    const x1 = clamp(Math.ceil(((b.right - r.x) * cols) / r.w - 0.5), 0, cols)
    count += x1 - x0
  }
  return count
}

function range(node: Region, b: Bounds): number {
  const r = node.box
  if (b.right <= r.x || b.left >= r.x + r.w || b.bottom <= r.y || b.top >= r.y + r.h) return 0
  // Shared output tables are counted here as visible entries, even though
  // they contribute no new parameters to the model-wide count.
  if (
    node.role !== 'output' &&
    b.left <= r.x &&
    b.right >= r.x + r.w &&
    b.top <= r.y &&
    b.bottom >= r.y + r.h
  ) {
    return node.count
  }
  if (node.role !== 'matrix') return node.children.reduce((a, n) => a + range(n, b), 0)

  const g = units(node)
  const first = clamp(Math.floor(((b.top - g.box.y) * g.rows) / g.box.h), 0, g.rows)
  const end = clamp(Math.ceil(((b.bottom - g.box.y) * g.rows) / g.box.h), 0, g.rows)
  const left = (b.left - g.box.x) / g.box.w
  const right = (b.right - g.box.x) / g.box.w
  let count = 0
  for (let j = first; j < end; j++) {
    const offset = rowStart(g, j)
    const cols = rowStart(g, j + 1) - offset
    const x0 = clamp(Math.floor(left * cols), 0, cols)
    const x1 = clamp(Math.ceil(right * cols), 0, cols)
    if (x0 >= x1) continue
    const one = (x: number) => {
      const i = offset + x
      return centers(weights(virtualChild(node, i, cell(g, i))), b)
    }
    // All interior units in one row have identical shapes and vertical clipping.
    // Only a row's two boundary units can be clipped horizontally.
    count += one(x0)
    if (x1 - x0 > 1) count += one(x1 - 1)
    if (x1 - x0 > 2) count += (x1 - x0 - 2) * one(x0 + 1)
  }
  return count
}

/** The exact readout starts once the projection has turned face-on. The
 * embedding and its output alias are never both in view at these scales. */
export function countInView(lens: Lens) {
  const { p, view } = lens
  if (p.detail < 1) return undefined
  let count = 0
  for (let i = p.first; i <= p.last; i++) {
    const f = p.plate(i)
    count += range(lens.plate(i), {
      left: -f.x / f.w,
      right: (view.w - f.x) / f.w,
      top: -f.y / f.h,
      bottom: (view.h - f.y) / f.h,
    })
  }
  return count
}
