import { clamp, distanceToRect, noise, sub, type Rect } from './math.ts'
import { plateStart, type Model } from './models.ts'

export type TensorKind =
  | 'tokens'
  | 'positions'
  | 'norm1'
  | 'norm2'
  | 'final'
  | 'query'
  | 'key'
  | 'value'
  | 'mix'
  | 'route'
  | 'gate'
  | 'up'
  | 'down'
  | 'logits'
export type Role =
  | 'layer'
  | 'input'
  | 'output'
  | 'attention'
  | 'feed'
  | 'head'
  | 'kv'
  | 'expert'
  | 'matrix'
  | 'unit'
  | 'weight'

export interface Tensor {
  kind: TensorKind
  rows: number
  /** For a linear map each row contains the incoming weights followed by an optional bias. */
  cols: number
  bias: boolean
  shared: boolean
  start: number
}

export interface Region {
  role: Role
  title: string
  plate: number
  /** Sibling number, zero based. */
  index: number
  box: Rect
  start: number
  count: number
  children: Region[]
  tensor?: Tensor
}
export type Path = Region[]

const sheet: Rect = { x: 0, y: 0, w: 1, h: 1 }
const number = (n: number) => String(n + 1).padStart(2, '0')
const titles: Record<TensorKind, string> = {
  tokens: 'Token embedding',
  positions: 'Position embedding',
  norm1: 'Attention norm',
  norm2: 'Feedforward norm',
  final: 'Final norm',
  query: 'Query',
  key: 'Key',
  value: 'Value',
  mix: 'Output projection',
  route: 'Router',
  gate: 'Gate',
  up: 'Expand',
  down: 'Contract',
  logits: 'Language model head',
}
export const isNorm = (kind: TensorKind) => ['norm1', 'norm2', 'final'].includes(kind)
export const isEmbedding = (kind: TensorKind) => kind === 'tokens' || kind === 'positions'

/** A ragged final row can leave a large dead end in a deep zoom. Distribute
 * the remainder evenly instead. The analytic inverse also works for prime sizes. */
export interface Packing {
  box: Rect
  count: number
  rows: number
}
export function packing(box: Rect, count: number, aspect = 1): Packing {
  const rows = clamp(Math.round(Math.sqrt((count * box.h) / (box.w * aspect))), 1, count)
  return { box, count, rows }
}
export const rowStart = (g: Packing, row: number) => Math.floor((row * g.count) / g.rows)

export function cell(g: Packing, i: number): Rect {
  const row = Math.ceil(((i + 1) * g.rows) / g.count) - 1
  const start = rowStart(g, row)
  const n = rowStart(g, row + 1) - start
  return sub(g.box, (i - start) / n, row / g.rows, 1 / n, 1 / g.rows)
}
export function cellAt(g: Packing, x: number, y: number) {
  const { box, rows } = g
  const row = clamp(Math.floor(((y - box.y) * rows) / box.h), 0, rows - 1)
  const start = rowStart(g, row)
  const n = rowStart(g, row + 1) - start
  return start + clamp(Math.floor(((x - box.x) * n) / box.w), 0, n - 1)
}

/** Iterate the intersection in grid coordinates, never all off-screen rows or columns. */
export function visitCells(g: Packing, clip: Rect, visit: (i: number, box: Rect) => void) {
  const { box, rows } = g
  const y0 = Math.max(0, Math.floor(((clip.y - box.y) * rows) / box.h))
  const y1 = Math.min(rows, Math.ceil(((clip.y + clip.h - box.y) * rows) / box.h))
  for (let row = y0; row < y1; row++) {
    const start = rowStart(g, row)
    const n = rowStart(g, row + 1) - start
    const x0 = Math.max(0, Math.floor(((clip.x - box.x) * n) / box.w))
    const x1 = Math.min(n, Math.ceil(((clip.x + clip.w - box.x) * n) / box.w))
    for (let col = x0; col < x1; col++) {
      visit(start + col, sub(box, col / n, row / rows, 1 / n, 1 / rows))
    }
  }
}

function pad(r: Rect, x: number, y = x) {
  return sub(r, x, y, 1 - 2 * x, 1 - 2 * y)
}

/** Coordinates are normalized within a single sheet. Storage order is an atlas
 * convention; all input weights to one output unit are contiguous. */
export function makePlate(m: Model, plate: number): Region {
  let next = plateStart(m, plate)
  const d = m.width
  const headWidth = d / m.heads
  const group = (role: Role, title: string, box: Rect, children: () => Region[], index = 0): Region => {
    const start = next
    const kids = children()
    return { role, title, index, plate, box, start, count: next - start, children: kids }
  }
  function tensor(kind: TensorKind, box: Rect, rows: number, inputs: number, bias = false): Region {
    const shared = kind === 'logits' && m.tied
    const cols = inputs + Number(bias)
    const start = shared ? 0 : next
    const count = rows * cols
    if (!shared) next += count
    return {
      role: 'matrix',
      title: titles[kind],
      index: 0,
      plate,
      box,
      start,
      count,
      children: [],
      tensor: { kind, rows, cols, bias, shared, start },
    }
  }
  const norm = (kind: TensorKind, box: Rect) => tensor(kind, box, m.affine ? 2 : 1, d)
  if (!plate) {
    return group('input', 'Embedding', sheet, () => [
      tensor('tokens', sub(sheet, 0.04, 0.125, m.positions ? 0.63 : 0.92, 0.78), m.vocab, d),
      ...(m.positions ? [tensor('positions', sub(sheet, 0.705, 0.125, 0.255, 0.78), m.positions, d)] : []),
    ])
  }
  if (plate === m.layers + 1) {
    return group('output', 'Output layer', sheet, () => [
      norm('final', sub(sheet, 0.04, 0.125, 0.92, 0.1)),
      tensor('logits', sub(sheet, 0.04, 0.29, 0.92, 0.62), m.vocab, d),
    ])
  }
  const sameHeads = m.kv === m.heads
  function attention(box: Rect) {
    const heads = packing(sub(box, 0.025, 0.418, 0.95, sameHeads ? 0.435 : 0.296), m.heads, 1.37)
    heads.rows = m.heads === 3 ? 1 : m.heads === 12 ? 3 : m.heads === 32 ? 4 : 8
    const shared = packing(sub(box, 0.025, 0.719, 0.95, 0.134), m.kv, 1)
    shared.rows = 1
    return group('attention', 'Self-attention', box, () => {
      const kids = [norm('norm1', sub(box, 0.037, 0.108, 0.926, 0.061))]
      for (let i = 0; i < m.heads; i++) {
        const b = pad(cell(heads, i), 0.055, 0.068)
        kids.push(
          group(
            'head',
            `Head ${number(i)}`,
            b,
            () => {
              const q = tensor(
                'query',
                sub(b, 0.05, 0.24, sameHeads ? 0.28 : 0.9, 0.69),
                headWidth,
                d,
                m.affine,
              )
              if (!sameHeads) return [q]
              return [
                q,
                tensor('key', sub(b, 0.36, 0.24, 0.28, 0.69), headWidth, d, m.affine),
                tensor('value', sub(b, 0.67, 0.24, 0.28, 0.69), headWidth, d, m.affine),
              ]
            },
            i,
          ),
        )
      }
      if (!sameHeads) {
        for (let i = 0; i < m.kv; i++) {
          const b = pad(cell(shared, i), 0.055, 0.068)
          kids.push(
            group(
              'kv',
              `Shared pair ${number(i)}`,
              b,
              () => [
                tensor('key', sub(b, 0.05, 0.24, 0.42, 0.69), headWidth, d),
                tensor('value', sub(b, 0.53, 0.24, 0.42, 0.69), headWidth, d),
              ],
              i,
            ),
          )
        }
      }
      kids.push(tensor('mix', sub(box, 0.037, 0.876, 0.926, 0.09), d, d, m.affine))
      return kids
    })
  }
  function feedforward(b: Rect) {
    const up = sub(b, 0, 0, 0.45, m.affine ? 1 : 0.475)
    const down = sub(b, 0.55, 0, 0.45, 1)
    return [
      tensor('up', up, m.hidden, d, m.affine),
      ...(m.affine ? [] : [tensor('gate', sub(b, 0, 0.525, 0.45, 0.475), m.hidden, d)]),
      tensor('down', down, d, m.hidden, m.affine),
    ]
  }
  function feed(box: Rect) {
    return group('feed', m.experts === 1 ? 'Feedforward' : 'Mixture of experts', box, () => {
      const kids = [norm('norm2', sub(box, 0.037, 0.108, 0.926, 0.061))]
      if (m.experts === 1) {
        return kids.concat(feedforward(sub(box, 0.037, 0.43, 0.926, 0.532)))
      }
      kids.push(tensor('route', sub(box, 0.037, 0.235, 0.926, 0.103), m.experts, d))
      const g = packing(sub(box, 0.025, 0.38, 0.95, 0.6), m.experts, 1.5)
      g.rows = m.experts === 8 ? 2 : 8
      for (let i = 0; i < m.experts; i++) {
        const b = pad(cell(g, i), 0.055, 0.068)
        kids.push(
          group('expert', `Expert ${number(i)}`, b, () => feedforward(sub(b, 0.045, 0.245, 0.91, 0.675)), i),
        )
      }
      return kids
    })
  }
  return group('layer', `Block ${number(plate - 1)}`, sheet, () => [
    attention(sub(sheet, 0.025, 0.11, 0.445, 0.765)),
    feed(sub(sheet, 0.53, 0.11, 0.445, 0.765)),
  ])
}

export function units(matrix: Region): Packing {
  const r = matrix.box
  // Reserve less label space on the long, thin projection and norm strips.
  const b = r.w > r.h * 2.7 ? sub(r, 0.018, 0.23, 0.964, 0.67) : sub(r, 0.04, 0.12, 0.92, 0.84)
  return packing(b, matrix.tensor!.rows, 1.75)
}

export function weights(unit: Region): Packing {
  return packing(sub(unit.box, 0.046, 0.204, 0.908, 0.732), unit.tensor!.cols, 1.8)
}

export function virtualChild(parent: Region, index: number, box: Rect): Region {
  const tensor = parent.tensor!
  const weight = parent.role === 'unit'
  const kind = tensor.kind
  const count = weight ? 1 : tensor.cols
  const bias = tensor.bias && index === tensor.cols - 1
  const title = weight
    ? bias
      ? 'Bias'
      : 'Weight'
    : isNorm(kind)
      ? index
        ? 'Offset'
        : 'Gain'
      : `${isEmbedding(kind) || kind === 'logits' ? 'Row' : 'Neuron'} ${index + 1}`
  return {
    title,
    role: weight ? 'weight' : 'unit',
    tensor,
    box,
    plate: parent.plate,
    index,
    start: parent.start + index * count,
    count,
    children: [],
  }
}

export function nearest(children: Region[], x: number, y: number) {
  let best = children[0]
  let d = Infinity
  for (const child of children) {
    const candidate = distanceToRect(x, y, child.box)
    if (candidate < d) {
      d = candidate
      best = child
    }
  }
  return best
}

export function pathAt(root: Region, u: number, v: number): Path {
  const path = [root]
  let r = root
  while (r.children.length) {
    r = nearest(r.children, u, v)
    path.push(r)
  }
  while (r.role !== 'weight') {
    const g = r.role === 'matrix' ? units(r) : weights(r)
    const i = cellAt(g, u, v)
    r = virtualChild(r, i, cell(g, i))
    path.push(r)
  }
  return path
}

/** Choose a real interior address, away from adjacent panels or their labels. */
export function into(r: Region, row?: number, column?: number): Path {
  const path: Path = [r]
  while (r.children.length) {
    const kids = r.children
    if (r.role === 'layer') r = kids[0]
    else if (r.role === 'attention') r = kids[Math.floor((kids.length - 1) * 0.38) + 1]
    else if (r.role === 'feed') r = kids[kids.length > 4 ? 2 : 1]
    else if (r.role === 'output') r = kids[1]
    else r = kids[0]
    path.push(r)
  }
  if (r.role === 'matrix') {
    const g = units(r)
    const i = row ?? Math.floor(g.count * 0.47)
    r = virtualChild(r, i, cell(g, i))
    path.push(r)
  }
  if (r.role === 'unit') {
    const g = weights(r)
    const i = column ?? Math.floor(g.count * 0.53)
    path.push(virtualChild(r, i, cell(g, i)))
  }
  return path
}

/** These samples are illustrative. The only actual trained values live in the tiny model. */
export function sampleWeight(m: Model, tensor: Tensor, address: number): number {
  const seed = address + m.layers * 100_000_000_000
  const x = noise(seed) + noise(seed + 77_951) + noise(seed + 154_369) - 1.5
  const gain = isNorm(tensor.kind) && address - tensor.start < tensor.cols
  return (gain ? 1 : 0) + (2 * x) / Math.sqrt(isNorm(tensor.kind) ? m.width : tensor.cols)
}
