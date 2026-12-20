import { clamp, distanceToRect, noise, sub, type Rect } from './math.ts'
import { finalRouting, visionInput, visionOutput, visionBlock, visionLayers, type Component } from './kimi.ts'
import { blockAt, plateStart, type Model } from './models.ts'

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
  | Component['kind']
export type Role =
  | 'layer'
  | 'input'
  | 'output'
  | 'attention'
  | 'feed'
  | 'head'
  | 'kv'
  | 'expert'
  | 'shared'
  | 'group'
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
  address: string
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
  map: 'Projection',
  memory: 'Local memory',
  gain: 'Gain',
  vector: 'Vector',
  table: 'Table',
}
export const isNorm = (kind: TensorKind) => ['norm1', 'norm2', 'final', 'gain'].includes(kind)
export const isEmbedding = (kind: TensorKind) => kind === 'tokens' || kind === 'positions' || kind === 'table'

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

const codes: Partial<Record<TensorKind, string>> = {
  tokens: 'T',
  positions: 'P',
  query: 'Q',
  key: 'K',
  value: 'V',
  mix: 'O',
  route: 'R',
  up: 'E',
  down: 'C',
  gate: 'G',
  norm1: 'N1',
  norm2: 'N2',
  final: 'N',
  logits: 'L',
}
const serial = (i: number, n: number) => String(i + 1).padStart(Math.max(2, String(n).length), '0')
const join = (base: string, part: string) => (base ? base + ':' + part : part)

/** Coordinates are normalized within a single sheet. Storage order is an atlas
 * convention; all input weights to one output unit are contiguous. The layer
 * address scopes the two halves directly, so expert 4 in block 47 is 47:04. */
export function makePlate(m: Model, plate: number): Region {
  let next = plateStart(m, plate)
  const d = m.width
  let prefix = ''
  function group(
    role: Role,
    title: string,
    box: Rect,
    code: string,
    children: () => Region[],
    index = 0,
  ): Region {
    const start = next
    const base = prefix
    const address = join(base, code)
    if (role !== 'feed' && role !== 'attention') prefix = address
    const kids = children()
    prefix = base
    return { role, title, index, plate, box, start, count: next - start, children: kids, address }
  }
  function tensor(
    kind: TensorKind,
    box: Rect,
    rows: number,
    inputs: number,
    bias = false,
    title = titles[kind],
    code = codes[kind],
  ): Region {
    const shared = kind === 'logits' && m.tied
    const cols = inputs + Number(bias)
    const start = shared ? 0 : next
    const count = rows * cols
    if (!shared) next += count
    if (!code) throw new Error('Missing address segment for ' + title)
    return {
      role: 'matrix',
      title,
      index: 0,
      plate,
      box,
      start,
      count,
      children: [],
      address: join(prefix, code),
      tensor: { kind, rows, cols, bias, shared, start },
    }
  }
  const norm = (kind: TensorKind, box: Rect) => tensor(kind, box, m.affine ? 2 : 1, d)
  function parts(items: Component[], box: Rect, rows: number) {
    const g = { box, count: items.length, rows }
    return items.map((item, i) =>
      tensor(item.kind, pad(cell(g, i), 0.022, 0.045), item.rows, item.cols, false, item.name, item.code),
    )
  }
  function bank(name: string, code: string, box: Rect, items: Component[], rows: number) {
    return group('group', name, box, code, () => parts(items, sub(box, 0.025, 0.265, 0.95, 0.685), rows))
  }
  function vision(box: Rect): Region {
    return group('group', 'Vision + bridge', box, 'IMG', () => {
      const patches = parts(visionInput, sub(box, 0.025, 0.12, 0.95, 0.105), 1)
      const grid = { box: sub(box, 0.025, 0.25, 0.95, 0.545), count: visionLayers, rows: 5 }
      const blocks = Array.from({ length: visionLayers }, (_, i) => {
        const r = pad(cell(grid, i), 0.036, 0.06)
        return bank('Image block ' + number(i), number(i), r, visionBlock, 2)
      })
      return [...patches, ...blocks, ...parts(visionOutput, sub(box, 0.025, 0.82, 0.95, 0.14), 1)]
    })
  }
  if (plate === 0) {
    const hasVision = m.kimi?.hybrid
    return group('input', hasVision ? 'Text & image input' : 'Embedding', sheet, 'IN', () => [
      tensor(
        'tokens',
        sub(sheet, 0.04, 0.125, hasVision ? 0.42 : m.positions ? 0.63 : 0.92, 0.78),
        m.vocab,
        d,
      ),
      ...(m.positions ? [tensor('positions', sub(sheet, 0.705, 0.125, 0.255, 0.78), m.positions, d)] : []),
      ...(hasVision ? [vision(sub(sheet, 0.49, 0.125, 0.47, 0.78))] : []),
    ])
  }
  if (plate === m.layers + 1) {
    const res = finalRouting(m)
    return group('output', 'Output layer', sheet, 'OUT', () => [
      norm('final', sub(sheet, 0.04, 0.125, res.length ? 0.38 : 0.92, 0.1)),
      ...(res.length ? parts(res, sub(sheet, 0.44, 0.12, 0.527, 0.11), 1) : []),
      tensor('logits', sub(sheet, 0.04, 0.29, 0.92, 0.62), m.vocab, d),
    ])
  }
  const layout = blockAt(m, plate)
  const { a } = layout
  const grouped = m.kv !== m.heads
  function attention(box: Rect) {
    const heads = packing(
      sub(box, 0.025, 0.418, 0.95, grouped || a.extras.length ? 0.296 : 0.435),
      m.heads,
      1.37,
    )
    heads.rows = m.heads <= 3 ? 1 : m.heads <= 8 ? 2 : m.heads <= 15 ? 3 : m.heads <= 32 ? 4 : 8
    const pairs = { box: sub(box, 0.025, 0.719, 0.95, 0.134), count: m.kv, rows: 1 }
    return group('attention', a.type, box, 'A', () => {
      const kids = [norm('norm1', sub(box, 0.037, 0.108, 0.926, 0.061))]
      for (let i = 0; i < m.heads; i++) {
        const b = pad(cell(heads, i), 0.055, 0.068)
        const id = serial(i, m.heads)
        kids.push(
          group(
            'head',
            'Head ' + id,
            b,
            'H' + id,
            () => {
              const q = tensor(
                'query',
                sub(b, 0.05, 0.24, grouped ? 0.9 : 0.28, 0.69),
                a.qRows,
                a.qCols,
                m.affine,
              )
              if (grouped) return [q]
              return [
                q,
                tensor('key', sub(b, 0.36, 0.24, 0.28, 0.69), a.kRows, a.kvCols, m.affine),
                tensor('value', sub(b, 0.67, 0.24, 0.28, 0.69), a.vRows, a.kvCols, m.affine),
              ]
            },
            i,
          ),
        )
      }
      if (grouped) {
        for (let i = 0; i < m.kv; i++) {
          const b = pad(cell(pairs, i), 0.055, 0.068)
          kids.push(
            group(
              'kv',
              'Shared pair ' + number(i),
              b,
              'KV' + number(i),
              () => [
                tensor('key', sub(b, 0.05, 0.24, 0.42, 0.69), a.kRows, a.kvCols),
                tensor('value', sub(b, 0.53, 0.24, 0.42, 0.69), a.vRows, a.kvCols),
              ],
              i,
            ),
          )
        }
      }
      if (a.extras.length)
        kids.push(
          bank(
            a.method === 'kda'
              ? 'Gates & memory'
              : a.method === 'dsa'
                ? 'Compression & sparse index'
                : 'Latent projections',
            'AX',
            sub(box, 0.037, 0.732, 0.926, 0.12),
            a.extras,
            a.extras.length > 6 ? 2 : 1,
          ),
        )
      kids.push(tensor('mix', sub(box, 0.037, 0.876, 0.926, 0.09), d, m.heads * a.vRows, m.affine))
      return kids
    })
  }
  function feedforward(b: Rect, input: number) {
    const { hidden } = layout
    // Moonshot's narrow specialists can have fewer features than their
    // input width. "Expand" and "Contract" would put those sizes backwards.
    const narrow = hidden < input
    return [
      tensor(
        'up',
        sub(b, 0, 0, 0.45, m.affine ? 1 : 0.475),
        hidden,
        input,
        m.affine,
        narrow ? 'Up projection' : titles.up,
      ),
      ...(m.affine ? [] : [tensor('gate', sub(b, 0, 0.525, 0.45, 0.475), hidden, input)]),
      tensor(
        'down',
        sub(b, 0.55, 0, 0.45, 1),
        input,
        hidden,
        m.affine,
        narrow ? 'Down projection' : titles.down,
      ),
    ]
  }
  function feed(box: Rect) {
    const { routed, feedExtras, shared } = layout
    return group('feed', routed ? 'Mixture of experts' : 'Feedforward', box, 'F', () => {
      const kids = [norm('norm2', sub(box, 0.037, 0.108, 0.926, 0.061))]
      if (!routed) {
        kids.push(...feedforward(sub(box, 0.037, 0.43, 0.926, feedExtras.length ? 0.396 : 0.532), d))
        if (feedExtras.length) kids.push(...parts(feedExtras, sub(box, 0.025, 0.85, 0.95, 0.12), 1))
        return kids
      }
      const extras = feedExtras.length > 0
      kids.push(
        tensor('route', sub(box, 0.037, extras ? 0.196 : 0.235, extras ? 0.392 : 0.926, 0.103), m.experts, d),
      )
      if (extras)
        kids.push(
          bank(
            m.kimi?.hybrid ? 'Latent projections' : 'Router offset',
            'FX',
            sub(box, 0.45, 0.196, 0.513, 0.103),
            feedExtras,
            1,
          ),
        )
      for (let i = 0; i < shared; i++) {
        const b = pad(sub(box, 0.024 + (i * 0.952) / shared, 0.316, 0.952 / shared, 0.173), 0.018, 0.04)
        kids.push(
          group(
            'shared',
            'Shared expert ' + number(i),
            b,
            'S' + number(i),
            () => feedforward(sub(b, 0.045, 0.245, 0.91, 0.675), d),
            i,
          ),
        )
      }
      const grid = {
        box: sub(box, 0.025, shared ? 0.504 : 0.38, 0.95, shared ? 0.476 : 0.6),
        count: m.experts,
        rows: m.experts === 896 ? 28 : m.experts === 384 ? 16 : m.experts === 8 ? 2 : 8,
      }
      for (let i = 0; i < m.experts; i++) {
        const b = pad(cell(grid, i), 0.055, 0.068)
        const id = serial(i, m.experts)
        kids.push(
          group(
            'expert',
            'Expert ' + id,
            b,
            id,
            () => feedforward(sub(b, 0.045, 0.245, 0.91, 0.675), layout.input),
            i,
          ),
        )
      }
      return kids
    })
  }
  const id = serial(plate - 1, m.layers)
  return group('layer', 'Block ' + id, sheet, id, () => [
    attention(sub(sheet, 0.025, 0.122, 0.445, 0.753)),
    feed(sub(sheet, 0.53, 0.122, 0.445, 0.753)),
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
    : kind === 'vector'
      ? 'Vector'
      : isNorm(kind)
        ? index
          ? 'Offset'
          : 'Gain'
        : `${isEmbedding(kind) || kind === 'logits' ? 'Row' : 'Neuron'} ${index + 1}`
  return {
    title,
    address: join(parent.address, weight && bias ? 'b' : String(index + 1)),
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
    else if (r.role === 'attention') {
      const heads = kids.filter((n) => n.role === 'head')
      r = heads[Math.floor(heads.length * 0.38)]
    } else if (r.role === 'feed') r = kids.find((k) => k.role === 'expert') ?? kids[1]
    else if (r.role === 'output') r = kids.at(-1)!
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
