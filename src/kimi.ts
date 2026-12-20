/** Shape metadata only. The public configuration and tensor-header references
 * are documented in docs/architecture.md. No vendor code or weights are loaded. */
import type { Model } from './models.ts'

export const kimi2: Model = {
  id: 'kimi-k2',
  name: 'Kimi K2',
  maker: 'Moonshot AI',
  year: '2025',
  description:
    'The first block is dense. In each later block one shared expert always runs alongside eight chosen by the router.',
  data: 'illustrated',
  layers: 61,
  width: 7168,
  heads: 64,
  kv: 64,
  hidden: 2048,
  vocab: 163840,
  positions: 0,
  experts: 384,
  active: 8,
  tied: false,
  affine: false,
  kimi: { dense: 18432, shared: 1, expertWidth: 7168, hybrid: false, reportedActive: 32e9 },
  sources: [
    ['Moonshot AI · Kimi K2 summary', 'https://huggingface.co/moonshotai/Kimi-K2-Instruct'],
    ['Kimi K2 · configuration', 'https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/config.json'],
    ['Kimi Team · Open Agentic Intelligence', 'https://arxiv.org/abs/2507.20534'],
  ],
}

export const kimi31: Model = {
  id: 'kimi-k31',
  name: 'Kimi K3.1 Pro',
  maker: 'Moonshot AI',
  year: '2026',
  description:
    '69 blocks update a compact memory. Another 24 look back through a sparse index. After a dense first block, 16 routed experts and two shared experts process each token.',
  data: 'illustrated',
  layers: 93,
  width: 7168,
  heads: 96,
  kv: 96,
  hidden: 3072,
  vocab: 163840,
  positions: 0,
  experts: 896,
  active: 16,
  tied: false,
  affine: false,
  kimi: { dense: 33792, shared: 2, expertWidth: 3584, hybrid: true, reportedActive: 104e9 },
  sources: [
    ['Moonshot AI · Kimi K3.1 Pro summary', 'https://huggingface.co/moonshotai/Kimi-K3.1-Pro'],
    [
      'Kimi K3.1 Pro · configuration',
      'https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json',
    ],
    [
      'Kimi K3.1 Pro · tensor index',
      'https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/model.safetensors.index.json',
    ],
  ],
}

export interface Component {
  code: string
  name: string
  rows: number
  cols: number
  kind: 'map' | 'gain' | 'vector' | 'memory' | 'table'
}
function part(
  code: string,
  name: string,
  rows: number,
  cols: number,
  kind: Component['kind'] = 'map',
): Component {
  return { code, name, rows, cols, kind }
}
export function lengthOf(parts: Component[]) {
  return parts.reduce((n, t) => n + t.rows * t.cols, 0)
}

function residual(d: number) {
  return [part('RN', 'Residual norm', 1, d, 'gain'), part('RP', 'Residual score', 1, d)]
}

/** Kimi K3.1 uses one-based block indices for its three-to-one cycle.
 * The last two blocks are both sparse-attention blocks. */
export function kimiAttention(m: Model, b: number) {
  const d = m.width
  const streams = m.heads * 128
  const kda = m.kimi!.hybrid && b % 4 !== 0 && b !== 93
  const extras: Component[] = []
  if (kda) {
    extras.push(
      part('F1', 'Forget · reduce', 128, d),
      part('F2', 'Forget · expand', streams, 128),
      part('B', 'Write strength', m.heads, d),
      part('CQ', 'Query convolution', streams, 4, 'memory'),
      part('CK', 'Key convolution', streams, 4, 'memory'),
      part('CV', 'Value convolution', streams, 4, 'memory'),
      part('AL', 'Decay rate', 1, 128, 'vector'),
      part('DT', 'Time offset', 1, streams, 'vector'),
      part('ON', 'Output norm', 1, 128, 'gain'),
    )
  } else {
    extras.push(
      part('QA', 'Compress query', 1536, d),
      part('QN', 'Query norm', 1, 1536, 'gain'),
      part('KA', 'Compress keys & values', 576, d),
      part('KN', 'Latent norm', 1, 512, 'gain'),
    )
    if (m.kimi!.hybrid)
      extras.push(
        part('IQ', 'Index queries', 4096, 1536),
        part('IK', 'Index keys', 128, d),
        part('IG', 'Index gain', 1, 128, 'gain'),
        part('IB', 'Index offset', 1, 128, 'vector'),
        part('IW', 'Index weights', 32, d),
      )
  }
  if (m.kimi!.hybrid) extras.push(part('OG', 'Output gate', streams, d), ...residual(d))
  return {
    type: kda ? 'Kimi Delta Attention' : m.kimi!.hybrid ? 'Gated sparse attention' : 'Latent attention',
    method: kda ? ('kda' as const) : m.kimi!.hybrid ? ('dsa' as const) : ('mla' as const),
    qRows: kda ? 128 : 192,
    qCols: kda ? d : 1536,
    kRows: 128,
    vRows: 128,
    kvCols: kda ? d : 512,
    extras,
  }
}

export function kimiFeed(m: Model, b: number) {
  const d = m.width
  const parts = m.kimi!.hybrid ? residual(d) : []
  if (b === 1) return parts
  if (m.kimi!.hybrid) {
    const w = m.kimi!.expertWidth
    parts.push(
      part('D', 'Route down', w, d),
      part('N', 'Latent norm', 1, w, 'gain'),
      part('U', 'Route up', d, w),
    )
  }
  parts.push(part('RB', 'Routing offset', 1, m.experts, 'vector'))
  return parts
}

export const visionBlock = [
  part('N1', 'Attention norm', 1, 1024, 'gain'),
  part('QKV', 'Query, key & value', 4608, 1024),
  part('O', 'Output projection', 1024, 1536),
  part('N2', 'Feedforward norm', 1, 1024, 'gain'),
  part('E', 'Expand', 4096, 1024),
  part('C', 'Contract', 1024, 4096),
]
export const visionInput = [
  part('PATCH', 'Image patches', 1024, 3 * 14 * 14),
  part('POS', 'Image positions', 64 * 64, 1024, 'table'),
]
export const visionOutput = [
  part('N', 'Image norm', 1, 1024, 'gain'),
  part('P1', 'Merge patches', 4096, 4096),
  part('P2', 'Image to text', 7168, 4096),
  part('PN', 'Bridge norm', 1, 7168, 'gain'),
]
export const visionLayers = 27
export const visionTotal =
  lengthOf(visionInput) + lengthOf(visionOutput) + visionLayers * lengthOf(visionBlock)
export const finalRouting = (m: Model) => (m.kimi?.hybrid ? residual(m.width) : [])
