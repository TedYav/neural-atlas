import { catalog } from './catalog.ts'
import {
  kimi2,
  kimi31,
  kimiAttention,
  kimiFeed,
  finalRouting,
  lengthOf,
  visionTotal,
  type Component,
} from './kimi.ts'

export { kimi2, kimi31 }
export interface Model {
  id: string
  name: string
  maker: string
  year?: string
  description: string
  data: 'illustrated' | 'hypothetical' | 'live'
  layers: number
  width: number
  heads: number
  /** Set when the joined heads have a different width from the residual stream. */
  headWidth?: number
  kv: number
  hidden: number
  vocab: number
  /** Number of learned positions. Zero for rotary positions. */
  positions: number
  experts: number
  active: number
  tied: boolean
  /** GPT-style affine LayerNorm and biased projections. Otherwise use
   * scale-only normalization and a gated feedforward network. */
  affine: boolean
  kimi?: { dense: number; shared: number; expertWidth: number; hybrid: boolean; reportedActive: number }
  sources: [string, string][]
}

export const gpt: Model = {
  id: 'gpt2',
  name: 'GPT-2 Small',
  maker: 'OpenAI',
  year: '2019',
  description: 'A compact decoder with a shared table for reading and predicting tokens.',
  data: 'illustrated',
  layers: 12,
  width: 768,
  heads: 12,
  kv: 12,
  hidden: 3072,
  vocab: 50257,
  positions: 1024,
  experts: 1,
  active: 1,
  tied: true,
  affine: true,
  sources: [
    ['OpenAI · model code', 'https://github.com/openai/gpt-2/blob/master/src/model.py'],
    ['GPT-2 · configuration', 'https://huggingface.co/openai-community/gpt2/blob/main/config.json'],
  ],
}

export const mixtral: Model = {
  id: 'mixtral',
  name: 'Mixtral 8×7B',
  maker: 'Mistral AI',
  year: '2023',
  description: 'Eight feedforward networks per block. Each token visits just two of them.',
  data: 'illustrated',
  layers: 32,
  width: 4096,
  heads: 32,
  kv: 8,
  hidden: 14336,
  vocab: 32000,
  positions: 0,
  experts: 8,
  active: 2,
  tied: false,
  affine: false,
  sources: [
    ['Mistral · Mixtral of Experts', 'https://arxiv.org/abs/2401.04088'],
    ['Mixtral · configuration', 'https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/main/config.json'],
  ],
}

export const llama: Model = {
  id: 'llama',
  name: 'Llama 3.1 405B',
  maker: 'Meta',
  year: '2024',
  description: 'A dense model with 126 successive blocks. Groups of 16 heads share keys and values.',
  data: 'illustrated',
  layers: 126,
  width: 16384,
  heads: 128,
  kv: 8,
  hidden: 53248,
  vocab: 128256,
  positions: 0,
  experts: 1,
  active: 1,
  tied: false,
  affine: false,
  sources: [
    ['Meta · The Llama 3 Herd of Models, table 3', 'https://arxiv.org/abs/2407.21783'],
    [
      '405B · tensor dimensions and vocabulary',
      'https://huggingface.co/RedHatAI/Meta-Llama-3.1-405B-Instruct-FP8/blob/main/config.json',
    ],
  ],
}

export const giant: Model = {
  id: 'giant',
  name: 'Atlas 10T',
  maker: 'Imagined model',
  description: 'A thought experiment with 64 experts per layer. Its layout is invented for this atlas.',
  data: 'hypothetical',
  layers: 96,
  width: 16384,
  heads: 128,
  kv: 8,
  hidden: 32768,
  vocab: 128256,
  positions: 0,
  experts: 64,
  active: 2,
  tied: false,
  affine: false,
  sources: [],
}

export const vocabulary = [
  'hello',
  'Hi',
  '!',
  'The',
  'sky',
  'is',
  'blue',
  'grass',
  'green',
  'cat',
  'says',
  'meow',
  'dog',
  'woof',
  'sun',
  'bright',
  'snow',
  'white',
  'coal',
  'black',
  'water',
  'wet',
  '.',
  'warm',
]
export const pocket: Model = {
  id: 'pocket',
  name: 'Pocket GPT',
  maker: 'Live in this browser',
  description:
    'A real two-block transformer trained on a handful of word completions. It can only choose among 24 tokens.',
  data: 'live',
  layers: 2,
  width: 12,
  heads: 3,
  kv: 3,
  hidden: 24,
  vocab: vocabulary.length,
  positions: 8,
  experts: 1,
  active: 1,
  tied: true,
  affine: true,
  sources: [],
}

function attentionLayout(m: Model, block: number) {
  if (m.kimi) return kimiAttention(m, block)
  const width = m.headWidth ?? m.width / m.heads
  return {
    type: 'Self-attention',
    method: 'standard' as const,
    qRows: width,
    kRows: width,
    vRows: width,
    qCols: m.width,
    kvCols: m.width,
    extras: [] as Component[],
  }
}

export function routedAt(m: Model, block: number) {
  return block > 0 && block <= m.layers && m.experts > 1 && (!m.kimi || block > 1)
}

function blockLayout(m: Model, block: number) {
  const d = m.width
  const bias = Number(m.affine)
  const norm = d * (1 + bias)
  const a = attentionLayout(m, block)
  const queries = a.qRows * (a.qCols + bias)
  const kv = (a.kRows + a.vRows) * (a.kvCols + bias)
  const mix = (m.heads * a.vRows + bias) * d
  const attention = m.heads * queries + m.kv * kv + mix + lengthOf(a.extras)
  const routed = routedAt(m, block)
  const hidden = m.kimi && !routed ? m.kimi.dense : m.hidden
  const shared = routed ? (m.kimi?.shared ?? 0) : 0
  const input = routed ? (m.kimi?.expertWidth ?? d) : d
  const feedExtras = m.kimi ? kimiFeed(m, block) : []
  const expert = (input + bias) * hidden * (m.affine ? 1 : 2) + (hidden + bias) * input
  const router = routed ? m.experts * d : 0
  const feed = expert * (routed ? m.experts : 1) + shared * 3 * d * hidden + router + lengthOf(feedExtras)
  const total = 2 * norm + attention + feed
  const inactive = routed ? (m.experts - m.active) * expert : 0
  return {
    block,
    a,
    attention,
    norm,
    mix,
    routed,
    hidden,
    shared,
    input,
    expert,
    router,
    feedExtras,
    feed,
    total,
    inactive,
  }
}
export type BlockLayout = ReturnType<typeof blockLayout>

function summarize(m: Model) {
  const norm = m.width * (1 + Number(m.affine))
  const vision = m.kimi?.hybrid ? visionTotal : 0
  const embedding = m.width * (m.vocab + m.positions) + vision
  const output = norm + (m.tied ? 0 : m.width * m.vocab) + lengthOf(finalRouting(m))
  const blocks = Array.from({ length: m.layers }, (_, i) => blockLayout(m, i + 1))
  const starts = [0, embedding]
  for (const b of blocks) starts.push(starts.at(-1)! + b.total)
  const total = starts.at(-1)! + output
  // Whole shared text tables are included, even for a single-row lookup.
  const active = total - vision - blocks.reduce((n, b) => n + b.inactive, 0)
  return { norm, embedding, vision, output, blocks, starts, total, active }
}

// Only keep structural descriptors. Even Kimi's 82,432 routed experts share
// the same small set of shapes. Never allocate a tensor to compute its size.
const summaries = new WeakMap<Model, ReturnType<typeof summarize>>()
export function counts(m: Model) {
  let result = summaries.get(m)
  if (!result) {
    result = summarize(m)
    summaries.set(m, result)
  }
  return result
}
export const models = [gpt, mixtral, llama, giant, pocket, kimi2, kimi31, ...catalog].sort(
  (a, b) => counts(a).total - counts(b).total,
)
export const plateStart = (m: Model, plate: number) => counts(m).starts[plate]
export const blockAt = (m: Model, plate: number) => counts(m).blocks[plate - 1]
export const activeSize = (m: Model) => m.kimi?.reportedActive ?? counts(m).active
export const tourBlock = (m: Model) => (m.kimi?.hybrid ? 48 : Math.ceil(m.layers / 2))

/** Dense projection work for a new token. Kimi counts just projection
 * matrices, excluding its recurrence, sparse token selection and cache math. */
export function projectionWork(m: Model, prefix: number, loops = 1) {
  const { width: d, heads, kv } = m
  let total = 0
  for (const b of counts(m).blocks) {
    const { a } = b
    const qkvo = heads * a.qRows * a.qCols + kv * (a.kRows + a.vRows) * a.kvCols + heads * a.vRows * d
    const experts = b.input * b.hidden * (m.affine ? 2 : 3) * (b.routed ? m.active : 1)
    const extra = [...a.extras, ...b.feedExtras].reduce(
      (n, t) => n + (t.kind === 'map' ? t.rows * t.cols : 0),
      0,
    )
    total +=
      qkvo +
      experts +
      b.router +
      3 * b.shared * b.hidden * d +
      extra +
      (m.kimi ? 0 : 2 * heads * a.qRows * prefix)
  }
  return (
    total * loops +
    d * m.vocab +
    finalRouting(m)
      .filter((t) => t.kind === 'map')
      .reduce((n, t) => n + t.rows * t.cols, 0)
  )
}
export const helloWork = (m: Model) => projectionWork(m, 1) + projectionWork(m, 2)
