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
  kv: number
  hidden: number
  vocab: number
  /** Number of learned positions. Zero for rotary positions. */
  positions: number
  experts: number
  active: number
  tied: boolean
  /** GPT-style affine LayerNorm, linear biases and GELU. Otherwise RMSNorm and SwiGLU. */
  affine: boolean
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

export const models: Model[] = [gpt, mixtral, llama, giant, pocket]

/** Count unique trainable scalars. No cache entries, buffers or duplicated tied output weights. */
export function counts(m: Model) {
  const { width: d, hidden: f, vocab, layers, heads, kv, experts } = m
  const bias = Number(m.affine)
  const norm = d * (1 + bias)
  const embedding = d * (vocab + m.positions)
  const attention = (d + bias) * (2 * d + (2 * kv * d) / heads)
  const expert = (d + bias) * f * (m.affine ? 1 : 2) + (f + bias) * d
  const router = experts > 1 ? d * experts : 0
  const layer = 2 * norm + attention + router + expert * experts
  const output = norm + (m.tied ? 0 : vocab * d)
  const total = embedding + layers * layer + output
  // Conventional active size includes the full embedding table and all shared parameters.
  const active = total - layers * (experts - m.active) * expert
  return { norm, embedding, attention, expert, router, layer, output, total, active }
}

/** Plates run from the input table (0), through blocks 1…L, to the readout (L+1). */
export function plateStart(m: Model, plate: number): number {
  const c = counts(m)
  return plate === 0 ? 0 : c.embedding + (plate - 1) * c.layer
}

/**
 * Multiplications in linear maps and attention dot products for one new
 * position when earlier keys and values are cached. Deliberately excludes
 * non-matrix work (nonlinearities, normalization, positions, sampling, etc.).
 */
export function projectionWork(m: Model, prefix: number, loops = 1) {
  const { width: d, hidden: f } = m
  const qkvo = d * (2 * d + (2 * m.kv * d) / m.heads)
  const experts = d * f * (m.affine ? 2 : 3) * m.active
  const router = m.experts > 1 ? d * m.experts : 0
  const attention = 2 * d * prefix
  const vocabularyScores = d * m.vocab
  return (qkvo + experts + router + attention) * m.layers * loops + vocabularyScores
}

export const helloWork = (m: Model) => projectionWork(m, 1) + projectionWork(m, 2)
