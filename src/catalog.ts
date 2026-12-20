import type { Model } from './models.ts'

// The same decoder family spans five orders of magnitude. Keep the dimensions
// next to each source. Parameter counts come from the shared layout arithmetic.
const rotary = {
  data: 'illustrated',
  positions: 0,
  experts: 1,
  active: 1,
  affine: false,
  tied: false,
} as const

const hub = 'https://huggingface.co/'
const stories = hub + 'karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add'
const redHat = hub + 'RedHatAI/Meta-Llama-3.1'
const llamaPaper = 'https://arxiv.org/abs/2407.21783'

export const catalog: Model[] = [
  {
    ...rotary,
    id: 'stories-260k',
    name: 'Stories 260K',
    maker: 'Andrej Karpathy',
    year: '2023',
    description:
      'A story writer small enough to use a vocabulary of just 512 pieces. Pairs of heads share keys and values.',
    layers: 5,
    width: 64,
    heads: 8,
    kv: 4,
    hidden: 172,
    vocab: 512,
    tied: true,
    sources: [
      ['Karpathy · training recipe', stories + '/stories260K'],
      ['llama2.c · model dimensions', 'https://github.com/karpathy/llama2.c#models'],
    ],
  },
  {
    ...rotary,
    id: 'stories-2m',
    name: 'TinyStories 2M',
    maker: 'shibatch',
    year: '2026',
    description:
      'A two-block model built to test inference software. Its unusual widths include 26 channels per head and 521 feedforward features.',
    layers: 2,
    width: 234,
    heads: 9,
    kv: 3,
    hidden: 521,
    vocab: 2002,
    sources: [
      ['shibatch · tinygpt1m', hub + 'shibatch/tinygpt1m'],
      [
        'TinyStories 2M · configuration',
        hub + 'shibatch/tinygpt1m/blob/35183741eec9273e191b1f3b333c6ce3655e4b58/hf/config.json',
      ],
    ],
  },
  {
    ...rotary,
    id: 'stories-15m',
    name: 'Stories 15M',
    maker: 'Andrej Karpathy',
    year: '2023',
    description:
      'Six blocks trained on short stories. The shared table of 32,000 tokens holds more than half of all the weights.',
    layers: 6,
    width: 288,
    heads: 6,
    kv: 6,
    hidden: 768,
    vocab: 32000,
    tied: true,
    sources: [
      ['llama2.c · model dimensions', 'https://github.com/karpathy/llama2.c#models'],
      ['Karpathy · TinyLlamas', stories],
    ],
  },
  {
    ...rotary,
    id: 'smollm2',
    name: 'SmolLM2 360M',
    maker: 'Hugging Face',
    year: '2024',
    description:
      'A narrow decoder with as many blocks as Llama 3.1 8B. Its 15 heads share five sets of keys and values.',
    layers: 32,
    width: 960,
    heads: 15,
    kv: 5,
    hidden: 2560,
    vocab: 49152,
    tied: true,
    sources: [
      [
        'Hugging Face · configuration',
        hub + 'HuggingFaceTB/SmolLM2-360M/blob/f8027fd0eaeea54caa13c31d31b9fdc459c38b49/config.json',
      ],
    ],
  },
  {
    ...rotary,
    id: 'tinyllama',
    name: 'TinyLlama 1.1B',
    maker: 'TinyLlama',
    year: '2023',
    description:
      'Eight queries share each pair of key and value projections. The input and output each have their own 32,000-row table.',
    layers: 22,
    width: 2048,
    heads: 32,
    kv: 4,
    hidden: 5632,
    vocab: 32000,
    sources: [
      [
        'TinyLlama · configuration',
        hub +
          'TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T/blob/59f6f375b26bde864a6ca194a9a3044570490064/config.json',
      ],
    ],
  },
  {
    ...rotary,
    id: 'llama-3b',
    name: 'Llama 3.2 3B',
    maker: 'Meta',
    year: '2024',
    description:
      'This small Llama reads and scores tokens with the same table. Sharing saves about 394 million parameters.',
    layers: 28,
    width: 3072,
    heads: 24,
    kv: 8,
    hidden: 8192,
    vocab: 128256,
    tied: true,
    sources: [
      ['Meta · Llama 3.2', hub + 'meta-llama/Llama-3.2-3B'],
      [
        'Red Hat · 3B dimensions',
        hub + 'RedHatAI/Llama-3.2-3B-Instruct-FP8/blob/f94118b8f9f26f1aff06b488468d33fa4c486475/config.json',
      ],
    ],
  },
  {
    ...rotary,
    id: 'llama-8b',
    name: 'Llama 3.1 8B',
    maker: 'Meta',
    year: '2024',
    description:
      'Each block has 32 attention heads and a single feedforward network. Compare the eight parallel experts in Mixtral 8×7B.',
    layers: 32,
    width: 4096,
    heads: 32,
    kv: 8,
    hidden: 14336,
    vocab: 128256,
    sources: [
      ['Meta · The Llama 3 Herd of Models', llamaPaper],
      [
        'Red Hat · 8B dimensions',
        redHat + '-8B-Instruct-FP8/blob/5bbe28ab517619a8766527ab71c5df1f6f162f1d/config.json',
      ],
    ],
  },
  {
    ...rotary,
    id: 'mistral-24b',
    name: 'Mistral Small 24B',
    maker: 'Mistral AI',
    year: '2025',
    description:
      'The signal narrows in attention. The 32 heads return 4,096 features in total, then a projection restores the width to 5,120.',
    layers: 40,
    width: 5120,
    heads: 32,
    headWidth: 128,
    kv: 8,
    hidden: 32768,
    vocab: 131072,
    sources: [
      [
        'Mistral AI · configuration',
        hub +
          'mistralai/Mistral-Small-24B-Base-2501/blob/b0a2e4ed093c26997495ae625528f81ea04b749f/config.json',
      ],
    ],
  },
  {
    ...rotary,
    id: 'llama-70b',
    name: 'Llama 3.1 70B',
    maker: 'Meta',
    year: '2024',
    description:
      'Twice as wide as the 8B model, with 80 blocks. Each block runs 64 attention heads in parallel.',
    layers: 80,
    width: 8192,
    heads: 64,
    kv: 8,
    hidden: 28672,
    vocab: 128256,
    sources: [
      ['Meta · The Llama 3 Herd of Models', llamaPaper],
      [
        'Red Hat · 70B dimensions',
        redHat + '-70B-Instruct-FP8/blob/8bde01a8b2d1da0dbcb3ba298efc5387fead8d57/config.json',
      ],
    ],
  },
  {
    ...rotary,
    id: 'mixtral-22b',
    name: 'Mixtral 8×22B',
    maker: 'Mistral AI',
    year: '2024',
    description:
      'Like its smaller sibling, this model runs two experts per token in each block. It has 24 more blocks and 16 more heads per block.',
    layers: 56,
    width: 6144,
    heads: 48,
    kv: 8,
    hidden: 16384,
    vocab: 32000,
    experts: 8,
    active: 2,
    sources: [
      [
        'Mistral AI · configuration',
        hub + 'mistralai/Mixtral-8x22B-v0.1/blob/e1cd34ff1747406fb2277635ed25242803009bc2/config.json',
      ],
    ],
  },
]
