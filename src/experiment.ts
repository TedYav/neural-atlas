import { into, isEmbedding, isNorm, sampleWeight, type Path, type Tensor } from './atlas.ts'
import { clamp, lerp, noise } from './math.ts'
import { counts, vocabulary, routedAt, tourBlock, type Model } from './models.ts'
import type { Lens } from './navigate.ts'
import {
  decoder,
  evaluate,
  examples,
  learn,
  predict,
  tensorKey,
  trainingStep,
  type Result,
} from './pocket.ts'

export type Mode = 'inference' | 'training' | 'hello'
export interface Prediction {
  token: string
  probability: number
}

export interface Pass {
  context: string[]
  selected: string
  choices: Prediction[]
  result?: Result
}

export interface Reading {
  value: number
  signal?: number
  output?: number
  gradient?: number
}
export type Inspect = (t: Tensor, address: number) => Reading

const ordered = (r: Result): Prediction[] =>
  vocabulary
    .map((token, i) => ({ token, probability: r.probabilities[i] }))
    .sort((a, b) => b.probability - a.probability)

/** A small top-k sampler. Keep the same choice across seeks within a run. */
export function sampleTop3(choices: Prediction[], draw: number) {
  const top = choices.slice(0, 3)
  let threshold = draw * top.reduce((total, item) => total + item.probability, 0)
  for (const item of top) {
    threshold -= item.probability
    if (threshold < 0) return item.token
  }
  return top.at(-1)!.token
}

const alternatives = [
  ['Hello', 'Hey'],
  ['clear', 'dark'],
  ['wet', 'tall'],
  ['purr', 'hello'],
  ['hello', 'bark'],
  ['cold', 'deep'],
  ['dark', 'hot'],
  ['cold', 'clear'],
  ['warm', 'hot'],
]

function illustrativeChoices(example: number, token: number, expected: string, step: number) {
  const secondary = token === 0 ? alternatives[example] : expected === '!' ? ['.', ' there'] : ['!', ',']
  const p = token === 0 ? (example ? 0.58 : 0.64) : 0.83
  const rest = (1 - p) * 0.78 ** step
  return [
    { token: expected, probability: 1 - rest },
    { token: secondary[0], probability: rest * 0.53 },
    { token: secondary[1], probability: rest * 0.26 },
  ]
}

export interface AttentionSample {
  tokens: string[]
  shares: number[]
  live: boolean
}
export type AttentionAt = (layer: number, head: number) => AttentionSample

/** Match the selected query head to the last position of the last visit to
 * this block by default. The illustrated models only get normalized example shares. */
function attentionSample(
  tokens: string[],
  result: Result | undefined,
  layer: number,
  head: number,
  pass: number = result?.loops ?? 1,
): AttentionSample {
  if (result) {
    const visit = (pass - 1) * (result.attention.length / result.loops) + layer - 1
    return { tokens, shares: Array.from(result.attention[visit][head].weights), live: true }
  }
  const seed = 329 * layer + head * 57 + tokens.length * 137
  const salient = head % 3 === 1 ? Math.max(0, tokens.length - 2) : (layer + head) % tokens.length
  const raw = tokens.map((_, i) => 0.085 + 0.26 * noise(seed + i) + (i === salient ? 0.63 : 0))
  const total = raw.reduce((a, b) => a + b, 0)
  return { tokens, shares: raw.map((p) => p / total), live: false }
}

/** Session state is local to each model. A training replay takes a snapshot of
 * this state, so scrubbing over the update cannot train a second time. */
export class Lab {
  model: Model
  weights?: Float64Array
  private initial?: Float64Array
  loops = 1
  example = 1
  steps = 0
  active: Result | undefined

  constructor(m: Model) {
    this.model = m
    if (m.data === 'live') {
      this.initial = learn()
      this.reset()
    }
  }
  reset() {
    this.steps = 0
    this.weights = this.initial?.slice()
    this.refresh()
  }
  refresh() {
    if (this.weights) this.active = predict(this.weights, examples[this.example].prompt, this.loops)
  }
  value = (t: Tensor, i: number) => {
    if (this.weights) return this.weights[i]
    return sampleWeight(this.model, t, i)
  }
  inspect: Inspect = (t, i) => read(t, i, this.value(t, i), this.active)
  attention: AttentionAt = (layer, head) =>
    attentionSample(examples[this.example].prompt, this.active, layer, head)
}

function read(
  t: Tensor,
  address: number,
  value: number,
  active?: Result,
  visit = active?.loops ?? 1,
): Reading {
  const row = Math.floor((address - t.start) / t.cols)
  const col = (address - t.start) % t.cols
  const bias = t.bias && col === t.cols - 1
  if (t.kind === 'vector' || isEmbedding(t.kind) || isNorm(t.kind)) return { value }
  const a = active?.earlier[visit - 1]?.get(tensorKey(t)) ?? active?.trace.get(tensorKey(t))
  const signal = bias ? 1 : a ? a.input[col] : (noise(col + 8867) - 0.5) * 3
  const output = a?.output[row]
  return { value, signal, output }
}

function focusPath(lens: Lens, block: number, mode: Mode, gradients?: Float64Array, expert = 0) {
  const root = lens.plate(block)
  const [attn, feed] = root.children
  if (mode === 'inference') return [root, ...into(attn)]
  if (mode === 'hello') {
    // With a single key, the first token's attention is exactly 1 regardless
    // of its query. Follow the value projection that actually carries content.
    const family = lens.model.heads === lens.model.kv ? 'head' : 'kv'
    const groups = attn.children.filter((n) => n.role === family)
    const part = groups[Math.floor(groups.length * 0.38)]
    const value = part.children.find((n) => n.tensor?.kind === 'value')!
    return [root, attn, part, ...into(value)]
  }
  const head: Path = [root, feed]
  if (routedAt(lens.model, block))
    head.push(feed.children.find((n) => n.role === 'expert' && n.index === expert)!)
  const parts = head.at(-1)!.children
  const linear = parts.find((t) => t.tensor?.kind === 'up')!
  if (!gradients) return head.concat(into(linear))
  // Pick a weight with a visible gradient, excluding the bias column.
  const { start, count, tensor } = linear
  let top = 0
  for (let i = 1; i < count; i++) {
    if (tensor!.bias && (i + 1) % tensor!.cols === 0) continue
    if (Math.abs(gradients[start + i]) > Math.abs(gradients[start + top])) top = i
  }
  return head.concat(into(linear, Math.floor(top / tensor!.cols), top % tensor!.cols))
}

export class Experiment {
  mode: Mode
  sampling: boolean
  model: Model
  lab: Lab
  example: number
  loops: number
  passes: Pass[]
  path: Path
  block: number
  step: number
  token = 0
  visit = 1
  update = 0
  loss = 0
  nextLoss = 0
  rate = 0.025
  private original?: Float64Array
  private next?: Float64Array
  private after?: Result
  private committed = false
  private sizes: ReturnType<typeof counts>

  constructor(lens: Lens, lab: Lab, mode: Mode, sample?: () => number) {
    const m = lab.model
    this.lab = lab
    this.model = m
    this.sizes = counts(m)
    this.block = tourBlock(m)
    this.mode = mode
    this.sampling = mode === 'inference' && !!sample
    this.step = lab.steps
    this.example = mode === 'hello' ? 0 : lab.example
    this.loops = mode === 'hello' ? 1 : lab.loops
    this.original = lab.weights
    const { prompt, reply } = examples[this.example]
    this.passes = []
    const context = [...prompt]
    const training = mode === 'training'
    const append = this.original && decoder(this.original, this.loops)
    for (let i = 0; i < (training ? 1 : 2); i++) {
      const w = this.original
      const result =
        w &&
        (training
          ? evaluate(w, context, reply[i], this.loops)
          : append!(i === 0 ? context : context.slice(-1)))
      const choices = result ? ordered(result) : illustrativeChoices(this.example, i, reply[i], 0)
      // The tour illustrates a fixed exchange. Inference defaults to greedy decoding.
      const selected =
        mode === 'hello' ? reply[i] : this.sampling ? sampleTop3(choices, sample!()) : choices[0].token
      this.passes.push({ context: [...context], selected, choices, result })
      context.push(selected)
    }
    const before = this.passes[0].result
    if (training) {
      if (this.original && before) {
        const result = trainingStep(this.original, before)
        this.next = result.next
        this.after = result.after
        this.loss = before.loss
        this.nextLoss = result.after.loss
        this.rate = result.rate
      } else {
        this.loss = -Math.log(this.passes[0].choices[0].probability)
        this.nextLoss = -Math.log(illustrativeChoices(this.example, 0, reply[0], 1)[0].probability)
      }
    }
    this.path = focusPath(lens, this.block, mode, before?.gradients, this.experts(this.block)[0])
  }

  attention: AttentionAt = (layer, head) =>
    attentionSample(this.pass.context, this.active, layer, head, this.visit)
  get pass() {
    return this.passes[this.token]
  }
  get target() {
    return examples[this.example].reply[0]
  }
  get focus() {
    return this.path.at(-1)!
  }
  get active() {
    return this.update === 1 && this.after ? this.after : this.pass.result
  }

  /** Generate only the chosen routes, once per illustrated token and layer. */
  private routes = new Map<number, number[]>()
  experts(layer: number) {
    const m = this.model
    if (!routedAt(m, layer)) return []
    const key = this.token * (m.layers + 1) + layer
    let route = this.routes.get(key)
    if (!route) {
      const selected = new Set<number>()
      let seed = key * 7919 + this.example * 163 + 517
      while (selected.size < m.active) selected.add(Math.floor(noise(++seed) * m.experts))
      route = Array.from(selected)
      this.routes.set(key, route)
    }
    return route
  }
  route = (layer: number, i: number) => this.experts(layer).includes(i)

  activeParameter = (address: number) => {
    const c = this.sizes
    const m = this.model
    // The hello and training prompts contain no images.
    if (address >= c.embedding - c.vision && address < c.embedding) return false
    if (m.experts === 1 || address < c.embedding || address >= c.starts.at(-1)!) return true
    let lo = 1,
      hi = m.layers
    while (lo < hi) {
      const mid = (lo + hi) >>> 1
      if (c.starts[mid + 1] <= address) lo = mid + 1
      else hi = mid
    }
    const b = c.blocks[lo - 1]
    if (!b.routed) return true
    const firstExpert = c.starts[lo + 1] - m.experts * b.expert
    return address < firstExpert || this.route(lo, Math.floor((address - firstExpert) / b.expert))
  }

  gradient(t: Tensor, i: number) {
    if (this.original) return this.passes[0].result!.gradients[i]
    if (!this.activeParameter(i)) return 0
    return ((noise(i + 222137) - 0.5) * 12) / Math.sqrt(t.cols)
  }

  value = (t: Tensor, i: number): number => {
    const x = this.original ? this.original[i] : sampleWeight(this.model, t, i)
    if (!this.update) return x
    const next = this.next ? this.next[i] : x - this.rate * this.gradient(t, i)
    return lerp(x, next, this.update)
  }

  inspect: Inspect = (t, i) => {
    const reading = read(t, i, this.value(t, i), this.active, this.visit)
    if (this.mode === 'training') reading.gradient = this.gradient(t, i)
    return reading
  }

  get weightChange() {
    const { start, tensor } = this.focus
    const old = this.original ? this.original[start] : sampleWeight(this.model, tensor!, start)
    const gradient = this.gradient(tensor!, start)
    const updated = old - this.rate * gradient
    return { old, updated, gradient, current: lerp(old, updated, clamp(this.update)) }
  }

  commit() {
    if (this.committed || !this.next || !this.rate) return
    this.committed = true
    this.lab.weights = this.next
    this.lab.steps++
    this.lab.refresh()
  }
}
