/**
 * A small, real, causal transformer. Every row used by the forward pass is
 * indexed by the very same atlas that the viewer renders. Gradients accumulate
 * into one shared array, including the two uses of the embedding table.
 */
import { makePlate, type Region, type Tensor } from './atlas.ts'
import { noise } from './math.ts'
import { counts, pocket as m, vocabulary } from './models.ts'

export interface Example {
  prompt: string[]
  reply: string[]
}
export const examples: Example[] = [
  { prompt: ['hello'], reply: ['Hi', '!'] },
  { prompt: ['The', 'sky', 'is'], reply: ['blue', '.'] },
  { prompt: ['The', 'grass', 'is'], reply: ['green', '.'] },
  { prompt: ['The', 'cat', 'says'], reply: ['meow', '!'] },
  { prompt: ['The', 'dog', 'says'], reply: ['woof', '!'] },
  { prompt: ['The', 'snow', 'is'], reply: ['white', '.'] },
  { prompt: ['The', 'coal', 'is'], reply: ['black', '.'] },
  { prompt: ['The', 'water', 'is'], reply: ['wet', '.'] },
  { prompt: ['The', 'sun', 'is'], reply: ['bright', '.'] },
]

export function tokenId(word: string) {
  const index = vocabulary.indexOf(word)
  if (index < 0) throw new RangeError('Word outside the pocket vocabulary')
  return index
}
export const vector = (n: number) => new Float64Array(n)
type Values = Float64Array
interface V {
  x: Values
  grad: Values
}
const vec = (n: number): V => ({ x: vector(n), grad: vector(n) })

export function softmax(values: Values) {
  const peak = Math.max(...values)
  const result = values.map((x) => Math.exp(x - peak))
  const sum = result.reduce((a, b) => a + b, 0)
  return result.map((x) => x / sum)
}

export interface Activation {
  input: Values
  output: Values
}
export const tensorKey = (t: Tensor) => t.kind + ':' + t.start

export interface AttentionTrace {
  query: Values
  keys: Values[]
  values: Values[]
  weights: Values
}

interface KV {
  k: V[]
  v: V[]
}
export interface Result {
  probabilities: Values
  gradients: Values
  loss: number
  target: number
  inputs: number[]
  loops: number
  /** Inputs and outputs at the final token, on the final visit. */
  trace: Map<string, Activation>
  /** Block activations for the same token on each earlier recurrence. */
  earlier: Map<string, Activation>[]
  /** Attention at the final token, indexed by visit, then head. */
  attention: AttentionTrace[][]
}

const tables = makePlate(m, 0).children.map((n) => n.tensor!)
const blocks = Array.from({ length: m.layers }, (_, i) => makePlate(m, i + 1))
const [norm, logits] = makePlate(m, m.layers + 1).children.map((n) => n.tensor!)

/** A tape records local derivatives in execution order; replaying in reverse
 * propagates a loss gradient through residual paths and cached keys/values. */
class Tape {
  w: Values
  dw = vector(counts(m).total)
  trace = new Map<string, Activation>()
  private earlier: Map<string, Activation>[] = []
  private recording = this.trace
  attention: AttentionTrace[][] = []
  cache: KV[][] = []
  back: (() => void)[] = []

  constructor(w: Values) {
    this.w = w
  }

  lookup(t: Tensor, row: number) {
    const y = vec(t.cols)
    const offset = t.start + row * t.cols
    y.x.set(this.w.subarray(offset, offset + t.cols))
    this.trace.set(tensorKey(t), { input: Float64Array.of(row), output: y.x })
    this.back.push(() => {
      for (let i = 0; i < t.cols; i++) this.dw[offset + i] += y.grad[i]
    })
    return y
  }

  linear(x: V, t: Tensor) {
    const n = x.x.length
    const y = vec(t.rows)
    for (let i = 0; i < t.rows; i++) {
      const row = t.start + i * t.cols
      let sum = t.bias ? this.w[row + n] : 0
      for (let j = 0; j < n; j++) sum += x.x[j] * this.w[row + j]
      y.x[i] = sum
    }
    this.recording.set(tensorKey(t), { input: x.x, output: y.x })
    this.back.push(() => {
      for (let i = 0; i < t.rows; i++) {
        const row = t.start + i * t.cols
        const g = y.grad[i]
        if (t.bias) this.dw[row + n] += g
        for (let j = 0; j < n; j++) {
          x.grad[j] += this.w[row + j] * g
          this.dw[row + j] += x.x[j] * g
        }
      }
    })
    return y
  }

  normalize(x: V, t: Tensor) {
    const n = x.x.length
    const y = vec(n)
    const offset = t.start
    const mean = x.x.reduce((a, b) => a + b, 0) / n
    const variance = x.x.reduce((a, b) => a + (b - mean) ** 2, 0) / n
    const inv = 1 / Math.sqrt(variance + 1e-5)
    const u = x.x.map((value) => (value - mean) * inv)
    for (let i = 0; i < n; i++) y.x[i] = u[i] * this.w[offset + i] + this.w[offset + n + i]
    this.recording.set(tensorKey(t), { input: u, output: y.x })
    this.back.push(() => {
      let sum = 0
      let weighted = 0
      for (let i = 0; i < n; i++) {
        const g = y.grad[i]
        this.dw[offset + i] += g * u[i]
        this.dw[offset + n + i] += g
        sum += g * this.w[offset + i]
        weighted += g * this.w[offset + i] * u[i]
      }
      for (let i = 0; i < n; i++) {
        x.grad[i] += inv * (y.grad[i] * this.w[offset + i] - (sum + u[i] * weighted) / n)
      }
    })
    return y
  }

  add(a: V, b: V) {
    const y = vec(a.x.length)
    for (let i = 0; i < y.x.length; i++) y.x[i] = a.x[i] + b.x[i]
    this.back.push(() => {
      for (let i = 0; i < y.x.length; i++) {
        a.grad[i] += y.grad[i]
        b.grad[i] += y.grad[i]
      }
    })
    return y
  }

  gelu(x: V) {
    const y = vec(x.x.length)
    const a = Math.sqrt(2 / Math.PI)
    const b = 0.044715
    const tanh = x.x.map((v) => Math.tanh(a * (v + b * v ** 3)))
    for (let i = 0; i < y.x.length; i++) y.x[i] = 0.5 * x.x[i] * (1 + tanh[i])
    this.back.push(() => {
      for (let i = 0; i < y.x.length; i++) {
        const v = x.x[i]
        const derivative = a * (1 + 3 * b * v * v) * (1 - tanh[i] ** 2)
        x.grad[i] += y.grad[i] * 0.5 * (1 + tanh[i] + v * derivative)
      }
    })
    return y
  }

  attend(x: V, head: Region, visit: number, dest: V) {
    const index = head.index
    const [qt, kt, vt] = head.children
    const query = this.linear(x, qt.tensor!)
    const cache = this.cache[visit][index]
    cache.k.push(this.linear(x, kt.tensor!))
    cache.v.push(this.linear(x, vt.tensor!))
    const n = cache.k.length // Freeze the causal prefix this query is allowed to see.
    const d = query.x.length
    const scale = 1 / Math.sqrt(d)
    const offset = index * d
    const scores = vector(n)
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < d; j++) scores[i] += query.x[j] * cache.k[i].x[j] * scale
    }
    const probs = softmax(scores)
    this.attention[visit][index] = {
      query: query.x,
      keys: cache.k.map((k) => k.x),
      values: cache.v.map((v) => v.x),
      weights: probs,
    }
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < d; j++) dest.x[offset + j] += probs[i] * cache.v[i].x[j]
    }
    this.back.push(() => {
      const contributions = vector(n)
      let average = 0
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < d; j++) {
          const g = dest.grad[offset + j]
          cache.v[i].grad[j] += probs[i] * g
          contributions[i] += g * cache.v[i].x[j]
        }
        average += probs[i] * contributions[i]
      }
      for (let i = 0; i < n; i++) {
        const g = probs[i] * (contributions[i] - average) * scale
        for (let j = 0; j < d; j++) {
          query.grad[j] += g * cache.k[i].x[j]
          cache.k[i].grad[j] += g * query.x[j]
        }
      }
    })
  }

  block(x: V, block: Region, visit: number) {
    this.cache[visit] ??= Array.from({ length: m.heads }, () => ({ k: [], v: [] }))
    this.attention[visit] ??= []
    const [a, f] = block.children
    const u = this.normalize(x, a.children[0].tensor!)
    const joined = vec(m.width)
    for (const h of a.children) if (h.role === 'head') this.attend(u, h, visit, joined)
    const attended = this.add(x, this.linear(joined, a.children.at(-1)!.tensor!))
    const normalized = this.normalize(attended, f.children[0].tensor!)
    const features = this.gelu(this.linear(normalized, f.children[1].tensor!))
    return this.add(attended, this.linear(features, f.children[2].tensor!))
  }

  run(inputs: number[], target: number, loops: number, backwards = true): Result {
    if (
      inputs.length < 1 ||
      inputs.length > m.positions ||
      inputs.some((i) => !Number.isInteger(i) || i < 0 || i >= m.vocab) ||
      !Number.isInteger(target) ||
      target < 0 ||
      target >= m.vocab
    )
      throw new RangeError('Invalid pocket sequence')
    if (!Number.isInteger(loops) || loops < 1 || loops > 4) throw new RangeError('Expected 1 to 4 passes')
    const prefix = this.cache[0]?.[0].k.length ?? 0
    if (prefix >= inputs.length || (backwards && prefix)) throw new RangeError('Invalid cached prefix')
    let last!: V
    for (let i = prefix; i < inputs.length; i++) {
      let x = this.add(this.lookup(tables[0], inputs[i]), this.lookup(tables[1], i))
      for (let k = 0; k < loops; k++) {
        // Only the final token is displayed. Reuse these maps for each
        // prefix position, keeping separate activations for each visit.
        this.recording = k === loops - 1 ? this.trace : (this.earlier[k] ??= new Map())
        for (let j = 0; j < blocks.length; j++) x = this.block(x, blocks[j], k * blocks.length + j)
      }
      last = x
    }
    const scores = this.linear(this.normalize(last, norm), logits)
    const probabilities = softmax(scores.x)
    const loss = -Math.log(probabilities[target])
    if (backwards) {
      scores.grad.set(probabilities)
      scores.grad[target] -= 1
      for (let i = this.back.length - 1; i >= 0; i--) this.back[i]()
    }
    return {
      inputs,
      target,
      loops,
      loss,
      probabilities,
      gradients: this.dw,
      trace: this.trace,
      earlier: this.earlier,
      attention: this.attention,
    }
  }
}

export function evaluate(w: Values, tokens: string[], expected: string, loops = 1) {
  return new Tape(w).run(tokens.map(tokenId), tokenId(expected), loops)
}

export function predict(w: Values, tokens: string[], loops = 1) {
  return new Tape(w).run(tokens.map(tokenId), 0, loops, false)
}

function initialWeights() {
  const w = vector(counts(m).total)
  function init(r: Region) {
    const t = r.tensor
    if (!t) return r.children.forEach(init)
    for (let i = 0; i < r.count; i++) {
      const bias = t.bias && (i + 1) % t.cols === 0
      w[r.start + i] = bias ? 0 : (noise(1526 + r.start + i) - 0.5) * 0.35
    }
    if (t.kind === 'norm1' || t.kind === 'norm2' || t.kind === 'final') {
      w.fill(1, r.start, r.start + t.cols)
      w.fill(0, r.start + t.cols, r.start + r.count)
    }
  }
  init(makePlate(m, 0))
  blocks.forEach(init)
  w.fill(1, norm.start, norm.start + m.width)
  return w
}

/** Each call processes only the new suffix. Cache entries are shared across
 * calls, but a fresh tape keeps the first prediction and its trace inspectable.
 * The caller starts a new decoder if the weights or recurrence depth change. */
export function decoder(w: Values, loops = 1) {
  const cache: KV[][] = []
  let context: number[] = []
  return (suffix: string[]) => {
    const step = new Tape(w)
    step.cache = cache
    const next = context.concat(suffix.map(tokenId))
    const result = step.run(next, 0, loops, false)
    context = next
    return result
  }
}

/** Learn word completions on device from fixed examples. Adam warms the model up;
 * the interactive trainer below uses simpler gradient descent so the update is inspectable. */
export function learn(steps = 540) {
  const w = initialWeights()
  const mean = vector(w.length),
    squares = vector(w.length)
  for (let step = 1; step <= steps; step++) {
    const example = examples[(step * 7) % examples.length]
    const second = step % 2 === 0
    const prompt = second ? [...example.prompt, example.reply[0]] : example.prompt
    const result = evaluate(w, prompt, example.reply[Number(second)])
    const rate = (0.012 * Math.sqrt(1 - 0.999 ** step)) / (1 - 0.9 ** step)
    for (let i = 0; i < w.length; i++) {
      const g = result.gradients[i]
      mean[i] = 0.9 * mean[i] + 0.1 * g
      squares[i] = 0.999 * squares[i] + 0.001 * g * g
      w[i] -= (rate * mean[i]) / (Math.sqrt(squares[i]) + 1e-8)
    }
  }
  return w
}

export function trainingStep(w: Values, before: Result, lr = 0.025) {
  let rate = lr
  for (let attempt = 0; attempt < 16; attempt++) {
    const next = w.map((a, i) => a - rate * before.gradients[i])
    const after = new Tape(next).run(before.inputs, before.target, before.loops)
    if (after.loss < before.loss) return { next, after, rate }
    rate /= 2
  }
  return { next: w.slice(), after: before, rate: 0 }
}
