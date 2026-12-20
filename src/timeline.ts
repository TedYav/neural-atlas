import { into, type Path } from './atlas.ts'
import { type Experiment } from './experiment.ts'
import { clamp, full, lerp, short, smooth } from './math.ts'
import { counts, helloWork } from './models.ts'
import { interpolate, scaleStops, type Lens } from './navigate.ts'
import { home, type Camera } from './view.ts'

type Diagram =
  | 'scale'
  | 'prompt'
  | 'vector'
  | 'attention'
  | 'multiply'
  | 'matrix'
  | 'expert'
  | 'cache'
  | 'distribution'
  | 'reply'
  | 'loss'
  | 'gradient'
  | 'update'
  | 'result'
  | 'loop'
export interface Beat {
  at: number
  title: string
  caption: string
  diagram: Diagram
}
const beat = (at: number, title: string, caption: string, diagram: Diagram): Beat => ({
  at,
  title,
  caption,
  diagram,
})

function hello(e: Experiment): Beat[] {
  const m = e.model
  const c = counts(m)
  const value = e.focus.tensor!
  return [
    beat(
      0,
      'You type “hello”',
      `Let’s follow one word through a network of ${full(c.total)} learned numbers.`,
      'scale',
    ),
    beat(
      4.6,
      'A word becomes numbers',
      `A piece of text is called a token. Looking up “hello” gives us ${full(m.width)} numbers.`,
      'vector',
    ),
    beat(
      9.6,
      'Pass the signal along',
      `The light is our signal. Each of the ${m.layers} transformer blocks adds to it, in order.`,
      'cache',
    ),
    beat(
      14.7,
      `${m.heads} attention heads at once`,
      'Each head can look back at earlier words. For now, “hello” can only look at itself.',
      'attention',
    ),
    beat(
      20,
      'What gets passed on?',
      'Queries match keys to choose what to read. Values carry the information.',
      'matrix',
    ),
    beat(
      24.5,
      'Inside one neuron',
      `Multiply ${full(value.cols - Number(value.bias))} ${m.kimi ? 'compressed ' : ''}inputs by their weights. Add up the products${value.bias ? ' and a bias' : ''}.`,
      'matrix',
    ),
    beat(
      28.5,
      'One tiny multiplication',
      'One weight scales a single input. A negative weight also flips its sign.',
      'multiply',
    ),
    beat(
      34.2,
      'Pull back',
      `This attention panel has ${full(e.path[1].count)} learned numbers, including normalization. That was one of them.`,
      'scale',
    ),
    m.experts > 1
      ? beat(
          38.3,
          'Choose a few experts',
          `A router picks ${m.active} of ${m.experts} experts.${m.kimi ? ` Another ${m.kimi.shared === 1 ? 'expert always runs' : 'two experts always run'}.` : ' The block adds their combined result to the signal.'}`,
          'expert',
        )
      : beat(
          38.3,
          'Keep the original signal',
          `A feedforward network tests for patterns. The residual path adds the original signal back.`,
          'cache',
        ),
    beat(
      43.1,
      'Score every possibility',
      `A final normalization rescales the signal. The output layer scores all ${full(m.vocab)} possible tokens.`,
      'distribution',
    ),
    beat(
      48.1,
      'Pick the first reply token',
      'Softmax turns scores into probabilities. For this example, we choose “Hi”.',
      'distribution',
    ),
    beat(
      52,
      'One more trip',
      m.kimi?.hybrid
        ? 'Some blocks carry a running memory, others look up “hello” in a cache. Our next choice is “!”.'
        : '“Hi” can look back at “hello” using saved keys and values. The next choice is “!”.',
      'attention',
    ),
    beat(
      56.7,
      'Hi!',
      `Two reply tokens. ${full(helloWork(m))} multiplications in the ${m.kimi ? 'text projections' : 'matrices alone'}. Every weight stayed put.`,
      'reply',
    ),
  ]
}

function inference(e: Experiment) {
  const m = e.model
  const p = e.passes[0]
  const last = p.context.at(-1)!
  const dense = m.experts === 1
  return [
    beat(
      0,
      'Read the prompt',
      `Split the text into tokens. Follow “${last}”, the last one, as the network predicts what comes next.`,
      'prompt',
    ),
    beat(
      2.2,
      'Look up an embedding',
      `Each token starts as a row of ${full(m.width)} numbers. These activations change with the input. The learned weights stay fixed.`,
      'vector',
    ),
    beat(
      4.4,
      'Gather context',
      `Each of the ${m.heads} heads can look at the current and earlier tokens. They work in parallel, then combine their findings.`,
      'attention',
    ),
    dense
      ? beat(
          7.2,
          'Find patterns',
          'The feedforward network expands the signal, applies a nonlinear function and condenses it. A residual path adds the result back.',
          'matrix',
        )
      : beat(
          7.2,
          'Route to experts',
          `A router chooses ${m.active} of ${m.experts} experts at this block.${m.kimi ? ` They work alongside ${m.kimi.shared} always-on expert${m.kimi.shared === 1 ? '' : 's'}.` : ' The rest stay idle.'} Their answers are blended.`,
          'expert',
        ),
    e.loops > 1
      ? beat(
          10,
          'Reuse the same blocks',
          `This experiment visits the same ${m.layers} blocks ${e.loops} times. That’s ${m.layers * e.loops} block computations with the same ${full(counts(m).total)} parameters.`,
          'loop',
        )
      : beat(
          10,
          m.kimi?.hybrid ? 'Carry context forward' : 'Save keys and values',
          m.kimi?.hybrid
            ? '69 blocks update a running memory in place. The other 24 index saved keys and values to find relevant tokens.'
            : m.kimi
              ? 'Each block saves a compressed record of earlier tokens. Later steps use that record to recover keys and values.'
              : 'Each successive block keeps a pair of lists for later tokens to look back at. This temporary memory is the KV cache.',
          'cache',
        ),
    beat(
      12.3,
      'Turn scores into probabilities',
      `A final normalization rescales the signal. The language model head scores ${full(m.vocab)} tokens. Softmax turns those scores into probabilities.`,
      'distribution',
    ),
    beat(
      15,
      `Choose “${p.selected}”`,
      e.sampling
        ? 'We drew from the top three tokens. Each chance is proportional to the length of its bar.'
        : 'Here we take the most likely token. At the end you can try sampling instead.',
      'distribution',
    ),
    beat(
      17,
      'Feed the new token back',
      `“${p.selected}” takes its own trip through the blocks. ${m.kimi?.hybrid ? 'It updates the gold states and adds one slot to each sparse cache.' : 'The keys and values from the prompt are already waiting.'}`,
      'cache',
    ),
    beat(
      19.4,
      'Look back one token further',
      m.kimi?.hybrid
        ? 'Here in a sparse block, an index picks positions to read. Each head chooses its own blend of their values.'
        : 'The new query can use the whole prefix. Each attention head chooses its own blend of the cached values.',
      'attention',
    ),
    beat(
      21.8,
      'Predict again',
      'Compute a fresh distribution over the same vocabulary. The input changed, so a different token can come out on top.',
      'distribution',
    ),
    beat(
      24,
      'Two tokens later',
      e.sampling
        ? 'A fresh draw can repeat a choice or give a different reply. The learned weights stay fixed.'
        : 'The reply grows one token at a time. Try sampling from the top three options with the same weights.',
      'reply',
    ),
  ]
}

function training(e: Experiment): Beat[] {
  return [
    beat(
      0,
      'Start with an example',
      `This time the next token is known. We want “${e.target}” to follow “${e.pass.context.join(' ')}”.`,
      'prompt',
    ),
    beat(
      2.4,
      'Make a prediction',
      'The forward pass runs just like inference. It uses the current weights to assign a probability to every possible answer.',
      'distribution',
    ),
    beat(
      6.5,
      'Measure the surprise',
      `Loss is −log of the probability assigned to “${e.target}”. The less likely the correct answer seemed, the larger the loss.`,
      'loss',
    ),
    beat(
      9.2,
      'Backpropagation',
      'Follow the pink pulse backward. The chain rule tells each weight how a small change in it would affect the loss.',
      'gradient',
    ),
    beat(
      13.4,
      'Read one gradient',
      'A positive gradient means increasing this weight would raise the loss locally. A negative one points the other way.',
      'gradient',
    ),
    beat(
      16.4,
      'Adjust the weights',
      'Subtract the learning rate times each gradient. Now the stored numbers themselves change. Watch this one move.',
      'update',
    ),
    beat(
      19.4,
      'Try the example again',
      'Run the same input with the updated weights. A smaller loss means the model assigned more probability to this answer.',
      'result',
    ),
  ]
}

type Position = 'home' | 'input' | 'layer' | 'head' | 'matrix' | 'unit' | 'weight' | 'output' | 'feed'
type Key = [number, Position]
const tourCamera: Key[] = [
  [0, 'home'],
  [3.8, 'home'],
  [6.9, 'input'],
  [8.5, 'input'],
  [11.5, 'home'],
  [12.9, 'home'],
  [16, 'layer'],
  [18.2, 'layer'],
  [20.6, 'head'],
  [22.1, 'head'],
  [23.8, 'matrix'],
  [24.5, 'matrix'],
  [26.8, 'unit'],
  [27.6, 'unit'],
  [30.4, 'weight'],
  [33.8, 'weight'],
  [38.4, 'layer'],
  [41, 'layer'],
  [43.5, 'home'],
  [44.4, 'home'],
  [46.4, 'output'],
  [48, 'output'],
  [50.2, 'home'],
  [60, 'home'],
]
const inferenceCamera: Key[] = [
  [0, 'home'],
  [1.3, 'home'],
  [3.1, 'input'],
  [3.7, 'input'],
  [4.9, 'home'],
  [6.1, 'layer'],
  [7.8, 'layer'],
  [8.7, 'feed'],
  [9.6, 'feed'],
  [11.7, 'home'],
  [17.6, 'home'],
  [19.7, 'layer'],
  [20.6, 'layer'],
  [22.5, 'home'],
  [26, 'home'],
]
const trainingCamera: Key[] = [
  [0, 'home'],
  [11.1, 'home'],
  [13.1, 'layer'],
  [15.9, 'weight'],
  [18.9, 'weight'],
  [22.6, 'home'],
  [24, 'home'],
]

/** Map an unrolled journey to a fixed set of shared layers. A return edge
 * joins the last block to the first, skipping embeddings and vocabulary. */
function recurrent(progress: number, layers: number, loops: number) {
  const span = layers + 3
  const entry = 2
  const exit = layers + 1
  const back = 1.25
  let x = progress * (span + (loops - 1) * (exit - entry + back))
  for (let visit = 1; visit < loops; visit++) {
    if (x < exit) return { pulse: x / span, repeat: visit, returning: undefined }
    if (x < exit + back) return { pulse: exit / span, repeat: visit, returning: (x - exit) / back }
    x -= exit - entry + back
  }
  return { pulse: clamp(x / span), repeat: loops, returning: undefined }
}

/** Sample camera, flow direction and captions from one shared clock. Seeking
 * backward yields the same scene without replaying side effects. */
export class Timeline {
  e: Experiment
  duration: number
  beats: Beat[]
  time = 0
  speed = 1
  playing = true
  follow: boolean
  private frames: Key[]

  constructor(e: Experiment) {
    this.e = e
    this.follow = e.mode !== 'inference'
    this.duration = e.mode === 'hello' ? 60 : e.mode === 'training' ? 24 : 26
    this.beats = e.mode === 'hello' ? hello(e) : e.mode === 'training' ? training(e) : inference(e)
    this.frames = e.mode === 'hello' ? tourCamera : e.mode === 'training' ? trainingCamera : inferenceCamera
  }
  get index() {
    return this.beats.findLastIndex((b) => b.at <= this.time)
  }
  get beat() {
    return this.beats[this.index]
  }
  get done() {
    return this.time >= this.duration
  }

  seek(time: number) {
    this.time = clamp(time, 0, this.duration)
    const { e, time: t } = this
    e.token = e.mode === 'training' ? 0 : Number(t >= (e.mode === 'hello' ? 52 : 17))
    e.update = e.mode === 'training' ? smooth(16.4, 19.3, t) : 0
    e.visit = this.motion.repeat
    if (this.done) this.playing = false
  }
  advance(delta: number) {
    if (!this.playing) return
    this.seek(this.time + Math.max(0, delta) * this.speed)
    if (this.done) this.e.commit()
  }
  toggle() {
    if (this.done) this.seek(0)
    this.playing = !this.playing
  }

  get revealed() {
    if (this.e.mode === 'training') return 0
    if (this.e.mode === 'hello') return Number(this.time >= 49.4) + Number(this.time >= 56.7)
    return Number(this.time >= 15) + Number(this.time >= 24)
  }

  get motion() {
    const { time: t, e } = this
    const m = e.model
    const lo = 1 / (m.layers + 3)
    const block = (e.block + 1) * lo
    let pulse = 0
    let reverse = false
    let repeat = 1
    let returning: number | undefined
    if (e.mode === 'training') {
      reverse = t >= 9.2 && t < 16.4
      if (t < 9.2) pulse = clamp((t - 0.6) / 5.9)
      else if (t < 16.4) pulse = 1 - clamp((t - 9.2) / 7.2)
      else if (t < 19.4) pulse = -1
      else pulse = clamp((t - 19.4) / 3.6)
      if (pulse >= 0 && e.loops > 1) {
        const journey = recurrent(pulse, m.layers, e.loops)
        pulse = journey.pulse
        repeat = journey.repeat
        returning = journey.returning
      }
    } else if (e.mode === 'hello') {
      if (t < 9.6) pulse = lerp(0, lo, clamp((t - 1) / 6))
      else if (t < 14.7) pulse = lerp(lo, block, clamp((t - 9.6) / 5.1))
      else if (t < 41) pulse = block + clamp((t - 14.7) / 26.3) * lo
      else if (t < 52) pulse = lerp(block + lo, 1, clamp((t - 41) / 6.9))
      else pulse = clamp((t - 52) / 4.65)
    } else {
      const k = t < 17 ? t : ((t - 17) * 14) / 7
      if (k < 4.4) pulse = lerp(0, block, k / 4.4)
      else if (k < 10) pulse = block + (lo * (k - 4.4)) / 5.6
      else if (e.loops > 1 && k < 12.35) {
        const turn = ((k - 10) / 2.35) * (e.loops - 1)
        const frac = turn % 1
        if (frac < 0.35) returning = frac / 0.35
        repeat = Math.min(e.loops, Math.floor(turn) + (returning === undefined ? 2 : 1))
        pulse = returning === undefined ? lerp(2 * lo, 1 - 2 * lo, (frac - 0.35) / 0.65) : 1 - 2 * lo
      } else {
        repeat = e.loops
        pulse =
          e.loops > 1
            ? lerp(1 - 2 * lo, 1, clamp((k - 12.35) / 1.5))
            : lerp(block + lo, 1, clamp((k - 10) / 3.6))
      }
    }
    const showResult = this.revealed > e.token
    const token =
      e.mode === 'training' && pulse >= 0.999
        ? e.target
        : showResult
          ? e.pass.selected
          : e.pass.context.at(-1)!
    const pin = e.mode === 'hello' ? t > 18.5 && t < 39 : e.mode === 'training' && t > 11 && t < 20
    return {
      pulse,
      reverse,
      repeat,
      returning,
      update: e.update,
      loops: e.loops,
      token,
      slots: e.pass.context.length,
      pin,
      cache: e.mode !== 'training',
    }
  }

  camera(lens: Lens) {
    const { e, frames, time } = this
    const m = e.model,
      v = lens.view
    const base = home(m)
    const stops = scaleStops(m, v, e.path)
    const layer = stops[1].cam
    const at = (pos: Position): Camera => {
      if (pos === 'home') return base
      if (pos === 'input' || pos === 'output')
        return { x: pos === 'input' ? 0 : m.layers + 1, y: 0, zoom: layer.zoom }
      if (pos === 'feed') return { x: layer.x + 0.21, y: 0, zoom: layer.zoom * 1.31 }
      const s = stops.find((b) => b.node?.role === pos || (pos === 'head' && b.node?.role === 'kv'))
      return s?.cam ?? layer
    }
    const i = Math.max(
      0,
      frames.findLastIndex(([start]) => start <= time),
    )
    const [start, here] = frames[i]
    const [end, there] = frames[i + 1] ?? frames[i]
    const t = start === end ? 0 : clamp((time - start) / (end - start))
    return interpolate(at(here), at(there), smooth(0, 1, t))
  }
}

/** A slow, uninterrupted dive and return between different layers for the
 * controls-hidden presentation. The outward leg uses the same weight. */
export function drift(lens: Lens, seconds: number) {
  const t = seconds % 72
  const cycle = Math.floor(seconds / 72)
  const m = lens.model
  const plate = lens.plate(1 + ((Math.floor(m.layers * 0.45) + cycle * 5) % m.layers))
  const path: Path = [plate, ...into(plate.children[cycle % 2])]
  const stops = scaleStops(m, lens.view, path)
  const near = stops.at(-1)!.cam
  const k = t < 7 ? 0 : t < 34 ? smooth(7, 34, t) : t < 42 ? 1 : 1 - smooth(42, 70, t)
  return { cam: interpolate(home(m), near, k), path }
}

export function describeScale(e: Experiment) {
  const n = counts(e.model).total
  return n > 10000 ? short(n, 2) : full(n)
}
