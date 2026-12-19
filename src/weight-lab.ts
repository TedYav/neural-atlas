import { into, isEmbedding, isNorm, type Path, type Region } from './atlas.ts'
import { signed } from './draw/details.ts'
import type { Lab } from './experiment.ts'
import { icon } from './icons.ts'
import { full } from './math.ts'
import { vocabulary } from './models.ts'
import type { Lens } from './navigate.ts'
import { examples, predict, tensorKey, tokenId, type Result } from './pocket.ts'

/** Pick the output entry with the largest local influence on a familiar token's score. */
export function exampleWeight(lens: Lens, lab: Lab): Path {
  const output = lens.plate(lens.model.layers + 1)
  const logits = output.children[1]
  const row = tokenId(examples[lab.example].reply[0])
  const features = lab.active!.trace.get(tensorKey(logits.tensor!))!.input
  let index = 0
  for (let i = 1; i < features.length; i++) if (Math.abs(features[i]) > Math.abs(features[index])) index = i
  return [output, ...into(logits, row, index)]
}

const percent = (p: number) => (100 * p).toFixed(2) + '%'
const sumTitle = (r: Region) => (r.tensor!.kind === 'logits' ? 'Token score' : 'Full row sum')

export class WeightTrial {
  r: Region
  initial: number
  baseline: Result
  current: Result
  prompt: string[]
  target: number
  private copy: Float64Array
  constructor(lab: Lab, r: Region) {
    this.r = r
    this.copy = lab.weights!.slice()
    this.initial = this.copy[r.start]
    this.baseline = this.current = lab.active!
    this.prompt = examples[lab.example].prompt
    this.target = tokenId(examples[lab.example].reply[0])
  }

  set(value: number) {
    this.copy[this.r.start] = value
    this.current = predict(this.copy, this.prompt, this.baseline.loops)
  }

  get value() {
    return this.copy[this.r.start]
  }

  get distribution() {
    // Keep the three baseline leaders in a stable order while the slider moves.
    const ids = Array.from(this.baseline.probabilities.keys())
    ids.sort((a, b) => this.baseline.probabilities[b] - this.baseline.probabilities[a])
    const winner = this.current.probabilities.indexOf(Math.max(...this.current.probabilities))
    const shown = [...new Set([this.target, ...ids.slice(0, 3)])].slice(0, 3)
    if (!shown.includes(winner)) shown[shown.length - 1] = winner
    return shown.map((i) => ({
      token: vocabulary[i],
      i,
      value: this.current.probabilities[i],
      initial: this.baseline.probabilities[i],
      winner: i === winner,
    }))
  }

  get calculation() {
    const r = this.r
    const t = r.tensor!
    const column = (r.start - t.start) % t.cols
    const row = Math.floor((r.start - t.start) / t.cols)
    const a = this.current.trace.get(tensorKey(t))!
    if (isEmbedding(t.kind)) {
      const label = t.kind === 'tokens' ? `“${vocabulary[row]}”` : `Position ${row + 1}`
      return { label, value: this.value, feature: column + 1 }
    }
    if (isNorm(t.kind)) {
      const gain = row === 0
      return {
        input: gain ? a.input[column] : 1,
        value: this.value,
        sum: a.output[column],
        parts: [],
        label: gain ? 'Gain' : 'Offset',
      }
    }
    const parts = Array.from({ length: t.cols }, (_, i) => {
      const bias = t.bias && i + 1 === t.cols
      return {
        input: bias ? 1 : a.input[i],
        weight: this.copy[t.start + row * t.cols + i],
        label: bias ? 'Bias' : String(i + 1),
        picked: i === column,
      }
    })
    return { input: parts[column].input, value: this.value, sum: a.output[row], parts, label: sumTitle(r) }
  }
}

function equation(trial: WeightTrial) {
  const calc = trial.calculation
  if (calc.input === undefined)
    return `<div>Entry ${calc.feature} · ${calc.label} <b>${signed(calc.value)}</b></div>`
  return `<div class="equation"><span class="term"><small>Input</small>${signed(calc.input)}</span>
      <span>×</span><span class="term"><small>Weight</small><strong class="value ${trial.value < 0 ? 'minus' : ''}">${signed(trial.value)}</strong></span>
      <span>=</span><span class="term"><small>Contribution</small>${signed(calc.input * trial.value)}</span></div>
    <div class="address">${isNorm(trial.r.tensor!.kind) ? 'Normalized feature' : calc.label} · ${signed(calc.sum!, 6)}</div>`
}

function rowTable(trial: WeightTrial) {
  const { parts } = trial.calculation
  if (!parts?.length) return ''
  return `<table><thead><tr><th>Term</th><th>Input</th><th>Weight</th><th>Product</th></tr></thead>
    <tbody>${parts.map((p) => `<tr${p.picked ? ' class="picked"' : ''}><td>${p.label}</td><td>${signed(p.input, 4)}</td><td>${signed(p.weight, 4)}</td><td>${signed(p.input * p.weight, 5)}</td></tr>`).join('')}</tbody></table>`
}

export function openTrial(dialog: HTMLDialogElement, lab: Lab, path: Path) {
  const r = path.at(-1)!
  const trial = new WeightTrial(lab, r)
  const linear = !isEmbedding(r.tensor!.kind) && !isNorm(r.tensor!.kind)
  const size = Math.max(1.25, Math.ceil(Math.abs(trial.initial) + 0.5))
  const loc = path
    .filter((n) => !['attention', 'feed'].includes(n.role))
    .map((n) => (n.role === 'weight' && n.title === 'Weight' ? 'Weight ' + (n.index + 1) : n.title))
    .join(' · ')
  const sentence = trial.prompt.join(' ')
  const row = path.at(-2)!.index
  const target = r.tensor!.kind === 'logits' ? `This row scores “${vocabulary[row]}”. ` : ''
  dialog.setAttribute('aria-label', 'Experiment with one weight')
  dialog.innerHTML = `<button class="close" aria-label="Close">${icon('close')}</button>
    <p class="eyebrow">Pocket GPT · Live experiment</p>
    <h2>Change one weight</h2>
    <p>${target}Drag the slider to run the model again. Closing this window restores the original weight.</p>
    <div class="trial">
      <div class="location">${loc} · #${full(r.start + 1)} overall</div>
      <div id="effect"></div>
      <input type="range" id="dial" aria-label="Weight" min="${-size}" max="${size}" value="${trial.initial}" step="any">
      <div class="dial-scale"><span>−${size}</span><button id="original">Reset · ${signed(trial.initial, 5)}</button><span>+${size}</span></div>
    </div>
    <div class="trial-prompt"><span>${sentence}</span>${icon('right')} <strong id="winner"></strong></div>
    <div id="distribution"></div>
    <p class="trial-note">White marks show the original probabilities. The longest bar wins.</p>
    ${linear ? '<details class="terms"><summary>See every multiplication in this row</summary><div id="terms"></div></details>' : ''}`
  const range = dialog.querySelector<HTMLInputElement>('#dial')!
  const distribution = dialog.querySelector<HTMLElement>('#distribution')!
  const terms = dialog.querySelector<HTMLElement>('#terms')
  function update() {
    const rows = trial.distribution
    dialog.querySelector('#effect')!.innerHTML = equation(trial)
    dialog.querySelector('#winner')!.textContent = rows.find((p) => p.winner)!.token
    distribution.innerHTML = rows
      .map(
        (p) => `<div class="bar ${p.winner ? 'winner' : ''}"><span>${p.token}</span>
      <i><u style="width:${100 * p.value}%"></u><em style="left:${100 * p.initial}%"></em></i><b>${percent(p.value)}</b></div>`,
      )
      .join('')
    if (terms) terms.innerHTML = rowTable(trial)
    range.setAttribute('aria-valuetext', signed(trial.value, 6))
  }
  range.oninput = () => {
    trial.set(+range.value)
    update()
  }
  dialog.querySelector<HTMLButtonElement>('#original')!.onclick = () => {
    range.value = String(trial.initial)
    trial.set(trial.initial)
    update()
  }
  update()
  dialog.showModal()
}
