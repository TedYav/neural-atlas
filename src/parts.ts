import type { Region } from './atlas.ts'
import { panelColor, share } from './draw/captions.ts'
import { colorAt, ink } from './draw/color.ts'
import { icon } from './icons.ts'
import { amount, full } from './math.ts'
import { blockAt, type Model } from './models.ts'
import type { Lens } from './navigate.ts'

type Measure = 'part' | 'shared' | 'block'

interface Part {
  name: string
  noun: string
  region: Region
  side: number
}

/** The interactive tiles leave room for navigation. Here the ratio of areas
 * is the actual ratio of trainable parameters, including subpixel shares. */
export function parts(m: Model, layer: Region, measure: Measure = 'part') {
  const [attention, feed] = layer.children
  const panels = measure === 'block'
  const a = panels ? attention : attention.children.find((n) => n.role === 'head')!
  const expert = feed.children.find((n) => n.role === (measure === 'shared' ? 'shared' : 'expert'))
  const b = panels ? feed : (expert ?? feed)
  const max = Math.max(a.count, b.count)
  function part(region: Region, name: string, noun: string): Part {
    return { region, name, noun, side: Math.sqrt(region.count / max) }
  }
  const left = panels
    ? part(a, a.title, 'the attention panel')
    : m.kv !== m.heads
      ? part(a, 'Head · query', 'the query in one head')
      : part(a, 'One head', 'one head')
  const right =
    b === feed
      ? part(b, b.title, 'the ' + b.title.toLowerCase() + ' panel')
      : b.role === 'shared'
        ? part(b, 'Shared expert', 'one shared expert')
        : m.kimi
          ? part(b, 'Routed expert', 'one routed expert')
          : part(b, 'One expert', 'one expert')
  const ratio = max / Math.min(a.count, b.count)
  const factor = (ratio > 1000 ? amount(ratio) : Number(ratio.toFixed(ratio < 10 ? 2 : 1))) + '×'
  return { left, right, factor }
}

function colors(lens: Lens, skin: number) {
  const c = colorAt(skin, lens.path[0].plate / (lens.model.layers + 1))
  return [ink(panelColor(c, skin, false)), ink(panelColor(c, skin, true))]
}
const initial = (lens: Lens) => (lens.stops[lens.level].node?.role === 'shared' ? 'shared' : 'part')

export function partButton(lens: Lens, skin: number) {
  const { left, right, factor } = parts(lens.model, lens.path[0], initial(lens))
  const tones = colors(lens, skin)
  const group = (part: Part, i: number) => `<span class="part" style="--part:${tones[i]}">
    <i style="--side:${part.side}"></i>
    <span>${part.name}<b>${amount(part.region.count)}</b></span></span>`
  return group(left, 0) + group(right, 1) + `<strong>${factor}</strong>` + icon('next')
}

export function showParts(dialog: HTMLDialogElement, lens: Lens, skin: number) {
  const layer = lens.path[0]
  const m = lens.model
  const block = blockAt(m, layer.plate)
  const tones = colors(lens, skin)
  const note =
    m.kv !== m.heads
      ? 'The head square counts the query weights. Several heads share keys and values.'
      : 'The head square includes its query, key and value projections. The panel also includes projections shared across heads.'
  dialog.innerHTML = `<section class="part-dialog">
    <button class="close" aria-label="Close comparison">${icon('close')}</button>
    <p class="eyebrow">${m.name} · ${layer.title}</p>
    <h2>Compare parameter counts</h2>
    <div class="layouts" role="group" aria-label="What to compare">
      <button data-compare="part">${block.shared ? 'Routed' : block.routed ? 'Head & expert' : 'Head & feedforward'}</button>
      ${block.shared ? '<button data-compare="shared">Shared</button>' : ''}
      <button data-compare="block">Whole panels</button>
    </div>
    <div id="part-graph"></div>
    <p class="ratio-explainer" aria-live="polite"></p>
    <p class="basis"></p>
  </section>`
  dialog.setAttribute('aria-label', 'Compare parts of this block')
  const tabs = dialog.querySelectorAll<HTMLButtonElement>('[data-compare]')
  function render(measure: Measure) {
    const { left, right, factor } = parts(m, layer, measure)
    for (const button of tabs) button.setAttribute('aria-pressed', String(measure === button.dataset.compare))
    dialog.querySelector('#part-graph')!.innerHTML = [left, right]
      .map(
        ({ name, side, region }, i) =>
          `<div class="part-column" style="--part:${tones[i]}">
        <div class="part-plot"><i style="--side:${side}"></i></div>
        <strong>${name}</strong><b>${full(region.count)}</b>
        <span>${share(region.count, layer.count)} of block</span>
      </div>`,
      )
      .join('')
    const [larger, smaller] = left.region.count > right.region.count ? [left, right] : [right, left]
    const a = larger.noun
    dialog.querySelector('.ratio-explainer')!.textContent =
      left.region.count === right.region.count
        ? 'These two parts have the same number of parameters.'
        : `${a[0].toUpperCase() + a.slice(1)} has ${factor} as many parameters as ${smaller.noun}.`
    dialog.querySelector('.basis')!.textContent =
      'Square area is proportional to parameter count. The map enlarges small parts for inspection. ' +
      (measure === 'block' ? 'Each panel includes its input normalization.' : note)
  }
  for (const b of tabs) b.onclick = () => render(b.dataset.compare as Measure)
  render(initial(lens))
  dialog.showModal()
  dialog.scrollTop = 0
}
