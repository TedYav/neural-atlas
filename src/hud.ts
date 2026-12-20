import { type Region, isNorm } from './atlas.ts'
import { dataName, explanation, readout } from './guide.ts'
import { icon } from './icons.ts'
import { overviewLabels } from './labels.ts'
import { amount, clamp, full, magnification, short, smooth } from './math.ts'
import { activeSize, counts, models, type Model } from './models.ts'
import type { Lens, Stop } from './navigate.ts'
import { signed, type Contents } from './draw/details.ts'
import { countInView } from './scope.ts'
import { palettes } from './draw/color.ts'

export const el = (id: string) => document.getElementById(id)!
export const html = (id: string, content: string) => {
  const node = el(id)
  if (node.innerHTML !== content) node.innerHTML = content
}
export function text(id: string, value: string) {
  const node = el(id)
  if (node.textContent !== value) node.textContent = value
}

export function modelMenu(current: Model) {
  html(
    'model-list',
    `<h2>Choose a model</h2>` +
      models
        .map((m) => {
          const c = counts(m)
          return `<button data-model="${m.id}" aria-pressed="${current === m}"><span><b>${m.name}</b>
      <small>${m.maker} · ${m.layers} layers · ${m.experts > 1 ? `${m.active} of ${m.experts} experts` : 'Dense'}</small></span>
      <span class="model-count">${c.total < 10000 ? full(c.total) : amount(c.total)}</span>${current === m ? icon('check') : ''}</button>`
        })
        .join('') +
      `<button id="compare">${icon('focus')} Compare model sizes</button>`,
  )
}

export function displayMenu({ skin, labels, constellation }: Contents, moving: boolean) {
  html(
    'settings',
    `<h2>Display</h2>
   <div class="palettes">${palettes.map((p, i) => `<button data-skin="${i}" aria-pressed="${skin === i}"><span style="background:linear-gradient(to right,${p.colors.join(',')})"></span>${p.name}</button>`).join('')}</div>
   <div class="layouts" role="group" aria-label="Overview style">
     <button data-layout="sheets" aria-pressed="${!constellation}">Crystal sheets</button>
     <button data-layout="stars" aria-pressed="${constellation}">Constellation</button>
   </div>
   <p class="layout-note">${constellation ? 'A sample of paths through each block. Nearby experts form clusters in large models.' : 'One sheet per stage. Zoom in to see how each one works.'}</p>
   <button id="labels" role="switch" aria-checked="${labels}">Labels <span></span></button>
   <button id="movement" role="switch" aria-checked="${moving}">Ambient motion <span></span></button>
   <button id="ambient">${icon('screen')}Presentation mode ${icon('next')}</button>`,
  )
}

function crumb(s: Stop, i: number, m: Model) {
  const r = s.node
  const name = !r
    ? m.name
    : r.role === 'weight'
      ? r.title === 'Bias'
        ? 'Bias'
        : `Weight ${r.index + 1}`
      : r.title
  return `<button data-level="${i}">${name}</button>`
}

export function inspectText(r: Region) {
  const shared = r.tensor?.shared ? 'shared ' : ''
  if (r.role === 'weight') return `Parameter ${full(r.start + 1)}`
  return `${full(r.count)} ${shared}parameters`
}

export class Hud {
  private labels = ''
  private levelKey = ''
  private crumbKey = ''
  private autoKey = ''
  private weightKey = ''

  constructor(m: Model) {
    text('model-name', m.name)
    const c = counts(m)
    const count = m.experts > 1 ? `<b>${short(activeSize(m))}</b> active` : `<b>${m.heads}</b> heads per layer`
    html(
      'stats',
      `<span><button id="size-info" data-tip="Compare model sizes · C"><b>${c.total < 10000 ? full(c.total) : amount(c.total)}</b> parameters</button></span><span><b>${m.layers}</b> layers</span><span>${count}</span>`,
    )
    el('model').setAttribute('aria-label', `Choose model, currently ${m.name}`)
    el('identity').classList.toggle('imagined', m.data === 'hypothetical')
    el('demo-weight').hidden = m.data !== 'live'
    modelMenu(m)
    el('inspector').innerHTML =
      '<div class="trail"></div><output id="in-frame" aria-live="off"></output><div class="subject"></div><div class="equation-card"></div>'
  }

  update(lens: Lens, opts: Contents, cinematic: boolean, playback: boolean) {
    const { cam, model: m, view: v } = lens
    const z = cam.zoom
    const zoom = magnification(z)
    text('readout', zoom)
    const isHome = Math.abs(cam.x - (m.layers + 1) / 2) < 0.01 && Math.abs(cam.y) < 0.01 && z < 1.01
    const auto = lens.flight?.auto
    const paused = lens.flight?.pause !== undefined
    const k = auto
      ? paused
        ? 'Resume'
        : 'Pause'
      : lens.level === lens.stops.length - 1
        ? 'Zoom out'
        : 'Auto zoom'
    if (this.autoKey !== k) {
      this.autoKey = k
      html(
        'dive',
        icon(auto ? (paused ? 'play' : 'pause') : k === 'Zoom out' ? 'arrowUp' : 'dive') +
          `<span>${k}</span>`,
      )
      el('dive').setAttribute('aria-label', k === 'Zoom out' ? 'Auto zoom to whole model' : k)
    }
    ;(el('minus') as HTMLButtonElement).disabled = z <= 1.00001
    ;(el('plus') as HTMLButtonElement).disabled = z >= lens.last.cam.zoom * 1.799
    const key =
      isHome && opts.labels && !cinematic
        ? [v.w, v.h, m.id, opts.skin, opts.constellation, playback].join()
        : ''
    if (this.labels !== key) {
      this.labels = key
      html('annotations', key ? overviewLabels(m, v, lens.p, opts.skin, opts.constellation) : '')
    }
    if (!key && el('annotations').children.length) el('annotations').replaceChildren()
    const t = smooth(1.02, 1.45, z)
    const identity = el('identity')
    identity.hidden = t === 1 || cinematic
    identity.style.opacity = String(1 - t)
    el('gestures').hidden = !isHome || playback || cinematic || !opts.labels
    this.scale(lens)
    const panel = el('inspector')
    panel.hidden = t < 0.8 || cinematic
    if (panel.hidden) return
    const level = Math.max(lens.level, 1)
    const count = opts.labels ? countInView(lens) : undefined
    const scope = el('in-frame')
    scope.hidden = count === undefined
    if (count !== undefined)
      text('in-frame', full(count) + (count === 1 ? ' parameter in frame' : ' parameters in frame'))
    const current = lens.stops[level].node!
    const address = `${current.plate}-${current.role}-${current.start}-${opts.labels}-${playback}`
    if (this.crumbKey !== address) {
      this.crumbKey = address
      const trail = panel.querySelector<HTMLElement>('.trail')!
      const subject = panel.querySelector<HTMLElement>('.subject')!
      trail.innerHTML =
        lens.stops
          .slice(0, level + 1)
          .map((s, i) => crumb(s, i, m))
          .join(icon('next')) + `<button class="about" aria-label="Model details">${icon('info')}</button>`
      subject.hidden = !opts.labels || playback
      const what = current.role === 'weight' ? dataName(m) : inspectText(current)
      subject.innerHTML = `<span>${what}</span> ${explanation(m, current)}`
      text('status', `${current.title}, ${what}. ${explanation(m, current)}`)
    }
    const eq = panel.querySelector<HTMLElement>('.equation-card')!
    eq.hidden = current.role !== 'weight' || !opts.labels || playback
    if (!eq.hidden) {
      const tensor = current.tensor!
      const value = opts.value(tensor, current.start)
      const k = `${current.start}-${tensor.kind}-${value}`
      if (this.weightKey !== k) {
        this.weightKey = k
        const reading = opts.inspect?.(tensor, current.start) ?? { value }
        eq.innerHTML = readout(lens, reading)
      }
    }
  }

  private scale(lens: Lens) {
    const { stops, level, cam } = lens
    const key = stops.map((s) => s.label).join() + String(lens.view.w < 700)
    const n = stops.length - 1
    if (this.levelKey !== key) {
      this.levelKey = key
      html(
        'levels',
        stops
          .map((s, i) => {
            const label = lens.view.w < 700 && s.label === 'Feedforward' ? 'MLP' : s.label
            return `<button style="left:${(100 * i) / n}%" data-level="${i}">${label}</button>`
          })
          .join(''),
      )
    }
    const buttons = el('levels').children
    for (let i = 0; i <= n; i++) {
      const button = buttons[i]
      const current = i === level ? 'step' : 'false'
      if (button.getAttribute('aria-current') !== current) button.setAttribute('aria-current', current)
      button.classList.toggle('past', i < level)
    }
    const index = clamp(
      stops.findLastIndex((s) => cam.zoom >= s.cam.zoom),
      0,
      n - 1,
    )
    const a = stops[index].cam.zoom
    const b = stops[index + 1].cam.zoom
    const t = clamp(Math.log(cam.zoom / a) / Math.log(b / a))
    el('scale').style.setProperty('--progress', `${((index + t) / n) * 100}%`)
  }

  hint(lens: Lens, target?: Region, x = 0, y = 0, contents?: Contents) {
    const h = el('hint')
    h.hidden = !target
    if (!target) return
    const name =
      target.tensor && isNorm(target.tensor.kind) && target.role === 'weight'
        ? 'Normalization weight'
        : target.title
    const explain =
      target.role === 'attention' || target.role === 'feed' || target.role === 'expert'
        ? `<p>${explanation(lens.model, target)}</p>`
        : ''
    const scalar =
      target.role === 'weight' && contents ? contents.inspect?.(target.tensor!, target.start) : undefined
    const result = scalar ? ` · ${signed(scalar.value)}` : ''
    const product =
      scalar?.signal !== undefined
        ? `<p>Input ${signed(scalar.signal, 4)} → ${signed(scalar.signal * scalar.value, 6)}</p>`
        : ''
    html('hint', `<b>${name}${result}</b> <span>${inspectText(target)}</span>${explain}${product}`)
    h.style.left = `${clamp(x + 14, 10, lens.view.w - h.offsetWidth - 10)}px`
    h.style.top = `${y > lens.view.h - h.offsetHeight - 26 ? y - h.offsetHeight - 14 : y + 18}px`
  }
}
