import { leaf } from './location.ts'
import { partButton } from './parts.ts'
import { type Region, isNorm } from './atlas.ts'
import { dataName, explanation, readout } from './guide.ts'
import { icon } from './icons.ts'
import { overviewLabels } from './labels.ts'
import { amount, clamp, full, magnification, short, smooth } from './math.ts'
import { activeSize, counts, models, type Model } from './models.ts'
import { type Lens, classify } from './navigate.ts'
import { signed, type Contents } from './draw/details.ts'
import { countInView } from './scope.ts'
import { palettes, colorAt, ink } from './draw/color.ts'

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
    `<h2>Choose a model <span>${models.length} models · by size</span></h2>
      <div class="model-choices" style="--rows:${Math.ceil(models.length / 2)}">` +
      models
        .map((m) => {
          const c = counts(m)
          return `<button data-model="${m.id}" aria-pressed="${current === m}"><span><b>${m.name}</b>
      <small>${m.maker} · ${m.layers} layers · ${m.experts > 1 ? `${m.active} of ${m.experts} ${m.kimi ? 'routed' : 'experts'}` : 'Dense'}</small></span>
      <span class="model-count">${c.total < 10000 ? full(c.total) : amount(c.total)}</span>${current === m ? icon('check') : ''}</button>`
        })
        .join('') +
      `</div><button id="compare">${icon('focus')} Compare model sizes</button>`,
  )
}

export function displayMenu({ skin, labels, layout }: Contents, moving: boolean) {
  html(
    'settings',
    `<h2>Display</h2>
   <div class="palettes">${palettes.map((p, i) => `<button data-skin="${i}" aria-pressed="${skin === i}"><span style="background:linear-gradient(to right,${p.colors.join(',')})"></span>${p.name}</button>`).join('')}</div>
   <div class="layouts" role="group" aria-label="Network style">
     <button data-layout="sheets" aria-pressed="${layout === 'sheets'}">Crystal</button>
     <button data-layout="stars" aria-pressed="${layout === 'stars'}">Constellation</button>
     <button data-layout="starfield" aria-pressed="${layout === 'starfield'}">Starfield</button>
   </div>
   <p class="layout-note">${layout === 'starfield' ? 'Follow luminous paths at every scale. During playback the active paths light up.' : layout === 'stars' ? 'A sample of paths through each block. Nearby experts form clusters in large models.' : 'One sheet per stage. Zoom in to see how each one works.'}</p>
   <button id="labels" role="switch" aria-checked="${labels}">Labels <span></span></button>
   <button id="movement" role="switch" aria-checked="${moving}">Ambient motion <span></span></button>
   <button id="ambient">${icon('screen')}Presentation mode ${icon('next')}</button>`,
  )
}

/** Keep one shared prefix in the pinned trail. Each visible code sits
 * directly above the plain-language word that decodes it. */
function addressTrail(lens: Lens, level: number, previous: string) {
  const current = lens.stops[level].node!
  const pieces = current.address.split(':')
  const old = previous.split(':')
  const changed = pieces.findIndex((s, i) => old[i] !== s)
  let segment = 0
  const crumbs = lens.stops.slice(1, level + 1).flatMap(({ node }, i) => {
    if (!node) return []
    const key = leaf(node)
    // A and F stand for the two whole panels. At a deeper address their
    // distinct child types already identify which half contains the focus.
    if ((node.role === 'attention' || node.role === 'feed') && node !== current) return []
    const title =
      node.role === 'layer'
        ? 'Block'
        : node.role === 'expert'
          ? 'Expert'
          : node.role === 'head'
            ? 'Head'
            : node.role === 'kv'
              ? 'KV pair'
              : node.role === 'shared'
                ? 'Shared'
                : node.role === 'weight' || node.role === 'matrix'
                  ? node.title
                  : classify(node)
    const animate = segment === changed && previous && !lens.flight
    segment++
    return [
      `<button class="segment${animate ? ' tick' : ''}" data-level="${i + 1}" title="${node.title} · ${node.address}"
      aria-label="${node.title}, address ${node.address}"><b>${key}</b><small>${title}</small></button>`,
    ]
  })
  return `<button class="model-crumb" data-level="0">${lens.model.name}</button>
    <div class="coordinates">${crumbs.join('<span aria-hidden="true">:</span>')}</div>
    <button id="share-place" aria-label="Copy link to ${current.address}" data-tip="Copy link to this spot">${icon('chain')}</button>
    <button class="about" aria-label="Model details">${icon('info')}</button>`
}

export function inspectText(r: Region) {
  const shared = r.tensor?.shared ? 'shared ' : ''
  if (r.role === 'weight') return `Parameter ${full(r.start + 1)}`
  return `${full(r.count)} ${shared}parameters`
}

export class Hud {
  private labels = ''
  private partKey = ''
  private levelKey = ''
  private crumbKey = ''
  private autoKey = ''
  private weightKey = ''

  constructor(m: Model) {
    text('model-name', m.name)
    const c = counts(m)
    const count =
      m.experts > 1 ? `<b>${short(activeSize(m))}</b> active` : `<b>${m.heads}</b> heads per layer`
    html(
      'stats',
      `<span><button id="size-info" data-tip="Compare model sizes · C"><b>${c.total < 10000 ? full(c.total) : amount(c.total)}</b> parameters</button></span><span><b>${m.layers}</b> layers</span><span>${count}</span>`,
    )
    el('model').setAttribute('aria-label', `Choose model, currently ${m.name}`)
    el('identity').classList.toggle('imagined', m.data === 'hypothetical')
    el('demo-weight').hidden = m.data !== 'live'
    modelMenu(m)
    el('inspector').innerHTML =
      '<div class="trail"></div><output id="in-frame" aria-live="off"></output><div class="subject"></div><button id="part-scale" aria-label="Compare parts of this block" hidden></button><div class="equation-card"></div>'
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
      isHome && opts.labels && !cinematic && !opts.orbit
        ? [v.w, v.h, m.id, opts.skin, opts.layout, playback].join()
        : ''
    if (this.labels !== key) {
      this.labels = key
      html('annotations', key ? overviewLabels(m, v, lens.p, opts.skin, opts.layout) : '')
    }
    if (!key && el('annotations').children.length) el('annotations').replaceChildren()
    const t = smooth(1.02, 1.45, z)
    const identity = el('identity')
    identity.hidden = t === 1 || cinematic
    identity.style.opacity = String(1 - t)
    el('gestures').hidden = !isHome || playback || cinematic || !opts.labels || !!opts.orbit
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
    const address = current.address
    const trail = panel.querySelector<HTMLElement>('.trail')!
    const subject = panel.querySelector<HTMLElement>('.subject')!
    const actions = el('part-scale')
    const root = lens.path[0]
    const relevant =
      root.role === 'layer' &&
      ['layer', 'attention', 'feed', 'head', 'expert', 'shared', 'kv'].includes(current.role)
    actions.hidden = !opts.labels || !relevant || z < lens.p.layerZoom * 0.62
    const partKey = [root.address, opts.skin, current.role === 'shared'].join()
    if (!actions.hidden && partKey !== this.partKey) {
      actions.innerHTML = partButton(lens, opts.skin)
      this.partKey = partKey
    }
    const tone = ink(colorAt(opts.skin, current.plate / (m.layers + 1)))
    panel.style.setProperty('--depth', tone)
    const showSubject = opts.labels && !playback
    if (this.crumbKey !== address || subject.hidden === showSubject) {
      trail.dataset.address = address
      trail.innerHTML = addressTrail(lens, level, this.crumbKey)
      this.crumbKey = address
      subject.hidden = !showSubject
      const what = current.role === 'weight' ? dataName(m) : inspectText(current)
      subject.innerHTML = `<span>${what}</span> ${explanation(m, current)}`
      text('status', `${current.title}, ${address}, ${what}. ${explanation(m, current)}`)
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
    const key = stops.map((s) => s.label).join() + String(lens.view.w < 940)
    const n = stops.length - 1
    if (this.levelKey !== key) {
      this.levelKey = key
      html(
        'levels',
        stops
          .map((s, i) => {
            const compact: Record<string, string> = {
              Feedforward: 'MLP',
              Attention: 'Attn',
              Neuron: 'Unit',
              Shared: 'Shared',
            }
            const label = lens.view.w < 940 ? (compact[s.label] ?? s.label) : s.label
            return `<button style="left:${(100 * i) / n}%" data-level="${i}">${label}</button>`
          })
          .join(''),
      )
    }
    el('levels').style.setProperty('--step-count', String(n))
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

  hint(lens: Lens, target?: Region, x = 0, y = 0, contents?: Contents, note?: string) {
    const h = el('hint')
    h.hidden = !target
    if (!target) return
    const name =
      target.tensor && isNorm(target.tensor.kind) && target.role === 'weight'
        ? 'Normalization weight'
        : target.title
    const explain =
      target.role === 'attention' ||
      target.role === 'feed' ||
      target.role === 'shared' ||
      target.role === 'expert'
        ? `<p>${explanation(lens.model, target)}</p>`
        : ''
    const scalar =
      target.role === 'weight' && contents ? contents.inspect?.(target.tensor!, target.start) : undefined
    const result = scalar ? ` · ${signed(scalar.value)}` : ''
    const product =
      scalar?.signal !== undefined
        ? `<p>Input ${signed(scalar.signal, 4)} → ${signed(scalar.signal * scalar.value, 6)}</p>`
        : ''
    const place = target.address.includes(':') ? `<code>${target.address}</code>` : ''
    const dims =
      target.role === 'matrix' && target.tensor
        ? `<p>${full(target.tensor.rows)} × ${full(target.tensor.cols - Number(target.tensor.bias))}${target.tensor.bias ? ' + biases' : ''}</p>`
        : ''
    html(
      'hint',
      `<b>${name}${result}</b>${place}<span>${inspectText(target)}</span>${note ? `<p>${note}</p>` : ''}${dims}${explain}${product}`,
    )
    const right = lens.view.w - h.offsetWidth - 10
    const bottom = lens.view.h - h.offsetHeight - 8
    h.style.left = `${clamp(x + 14 > right ? x - h.offsetWidth - 14 : x + 14, 10, right)}px`
    h.style.top = `${clamp(y + 18 > bottom ? y - h.offsetHeight - 14 : y + 18, 8, bottom)}px`
  }
}
