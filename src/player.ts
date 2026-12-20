import { signed } from './draw/details.ts'
import type { Experiment, Prediction } from './experiment.ts'
import { el, html, text } from './hud.ts'
import { icon } from './icons.ts'
import { clamp, full, magnification, noise, short } from './math.ts'
import { activeSize, counts, helloWork } from './models.ts'
import type { Lens } from './navigate.ts'
import { examples } from './pocket.ts'
import { describeScale, type Timeline } from './timeline.ts'

const timeStamp = (t: number) =>
  Math.floor(t / 60) +
  ':' +
  Math.floor(t % 60)
    .toString()
    .padStart(2, '0')
const percent = (n: number) => (n * 100).toFixed(1) + '%'
const bar = (p: Prediction) =>
  `<div class="bar"><span>${p.token}</span><i><u style="width:${100 * p.probability}%"></u></i><b>${percent(p.probability)}</b></div>`
const options = (choices: string[], current: number) =>
  choices
    .map((name, i) => `<option value="${i}" ${i === current ? 'selected' : ''}>${name}</option>`)
    .join('')

function response(e: Experiment, n: number) {
  return e.passes
    .slice(0, n)
    .map((p, i) => (i && !/^[!.,?]/.test(p.selected) ? ' ' + p.selected : p.selected))
    .join('')
}

function promptHtml(e: Experiment) {
  const tokens = e.passes[0].context
  const input = tokens
    .map((s, i) => `<span class="token ${i + 1 === tokens.length ? 'lit' : ''}">${s}</span>`)
    .join('')
  if (e.mode === 'hello') return `<span class="story-word">“hello”</span>`
  return `<label class="sentence-select">${input} ${icon('chevron')}<select id="example" aria-label="Choose input">
    ${options(
      examples.map((p) => p.prompt.join(' ')),
      e.example,
    )}</select></label>`
}

export function mountPlayer(tl: Timeline) {
  const { e } = tl
  const live = e.model.data === 'live'
  const training = e.mode === 'training'
  const story = e.mode === 'hello'
  const label = live
    ? story
      ? 'Live weights · scripted reply'
      : training
        ? 'Live · step ' + (e.step + 1)
        : 'Live model'
    : e.model.data === 'hypothetical'
      ? 'Hypothetical · simulated'
      : 'Simulation'
  el('playback').innerHTML = `<div class="run-top">
    <div class="run-title">
      <button id="run-model" aria-expanded="false" aria-controls="model-list" aria-label="Change model">${e.model.name}${icon('chevron')}</button>
      <button class="about run-source" data-short="${live ? (story ? 'Scripted' : 'Live') : 'Simulation'}">${label}</button>
    </div>
    <div id="sentence">${promptHtml(e)}<span id="result"></span></div>
    ${
      live && !story
        ? `<div class="loop-controls">
      <label>Shared blocks ${icon('cycle')}<select id="loops" aria-label="Recurrent passes">${options(['1 pass', '2 passes', '3 passes', '4 passes'], e.loops - 1)}</select></label>
      <span>${e.loops * e.model.layers} visits · ${full(counts(e.model).total)} weights</span>
    </div>`
        : ''
    }
  </div>
  <div class="run-lens"><span id="run-scale"></span><button id="overview" aria-label="See whole model">${icon('fit')}</button></div>
  <div id="memo"></div>`
  delete el('transport').dataset.cue
  el('transport').innerHTML = `<div class="cue">
    <div class="cue-copy">
      <div class="cue-head"><span id="beat-index"></span><h2 id="beat-title"></h2></div>
      <p id="beat-caption"></p>
    </div>
    <div class="cue-actions">
      ${training && live ? '<button id="restore" title="Reset the trained weights">Reset</button>' : ''}
      <button id="follow" aria-label="${story ? 'Tour camera' : training ? 'Follow update' : 'Follow token'}" aria-pressed="${tl.follow}">${icon('focus')}<span>${story ? 'Tour camera' : training ? 'Follow update' : 'Follow token'}</span></button>
      <button id="leave" aria-label="Exit playback" title="Explore freely">${icon('close')}</button>
    </div>
  </div>
  <div id="time-controls">
    <button id="back-beat" aria-label="Previous step">${icon('previousBeat')}</button>
    <button id="play-toggle" aria-label="Pause">${icon('pause')}</button>
    <button id="next-beat" aria-label="Next step">${icon('nextBeat')}</button>
    <div id="scrubber">
      <div class="rail">${tl.beats
        .slice(1)
        .map((b) => `<i style="left:${(100 * b.at) / tl.duration}%"></i>`)
        .join('')}</div>
      <input id="seek" aria-label="Playback time" type="range" min="0" max="${tl.duration}" value="0" step="0.01">
    </div>
    <span class="stamp"><span id="elapsed"></span><span> / </span><span>${timeStamp(tl.duration)}</span></span>
    <label id="speed-label">
      <select aria-label="Playback speed" id="speed">${[0.25, 0.5, 1, 1.5, 2].map((s) => `<option value="${s}" ${tl.speed === s ? 'selected' : ''}>${s}×</option>`).join('')}</select>
      ${icon('chevron')}
    </label>
  </div>`
  el('playback').hidden = false
  el('transport').hidden = false
  el('dock').hidden = true
  el('app').classList.add('playing')
  el('app').dataset.mode = e.mode
}

export function removePlayer() {
  el('playback').hidden = true
  el('playback').replaceChildren()
  el('transport').hidden = true
  el('transport').replaceChildren()
  el('dock').hidden = false
  el('app').classList.remove('playing')
  delete el('app').dataset.mode
}

function vectorStrip(e: Experiment) {
  const a = e.active?.trace.get('tokens:0')?.output
  const count = Math.min(42, e.model.width)
  return `<div class="vector">${Array.from({ length: count }, (_, i) => {
    const x = a ? a[i] * 2 : noise(136 * i + e.example * 265) - 0.5
    const h = clamp(Math.abs(x), 0.07, 1) * 50
    return `<i style="height:${h}%;bottom:${x < 0 ? 50 - h : 50}%;background:${x < 0 ? '#f792a3' : 'var(--accent)'}"></i>`
  }).join('')}</div>`
}

function cacheDiagram(tl: Timeline) {
  const { e } = tl
  const m = e.model
  const n = e.pass.context.length
  const entry = (tl.motion.repeat - 1) * m.layers + Math.floor(tl.motion.pulse * (m.layers + 3) - 1)
  if (m.kimi?.hybrid) {
    // Three rows let us show all 93 blocks. A gold state is updated in
    // place. A sparse-attention cache gains a new entry for each token.
    return `<div class="cache-grid hybrid" style="--n:31">${counts(m)
      .blocks.map((b, i) => {
        if (b.a.method === 'kda')
          return `<span class="memory"><i class="${i < entry ? 'updated' : n > 1 ? 'retained' : ''}"></i></span>`
        return `<span>${Array.from({ length: n }, (_, j) => `<i class="${j + 1 < n || i < entry ? 'saved' : ''}"></i>`).join('')}</span>`
      })
      .join('')}</div>`
  }
  const cells = Math.min(m.layers * e.loops, 32)
  return `<div class="cache-grid" style="--n:${cells}">${Array.from({ length: cells }, (_, i) => {
    const layer = Math.floor((i * m.layers * e.loops) / cells)
    return `<span>${Array.from({ length: n }, (_, j) => `<i class="${j + 1 < n || layer < entry ? 'saved' : ''}"></i>`).join('')}</span>`
  }).join('')}</div>`
}

function memo(tl: Timeline) {
  const { e, beat } = tl
  const { model: m, pass } = e
  const title = (s: string) => `<h3>${s}</h3>`
  const large = (s: string) => `<div class="figure">${s}</div>`
  const note = (s: string) => `<div class="memo-note">${s}</div>`
  const live = m.data === 'live'
  switch (beat.diagram) {
    case 'scale':
      return (
        title('Learned parameters') +
        large(describeScale(e)) +
        note(`${full(m.layers)} blocks · ${full(m.heads)} heads in each`)
      )
    case 'prompt':
      return (
        title(e.mode === 'training' ? 'Target token' : 'Current token') +
        large(e.mode === 'training' ? e.target : pass.context.at(-1)!) +
        note(`${pass.context.length} ${pass.context.length === 1 ? 'token' : 'tokens'} in this example`)
      )
    case 'vector':
      return (
        title(`Embedding · “${pass.context.at(-1)}”`) +
        vectorStrip(e) +
        note(live ? '12 values, read from the model' : `42 of ${full(m.width)} features · illustrated`)
      )
    case 'cache':
      return (
        title(
          m.kimi?.hybrid
            ? 'Two kinds of memory'
            : m.kimi
              ? 'Compressed KV cache'
              : e.mode === 'hello'
                ? 'Saved keys & values'
                : 'KV cache',
        ) +
        cacheDiagram(tl) +
        note(
          m.kimi?.hybrid
            ? '<span class="state-key">69 states</span> · <span class="cache-key">24 sparse caches</span>'
            : `${pass.context.length} token ${pass.context.length === 1 ? 'slot' : 'slots'} × ${m.layers * e.loops} ${e.loops > 1 ? 'visits' : 'layers'}${m.layers > 32 ? ' · grouped' : ''}`,
        )
      )
    case 'attention': {
      const h =
        e.path.find((r) => r.role === 'head')?.index ??
        ((e.path.find((r) => r.role === 'kv')?.index ?? 0) * m.heads) / m.kv
      const { shares } = e.attention(e.block, h)
      return (
        title(`Block ${e.block} · Head ${h + 1}`) +
        pass.context.map((token, i) => bar({ token, probability: shares[i] })).join('') +
        note(`Attention from “${pass.context.at(-1)}”`)
      )
    }
    case 'matrix': {
      const node = e.path.find((r) => r.role === 'matrix')!
      if (e.mode === 'inference') {
        const dims = [m.width, m.hidden, m.width].map(full).join(' → ')
        return title('Feedforward') + large(dims) + note('Features per token')
      }
      return (
        title(`${node.title} · ${node.address}`) +
        large(`${full(node.tensor!.rows)} × ${full(node.tensor!.cols - Number(node.tensor!.bias))}`) +
        note(`${full(node.count)} parameters${node.tensor!.bias ? ' including biases' : ''}`)
      )
    }
    case 'multiply': {
      const r = e.focus,
        a = e.inspect(r.tensor!, r.start)
      const input = a.signal ?? 0
      return (
        title('Input × weight') +
        large(`${signed(input, 3)} × ${signed(a.value, 4)}`) +
        note(`Contribution ${signed(input * a.value, 6)}`)
      )
    }
    case 'expert': {
      const c = counts(m)
      const selected = e.experts(e.block)
      const active = activeSize(m)
      const columns = m.experts > 64 ? (m.experts === 896 ? 32 : 24) : 8
      const badge = m.kimi ? ` + ${m.kimi.shared} shared` : ' experts'
      return (
        title(`Block ${e.block} · ${m.active} of ${m.experts}${badge}`) +
        `<div class="expert-city ${m.experts > 64 ? 'compact' : ''}" style="--columns:${columns}">${Array.from({ length: m.experts }, (_, i) => `<b class="${selected.includes(i) ? 'on' : ''}" title="Expert ${i + 1}">${m.experts > 64 ? '' : i + 1}</b>`).join('')}</div>` +
        note(`${short(active)} of ${short(c.total)} active · ${((100 * active) / c.total).toFixed(1)}%`)
      )
    }
    case 'loop':
      return (
        title('Shared transformer blocks') +
        large(`Pass ${tl.motion.repeat} of ${e.loops}`) +
        note('Same weights, updated signal')
      )
    case 'distribution':
      return (
        title('Next-token probabilities') +
        pass.choices.slice(0, 3).map(bar).join('') +
        note('Top 3 · ' + full(m.vocab) + ' possible tokens')
      )
    case 'reply':
      if (e.mode === 'hello')
        return (
          title('Just to say “Hi!”') +
          large(full(helloWork(m))) +
          note(
            m.kimi ? 'Multiplications in the text projections' : 'Individual multiplications in the matrices',
          ) +
          '<button class="about method">How is this counted? ' +
          icon('info') +
          '</button>'
        )
      return (
        title(e.sampling ? 'Sampled reply' : 'Most likely at each step') +
        large(response(e, 2)) +
        `<button id="sample-again">${icon('cycle')}${e.sampling ? 'Sample again' : 'Sample from top 3'}</button>`
      )
    case 'loss':
      return (
        title('Cross-entropy loss') +
        large(e.loss.toFixed(4)) +
        note(`Chance of “${e.target}” · ${percent(Math.exp(-e.loss))}`)
      )
    case 'gradient':
      return (
        title('Gradient · one weight') +
        large(signed(e.weightChange.gradient, 6)) +
        note(`${e.path.find((r) => r.role === 'matrix')!.title} · ${e.focus.address}`)
      )
    case 'update':
      return (
        title('Weight update') +
        large(signed(e.weightChange.current, 6)) +
        note(`Started at ${signed(e.weightChange.old, 6)} · Rate ${Number(e.rate.toPrecision(3))}`)
      )
    case 'result':
      return (
        title('Loss · before & after') +
        large(`${e.loss.toFixed(3)} → ${e.nextLoss.toFixed(3)}`) +
        note(`P(“${e.target}”) · ${percent(Math.exp(-e.loss))} → ${percent(Math.exp(-e.nextLoss))}`) +
        (live && tl.done ? '<button id="train-again">Train another step ' + icon('right') + '</button>' : '')
      )
  }
}

export function updatePlayer(tl: Timeline, lens: Lens) {
  const { e, beat } = tl
  const key = `${tl.index}-${tl.done}`
  if (el('transport').dataset.cue !== key) {
    el('transport').dataset.cue = key
    text('beat-index', `${tl.index + 1} / ${tl.beats.length}`)
    text('beat-title', beat.title)
    text('beat-caption', beat.caption)
    text('status', beat.title + '. ' + beat.caption)
  }
  const reply = response(e, tl.revealed)
  const training = e.mode === 'training'
  const target = training ? e.target : reply
  const output = el('result')
  const secondPass = e.token === 1 && tl.revealed === 1
  el('sentence').classList.toggle('second-pass', secondPass)
  if (output.dataset.token !== target) {
    output.dataset.token = target
    output.innerHTML =
      icon('right') +
      `<span class="reply ${!target ? 'pending' : ''}">${training ? 'Target · ' : ''}${target || '···'}</span>`
  }
  const memoKey =
    key +
    '-' +
    e.token +
    '-' +
    e.visit +
    '-' +
    (beat.diagram === 'cache'
      ? Math.floor(tl.motion.pulse * (e.model.layers + 3))
      : beat.diagram === 'update'
        ? e.update.toFixed(3)
        : tl.motion.repeat)
  if (el('memo').dataset.key !== memoKey) {
    el('memo').dataset.key = memoKey
    el('memo').dataset.diagram = beat.diagram
    el('memo').innerHTML = memo(tl)
  }
  text('run-scale', magnification(lens.cam.zoom))
  text('elapsed', timeStamp(tl.time))
  el('follow').setAttribute('aria-pressed', String(tl.follow))
  const toggle = el('play-toggle')
  const label = tl.playing ? 'Pause' : tl.done ? 'Replay' : 'Play'
  if (toggle.getAttribute('aria-label') !== label) {
    toggle.setAttribute('aria-label', label)
    html('play-toggle', icon(label.toLowerCase()))
  }
  el('scrubber').style.setProperty('--played', `${(tl.time / tl.duration) * 100}%`)
  const seek = el('seek') as HTMLInputElement
  seek.value = String(tl.time)
  seek.setAttribute('aria-valuetext', timeStamp(tl.time) + ' · ' + beat.title)
  el('transport').classList.toggle('backward', tl.motion.reverse)
}

export function nextBeat(tl: Timeline, dir: number) {
  const replay = dir < 0 && tl.time - tl.beat.at > 1.5
  const next = tl.beats[clamp(tl.index + dir, 0, tl.beats.length - 1)].at
  tl.seek(replay ? tl.beat.at : dir > 0 && tl.index === tl.beats.length - 1 ? tl.duration : next)
}
