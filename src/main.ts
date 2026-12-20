import './style.css'
import './panels.css'
import './player.css'
import './places.css'
import projectLicense from '../LICENSE?raw'
import interLicense from '@fontsource-variable/inter/LICENSE?raw'
import plexLicense from '@fontsource/ibm-plex-mono/LICENSE?raw'
import { into, type Region } from './atlas.ts'
import { Experiment, Lab, type Mode } from './experiment.ts'
import { mountPlayer, nextBeat, removePlayer, updatePlayer } from './player.ts'
import { Timeline, drift } from './timeline.ts'
import { compare } from './compare.ts'
import { home } from './view.ts'
import { Scene } from './draw/scene.ts'
import { space } from './draw/overview.ts'
import type { Contents, Layout } from './draw/details.ts'
import { helpContent, modelInfo } from './guide.ts'
import { displayMenu, el, Hud } from './hud.ts'
import { addIcons, icon } from './icons.ts'
import { bindRuler, Gestures } from './input.ts'
import { clamp, type Point } from './math.ts'
import { exampleWeight, openTrial } from './weight-lab.ts'
import { gpt, models, pocket, type Model } from './models.ts'
import { showParts } from './parts.ts'
import { aim, appearanceOf, placeHash } from './location.ts'
import { Lens, interpolate, type Flight } from './navigate.ts'
import { Orbit, zoomAnchor, faceOn, orbitLimit } from './orbit.ts'

addIcons()
const stage = el('stage')
const canvas = el('flow') as HTMLCanvasElement
const modal = el('modal') as HTMLDialogElement
const reduced = matchMedia('(prefers-reduced-motion: reduce)')
const measure = () => ({
  w: stage.clientWidth,
  h: stage.clientHeight,
  dpr: Math.min(2, devicePixelRatio),
  playback: el('app').classList.contains('playing') && !el('app').classList.contains('cinema'),
})
const orbit = new Orbit()
let enterOrbitAfter: Flight | undefined
let anchor: ReturnType<typeof zoomAnchor> | undefined
let lens = new Lens(gpt, measure())
let scene = new Scene(lens.view, 0)
const labs = new Map<Model, Lab>()
function labFor(m: Model) {
  if (!labs.has(m)) labs.set(m, new Lab(m))
  return labs.get(m)!
}
let lab = labFor(lens.model)
let hud = new Hud(lens.model)
let moving = !reduced.matches
let dirty = true
let overlayDirty = false
let quick = false
let nowRequest = 0
let last = 0
let seconds = 0
let menu = ''
let scrubbing = false
let cinema = false
let driftTime = 0
let exitTimer = 0
let placeTimer = 0
let pendingHash: string | undefined
let timeline: Timeline | undefined
const state: Contents = {
  skin: 0,
  layout: 'sheets',
  playback: false,
  token: 0,
  labels: true,
  value: lab.value,
  inspect: lab.inspect,
  attention: lab.attention,
}

function request() {
  if (!nowRequest && !document.hidden) nowRequest = requestAnimationFrame(frame)
}
function redraw() {
  dirty = true
  request()
}

function frame(now: number) {
  nowRequest = 0
  gestures.tick(now)
  const entering = enterOrbitAfter && enterOrbitAfter === lens.flight
  if (lens.tick(now)) {
    dirty = true
    if (entering && !lens.flight) orbit.set(true, now, reduced.matches)
  }
  if (enterOrbitAfter !== lens.flight) enterOrbitAfter = undefined
  const flight = !!lens.flight && lens.flight.pause === undefined
  const dt = last ? clamp((now - last) / 1000, 0, 0.5) : 0
  const turning = orbit.moving && (!orbit.spinning || (lens.cam.zoom <= orbitLimit && !menu && !modal.open))
  const animate = !!timeline?.playing || (cinema && !timeline) || flight || gestures.active || turning
  if (dirty || overlayDirty || quick || animate || dt >= 0.03) {
    last = now
    if (moving) seconds += Math.min(0.09, dt)
    let tracking = false
    if (timeline) {
      const { e } = timeline
      const token = state.token
      const visit = e.visit
      const update = e.update
      if (!modal.open && !menu) {
        const wasPlaying = timeline.playing
        timeline.advance(dt)
        // Replay the same experiment. A live training step commits at most
        // once, no matter how many times the presentation loops.
        if (wasPlaying && cinema && timeline.done) timeline.toggle()
      }
      if (e.token !== token || e.visit !== visit || e.update !== update) dirty = true
      state.token = e.token
      if (timeline.follow) {
        const c = timeline.camera(lens)
        tracking = timeline.playing && c.zoom !== lens.cam.zoom
        if (c.x !== lens.cam.x || c.y !== lens.cam.y || c.zoom !== lens.cam.zoom) dirty = true
        lens.cam = c
      }
      if (!cinema) updatePlayer(timeline, lens)
    } else if (cinema && !orbit.spinning) {
      driftTime += dt
      const { cam, path } = drift(lens, driftTime)
      if (cam.zoom !== lens.cam.zoom || dirty) {
        lens.select(path)
        lens.cam = cam
        dirty = tracking = true
      }
    }
    if (turning && orbit.tick(now, dt)) dirty = true
    if ((tracking || turning) && state.highlight) hover()
    state.orbit = orbit.pose
    const content = cinema && state.layout === 'starfield' ? { ...state, labels: false } : state
    const active = gestures.active || flight || tracking || scrubbing || turning
    if (dirty || (quick && !active)) {
      scene.draw(lens, content, active)
      hud.update(lens, state, cinema || !!timeline, !!timeline)
      updateOrbit()
      if ((!active || (turning && orbit.spinning && !gestures.active && !flight)) && !timeline && !cinema)
        rememberPlace()
      dirty = false
      quick = active
    }
    scene.animate(lens, content, timeline?.time ?? seconds, timeline?.motion)
    overlayDirty = false
  }
  if (animate || (moving && !timeline) || quick) request()
}

function menuTrigger() {
  return el(menu === 'settings' ? 'display' : timeline ? 'run-model' : 'model')
}
function closeMenu(restoreFocus = false) {
  if (!menu) return
  el(menu).hidden = true
  menuTrigger().setAttribute('aria-expanded', 'false')
  if (restoreFocus) menuTrigger().focus({ preventScroll: true })
  menu = ''
  if (orbit.spinning) request()
}
function popover(id: 'model-list' | 'settings', keyboard = false) {
  const was = menu
  closeMenu()
  hover()
  if (was === id) return
  menu = id
  if (menu === 'settings') displayMenu(state, moving)
  el(id).hidden = false
  menuTrigger().setAttribute('aria-expanded', 'true')
  const selected = el(id).querySelector<HTMLElement>(
    menu === 'settings' ? '.palettes [aria-pressed="true"]' : '[aria-pressed="true"]',
  )
  if (keyboard) selected?.focus({ preventScroll: true })
  if (menu === 'model-list') {
    const choices = el(menu).querySelector<HTMLElement>('.model-choices')!
    choices.scrollTop = 0
    selected?.scrollIntoView({ block: 'nearest' })
  }
}

function currentHash(address?: string) {
  return placeHash(lens.model, address, {
    layout: state.layout,
    skin: state.skin,
    orbit: orbit.enabled ? orbit.pose : undefined,
    spinning: orbit.spinning,
  })
}

async function copyPlace(button: HTMLButtonElement) {
  const address =
    button.id === 'share-place'
      ? el('inspector').querySelector<HTMLElement>('.trail')!.dataset.address
      : undefined
  const hint = button.dataset.tip

  const base =
    location.protocol === 'https:'
      ? location.origin + location.pathname
      : 'https://tedyav.github.io/neural-atlas/'
  const url = base + currentHash(address)
  try {
    await navigator.clipboard.writeText(url)
    button.innerHTML = icon('check')
    button.dataset.tip = 'Link copied'
    el('status').textContent = 'Link copied for ' + (address ?? lens.model.name)
    window.setTimeout(() => {
      button.innerHTML = icon('chain')
      button.dataset.tip = hint
    }, 1700)
  } catch {
    modal.innerHTML = `<button class="close" aria-label="Close">${icon('close')}</button><h2>Link to this spot</h2>
      <input id="place-url" readonly aria-label="Location link"><p>This link opens the same part of the model. Training changes stay in this tab.</p>`
    const input = modal.querySelector('input')!
    input.value = url
    modal.setAttribute('aria-label', 'Link to this spot')
    modal.showModal()
    input.select()
  }
}

function openInfo(about: boolean) {
  closeMenu()
  hover()
  modal.innerHTML =
    `<button class="close" aria-label="Close">${icon('close')}</button>` +
    (about ? modelInfo(lens.model) : helpContent())
  modal.setAttribute('aria-label', about ? 'Model details' : 'How to explore')
  if (!about) {
    const notices = [
      ['Neural Atlas · MIT', projectLicense],
      ['Inter · SIL Open Font License', interLicense],
      ['IBM Plex Mono · SIL Open Font License', plexLicense],
    ]
    for (const [title, body] of notices) {
      const license = document.createElement('details')
      license.className = 'terms licenses'
      const summary = document.createElement('summary')
      const pre = document.createElement('pre')
      summary.textContent = title
      pre.textContent = body
      license.append(summary, pre)
      modal.append(license)
    }
  }
  modal.showModal()
  modal.scrollTop = 0
}

function hover(pos?: Point) {
  const hit =
    pos &&
    !menu &&
    !cinema &&
    !(canRotate() && orbit.moving) &&
    !lens.flight &&
    !(timeline?.playing && timeline.follow)
      ? scene.target(lens, state, pos)
      : undefined
  canvas.style.cursor = hit ? 'pointer' : ''
  if (!state.highlight && !hit) return
  state.highlight = hit?.node
  state.selectedStar = hit?.star
  overlayDirty = true
  hud.hint(lens, state.labels && !timeline?.playing ? hit?.node : undefined, pos?.x, pos?.y, state, hit?.note)
  request()
}

function canRotate() {
  return orbit.enabled && lens.cam.zoom <= orbitLimit && !cinema
}

function updateOrbit() {
  const available = canRotate()
  el('orbit').setAttribute('aria-pressed', String(available))
  el('orbit-tools').hidden = !available || !!lens.flight
  el('spin').setAttribute('aria-pressed', String(orbit.spinning))
  const name = orbit.spinning ? 'Pause spin' : 'Spin'
  if (el('spin').textContent !== name) el('spin').innerHTML = icon(orbit.spinning ? 'pause' : 'play') + name
}

function toggleOrbit() {
  anchor = undefined
  if (canRotate()) {
    orbit.set(false, performance.now(), reduced.matches)
    hover()
    redraw()
    return
  }
  // If we were inspecting an interior, pull back before tilting. Otherwise
  // the onset of 3D would erase a small model's detail in a single frame.
  if (lens.cam.zoom > orbitLimit || lens.flight) go(0)
  if (!orbit.enabled) {
    if (lens.flight) enterOrbitAfter = lens.flight
    else orbit.set(true, performance.now(), reduced.matches)
  }
  hover()
  redraw()
}

function rotate(dx: number, dy: number) {
  if (!canRotate()) return false
  const k = (2 * Math.PI) / Math.max(430, lens.view.w * 0.82)
  orbit.rotate(dx * k, dy * k)
  anchor = undefined
  redraw()
  return true
}

function stopMotion() {
  if (timeline) timeline.follow = false
  lens.flight = undefined
  hover()
  redraw()
}

function takeControl() {
  anchor = undefined
  gestures.clear()
  closeMenu()
  stopMotion()
}

function go(i: number, auto = false) {
  takeControl()
  if (i > 0 && orbit.spinning) orbit.stop()
  lens.go(i, performance.now(), reduced.matches, auto)
  redraw()
}

function platePath(root: Region) {
  return root.role === 'layer' && lens.model.experts > 1 ? [root, ...into(root.children[1])] : into(root)
}

function divePlate(index: number) {
  lens.select(platePath(lens.plate(index)))
  go(1)
}

function tap(pos: Point) {
  takeControl()
  const target = scene.target(lens, state, pos)?.node
  if (!target) return
  if (['input', 'output', 'layer'].includes(target.role)) {
    divePlate(target.plate)
    return
  }
  // A star need not be over its corresponding tile. Resolve its canonical
  // address exactly as a shared link does, then fly to the chosen stop.
  const old = lens.cam
  if (!aim(lens, target.address)) return
  const level = lens.level
  lens.cam = old
  go(level)
}

function setModel(m: Model, next = new Lens(m, measure()), focus = true) {
  const mode = timeline?.e.mode
  takeControl()
  lens = next
  if (!scene.fits(lens.view)) scene = new Scene(lens.view, state.skin)
  lab = labFor(m)
  state.value = lab.value
  state.inspect = lab.inspect
  state.attention = lab.attention
  hud = new Hud(m)
  if (mode) start(mode)
  if (focus) el(mode ? 'run-model' : 'model').focus({ preventScroll: true })
  redraw()
}

function nudge(factor: number) {
  takeControl()
  const { cx, cy } = lens.p
  const old = lens.cam
  lens.zoomAt(factor, { x: cx, y: cy }, true)
  const next = lens.cam
  lens.cam = old
  lens.fly(next, performance.now(), reduced.matches ? 0 : 260)
}

function pause() {
  if (timeline) {
    hover()
    timeline.toggle()
    last = performance.now()
    redraw()
    return
  }
  const f = lens.flight
  if (!f && orbit.spinning && canRotate()) {
    orbit.stop()
    redraw()
    return
  }
  if (f) {
    const t = performance.now()
    if (f.pause === undefined) f.pause = t
    else {
      f.began += t - f.pause
      f.pause = undefined
    }
  } else moving = !moving
  redraw()
}

function autoZoom() {
  if (lens.flight?.auto) pause()
  else go(lens.level === lens.stops.length - 1 ? 0 : lens.stops.length - 1, true)
}
const gestures = new Gestures(canvas, {
  suspended: () => cinema,
  stopMotion: () => {
    if (canRotate()) orbit.stop()
    stopMotion()
  },
  orbit: rotate,
  pan: (dx, dy) => {
    lens.pan(dx, dy)
    redraw()
  },
  zoom: (factor, at) => {
    const pose = state.orbit
    if (pose && factor > 1 && lens.cam.zoom < faceOn) {
      orbit.stop()
      if (!anchor || Math.hypot(anchor.at.x - at.x, anchor.at.y - at.y) > 55) {
        anchor = zoomAnchor(lens, pose, at, scene.anchor(lens, state, at))
      }
    } else anchor = undefined
    lens.zoomAt(factor, at)
    if (anchor) {
      anchor.apply(lens, at)
      lens.select(platePath(lens.plate(anchor.index)))
    }
    redraw()
  },
  tap,
  hover,
  requestFrame: request,
})

bindRuler(
  el('scale'),
  (fraction) => {
    if (!scrubbing) takeControl()
    scrubbing = true
    const stops = lens.stops
    const x = fraction * (stops.length - 1)
    const index = Math.min(stops.length - 2, Math.floor(x))
    lens.cam = interpolate(stops[index].cam, stops[index + 1].cam, x - index)
    redraw()
  },
  () => {
    scrubbing = false
    redraw()
  },
)

function resize() {
  const v = measure()
  if (
    !v.w ||
    !v.h ||
    (v.w === lens.view.w &&
      v.h === lens.view.h &&
      v.dpr === lens.view.dpr &&
      scene.fits(v) &&
      v.playback === lens.view.playback)
  )
    return
  anchor = undefined
  lens.resize(v)
  scene = new Scene(v, state.skin)
  hud = new Hud(lens.model)
  hover()
  redraw()
}
new ResizeObserver(resize).observe(stage)
window.addEventListener('resize', resize)
let hiddenAt = 0
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    hiddenAt = performance.now()
    cancelAnimationFrame(nowRequest)
    nowRequest = 0
  } else {
    last = performance.now()
    if (hiddenAt && lens.flight && lens.flight.pause === undefined) lens.flight.began += last - hiddenAt
    hiddenAt = 0
    redraw()
  }
})
document.fonts.ready.then(redraw)

async function fullscreen() {
  try {
    if (document.fullscreenElement) await document.exitFullscreen()
    else await document.documentElement.requestFullscreen()
  } catch {
    el('expand').hidden = true
  }
}
if (!document.fullscreenEnabled) el('expand').hidden = true
document.addEventListener('fullscreenchange', () => {
  const expanded = !!document.fullscreenElement
  el('expand').innerHTML = icon(expanded ? 'collapse' : 'expand')
  el('expand').setAttribute('aria-label', expanded ? 'Exit full screen' : 'Enter full screen')
  el('expand').dataset.tip = expanded ? 'Exit full screen · F' : 'Full screen · F'
})
document.addEventListener('pointerdown', (e) => {
  if (!(e.target as Element).closest('.popover,#model,#run-model,#display')) closeMenu()
})
modal.addEventListener('close', redraw)
modal.addEventListener('click', (e) => {
  if ((e.target as Element).closest('.close') || (e.target === modal && !modal.matches(':hover')))
    modal.close()
})
function activeMode(mode: string) {
  for (const button of document.querySelectorAll<HTMLElement>('[data-mode]')) {
    if (button.matches('button')) button.setAttribute('aria-pressed', String(button.dataset.mode === mode))
  }
}

function start(mode: Mode, sample = false) {
  anchor = undefined
  const speed = timeline?.e.mode === mode ? timeline.speed : 1
  const following = timeline?.e.mode === mode ? timeline.follow : undefined
  gestures.clear()
  closeMenu()
  hover()
  lens.flight = undefined
  lens.cam = home(lens.model)
  const e = new Experiment(lens, lab, mode, sample ? Math.random : undefined)
  timeline = new Timeline(e)
  if (sample) timeline.seek(12.3)
  timeline.speed = speed
  timeline.follow = following ?? (timeline.follow && !reduced.matches)
  state.playback = true
  state.activeParameter = e.activeParameter
  state.value = e.value
  state.inspect = e.inspect
  state.attention = e.attention
  state.route = e.model.experts > 1 ? e.route : undefined
  state.routes = e.model.experts > 1 ? (layer) => e.experts(layer) : undefined
  lens.select(e.path)
  mountPlayer(timeline)
  activeMode(mode === 'hello' ? 'inference' : mode)
  resize()
  last = performance.now()
  redraw()
}

function leave() {
  closeMenu()
  anchor = undefined
  if (timeline) {
    timeline = undefined
    removePlayer()
  }
  cinema = false
  clearTimeout(exitTimer)
  el('app').classList.remove('cinema')
  el('leave-ambient').hidden = true
  activeMode('explore')
  state.value = lab.value
  state.inspect = lab.inspect
  state.attention = lab.attention
  state.playback = false
  state.activeParameter = undefined
  state.route = undefined
  state.routes = undefined
  lens = new Lens(lab.model, measure())
  scene = new Scene(lens.view, state.skin)
  hud = new Hud(lab.model)
  gestures.clear()
  hover()
  redraw()
}

function showExit() {
  el('leave-ambient').classList.remove('faded')
  clearTimeout(exitTimer)
  exitTimer = window.setTimeout(() => el('leave-ambient').classList.add('faded'), 2600)
}
function ambient() {
  if (timeline) {
    closeMenu()
    gestures.clear()
    hover()
    if (timeline.done) timeline.toggle()
  } else leave()
  cinema = true
  el('app').classList.add('cinema')
  el('leave-ambient').innerHTML = icon('close') + 'Exit presentation'
  el('leave-ambient').hidden = false
  showExit()
  driftTime = 0
  last = performance.now()
  resize()
  redraw()
}
function exitPresentation() {
  if (!timeline) {
    leave()
    return
  }
  cinema = false
  clearTimeout(exitTimer)
  el('app').classList.remove('cinema')
  el('leave-ambient').hidden = true
  resize()
  redraw()
}
el('leave-ambient').onclick = exitPresentation
document.addEventListener('pointermove', () => {
  if (cinema) showExit()
})
canvas.addEventListener(
  'pointerdown',
  (e) => {
    if (cinema) {
      e.stopImmediatePropagation()
      exitPresentation()
    }
  },
  true,
)
el('brand').onclick = () => (timeline || cinema ? leave() : go(0))
el('hello').onclick = () => start('hello')
el('model').onclick = (e) => popover('model-list', e.detail === 0)
let previousLayout: Layout = 'sheets'
function changeLayout(layout: Layout) {
  hover()
  anchor = undefined
  if (layout !== 'starfield') previousLayout = layout
  state.layout = layout
  el('starfield').setAttribute('aria-pressed', String(layout === 'starfield'))
  redraw()
}
function toggleStarfield() {
  changeLayout(state.layout === 'starfield' ? previousLayout : 'starfield')
}
el('starfield').onclick = toggleStarfield
el('orbit').onclick = toggleOrbit
el('straighten').onclick = () => {
  orbit.set(true, performance.now(), reduced.matches, { yaw: 0, pitch: 0 })
  go(0)
}
el('spin').onclick = () => {
  if (orbit.spinning) orbit.stop()
  else orbit.spinning = true
  hover()
  redraw()
}
el('display').onclick = (e) => popover('settings', e.detail === 0)
el('help').onclick = () => openInfo(false)
el('about').onclick = () => openInfo(true)
el('reset').onclick = () => go(0)
el('minus').onclick = () => nudge(0.5)
el('plus').onclick = () => nudge(2)
el('expand').onclick = fullscreen
el('dive').onclick = autoZoom

document.addEventListener('click', (e) => {
  const button = (e.target as Element).closest('button')
  if (!button) return
  const { plate, level, model, skin, mode, layout } = button.dataset
  if (mode === 'inference' || mode === 'training') start(mode)
  if (mode === 'explore') timeline || cinema ? leave() : go(0)
  if (button.id === 'demo-weight' || button.classList.contains('try-weight')) {
    const example = lens.model !== pocket || button.id === 'demo-weight'
    if (lens.model !== pocket) setModel(pocket)
    takeControl()
    if (example) lens.select(exampleWeight(lens, lab))
    lens.cam = lens.last.cam
    openTrial(modal, lab, lens.path)
    modal.scrollTop = 0
    redraw()
    return
  }
  if (button.id === 'share-place' || button.id === 'share-model') {
    takeControl()
    void copyPlace(button)
    return
  }
  if (button.id === 'part-scale') {
    takeControl()
    showParts(modal, lens, state.skin)
    return
  }
  if (button.id === 'compare' || button.id === 'size-info') {
    closeMenu()
    compare(modal, lens, state)
    return
  }
  if (button.id === 'ambient') {
    ambient()
    return
  }
  if (timeline) {
    switch (button.id) {
      case 'play-toggle':
        pause()
        break
      case 'overview':
        go(0)
        break
      case 'leave':
        leave()
        break
      case 'follow':
        timeline.follow = !timeline.follow
        if (timeline.follow) {
          lens.flight = undefined
          lens.select(timeline.e.path)
        }
        break
      case 'run-model':
        popover('model-list', e.detail === 0)
        break
      case 'back-beat':
        nextBeat(timeline, -1)
        break
      case 'next-beat':
        nextBeat(timeline, 1)
        break
      case 'sample-again':
        start('inference', true)
        break
      case 'train-again':
        timeline.e.commit()
        start('training')
        break
      case 'restore':
        lab.reset()
        start(timeline.e.mode)
        timeline.playing = false
        break
    }
    redraw()
  }
  if (plate !== undefined) divePlate(+plate)
  if (level !== undefined) go(+level)
  if (model !== undefined) setModel(models.find((m) => m.id === model)!)
  if (button.classList.contains('about')) openInfo(true)
  if (button.closest('#settings')) {
    if (layout === 'sheets' || layout === 'stars' || layout === 'starfield') changeLayout(layout)
    if (skin !== undefined) {
      state.skin = +skin
      space(scene.sky, lens.view, state.skin)
    }
    if (button.id === 'labels') state.labels = !state.labels
    if (button.id === 'movement') moving = !moving
    displayMenu(state, moving)
    if (e.detail === 0) {
      const selector =
        layout !== undefined
          ? `[data-layout="${layout}"]`
          : skin !== undefined
            ? `[data-skin="${skin}"]`
            : '#' + button.id
      el('settings').querySelector<HTMLElement>(selector)?.focus({ preventScroll: true })
    }
    redraw()
  }
})
el('transport').addEventListener('input', (e) => {
  if (!timeline) return
  const control = e.target as HTMLInputElement
  if (control.id === 'speed') timeline.speed = +control.value
  if (control.id === 'seek') {
    hover()
    timeline.seek(+control.value)
    last = performance.now()
  }
  redraw()
})
let wasPlaying = false
el('transport').addEventListener('pointerdown', (e) => {
  if (timeline && (e.target as Element).id === 'seek') {
    wasPlaying = timeline.playing
    timeline.playing = false
    redraw()
  }
})
function scrubbed() {
  if (timeline && wasPlaying && !timeline.done) {
    timeline.playing = true
    last = performance.now()
    redraw()
  }
  wasPlaying = false
}
document.addEventListener('pointerup', scrubbed)
document.addEventListener('pointercancel', scrubbed)
el('playback').addEventListener('change', (e) => {
  if (!timeline) return
  const control = e.target as HTMLSelectElement
  if (control.id === 'example') lab.example = +control.value
  if (control.id === 'loops') lab.loops = +control.value + 1
  lab.refresh()
  start(timeline.e.mode)
})
document.addEventListener('keydown', (e) => {
  if (modal.open || e.metaKey || e.altKey || e.ctrlKey) return
  if (cinema && (e.key === 'Escape' || e.key.toLowerCase() === 'p' || (!timeline && e.key === ' '))) {
    e.preventDefault()
    exitPresentation()
    return
  }
  if (e.key === 'Escape') {
    if (menu) closeMenu(true)
    else if (timeline) leave()
    else if (lens.flight) takeControl()
    else if (canRotate()) toggleOrbit()
    else go(0)
    return
  }
  if (menu) {
    const choices = Array.from(el(menu).querySelectorAll<HTMLButtonElement>('button'))
    const current = choices.indexOf(document.activeElement as HTMLButtonElement)
    if (e.key === 'Tab') {
      if ((e.shiftKey && current <= 0) || (!e.shiftKey && current === choices.length - 1)) closeMenu(true)
      return
    }
    if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) {
      e.preventDefault()
      const dir = e.key === 'ArrowUp' || e.key === 'ArrowLeft' ? -1 : 1
      const across =
        menu === 'model-list' &&
        current >= 0 &&
        current < models.length &&
        (e.key === 'ArrowLeft' || e.key === 'ArrowRight') &&
        choices[0].offsetLeft !== choices[models.length - 1].offsetLeft
      if (across) {
        const target = current + dir * Math.ceil(models.length / 2)
        if (target >= 0 && target < choices.length) choices[target].focus()
        return
      }
      const index =
        e.key === 'Home'
          ? 0
          : e.key === 'End'
            ? choices.length - 1
            : current < 0
              ? 0
              : (current + dir + choices.length) % choices.length
      choices[index].focus()
    }
    return
  }
  // WebKit can still target a slider for one key after its dialog closes.
  // Only an editor that is still on screen should consume app shortcuts.
  const editor = (e.target as Element).closest('select,input,textarea,[contenteditable]')
  if (editor?.getClientRects().length) return
  const key = e.key.toLowerCase()
  if (
    cinema &&
    !['s', 'f', ' '].includes(key) &&
    !(timeline && (key === 'arrowleft' || key === 'arrowright'))
  )
    return
  if (key === ' ' && (e.target as Element).closest('button')?.getClientRects().length && !timeline) return
  if (canRotate() && key.startsWith('arrow') && (!timeline || e.shiftKey)) {
    e.preventDefault()
    takeControl()
    const step = Math.PI / 18
    orbit.rotate(
      key === 'arrowleft' ? -step : key === 'arrowright' ? step : 0,
      key === 'arrowup' ? -step : key === 'arrowdown' ? step : 0,
    )
    redraw()
    return
  }
  if (timeline && (key === 'arrowright' || key === 'arrowleft')) {
    e.preventDefault()
    nextBeat(timeline, key === 'arrowright' ? 1 : -1)
    redraw()
    return
  }
  if (key === '0' || key === 'home') go(0)
  else if (key === '+' || key === '=') nudge(2)
  else if (key === '-') nudge(0.5)
  else if (key === 's' && !e.repeat) toggleStarfield()
  else if (key === 'r' && !e.repeat && !cinema) toggleOrbit()
  else if (key === 'f') void fullscreen()
  else if (key === 'c' && !cinema) compare(modal, lens, state)
  else if (key === 'z' && !timeline && !cinema) autoZoom()
  else if (key === 'p' && !e.repeat) ambient()
  else if (key === '?') openInfo(false)
  else if (key === ' ') pause()
  else if (key.startsWith('arrow')) {
    takeControl()
    lens.pan(
      key === 'arrowleft' ? 75 : key === 'arrowright' ? -75 : 0,
      key === 'arrowup' ? 75 : key === 'arrowdown' ? -75 : 0,
    )
  } else return
  e.preventDefault()
  redraw()
})

// Keep a reload or copied address bar aligned with a settled view. Avoid
// adding history entries for each tick of a pinch or pan.
function rememberPlace() {
  const focus = lens.stops[lens.level].node
  const hash = currentHash(focus?.address)
  // A spin reuses one stable fragment. Debounce like any other view so a
  // pending hashchange always gets to process an incoming link before a write.
  if (hash === pendingHash) return
  clearTimeout(placeTimer)
  pendingHash = undefined
  if (hash === location.hash) return
  pendingHash = hash
  const previous = location.href
  placeTimer = window.setTimeout(() => {
    pendingHash = undefined
    if (location.href !== previous || timeline || cinema || lens.flight || gestures.active || scrubbing)
      return
    try {
      history.replaceState(history.state, '', previous.split('#')[0] + hash)
    } catch {
      // An embedded or local document may have restricted history access.
      // The explicit link button still works independently of the URL bar.
    }
  }, 400)
}

// Only a model, an exact atlas address and recognized display options can select a view.
function readPlace() {
  clearTimeout(placeTimer)
  pendingHash = undefined
  if (location.hash.length > 300) return
  let fragment
  try {
    fragment = decodeURIComponent(location.hash.slice(1)) || gpt.id
  } catch {
    return
  }
  const [path, query = ''] = fragment.split('?')
  const [id, address, extra] = path.split('/')
  const model = models.find((m) => m.id === id)
  if (!model || extra !== undefined) return
  const next = new Lens(model, measure())
  if (address && !aim(next, address)) return
  if (modal.open) modal.close()
  if (timeline || cinema) {
    leave()
    next.resize(measure())
  }
  const options = appearanceOf(query)
  changeLayout(options.layout)
  orbit.set(!!options.orbit || !!options.spinning, performance.now(), true, options.orbit)
  orbit.spinning = !!options.spinning && !reduced.matches
  if (state.skin !== options.skin) {
    state.skin = options.skin
    space(scene.sky, next.view, state.skin)
  }
  setModel(model, next, false)
}
window.addEventListener('hashchange', readPlace)
if (location.hash) readPlace()
request()
