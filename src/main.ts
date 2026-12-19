import './style.css'
import './panels.css'
import { into, sampleWeight, type Path, type Region } from './atlas.ts'
import { Scene, targetAt } from './draw/scene.ts'
import { space } from './draw/overview.ts'
import type { Contents } from './draw/details.ts'
import { helpContent, modelInfo } from './guide.ts'
import { displayMenu, el, Hud } from './hud.ts'
import { addIcons, icon } from './icons.ts'
import { Gestures } from './input.ts'
import { clamp, type Point } from './math.ts'
import { gpt, models, type Model } from './models.ts'
import { Lens, focusOn } from './navigate.ts'

addIcons()
const stage = el('stage')
const canvas = el('flow') as HTMLCanvasElement
const modal = el('modal') as HTMLDialogElement
const reduced = matchMedia('(prefers-reduced-motion: reduce)')
const measure = () => ({ w: stage.clientWidth, h: stage.clientHeight, dpr: Math.min(2, devicePixelRatio) })
let lens = new Lens(gpt, measure())
let scene = new Scene(lens.view,0)
let hud = new Hud(lens.model)
let moving = !reduced.matches
let dirty = true
let quick = false
let nowRequest = 0
let last = 0
let seconds = 0
let menu = ''
let cinematic = false
let playback = false
const state: Contents = {
  skin: 0,
  labels: true,
  value: (t,i) => sampleWeight(lens.model,t,i),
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
  if (lens.tick(now)) dirty = true
  const animating = !!lens.flight && lens.flight.pause === undefined
  const active = gestures.active || animating
  const dt = clamp((now-last) / 1000,0,.08)
  if (dirty || quick || active || dt >= .03 || state.highlight) {
    last = now
    if (moving) seconds += dt
    if (dirty || (quick && !active)) {
      scene.draw(lens,state,active)
      hud.update(lens,state,cinematic,playback)
      dirty = false
      quick = active
    }
    scene.animate(lens,state,seconds)
  }
  if (active || moving || quick) request()
}

function closeMenu() {
  if (!menu) return
  el(menu).hidden = true
  el(menu === 'settings' ? 'display' : 'model').setAttribute('aria-expanded','false')
  menu = ''
}
function popover(id: 'model-list' | 'settings') {
  const was = menu
  closeMenu()
  hover()
  if (was === id) return
  menu = id
  if (menu === 'settings') displayMenu(state.skin,state.labels,moving)
  el(id).hidden = false
  el(id === 'settings' ? 'display' : 'model').setAttribute('aria-expanded','true')
}

function openInfo(about: boolean) {
  closeMenu()
  hover()
  modal.innerHTML = `<button class="close" aria-label="Close">${icon('close')}</button>` + (about ? modelInfo(lens.model) : helpContent())
  modal.setAttribute('aria-label',about ? 'Model details' : 'How to explore')
  modal.showModal()
}

function hover(pos?: Point) {
  const target = pos && !menu && !cinematic && !lens.flight ? targetAt(lens,pos) : undefined
  canvas.style.cursor = target ? 'pointer' : ''
  if (state.highlight === target && !target) return
  state.highlight = target
  hud.hint(lens,state.labels && !playback ? target : undefined,pos?.x,pos?.y)
  request()
}

function stopMotion() {
  lens.flight = undefined
  hover()
  redraw()
}

function takeControl() {
  gestures.clear()
  closeMenu()
  stopMotion()
}

function go(i: number, auto = false) {
  takeControl()
  lens.go(i,performance.now(),reduced.matches,auto)
  redraw()
}

function platePath(root: Region) {
  return root.role === 'layer' && lens.model.experts > 1 ? [root,...into(root.children[1])] : into(root)
}

function divePlate(index: number) {
  lens.select(platePath(lens.plate(index)))
  go(1)
}

function tap(pos: Point) {
  takeControl()
  const target = targetAt(lens,pos)
  if (!target) return
  if (['input','output','layer'].includes(target.role)) {
    divePlate(target.plate)
    return
  }
  const path = lens.pathUnder(pos)
  const prefix = path.slice(0, path.findIndex(r=>r.role === target.role))
  const fullPath: Path = [...prefix,...into(target)]
  lens.select(fullPath)
  const i = lens.stops.findIndex(s=>s.node?.role === target.role)
  if (i >= 0) {
    go(i)
  } else {
    const { w, h } = target.box
    const zoom = lens.p.layerZoom * Math.min(1 / w, 1.4 / h)
    lens.fly(focusOn(target,zoom),performance.now(),reduced.matches ? 0 : 500)
  }
}

function setModel(m: Model) {
  takeControl()
  lens = new Lens(m,measure())
  hud = new Hud(m)
  el('model').focus({preventScroll:true})
  redraw()
}

function nudge(factor: number) {
  takeControl()
  const {cx,cy} = lens.p
  const old = lens.cam
  lens.zoomAt(factor, { x:cx, y:cy }, true)
  const next = lens.cam
  lens.cam = old
  lens.fly(next,performance.now(),reduced.matches ? 0 : 260)
}

function pause() {
  const f = lens.flight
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
  else go(lens.level === lens.stops.length - 1 ? 0 : lens.stops.length-1,true)
}
const gestures = new Gestures(canvas, {
  stopMotion,
  pan: (dx,dy) => { lens.pan(dx,dy); redraw() },
  zoom: (factor,at) => { lens.zoomAt(factor,at); redraw() },
  tap, hover, requestFrame: request,
})

function resize() {
  const v = measure()
  if (!v.w || !v.h || (v.w === lens.view.w && v.h === lens.view.h && v.dpr === lens.view.dpr)) return
  lens.resize(v)
  scene = new Scene(v,state.skin)
  hud = new Hud(lens.model)
  hover()
  redraw()
}
new ResizeObserver(resize).observe(stage)
window.addEventListener('resize',resize)
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) {
    last = performance.now()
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
document.addEventListener('fullscreenchange',()=>{
  const expanded = !!document.fullscreenElement
  el('expand').innerHTML = icon(expanded ? 'collapse' : 'expand')
  el('expand').setAttribute('aria-label',expanded ? 'Exit full screen' : 'Enter full screen')
  el('expand').dataset.tip = expanded ? 'Exit full screen · F' : 'Full screen · F'
})
document.addEventListener('pointerdown',e=>{
  if (!(e.target as Element).closest('.popover,#model,#display')) closeMenu()
})
modal.addEventListener('click',e=>{
  if ((e.target as Element).closest('.close') || (e.target === modal && !modal.matches(':hover'))) modal.close()
})
el('brand').onclick = () => go(0)
el('model').onclick = () => popover('model-list')
el('display').onclick = () => popover('settings')
el('help').onclick = () => openInfo(false)
el('about').onclick = () => openInfo(true)
el('reset').onclick = () => go(0)
el('minus').onclick = () => nudge(.5)
el('plus').onclick = () => nudge(2)
el('expand').onclick = fullscreen
el('dive').onclick = autoZoom

document.addEventListener('click', e=>{
  const button = (e.target as Element).closest('button')
  if (!button) return
  const { plate, level, model, skin } = button.dataset
  if (plate !== undefined) divePlate(+plate)
  if (level !== undefined) go(+level)
  if (model !== undefined) setModel(models[+model])
  if (button.classList.contains('about')) openInfo(true)
  if (button.closest('#settings')) {
    if (skin !== undefined) {
      state.skin = +skin
      space(scene.sky, lens.view, state.skin)
    }
    if (button.id === 'labels') state.labels = !state.labels
    if (button.id === 'movement') moving = !moving
    displayMenu(state.skin,state.labels,moving)
    redraw()
  }
})
document.addEventListener('keydown',e=>{
  if (modal.open || e.metaKey || e.altKey || e.ctrlKey) return
  if (e.key === 'Escape') {
    if (menu) closeMenu()
    else if (lens.flight) takeControl()
    else go(0)
    return
  }
  if ((e.target as Element).closest('select,input,textarea,[contenteditable]')) return
  const key = e.key.toLowerCase()
  if (key === ' ' && (e.target as Element).closest('button')) return
  if (key === '0' || key === 'home') go(0)
  else if (key === '+' || key === '=') nudge(2)
  else if (key === '-') nudge(.5)
  else if (key === 'f') void fullscreen()
  else if (key === '?') openInfo(false)
  else if (key === ' ') pause()
  else if (key.startsWith('arrow')) {
    takeControl()
    lens.pan(key === 'arrowleft' ? 75 : key === 'arrowright' ? -75 : 0,
      key === 'arrowup' ? 75 : key === 'arrowdown' ? -75 : 0)
  } else return
  e.preventDefault()
  redraw()
})

request()
