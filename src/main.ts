import './style.css'
import { addIcons } from './icons.ts'
import { gpt, counts } from './models.ts'
import { magnification, short } from './math.ts'
import { home, projection } from './view.ts'
import { surface } from './draw/pens.ts'
import { energy, overview, space } from './draw/overview.ts'
import { overviewLabels } from './labels.ts'

addIcons()
const el = (id: string) => document.getElementById(id)!
const getSurface = (id: string) => surface(el(id) as HTMLCanvasElement, v, id !== 'universe')
const m = gpt
const cam = home(m)
const v = { w: el('stage').clientWidth, h: el('stage').clientHeight, dpr: Math.min(2, devicePixelRatio) }
const p = projection(m, v, cam)
const ctx = getSurface('network')
const rays = getSurface('flow')
space(getSurface('universe'), v, 0)
overview(ctx, v, m, p, 0)
el('model-name').textContent = m.name
el('stats').innerHTML = `<span><b>${short(counts(m).total)}</b> parameters</span><span><b>${m.layers}</b> layers</span><span><b>${m.heads}</b> heads per layer</span>`
el('readout').textContent = magnification(cam.zoom)
el('levels').innerHTML = ['Model','Layer','Head','Matrix','Neuron','Weight'].map((name, i) =>
  `<button style="left:${i * 20}%" data-level="${i}" aria-current="${!i ? 'step' : 'false'}">${name}</button>`).join('')
el('annotations').innerHTML = overviewLabels(m,v,p,0)
function loop(t: number) {
  rays.clearRect(0, 0, v.w, v.h)
  energy(rays, m, p, 0, t * .001)
  requestAnimationFrame(loop)
}
requestAnimationFrame(loop)
