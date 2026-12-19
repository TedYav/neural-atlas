import { type Contents, signed } from './draw/details.ts'
import { colorAt, ink, tint, type RGB } from './draw/color.ts'
import { dot, glow, light, surface, type Pen } from './draw/pens.ts'
import { Gestures } from './input.ts'
import { icon } from './icons.ts'
import { clamp, full, lerp, noise, short, smooth } from './math.ts'
import { counts, models } from './models.ts'
import type { Lens } from './navigate.ts'

export const scales = [
  { id: 'one', name: 'One parameter', count: 1 },
  ...models
    .map((m) => ({ id: m.id, name: m.name, count: counts(m).total }))
    .sort((a, b) => a.count - b.count),
]

export const logLimit = Math.log10(scales.at(-1)!.count)
export const relativeRadius = (count: number, reference: number) => Math.sqrt(count / reference)

export function readingTime(n: number) {
  const years = n / 31557600
  if (n < 60) return full(n) + (n === 1 ? ' second' : ' seconds')
  if (n < 3600) return Math.floor(n / 60) + ' min ' + (n % 60) + ' sec'
  if (n < 86400) return (n / 3600).toFixed(1) + ' hours'
  if (years < 1) return (n / 86400).toFixed(1) + ' days'
  if (years < 100) return years.toFixed(2) + ' years'
  return full(years) + ' years'
}

const palette: RGB[] = scales.map((_, i) =>
  i === 0 ? [222, 246, 255] : colorAt(0, (i - 1) / (scales.length - 2)),
)
const color = (index: number) => palette[index]

function ring(ctx: Pen, radius: number, c: RGB, opacity: number, lineWidth: number) {
  ctx.beginPath()
  ctx.arc(0, 0, radius, 0, Math.PI * 2)
  ctx.strokeStyle = ink(c, opacity)
  ctx.lineWidth = lineWidth
  ctx.stroke()
}

/** The circles, not the decorative grain inside them, carry the area encoding.
 * Generate just the few decades of the star field that intersect the window. */
function draw(ctx: Pen, width: number, height: number, scale: number, value: number) {
  const unit = Math.min(width, height) * 0.418
  const limit = Math.hypot(width, height) / 2
  const count = 10 ** scale
  const r = (n: number) => unit * relativeRadius(n, count)
  ctx.clearRect(0, 0, width, height)
  ctx.save()
  ctx.translate(width / 2, height / 2)
  glow(ctx, 0, 0, width * 0.72, height * 0.67, [47, 65, 105], 0.28)
  for (let i = scales.length - 1; i >= 0; i--) {
    const rad = r(scales[i].count)
    if (rad < 0.55) continue
    const c = color(i)
    if (rad > limit * 1.5) continue
    const haze = Math.max(0.15, 1 - smooth(unit, limit * 1.5, rad))
    glow(ctx, 0, 0, rad * 1.5, rad * 1.5, c, 0.17 * haze)
    const g = ctx.createRadialGradient(0, 0, 0, 0, 0, rad)
    g.addColorStop(0, '#050912')
    g.addColorStop(0.68, '#080d1a')
    g.addColorStop(0.93, ink(c, 0.084))
    g.addColorStop(1, ink(c, 0.29))
    ctx.beginPath()
    ctx.arc(0, 0, rad, 0, Math.PI * 2)
    ctx.fillStyle = g
    ctx.fill()
    ring(ctx, rad, c, 0.9, 1.45)
    if (rad > 17) {
      ring(ctx, rad - 3, c, 0.27, 0.8)
      light(ctx, rad * Math.cos(i * 0.82), rad * Math.sin(i * 0.82), 14, c, 0.96)
    }
  }

  // Orient very long intervals with hairlines every factor of ten in area.
  const maximum = r(scales.at(-1)!.count)
  const inner = Math.max(1, Math.floor(scale) - 3)
  const outer = Math.min(Math.floor(logLimit), Math.ceil(scale) + 1)
  for (let i = inner; i <= outer; i++) {
    const radius = r(10 ** i)
    if (radius < 6 || radius > limit) continue
    ctx.setLineDash([1.2, 4.2])
    ring(ctx, radius, [181, 214, 250], 0.3, 1)
    ctx.setLineDash([])
  }

  // Stable points, keyed to absolute radial bands, stay in the same places
  // when a trip is reversed. Only visible bands need to be drawn.
  if (scale > 0.08) {
    for (let i = inner; i <= outer + 1; i++) {
      const edge = 10 ** i
      const radius = r(edge)
      const low = radius / Math.sqrt(10)
      if (low > limit || radius < 2) continue
      const n = Math.min(3200, Math.ceil(0.9 * edge))
      for (let j = 0; j < n; j++) {
        const id = i * 117817 + j
        const area = edge * (0.1 + (0.9 * (j + 0.5)) / n)
        const rad = r(area)
        if (rad > limit || rad > maximum || rad < 2) continue
        const band = scales.findIndex((s) => s.count >= area)
        const angle = j * 2.399963229728653 + i * 2.94 + noise(id + 34091) * 0.035
        const x = Math.cos(angle) * rad,
          y = Math.sin(angle) * rad
        const a = clamp(rad / unit, 0.06, 1)
        const size = clamp((rad / Math.sqrt(n)) * 0.31, 0.46, 1.6)
        const t = noise(id + 2913)
        const c = color(band)
        const alpha = (0.22 + 0.74 * t) * (0.46 + 0.54 * a)
        ctx.fillStyle = ink(c, alpha)
        ctx.fillRect(x - size / 2, y - size / 2, size, size)
        if (t > 0.973 || (n < 300 && t > 0.68)) light(ctx, x, y, 4 + size * 3, c, alpha)
      }
    }
  }
  const one = r(1)
  if (one >= 22) {
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillStyle = '#edfffd'
    ctx.font = `400 ${clamp(one * 0.22, 9, 32)}px "Plex Mono", monospace`
    if (one >= 42) ctx.fillText(signed(value, 5), 0, 0)
    else ctx.fillText('1', 0, 0)
    if (one > 77) {
      ctx.fillStyle = '#a8c8d6'
      ctx.font = '13px Inter, sans-serif'
      ctx.fillText('One stored number', 0, 38)
    }
  } else if (one > 1) {
    dot(ctx, 0, 0, Math.min(2, one), 'white')
  }
  // The fixed ticks are a ruler. Its area is the count in the readout.
  for (let j = 0; j < 96; j++) {
    const t = (2 * Math.PI * j) / 96
    const len = j % 8 === 0 ? 9 : j % 4 === 0 ? 5 : 2
    ctx.beginPath()
    ctx.moveTo(Math.cos(t) * (unit + 5), Math.sin(t) * (unit + 5))
    ctx.lineTo(Math.cos(t) * (unit + 5 + len), Math.sin(t) * (unit + 5 + len))
    ctx.strokeStyle = ink([179, 205, 238], j % 4 === 0 ? 0.7 : 0.29)
    ctx.lineWidth = 1
    ctx.stroke()
  }
  for (let i = 1; i < scales.length; i++) {
    const rad = r(scales[i].count)
    const next = r(scales[i - 1].count)
    if (rad < 43 || rad > Math.min(height, width) * 0.63 || rad - next < 30) continue
    const name = scales[i].name
    const c = color(i)
    ctx.font = `550 ${rad > 85 ? 13 : 10}px Inter, sans-serif`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    const text = ctx.measureText(name).width
    const y = -rad + 17
    if (text > rad * 1.8) continue
    ctx.fillStyle = '#070d18d9'
    ctx.beginPath()
    ctx.roundRect(-text / 2 - 7, y - 10, text + 14, 20, 7)
    ctx.fill()
    ctx.fillStyle = ink(tint(c, 0.4))
    ctx.fillText(name, 0, y)
  }
  ctx.restore()
}

export function compare(dialog: HTMLDialogElement, lens: Lens, state: Contents) {
  const focus = lens.last.node!
  const value = state.value(focus.tensor!, focus.start)
  const choices = scales.map(
    (s, i) => `<button data-disc="${i}" style="--disc:${ink(color(i))}">
    <i></i><span>${s.name}</span><b>${s.count < 10000 ? full(s.count) : short(s.count, 2)}</b></button>`,
  )
  dialog.innerHTML = `<section class="comparison">
    <button class="close" aria-label="Close comparison">${icon('close')}</button>
    <h2>How big is a model?</h2>
    <p>Each circle’s area shows the model’s parameter count. The circles share a center for comparison.</p>
    <div class="measure-body">
      <div class="disc-field"><canvas id="discs" role="img" aria-label="Concentric circles with area proportional to parameter count"></canvas></div>
      <div class="measure-aside">
        <div class="units"><span id="capacity"></span><small>parameters inside the ruler</small></div>
        <p id="countdown"></p>
        <div id="disc-list">${choices.reverse().join('')}</div>
      </div>
    </div>
    <div class="measure-controls">
      <button id="sweep"></button>
      <input id="measure" aria-label="Parameter count, powers of ten" type="range" min="0" max="${logLimit}" step="any">
    </div>
  </section>`
  dialog.setAttribute('aria-label', 'Compare model sizes')
  dialog.showModal()
  dialog.scrollTop = 0
  const canvas = dialog.querySelector<HTMLCanvasElement>('#discs')!
  const slider = dialog.querySelector<HTMLInputElement>('#measure')!
  const list = dialog.querySelector<HTMLElement>('#disc-list')!
  const button = dialog.querySelector<HTMLButtonElement>('#sweep')!
  const countLabel = dialog.querySelector<HTMLElement>('#capacity')!
  const timeLabel = dialog.querySelector<HTMLElement>('#countdown')!
  const width = () => canvas.clientWidth
  const height = () => canvas.clientHeight
  let ctx: Pen
  let scale = logLimit
  let animation = 0
  let sweep = false
  function display() {
    const count = Math.round(10 ** scale)
    slider.value = String(scale)
    slider.setAttribute('aria-valuetext', full(count) + ' parameters')
    countLabel.textContent = full(count)
    countLabel.nextElementSibling!.textContent =
      (count === 1 ? 'parameter' : 'parameters') + ' inside the ruler'
    timeLabel.textContent = 'Reading one number every second would take ' + readingTime(count) + '.'
    for (const el of list.querySelectorAll<HTMLButtonElement>('button')) {
      el.setAttribute('aria-pressed', String(scales[Number(el.dataset.disc)].count === count))
    }
    if (ctx) draw(ctx, width(), height(), scale, value)
  }
  function resize() {
    if (!width() || !height()) return
    ctx = surface(canvas, { w: width(), h: height(), dpr: Math.min(2, devicePixelRatio) })
    display()
  }
  function end() {
    cancelAnimationFrame(animation)
    sweep = false
    button.innerHTML = icon('play') + 'Pull back from one'
  }
  function move(start: number, finish: number, duration: number, auto = false) {
    end()
    sweep = auto
    if (auto) button.innerHTML = icon('pause') + 'Pause'
    const began = performance.now()
    const tick = (now: number) => {
      const t = clamp((now - began) / duration)
      const f = auto ? lerp(t, smooth(0, 1, t), 0.34) : smooth(0, 1, t)
      scale = lerp(start, finish, f)
      display()
      if (t < 1) animation = requestAnimationFrame(tick)
      else end()
    }
    animation = requestAnimationFrame(tick)
  }
  let resume = false
  let wheelFrame = 0
  const clear = () => {
    end()
    resume = false
  }
  slider.oninput = () => {
    clear()
    scale = Number(slider.value)
    display()
  }
  list.onclick = (e) => {
    const target = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-disc]')
    if (!target) return
    clear()
    const stop = Math.log10(scales[Number(target.dataset.disc)].count)
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
      scale = stop
      display()
    } else move(scale, stop, clamp(Math.abs(stop - scale) * 190, 400, 2000))
  }
  button.onclick = () => {
    if (sweep) {
      end()
      resume = true
      button.innerHTML = icon('play') + 'Resume'
      return
    }
    const start = resume ? scale : 0
    resume = false
    move(start, logLimit, Math.max(300, (logLimit - start) * 2150), true)
  }
  const manual = (delta: number) => {
    scale = clamp(scale + delta, 0, logLimit)
    display()
  }
  const gestures = new Gestures(canvas, {
    stopMotion: clear,
    zoom(factor) {
      manual(-2 * Math.log10(factor))
    },
    pan(dx) {
      manual((dx * logLimit) / width())
    },
    tap() {},
    hover() {},
    requestFrame() {
      if (wheelFrame) return
      const frame = (now: number) => {
        gestures.tick(now)
        wheelFrame = gestures.active ? requestAnimationFrame(frame) : 0
      }
      wheelFrame = requestAnimationFrame(frame)
    },
  })
  const observer = new ResizeObserver(resize)
  observer.observe(canvas)
  end()
  resize()
  dialog.addEventListener(
    'close',
    () => {
      observer.disconnect()
      cancelAnimationFrame(wheelFrame)
      end()
    },
    { once: true },
  )
}
