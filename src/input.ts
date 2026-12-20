import { clamp, type Point } from './math.ts'

interface Handlers {
  suspended?(): boolean
  stopMotion(): void
  zoom(factor: number, at: Point): void
  pan(dx: number, dy: number): void
  orbit?(dx: number, dy: number): boolean
  tap(at: Point): void
  hover(at?: Point): void
  requestFrame(): void
}

const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y)
const midpoint = (a: Point, b: Point) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 })

/** Only the canvas owns touch gestures. The controls retain normal browser behavior. */
export class Gestures {
  private h: Handlers
  private amount = 0
  private dragging = false
  private at = { x: 0, y: 0 }
  private lastTime = 0
  private previous = 0

  constructor(canvas: HTMLCanvasElement, h: Handlers) {
    this.h = h
    const fingers = new Map<number, Point>()
    const local = (e: MouseEvent): Point => {
      const rect = canvas.getBoundingClientRect()
      return { x: e.clientX - rect.left, y: e.clientY - rect.top }
    }
    let origin: Point | undefined
    let moved = false
    canvas.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || h.suspended?.()) return
      this.clear()
      h.stopMotion()
      h.hover()
      canvas.setPointerCapture(e.pointerId)
      const pt = local(e)
      if (fingers.size === 0) {
        origin = pt
        moved = false
      } else moved = true
      fingers.set(e.pointerId, pt)
    })
    canvas.addEventListener('pointermove', (e) => {
      if (h.suspended?.()) return
      const pos = local(e)
      const last = fingers.get(e.pointerId)
      if (!last) {
        if (e.pointerType === 'mouse' && !fingers.size && !this.amount) h.hover(pos)
        return
      }
      if (origin && distance(pos, origin) > 4) moved = true
      if (!moved) return
      this.dragging = true
      if (fingers.size === 1) {
        const dx = pos.x - last.x,
          dy = pos.y - last.y
        if (e.shiftKey || !h.orbit?.(dx, dy)) h.pan(dx, dy)
      } else if (fingers.size === 2) {
        const other = Array.from(fingers.entries()).find(([id]) => id !== e.pointerId)![1]
        const a = midpoint(last, other)
        const b = midpoint(pos, other)
        h.pan(b.x - a.x, b.y - a.y)
        const d0 = distance(last, other)
        if (d0 >= 4) h.zoom(clamp(distance(pos, other) / d0, 0.45, 2.2), b)
      }
      fingers.set(e.pointerId, pos)
    })
    const release = (e: PointerEvent) => {
      const tapped = fingers.has(e.pointerId) && !moved && e.type === 'pointerup'
      fingers.delete(e.pointerId)
      if (!fingers.size) {
        origin = undefined
        if (this.dragging) {
          this.dragging = false
          h.requestFrame()
        }
      }
      if (tapped) h.tap(local(e))
    }
    canvas.addEventListener('pointerup', release)
    canvas.addEventListener('pointercancel', release)
    canvas.addEventListener('lostpointercapture', release)
    canvas.addEventListener('pointerleave', () => h.hover())
    canvas.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault()
        if (h.suspended?.()) return
        h.stopMotion()
        h.hover()
        this.at = local(e)
        const scale = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 600 : 1
        if (!e.ctrlKey && Math.abs(e.deltaX) > Math.abs(e.deltaY) * 1.4) {
          h.pan(-e.deltaX * scale, -e.deltaY * scale)
          return
        }
        const delta = clamp(-e.deltaY * scale * (e.ctrlKey ? 0.011 : 0.0036), -1.1, 1.1)
        if (this.amount * delta < 0) this.amount = 0
        this.amount = clamp(this.amount + delta, -2.2, 2.2)
        this.lastTime = performance.now()
        h.requestFrame()
      },
      { passive: false },
    )

    // Safari delivers native trackpad pinches as gesture events.
    let scale = 1
    canvas.addEventListener('gesturestart', (e) => {
      e.preventDefault()
      scale = 1
    })
    canvas.addEventListener('gesturechange', (e) => {
      e.preventDefault()
      if (fingers.size >= 2 || h.suspended?.()) return
      const event = e as MouseEvent & { scale: number }
      this.clear()
      h.stopMotion()
      h.zoom(event.scale / scale, local(event))
      scale = event.scale
    })
  }
  get active() {
    return this.dragging || this.amount !== 0
  }
  clear() {
    this.amount = 0
  }
  tick(now: number) {
    if (!this.amount) return
    const dt = clamp(now - this.previous, 8, 36)
    this.previous = now
    const step =
      Math.abs(this.amount) < 0.001 || now - this.lastTime > 250
        ? this.amount
        : this.amount * (1 - Math.exp(-dt / 48))
    this.amount -= step
    this.h.zoom(Math.exp(step), this.at)
  }
}

/** The same ruler supports button clicks and continuous scrubbing. Capture
 * after the drag threshold so ordinary clicks retain native keyboard focus. */
export function bindRuler(element: HTMLElement, scrub: (t: number) => void, release: () => void) {
  let id: number | undefined
  let start = 0
  let dragging = false
  let consumed = false
  const set = (x: number) => {
    const r = element.getBoundingClientRect()
    scrub(clamp((x - r.left) / r.width))
  }
  element.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || !e.isPrimary) return
    id = e.pointerId
    start = e.clientX
    consumed = false
    dragging = !(e.target as Element).closest('button')
    if (dragging) {
      element.setPointerCapture(id)
      set(start)
    }
  })
  element.addEventListener('pointermove', (e) => {
    if (e.pointerId !== id) return
    if (!dragging && Math.abs(e.clientX - start) > 4) {
      element.setPointerCapture(id)
      dragging = true
    }
    if (dragging) set(e.clientX)
  })
  const stop = (e: PointerEvent) => {
    if (e.pointerId !== id) return
    if (dragging) {
      consumed = true
      release()
    }
    id = undefined
    dragging = false
  }
  window.addEventListener('pointerup', stop)
  window.addEventListener('pointercancel', stop)
  element.addEventListener(
    'click',
    (e) => {
      if (consumed && e.detail) {
        e.stopPropagation()
        consumed = false
      }
    },
    true,
  )
}
