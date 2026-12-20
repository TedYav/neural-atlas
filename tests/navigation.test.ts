import assert from 'node:assert/strict'
import test from 'node:test'
import { center, noise } from '../src/math.ts'
import { models, kimi31 } from '../src/models.ts'
import { aim } from '../src/location.ts'
import { anchoredZoom, interpolate, Lens, plateLimit } from '../src/navigate.ts'
import { detailOpacity, targetAt } from '../src/draw/scene.ts'
import { home, projection } from '../src/view.ts'

const wide = { w: 1440, h: 734, dpr: 2 }
const phone = { w: 390, h: 614, dpr: 2 }

test('visible interiors fit in the cache throughout a zoom, including on wide monitors', () => {
  for (const model of models) {
    for (const w of [320, 1440, 2560, 5120]) {
      const lens = new Lens(model, { ...wide, w })
      const layer = lens.p.layerZoom
      for (let zoom = 1; zoom < layer; zoom *= 1.05) {
        lens.cam.zoom = zoom
        if (detailOpacity(lens) > 0) {
          const p = lens.p
          assert.ok(p.last - p.first + 1 <= plateLimit)
        }
      }
      lens.cam.zoom = layer
      assert.equal(detailOpacity(lens), 1)
    }
  }
})

test('wheel and pinch anchors stay attached to a rotating sheet', () => {
  for (const m of models)
    for (const view of [wide, phone]) {
      let cam = home(m)
      for (const index of [0, Math.ceil(m.layers / 2), m.layers + 1]) {
        const pos = projection(m, view, cam).project(index, 0.23, 0.82)
        for (const z of [1.8, 2.5, 30, 300, 1500000, 15, 1]) {
          cam = anchoredZoom(m, view, cam, z, pos)
          const after = projection(m, view, cam).project(index, 0.23, 0.82)
          assert.ok(Math.hypot(after.x - pos.x, after.y - pos.y) < 0.001)
        }
      }
    }
})

test('automatic dives and returns retain the same target, even after a resize', () => {
  for (const m of models) {
    const lens = new Lens(m, wide)
    const address = lens.last.node!.start
    for (const [i, s] of lens.stops.entries()) {
      lens.go(i, 0, true)
      assert.equal(lens.level, i)
      if (s.node) {
        const pos = center(s.node.box)
        const screen = lens.p.project(s.node.plate, pos.x, pos.y)
        assert.ok(Math.abs(screen.x - lens.p.cx) < 0.001)
        assert.ok(Math.abs(screen.y - lens.p.cy) < 0.001)
      }
    }
    lens.resize(phone)
    assert.equal(lens.centerPath().at(-1)!.start, address)
    assert.equal(lens.cam.zoom, lens.last.cam.zoom)
    lens.go(0, 0, false, true)
    lens.tick(10_000)
    lens.tick(90_000)
    assert.deepEqual(lens.cam, home(m))
    assert.equal(lens.flight, undefined)
    assert.equal(lens.last.node!.start, address)
    assert.deepEqual(interpolate(home(m), lens.last.cam, 1), lens.last.cam)
  }
})

test('deep free zoom over a gutter, header or edge resolves to a visible scalar on the same sheet', () => {
  for (const m of models)
    for (const view of [wide, phone]) {
      for (let k = 0; k < 36; k++) {
        const lens = new Lens(m, view)
        const plate = Math.floor(noise(7 * k + 23) * (m.layers + 2))
        const pos = k ? lens.p.project(plate, noise(k + 25), noise(254 + k)) : { x: lens.p.cx, y: lens.p.cy }
        for (let i = 0; i < 95; i++) {
          const before = lens.cam.zoom
          lens.zoomAt(1.33, pos)
          assert.ok(lens.cam.zoom >= before)
          if (before === lens.cam.zoom) break
        }
        const w = lens.last.node!
        assert.equal(lens.stops[lens.level].node?.role, 'weight')
        if (k) assert.equal(w.plate, plate)
        const centerPos = center(w.box)
        const q = lens.p.project(w.plate, centerPos.x, centerPos.y)
        const dx = Math.abs(q.x - pos.x) / (w.box.w * lens.p.width)
        const dy = Math.abs(q.y - pos.y) / (w.box.h * lens.p.height)
        assert.ok(dx <= 0.51 && dy <= 0.51, `${m.id} ${k}: ${dx}, ${dy}`)
        lens.zoomAt((1 / lens.cam.zoom) * 0.98, pos)
        assert.deepEqual(lens.cam, home(m))
      }
    }
})

test('long norm vectors stay readable and remain distinct from magnified scalars', () => {
  for (const m of models) {
    const lens = new Lens(m, wide)
    const root = lens.plate(1)
    const norm = root.children[0].children[0]
    const { x, y } = center(norm.box)
    lens.select(lens.pathUnder(lens.p.project(1, x, y)))
    const unit = lens.stops.at(-2)!
    lens.cam = unit.cam
    assert.equal(unit.label, 'Vector')
    assert.ok(unit.node!.box.h * lens.p.height > wide.h * 0.4)
    assert.ok(unit.cam.zoom < lens.last.cam.zoom)
  }
})

test('a landscape phone with browser chrome can still show the weight value in the tour', () => {
  for (const m of models) {
    const lens = new Lens(m, { w: 802, h: 133, dpr: 2, playback: true })
    lens.cam = lens.last.cam
    const { w, h } = lens.last.node!.box
    assert.ok(Math.min(w * lens.p.width, h * lens.p.height) >= 54, m.name)
  }
})

test('a tap can enter a three-pixel expert from the phone panel, including its gutter', () => {
  const lens = new Lens(kimi31, { w: 320, h: 405, dpr: 2 })
  assert.ok(aim(lens, '48:F'))
  const feed = lens.path[1]
  const experts = feed.children.filter((n) => n.role === 'expert')
  for (const n of [0, 45, 450, 895]) {
    const r = experts[n]
    const b = r.box
    assert.ok(b.h * lens.p.height < 6)
    for (const delta of [0, 0.54]) {
      const pos = lens.p.project(48, b.x + b.w * (0.5 + delta), b.y + b.h * 0.5)
      assert.equal(targetAt(lens, pos)?.address, r.address)
    }
  }
})
