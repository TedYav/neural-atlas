import { detailOpacity } from '../src/draw/scene.ts'
import assert from 'node:assert/strict'
import test from 'node:test'
import { Orbit, initialAngle, orbitView, pickSheet, rotation, zoomAnchor } from '../src/orbit.ts'
import { Lens } from '../src/navigate.ts'
import { giant, gpt, models, pocket } from '../src/models.ts'
import { appearanceOf, placeHash } from '../src/location.ts'
import { starPosition } from '../src/draw/starfield.ts'
import { terminus } from '../src/draw/overview.ts'

const desktop = { w: 1440, h: 734, dpr: 1 }
const phone = { w: 375, h: 441, dpr: 2 }
const close = (a: number, b: number) => assert.ok(Math.abs(a - b) < 1e-7, `${a} != ${b}`)

test('orbit is a rigid rotation. Near and far points move in opposite directions', () => {
  for (const yaw of [-2.7, -0.7, 0, Math.PI / 2, Math.PI]) {
    for (const pitch of [-1.47, -0.34, 0, 0.67, 1.47]) {
      const rotate = rotation({ yaw, pitch })
      const a = rotate(6, -2, 8),
        b = rotate(-11, 3, -7)
      close(Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z), Math.hypot(17, -5, 15))
    }
  }
  const turn = rotation({ yaw: Math.PI / 2, pitch: 0 })
  close(turn(10, 0, 8).x, 8)
  close(turn(10, 0, -8).x, -8)
})

test('orbit keeps each endpoint in view at home and aligns exactly for every addressable stop', () => {
  for (const model of models)
    for (const view of [desktop, phone, { w: 802, h: 133, dpr: 2, playback: true }]) {
      const lens = new Lens(model, view)
      for (const yaw of [-3.14, -1.6, -0.3, 0, 1, 1.6, 2.4]) {
        for (const pitch of [-1.47, -0.45, 0, 0.68, 1.47]) {
          const p = orbitView(lens, { yaw, pitch })
          for (const side of [true, false]) {
            const q = terminus(p, model, side)
            assert.ok(
              q.x >= 0 && q.x <= view.w && q.y >= 0 && q.y <= view.h,
              JSON.stringify({ model: model.id, view, yaw, pitch, q }),
            )
          }
        }
      }
      for (const s of lens.stops.slice(1)) {
        lens.cam = s.cam
        assert.equal(orbitView(lens, initialAngle).rotated, false)
        assert.deepEqual(orbitView(lens, initialAngle).project(1, 0.37, 0.41), lens.p.project(1, 0.37, 0.41))
      }
    }
})

test('a rotated face can be picked, including a model viewed from the other side', () => {
  for (const model of [pocket, gpt, giant]) {
    const lens = new Lens(model, desktop)
    for (const yaw of [0, 0.63, -0.8, Math.PI, 2.69]) {
      const p = orbitView(lens, { yaw, pitch: 0.42 })
      for (let i = 0; i <= model.layers + 1; i++) {
        const pos = p.project(i, 0.5, 0.5)
        assert.equal(pickSheet(p, pos)?.index, i, model.name + ' ' + yaw + ' at ' + i)
      }
    }
  }
})

test('zooming toward a star holds it fixed while facing its sheet', () => {
  for (const model of [pocket, gpt, giant])
    for (const v of [desktop, phone]) {
      const l = new Lens(model, v)
      const stage = model.layers
      const pose = { yaw: 2.18, pitch: 0.31 }
      const star = starPosition(orbitView(l, pose), model, stage, 5, 24)
      const { u, v: y, z } = star.anchor
      const anchor = zoomAnchor(l, pose, star, star.anchor)
      for (const zoom of [1.01, 1.21, 1.4, 1.85, 2.2, 2.55]) {
        l.zoomAt(zoom / l.cam.zoom, star)
        anchor.apply(l, star)
        const after = orbitView(l, pose).project(stage, u, y, z)
        close(after.x, star.x)
        close(after.y, star.y)
      }
      assert.equal(l.pathUnder(star)[0].plate, stage)
      for (let j = 0; j < 20; j++) {
        l.zoomAt(1.3, star)
        assert.equal(l.path[0].plate, stage)
      }
    }
})

test('orbit can stop mid-tween, honors reduced motion and supports many complete turns', () => {
  const o = new Orbit()
  o.set(true, 0, false)
  o.tick(337, 0.01)
  assert.ok(o.pose!.yaw > 0 && o.pose!.yaw < initialAngle.yaw)
  o.stop()
  const before = o.pose!.yaw
  assert.equal(o.tick(1500, 0.01), false)
  assert.equal(o.pose!.yaw, before)
  o.set(true, 0, true)
  assert.deepEqual(o.pose, initialAngle)
  o.spinning = true
  for (let i = 0; i < 4800; i++) o.tick(i, 0.05)
  close(o.pose!.yaw, initialAngle.yaw)
  o.rotate(25 * Math.PI, 200)
  assert.equal(o.spinning, false)
  assert.ok(Math.abs(o.pose!.yaw) <= Math.PI)
  assert.ok(Math.abs(o.pose!.pitch) < Math.PI / 2)
  o.set(false, 7000, true)
  assert.equal(o.pose, undefined)
})

test('old and new links round trip without accepting arbitrary options or angles', () => {
  const flat = { layout: 'sheets', skin: 0 } as const
  assert.equal(placeHash(gpt, undefined, flat), '')
  assert.equal(placeHash(giant, '47', flat), '#giant/47')
  const fancy = placeHash(giant, '47:04:E:83:227', { layout: 'starfield', skin: 2, orbit: initialAngle })
  assert.equal(fancy, '#giant/47:04:E:83:227?view=starfield&palette=ember&orbit=42,-8')
  assert.equal(placeHash(giant, '47:04:E:83:227', appearanceOf(fancy.split('?')[1])), fancy)
  assert.equal(appearanceOf('view=starfield&orbit=spin').spinning, true)
  for (const raw of ['NaN,22', '37,96', '23.0,31', '-181,77', '<script>', '-37,1e2']) {
    assert.deepEqual(appearanceOf('view=bogus&palette=999&orbit=' + raw), flat)
  }
})

test('no flat interiors appear until the 3D overview is aligned, even for only two blocks', () => {
  for (const m of models)
    for (const v of [desktop, phone, { w: 2560, h: 1300, dpr: 1 }]) {
      const lens = new Lens(m, v)
      for (const z of [1, 1.35, 1.65, 1.87, 2, 2.24, 2.48, 2.67, 3, 3.4]) {
        lens.cam.zoom = z
        if (orbitView(lens, initialAngle).rotated) assert.equal(detailOpacity(lens, true), 0)
      }
      lens.cam = lens.stops[1].cam
      assert.equal(detailOpacity(lens, true), 1)
    }
})
