import test from 'node:test'
import assert from 'node:assert/strict'
import { cell, units, virtualChild, weights, type Region } from '../src/atlas.ts'
import { center, noise } from '../src/math.ts'
import { giant, pocket } from '../src/models.ts'
import { Lens } from '../src/navigate.ts'
import { countInView } from '../src/scope.ts'

test('analytic viewport count matches every pocket parameter center, including shared output entries', () => {
  const lens = new Lens(pocket, { w: 1260, h: 603, dpr: 1 })
  assert.equal(countInView(lens), undefined)
  for (let k = 0; k < 72; k++) {
    lens.cam = {
      zoom: lens.p.layerZoom * (1 + noise(k + 7) * 9),
      x: (k % 4) + (noise(k + 667) - 0.5) * 0.8,
      y: noise(k + 223) - 0.5,
    }
    const p = lens.p
    let expected = 0
    function brute(r: Region) {
      if (!r.tensor) return r.children.forEach(brute)
      const g = units(r)
      for (let i = 0; i < g.count; i++) {
        const h = weights(virtualChild(r, i, cell(g, i)))
        for (let j = 0; j < h.count; j++) {
          const pt = center(cell(h, j))
          const pos = p.project(r.plate, pt.x, pt.y)
          if (pos.x >= 0 && pos.x < lens.view.w && pos.y >= 0 && pos.y < lens.view.h) expected++
        }
      }
    }
    for (let i = p.first; i <= p.last; i++) brute(lens.plate(i))
    assert.equal(countInView(lens), expected)
  }
})
test('scope shrinks through the expert, matrix, neuron and weight views of the ten trillion model', () => {
  const lens = new Lens(giant, { w: 1440, h: 740, dpr: 2 })
  let previous = Infinity
  for (const s of lens.stops.slice(1)) {
    lens.cam = s.cam
    const n = countInView(lens)!
    assert.ok(Number.isSafeInteger(n) && n > 0 && n < previous)
    previous = n
  }
  assert.ok(previous < 80)
})

test('deep pans cannot strand the camera in the empty space between sections', () => {
  const lens = new Lens(giant, { w: 1220, h: 650, dpr: 1 })
  lens.go(lens.stops.length - 1, 0, true)
  for (let i = 0; i < 120; i++) {
    lens.pan(5000 * (noise(12 * i) - 0.5), 10000 * (noise(319 + i) - 0.5))
    assert.ok(countInView(lens)! > 0)
  }
})
