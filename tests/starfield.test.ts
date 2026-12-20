import assert from 'node:assert/strict'
import test from 'node:test'
import type { Contents } from '../src/draw/details.ts'
import { section, stars } from '../src/draw/starfield.ts'
import { Experiment, Lab } from '../src/experiment.ts'
import { giant, kimi2, kimi31, mixtral, models, pocket } from '../src/models.ts'
import { Lens } from '../src/navigate.ts'

const screen = { w: 1440, h: 743, dpr: 1 }
function playback(e: Experiment): Contents {
  return {
    layout: 'starfield',
    labels: true,
    skin: 0,
    playback: true,
    token: e.token,
    inspect: e.inspect,
    value: e.value,
    routes: (i) => e.experts(i),
  }
}

test('a routed star lights up exactly when its range contains a selected expert', () => {
  for (const m of [mixtral, giant, kimi2, kimi31]) {
    const lens = new Lens(m, screen)
    const e = new Experiment(lens, new Lab(m), 'inference')
    const p = lens.p
    for (const stage of [1, e.block, m.layers]) {
      e.token = 0
      const first = stars(lens, p, playback(e), stage)
      const { routed } = section(m, stage)
      if (m.kimi && stage === 1) {
        assert.equal(routed, 0)
        continue
      }
      for (const token of [0, 1, 0]) {
        e.token = token
        const sky = stars(lens, p, playback(e), stage)
        if (!token) assert.deepEqual(sky, first)
        for (const [j, star] of sky.entries()) {
          const lit =
            j >= routed || e.experts(stage).some((id) => Math.floor((id * routed) / m.experts) === j)
          assert.equal(star.power > 0, lit)
          assert.equal(star.x, first[j].x)
          assert.equal(star.y, first[j].y)
          assert.equal(star.depth, first[j].depth)
        }
      }
      assert.equal(first.length, routed + (m.kimi?.shared ?? 0))
    }
  }
})

test('Pocket stars use the trained down projection inputs for each token', () => {
  const lens = new Lens(pocket, screen)
  const e = new Experiment(lens, new Lab(pocket), 'inference')
  for (const token of [0, 1]) {
    e.token = token
    for (const stage of [1, 2]) {
      const t = lens.plate(stage).children[1].children.find((n) => n.tensor?.kind === 'down')!.tensor!
      const channel = e.active!.trace.get('down:' + t.start)!.input
      const sky = stars(lens, lens.p, playback(e), stage)
      assert.deepEqual(
        sky.map((q) => q.power),
        Array.from(channel, (x) => 0.05 + 0.95 * Math.tanh(Math.abs(x))),
      )
    }
  }
})

test('overview geometry stays bounded for every layout', () => {
  for (const m of models) {
    const lens = new Lens(m, screen)
    const e = new Experiment(lens, new Lab(m), 'inference')
    const p = lens.p
    for (let i = -1; i <= m.layers + 2; i++) {
      const sky = stars(lens, p, playback(e), i)
      assert.ok(sky.length >= 1 && sky.length <= 66)
      for (const s of sky) {
        assert.ok([s.x, s.y, s.depth].every(Number.isFinite))
        assert.ok(s.power >= 0 && s.power <= 1)
      }
    }
  }
})
