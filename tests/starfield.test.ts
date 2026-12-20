import { Wiring } from '../src/draw/wiring.ts'
import type { Pen } from '../src/draw/pens.ts'
import { Timeline } from '../src/timeline.ts'
import assert from 'node:assert/strict'
import test from 'node:test'
import type { Contents } from '../src/draw/details.ts'
import { section, starHit, stars } from '../src/draw/starfield.ts'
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

test('every shared expert receives a wire even in a sampled bank of 896', () => {
  const lens = new Lens(kimi31, screen)
  const node = lens.plate(2).children[1]
  const seeds = new Set<number>()
  const ink = new Wiring()
  ink.wire = (_ctx, _face, _a, _b, _color, seed) => {
    seeds.add(seed)
  }
  ink.connect({} as Pen, lens.p.plate(2), node, [255, 255, 255])
  for (const n of node.children.filter((c) => c.role === 'shared')) assert.ok(seeds.has(n.start), n.address)
  assert.ok(seeds.size < 100, 'other routes remain sampled')
})

test('live stars and weight inputs change with each visit to a shared Pocket block', () => {
  const lens = new Lens(pocket, screen)
  const lab = new Lab(pocket)
  lab.loops = 3
  const e = new Experiment(lens, lab, 'inference')
  const tl = new Timeline(e)
  const stage = 1
  const t = lens.plate(stage).children[1].children.find((n) => n.tensor?.kind === 'down')!.tensor!
  const passes = new Set<number>()
  const powers = []
  for (const time of [0, 10.6, 12.4]) {
    tl.seek(time)
    passes.add(e.visit)
    const trace = e.active!.earlier[e.visit - 1] ?? e.active!.trace
    const channel = trace.get('down:' + t.start)!.input
    const sky = stars(lens, lens.p, playback(e), stage)
    assert.deepEqual(
      sky.map((q) => q.power),
      Array.from(channel, (x) => 0.05 + 0.95 * Math.tanh(Math.abs(x))),
    )
    assert.equal(e.inspect(t, t.start).signal, channel[0])
    powers.push(sky.map((q) => q.power))
  }
  assert.equal(passes.size, 3)
  assert.notDeepEqual(powers[0], powers[1])
  assert.notDeepEqual(powers[1], powers[2])
})

test('one-to-one stars lead to their own address and larger groups disclose the range', () => {
  for (const m of [pocket, mixtral, giant, kimi2, kimi31]) {
    const lens = new Lens(m, screen)
    const e = new Experiment(lens, new Lab(m), 'inference')
    const state = playback(e)
    const i = e.block
    const layer = lens.plate(i)
    const { routed } = section(m, i)
    for (const star of stars(lens, lens.p, state, i)) {
      const { node, note } = starHit(lens, state, star)
      if (m === pocket) {
        assert.equal(node.role, 'unit')
        assert.equal(node.index, star.slot)
        assert.equal(node.tensor?.kind, 'up')
        assert.match(note!, /After GELU/)
      } else if (star.slot >= routed) {
        assert.equal(node.role, 'shared')
        assert.equal(node.index, star.slot - routed)
      } else if (m.experts <= 64) {
        assert.equal(node.role, 'expert')
        assert.equal(node.index, star.slot)
        assert.equal(note, star.power ? 'Active for this token' : 'Idle for this token')
      } else {
        const count = m.experts / routed
        const from = star.slot * count
        const active = e.experts(i).filter((j) => j >= from && j < from + count)
        assert.ok(note!.includes('Experts ' + (from + 1) + '–' + (from + count)))
        if (active.length === 1) {
          assert.equal(node.role, 'expert')
          assert.equal(node.index, active[0])
        } else assert.equal(node, layer.children[1])
      }
    }
  }
})
