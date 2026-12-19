import assert from 'node:assert/strict'
import test from 'node:test'
import { Experiment, Lab } from '../src/experiment.ts'
import { giant, gpt, models, pocket } from '../src/models.ts'
import { Lens } from '../src/navigate.ts'
import { Timeline } from '../src/timeline.ts'
import { home } from '../src/view.ts'

const v = { w: 1280, h: 630, dpr: 2 }

test('60 second tour reaches the scalar it explains and ends with two tokens', () => {
  for (const m of models) {
    const lens = new Lens(m, v)
    const e = new Experiment(lens, new Lab(m), 'hello')
    lens.select(e.path)
    assert.equal(e.focus.tensor!.kind, 'value')
    const t = new Timeline(e)
    assert.equal(t.duration, 60)
    assert.deepEqual(t.camera(lens), home(m))
    for (let i = 0; i <= 60; i++) {
      t.seek(i)
      lens.cam = t.camera(lens)
      assert.ok(lens.cam.zoom >= 1)
      assert.ok(t.motion.pulse >= 0 && t.motion.pulse <= 1)
      if (i === 32) assert.equal(lens.centerPath().at(-1)!.start, e.focus.start)
    }
    assert.deepEqual(lens.cam, home(m))
    assert.equal(e.passes.map((p) => p.selected).join(''), 'Hi!')
    assert.equal(t.revealed, 2)
    assert.equal(t.playing, false)
  }
})

test('the inference trace reuses weights on the next token, then can rewind', () => {
  for (const m of [gpt, pocket, giant]) {
    const lab = new Lab(m)
    const lens = new Lens(m, v)
    const e = new Experiment(lens, lab, 'inference')
    const t = new Timeline(e)
    const w = e.value(e.focus.tensor!, e.focus.start)
    const route = e.experts(1)
    t.seek(21)
    assert.equal(e.pass.context.length, e.passes[0].context.length + 1)
    assert.equal(e.value(e.focus.tensor!, e.focus.start), w)
    if (m.experts > 1) {
      assert.notDeepEqual(route, e.experts(1))
      assert.equal(new Set(route).size, m.active)
    }
    t.seek(0)
    assert.equal(e.token, 0)
    assert.deepEqual(e.experts(1), route)
  }
})

test('training snapshots are reversible and a completed live step is committed once', () => {
  const lab = new Lab(pocket)
  const lens = new Lens(pocket, v)
  const e = new Experiment(lens, lab, 'training')
  const t = new Timeline(e)
  const before = lab.weights!.slice()
  t.seek(12)
  assert.ok(t.motion.reverse)
  t.seek(18)
  const partial = e.weightChange.current
  assert.notEqual(partial, e.weightChange.old)
  t.seek(21)
  assert.equal(e.weightChange.current, e.weightChange.updated)
  assert.ok(e.nextLoss < e.loss)
  t.seek(18)
  assert.equal(e.weightChange.current, partial)
  assert.deepEqual(lab.weights, before)
  t.advance(10)
  assert.equal(lab.steps, 1)
  assert.equal(lab.weights![e.focus.start], e.weightChange.updated)
  t.toggle()
  t.advance(24)
  assert.equal(lab.steps, 1)
  lab.reset()
  assert.deepEqual(lab.weights, before)
})

test('in an illustrated sparse training step only routed experts change', () => {
  const lab = new Lab(giant)
  const lens = new Lens(giant, v)
  const e = new Experiment(lens, lab, 'training')
  const t = new Timeline(e)
  const experts = lens.plate(e.block).children[1].children.slice(2)
  t.seek(20)
  const updated = experts.filter((expert) => {
    const x = expert.children[0]
    return e.value(x.tensor!, x.start) !== lab.value(x.tensor!, x.start)
  })
  assert.deepEqual(
    updated.map((i) => i.index),
    e.experts(e.block).sort((a, b) => a - b),
  )
})

test('the attention strip and the prediction trace use identical shares', () => {
  const lab = new Lab(pocket)
  lab.loops = 2
  const e = new Experiment(new Lens(pocket, v), lab, 'inference')
  const t = new Timeline(e)
  for (const time of [0, 13, 19, 25]) {
    t.seek(time)
    for (let head = 0; head < pocket.heads; head++) {
      const sample = e.attention(2, head)
      assert.deepEqual(
        sample.shares,
        Array.from(e.pass.result!.attention[time === 0 || time === 19 ? 1 : 3][head].weights),
      )
      assert.equal(sample.tokens.length, time < 17 ? 3 : 4)
    }
  }
  assert.strictEqual(
    e.passes[0].result!.attention[0][1].values[1],
    e.passes[1].result!.attention[0][1].values[1],
  )
})

test('a sample affects the next input, remains stable on rewind, and leaves the original weights alone', () => {
  for (const m of [gpt, pocket]) {
    const lab = new Lab(m)
    const lens = new Lens(m, v)
    const high = new Experiment(lens, lab, 'inference', () => 0.99999)
    const low = new Experiment(lens, lab, 'inference', () => 0)
    const tl = new Timeline(high)
    const [first, second] = high.passes
    assert.notEqual(first.selected, low.passes[0].selected)
    assert.equal(first.selected, first.choices[2].token)
    assert.equal(second.context.at(-1), first.selected)
    tl.seek(24)
    tl.seek(3)
    assert.equal(tl.e.pass.selected, first.selected)
    assert.equal(lab.steps, 0)
    assert.equal(
      high.value(high.focus.tensor!, high.focus.start),
      low.value(low.focus.tensor!, low.focus.start),
    )
  }
})

test('recurrent forward and backward pulses revisit each block without counting new parameters', () => {
  const lab = new Lab(pocket)
  lab.loops = 4
  const lens = new Lens(pocket, v)
  const t = new Timeline(new Experiment(lens, lab, 'training'))
  const forward = new Set<number>()
  const backward = new Set<number>()
  for (let i = 0; i < 1640; i++) {
    t.seek(i / 100)
    const { repeat, reverse, pulse, returning } = t.motion
    assert.ok(pulse >= 0 && pulse <= 1)
    if (returning === undefined) (reverse ? backward : forward).add(repeat)
    else assert.ok(returning >= 0 && returning <= 1)
  }
  assert.deepEqual([...forward], [1, 2, 3, 4])
  assert.deepEqual([...backward], [4, 3, 2, 1])
  assert.equal(lab.weights!.length, 2976)
})
