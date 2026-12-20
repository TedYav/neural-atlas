import test from 'node:test'
import assert from 'node:assert/strict'
import {
  counts,
  gpt,
  mixtral,
  llama,
  giant,
  models,
  plateStart,
  helloWork,
  pocket,
  projectionWork,
} from '../src/models.ts'

test('parameter totals include biases and norms, and count tied tables only once', () => {
  assert.equal(counts(gpt).total, 124_439_808)
  assert.equal(counts(mixtral).total, 46_702_792_704)
  assert.equal(counts(llama).total, 405_853_388_800)
  assert.equal(counts(giant).total, 9_954_672_001_024)
  assert.equal(counts(mixtral).active, 12_879_925_248)
  assert.equal(counts(gpt).output, 2 * gpt.width)
  assert.equal(counts({ ...gpt, tied: false }).total - counts(gpt).total, gpt.width * gpt.vocab)
})

test('each block has a unique contiguous range of safe integer addresses', () => {
  for (const m of models) {
    const c = counts(m)
    assert.equal(plateStart(m, 1), c.embedding)
    for (let b = 1; b <= m.layers; b++)
      assert.equal(plateStart(m, b + 1) - plateStart(m, b), c.blocks[b - 1].total)
    assert.equal(plateStart(m, m.layers + 1) + c.output, c.total)
    assert.ok(Number.isSafeInteger(c.total))
  }
})

test('hello counts scalar multiplies in the two cached decode steps, not every stored weight', () => {
  assert.equal(helloWork(gpt), 247_119_360)
  assert.equal(helloWork(pocket), 5328)
  assert.equal(projectionWork(giant, 2) - projectionWork(giant, 1), 2 * giant.width * giant.layers)
  assert.equal(
    helloWork({ ...giant, active: 3 }) - helloWork(giant),
    6 * giant.layers * giant.width * giant.hidden,
  )
  assert.equal(projectionWork(pocket, 1, 2), projectionWork(pocket, 1) * 2 - pocket.width * pocket.vocab)
})
