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

test('new decoders reconcile with the published headers and logical tensor totals', () => {
  const expected = {
    'stories-260k': 260_032,
    'stories-2m': 1_961_622,
    'stories-15m': 15_191_712,
    smollm2: 361_821_120,
    tinyllama: 1_100_048_384,
    'llama-3b': 3_212_749_824,
    'llama-8b': 8_030_261_248,
    'mistral-24b': 23_572_403_200,
    'llama-70b': 70_553_706_496,
    'mixtral-22b': 140_620_634_112,
  }
  for (const [id, total] of Object.entries(expected)) {
    const model = models.find((m) => m.id === id)!
    assert.equal(model.data, 'illustrated')
    assert.ok(model.sources.length > 0)
    assert.equal(counts(model).total, total, id)
  }
  assert.equal(counts(models.find((m) => m.id === 'mixtral-22b')!).active, 39_152_031_744)
})

test('Mistral Small scores and mixes 32 heads of width 128 inside its 5,120-wide stream', () => {
  const m = models.find((m) => m.id === 'mistral-24b')!
  assert.equal(counts(m).blocks[0].mix, 4096 * 5120)
  assert.equal(projectionWork(m, 2) - projectionWork(m, 1), 40 * 2 * 32 * 128)
})
