import assert from 'node:assert/strict'
import test from 'node:test'
import { makePlate, into } from '../src/atlas.ts'
import { activeSize, blockAt, counts, giant, kimi2, kimi31, models, plateStart } from '../src/models.ts'
import { Lens } from '../src/navigate.ts'
import { aim, locate } from '../src/location.ts'
import { Experiment, Lab } from '../src/experiment.ts'

const screen = { w: 1366, h: 660, dpr: 2 }

test('the picker is strictly ascending, independent of the starting model', () => {
  assert.deepEqual(
    models.map((m) => m.id),
    ['pocket', 'gpt2', 'mixtral', 'llama', 'kimi-k2', 'kimi-k31', 'giant'],
  )
  for (let i = 1; i < models.length; i++) assert.ok(counts(models[i - 1]).total < counts(models[i]).total)
})

test('Moonshot shapes reconcile with independent sums of the published tensor headers', () => {
  // One logical parameter per FP8 entry, two per packed MXFP4 byte.
  // Exclude storage scales and K2 rotary frequency buffers.
  const k = counts(kimi2)
  assert.equal(k.total, 1_026_408_232_448)
  assert.equal(k.active, 32_861_500_928)
  assert.equal(k.blocks[1].total, 17_059_365_248)
  assert.equal(k.blocks[0].attention, 101_124_096)
  assert.equal(activeSize(kimi2), 32e9)
  const c = counts(kimi31)
  assert.equal(c.total, 2_780_110_363_392)
  assert.equal(c.vision, 401_214_464 + 46_144_512)
  assert.equal(c.active, 105_542_546_176)
  assert.equal(activeSize(kimi31), 104e9)
  assert.equal(c.blocks[0].total, 1_170_446_592)
  assert.equal(c.blocks[1].total, 30_228_720_256)
  assert.equal(c.blocks[3].total, 30_024_614_528)
  assert.equal(c.blocks.filter((b) => b.a.method === 'kda').length, 69)
  assert.equal(c.blocks.filter((b) => b.a.method === 'dsa').length, 24)
  assert.equal(blockAt(kimi31, 93).a.method, 'dsa')
  for (const m of [kimi2, kimi31]) {
    const e = new Experiment(new Lens(m, screen), new Lab(m), 'training')
    assert.deepEqual(e.experts(1), [])
    assert.equal(new Set(e.experts(2)).size, m.active)
    const feed = makePlate(m, 2).children[1]
    assert.equal(feed.children.filter((n) => n.role === 'shared').length, m.kimi!.shared)
    const experts = feed.children.filter((n) => n.role === 'expert')
    assert.equal(experts.length, m.experts)
    assert.equal(experts.at(-1)!.start + experts.at(-1)!.count, plateStart(m, 3))
    for (const item of experts) {
      const weight = into(item).at(-1)!
      assert.equal(e.gradient(weight.tensor!, weight.start) !== 0, e.route(2, item.index))
    }
  }
})

test('the full address identifies the weight even when a local index repeats', () => {
  const lens = new Lens(giant, screen)
  const id = '47:04:E:83:227'
  assert.ok(aim(lens, id))
  assert.equal(lens.centerPath().at(-1)!.address, id)
  const path = locate(lens, id)!
  assert.deepEqual(
    path.map((n) => n.title),
    ['Block 47', 'Mixture of experts', 'Expert 04', 'Expand', 'Neuron 83', 'Weight'],
  )
  for (const next of ['48:04:E:83:227', '47:03:E:83:227', '47:04:G:83:227', '47:H004:Q:83:227']) {
    assert.notEqual(locate(lens, next)!.at(-1)!.start, path.at(-1)!.start)
  }
  const kimi = new Lens(kimi31, screen)
  for (const id of [
    '47:896:G:3072:3584',
    '48:AX:IQ:4096:1536',
    '48:S02:C:7168:3072',
    'IN:IMG:27:E:4096:1024',
    'OUT:L:163840:7168',
  ]) {
    assert.ok(aim(kimi, id), id)
    assert.equal(kimi.centerPath().at(-1)!.address, id)
  }
  for (const invalid of [
    '00',
    '47:04:E:0:0',
    '47:04:E:83:227:1',
    '47:99',
    '47:04:<script>',
    '47:04:E:83:b',
    '48:AX',
    'IN:IMG',
  ])
    assert.equal(locate(lens, invalid), undefined)
})

test('every hierarchy address is unambiguous, including aliases, biases and expert banks', () => {
  for (const model of models) {
    const lens = new Lens(model, screen)
    for (const index of new Set([0, 1, 2, Math.min(4, model.layers), model.layers, model.layers + 1])) {
      const seen = new Set<string>()
      function verify(r: ReturnType<typeof makePlate>) {
        assert.ok(!seen.has(r.address), r.address)
        seen.add(r.address)
        assert.equal(locate(lens, r.address)?.at(-1), r)
        for (const child of r.children) verify(child)
      }
      verify(lens.plate(index))
    }
  }
  const gpt = new Lens(
    models.find((m) => m.id === 'gpt2')!,
    screen,
  )
  assert.equal(locate(gpt, '06:H01:Q:1:b')!.at(-1)!.title, 'Bias')
  assert.equal(locate(gpt, '06:H01:Q:1:769'), undefined)
  assert.equal(locate(gpt, 'IN:T:50257:768')!.at(-1)!.start, locate(gpt, 'OUT:L:50257:768')!.at(-1)!.start)
})
