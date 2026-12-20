import test from 'node:test'
import assert from 'node:assert/strict'
import { scales, relativeRadius, readingTime } from '../src/compare.ts'
import { makePlate } from '../src/atlas.ts'
import { giant, kimi31, models } from '../src/models.ts'
import { parts } from '../src/parts.ts'
import { share } from '../src/draw/captions.ts'
import { amount } from '../src/math.ts'

test('all comparison circles share one area-per-parameter and exact stop counts', () => {
  for (const ref of scales)
    for (const item of scales) {
      assert.ok(Math.abs((relativeRadius(item.count, ref.count) ** 2 * ref.count) / item.count - 1) < 1e-12)
      assert.equal(Math.round(10 ** Math.log10(item.count)), item.count)
    }
  assert.equal(readingTime(2976), '49 min 36 sec')
  assert.equal(readingTime(scales.at(-1)!.count), '315,445 years')
})

test('the block split and square areas measure stored parameters, including the smallest slice', () => {
  for (const model of models) {
    for (const index of new Set([1, 2, model.layers])) {
      const sheet = makePlate(model, index)
      for (const measure of ['block', 'part'] as const) {
        const { left, right } = parts(model, sheet, measure)
        assert.ok(Math.abs((left.side / right.side) ** 2 - left.region.count / right.region.count) < 1e-12)
        assert.equal(Math.max(left.side, right.side), 1)
        if (measure === 'block') assert.equal(left.region.count + right.region.count, sheet.count)
        for (const part of [left, right]) assert.notEqual(share(part.region.count, sheet.count), '0%')
      }
    }
  }
  const block = makePlate(giant, 47)
  const { left, right, factor } = parts(giant, block)
  assert.equal(left.region.count, 2_097_152)
  assert.equal(right.region.count, 1_610_612_736)
  assert.equal(factor, '768×')
  assert.equal(share(left.region.count, block.count), '0.002%')
  const panels = parts(giant, block, 'block')
  assert.equal(panels.right.region.count, 103_080_280_064)
  assert.equal(amount(panels.right.region.count), '103.1B')
  assert.equal(share(panels.right.region.count, block.count), '99.45%')
  assert.equal(share(panels.left.region.count, block.count), '0.55%')
  const hybrid = makePlate(kimi31, 47)
  assert.equal(
    parts(kimi31, hybrid, 'shared').right.region.count,
    2 * parts(kimi31, hybrid).right.region.count,
  )
})
