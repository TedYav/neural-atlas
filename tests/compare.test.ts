import test from 'node:test'
import assert from 'node:assert/strict'
import { scales, relativeRadius, readingTime } from '../src/compare.ts'

test('all comparison circles share one area-per-parameter and exact stop counts', () => {
  for (const ref of scales)
    for (const item of scales) {
      assert.ok(Math.abs((relativeRadius(item.count, ref.count) ** 2 * ref.count) / item.count - 1) < 1e-12)
      assert.equal(Math.round(10 ** Math.log10(item.count)), item.count)
    }
  assert.equal(readingTime(2976), '49 min 36 sec')
  assert.equal(readingTime(scales.at(-1)!.count), '315,445 years')
})
