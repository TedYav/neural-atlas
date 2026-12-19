import { strict as assert } from 'node:assert'
import test from 'node:test'
import {
  cell,
  cellAt,
  into,
  makePlate,
  packing,
  pathAt,
  sampleWeight,
  visitCells,
  type Region,
} from '../src/atlas.ts'
import { center } from '../src/math.ts'
import { counts, models, plateStart } from '../src/models.ts'

test('all trainable tensors form a partition of each model, excluding aliases', () => {
  for (const m of models) {
    let offset = 0
    function check(r: Region) {
      if (r.tensor?.shared) {
        assert.equal(r.start, 0)
        assert.equal(r.count, m.width * m.vocab)
        return
      }
      assert.equal(r.start, offset)
      if (r.tensor) offset += r.tensor.cols * r.tensor.rows
      else r.children.forEach(check)
      assert.equal(r.start + r.count, offset, r.title)
    }
    for (let plate = 0; plate <= m.layers + 1; plate++) {
      assert.equal(plateStart(m, plate), offset)
      check(makePlate(m, plate))
    }
    assert.equal(offset, counts(m).total)
  }
})

test('ragged grids round trip, including prime vocabulary sizes and thin biases', () => {
  for (const count of [1, 2, 31, 768, 769, 14336, 50257, 128256]) {
    const box = { x: 0.048, y: 0.12, w: 0.2, h: 0.6 }
    const g = packing(box, count, 1.5)
    let emitted = 0
    visitCells(g, box, (i, rect) => {
      const { x, y } = center(rect)
      assert.equal(cellAt(g, x, y), i)
      assert.equal(i, emitted++)
    })
    assert.equal(emitted, count)
    const last = cell(g, count - 1)
    const visible: number[] = []
    visitCells(g, { ...center(last), w: 0.00001, h: 0.00001 }, (i) => visible.push(i))
    assert.deepEqual(visible, [count - 1])
  }
})

test('each matrix, neuron and scalar survives a return trip from its local coordinates', () => {
  for (const m of models)
    for (const i of [0, m.layers, m.layers + 1]) {
      const root = makePlate(m, i)
      function check(node: Region) {
        if (node.tensor) {
          for (const [row, col] of [
            [0, 0],
            [node.tensor.rows - 1, node.tensor.cols - 1],
          ]) {
            const weight = into(node, row, col).at(-1)!
            const pos = center(weight.box)
            const result = pathAt(root, pos.x, pos.y).at(-1)!
            assert.equal(result.start, node.start + row * node.tensor.cols + col)
            assert.equal(weight.start, result.start)
            assert.equal(
              sampleWeight(m, node.tensor, weight.start),
              sampleWeight(m, result.tensor!, result.start),
            )
          }
        } else node.children.forEach(check)
      }
      check(root)
    }
})
