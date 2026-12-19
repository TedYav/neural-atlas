import assert from 'node:assert/strict'
import test from 'node:test'
import { makePlate, type Region } from '../src/atlas.ts'
import { counts, pocket, vocabulary } from '../src/models.ts'
import { evaluate, examples, learn, predict, tensorKey, trainingStep } from '../src/pocket.ts'

const w = learn()
const top = (p: Float64Array) => vocabulary[p.indexOf(Math.max(...p))]

test('the pocket decoder learns the examples and predicts two tokens without updating weights', () => {
  assert.equal(w.length, counts(pocket).total)
  assert.equal(w.length, 2976)
  const original = w.slice()
  for (const {prompt,reply} of examples) {
    const a = predict(w,prompt)
    const b = predict(w,[...prompt,top(a.probabilities)])
    assert.equal(top(a.probabilities),reply[0],prompt.join(' '))
    assert.equal(top(b.probabilities),reply[1])
    assert.ok(Math.abs(a.probabilities.reduce((u,v)=>u+v,0)-1)<1e-12)
    assert.ok(a.gradients.every(g=>g===0))
    for (const [i,visit] of b.attention.entries()) for (const [j,head] of visit.entries()) {
      assert.equal(head.keys.length,prompt.length+1)
      assert.deepEqual(head.keys.slice(0,-1),a.attention[i][j].keys)
      assert.deepEqual(head.values.slice(0,-1),a.attention[i][j].values)
      assert.ok(Math.abs(head.weights.reduce((u,v)=>u+v,0)-1)<1e-12)
    }
  }
  assert.deepEqual(w,original)
})

test('every displayed linear row reconstructs its recorded activation from the visible parameters', () => {
  const result = predict(w,examples[2].prompt,2)
  assert.equal(result.attention.length, pocket.layers * 2)
  function check(r: Region) {
    const t = r.tensor
    if (!t) return r.children.forEach(check)
    const act = result.trace.get(tensorKey(t))!
    assert.ok(act, r.title)
    if (['tokens','positions','norm1','norm2','final'].includes(t.kind)) return
    for (let row=0;row<t.rows;row++) {
      const start = t.start + row * t.cols
      const sum = act.input.reduce((a,b,i)=>a+b*w[start+i],t.bias ? w[start+t.cols-1] : 0)
      assert.ok(Math.abs(sum-act.output[row]) < 1e-12)
    }
  }
  for (let i=0;i<pocket.layers+2;i++) check(makePlate(pocket,i))
})

test('reverse-mode gradients agree with numerical central differences, including shared & recurrent weights', () => {
  const context = examples[1]
  const original = w.slice()
  for (const loops of [1,2]) {
    const loss = () => evaluate(original,context.prompt,context.reply[0],loops)
    const base = loss()
    const epsilon = 1e-5
    for (let i=0; i<w.length; i+=loops===1 ? 1 : 11) {
      original[i] = w[i]+epsilon
      const hi = loss().loss
      original[i] = w[i]-epsilon
      const lo = loss().loss
      original[i] = w[i]
      const numerical = (hi-lo)/(2*epsilon)
      assert.ok(Math.abs(numerical - base.gradients[i]) < 1e-6*(1+Math.abs(numerical)),
        `parameter ${i}, passes ${loops}: ${numerical} vs ${base.gradients[i]}`)
    }
  }
})

test('one real gradient step reduces loss without mutating its snapshot', () => {
  for (const {prompt,reply} of examples) for (const loops of [1,2,3,4]) {
    const before = evaluate(w,prompt,reply[0],loops)
    const { next, after, rate } = trainingStep(w,before)
    assert.ok(rate>0)
    assert.ok(after.loss < before.loss)
    assert.ok(after.probabilities[after.target] > before.probabilities[before.target])
    assert.ok(next.every((x,i)=>x === w[i]-rate*before.gradients[i]))
  }
})
