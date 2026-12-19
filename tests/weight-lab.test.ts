import test from 'node:test'
import assert from 'node:assert/strict'
import { Lab } from '../src/experiment.ts'
import { pocket } from '../src/models.ts'
import { Lens } from '../src/navigate.ts'
import { WeightTrial, exampleWeight } from '../src/weight-lab.ts'

test('a single real parameter can change a prediction without mutating the live model', () => {
  const lens = new Lens(pocket, { w: 1240, h: 720, dpr: 1 })
  const lab = new Lab(pocket)
  const r = exampleWeight(lens, lab).at(-1)!
  const trial = new WeightTrial(lab, r)
  const initial = lab.weights!.slice()
  const winner = () => trial.distribution.find((p) => p.winner)!.token
  assert.equal(winner(), 'blue')
  trial.set(-2)
  assert.equal(winner(), 'black')
  const c = trial.calculation
  assert.ok(Math.abs(c.parts!.reduce((sum, t) => sum + t.input * t.weight, 0) - c.sum!) < 1e-12)
  assert.deepEqual(lab.weights, initial)
  trial.set(trial.initial)
  assert.deepEqual(trial.current.probabilities, trial.baseline.probabilities)
})
