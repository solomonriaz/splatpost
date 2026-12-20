import { FLOATS, RECORD } from "./layout.mjs"
import { initialize } from "./pack.mjs"
import { cameraOrder } from "./random.mjs"
import { maxSplats } from "./gpu.mjs"

function direction(raw, k, axis) {
  const x = raw[k + 8],
    y = raw[k + 9],
    z = raw[k + 10],
    w = raw[k + 11]
  switch (axis) {
    case 0:
      return [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)]
    case 1:
      return [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)]
    default:
      return [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]
  }
}

// Bounded density control. Scores are measured in the training views only.
// Split a broad high-error Gaussian along its principal axis while preserving
// the first two spatial moments of the resulting equal-weight mixture.
export function redistribute(raw, moments, records, goal, isotropic = false) {
  const count = raw.length / FLOATS
  if (
    !Number.isInteger(goal) ||
    goal < count ||
    goal > count * 2 ||
    goal > maxSplats ||
    records.length !== RECORD * count ||
    moments.length !== 2 * FLOATS * count
  )
    throw new Error("Infeasible split budget")
  const scores = new Float64Array(count)
  const rank = new Uint32Array(count)
  for (let i = 0; i < count; i++) {
    rank[i] = i
    const j = RECORD * i + FLOATS
    const mass = records[j]
    const error = records[j + 1]
    const grad = records[j + 2]
    // Reward high residual over a large footprint, softened by sqrt(area).
    scores[i] = (error + 0.75 * grad) / Math.pow(mass + 1, 0.28)
  }
  rank.sort((a, b) => scores[b] - scores[a] || a - b)
  const model = new Float32Array(goal * FLOATS),
    state = new Float32Array(goal * 2 * FLOATS)
  model.set(raw)
  state.set(moments)
  const splits = goal - count
  for (let t = 0; t < splits; t++) {
    const i = rank[t],
      k = i * FLOATS,
      l = (count + t) * FLOATS
    const axis =
      raw[k + 4] >= raw[k + 5] && raw[k + 4] >= raw[k + 6] ? 0 : raw[k + 5] >= raw[k + 6] ? 1 : 2
    const dir = direction(raw, k, axis)
    const length = Math.exp(raw[k + 4 + axis])
    const factor = 0.76
    const shrink = 0.5 * Math.log(1 - factor * factor)
    const alpha = 1 / (1 + Math.exp(-raw[k + 3]))
    const a = Math.min(0.94, alpha * 0.91)
    model.set(raw.subarray(k, k + FLOATS), l)
    model[k + 3] = model[l + 3] = Math.log(a / (1 - a))
    for (let d = 0; d < 3; d++) {
      model[k + d] -= factor * length * dir[d]
      model[l + d] += factor * length * dir[d]
      if (d === axis || isotropic) {
        model[k + 4 + d] = model[l + 4 + d] = Math.max(-7.6, raw[k + 4 + d] + shrink)
      }
    }
    // Reset momentum but inherit the parent's scale of recent gradients.
    state.fill(0, 2 * k, 2 * k + FLOATS)
    state.set(moments.subarray(2 * k + FLOATS, 2 * k + 2 * FLOATS), 2 * l + FLOATS)
  }
  return { model, moments: state }
}

export function splitPlan(initial, budget, steps) {
  if (!Number.isInteger(budget) || budget < initial || budget > maxSplats || !initial)
    throw new Error("Budget must cover the seed cloud and fit in 65,535 splats")
  if (!Number.isInteger(steps) || steps < 1 || steps > 100000)
    throw new Error("Step count must be in [1,100000]")
  const plan = new Map()
  if (budget === initial) return plan
  const rounds = Math.max(Math.ceil(Math.log2(budget / initial)), Math.min(8, budget - initial))
  if (steps < rounds * 3) throw new Error("Too few steps for density control")
  let count = initial
  for (let r = 1; r <= rounds; r++) {
    const t = Math.floor(steps * (0.1 + (0.57 * r) / rounds))
    const goal = r === rounds ? budget : Math.round(initial * (budget / initial) ** (r / rounds))
    if (goal > count) plan.set(t, goal)
    count = goal
  }
  return plan
}

// The UI owns this loop one batch at a time. No synchronous waits or hidden
// server process. A paused session retains the complete optimizer state.
export class Training {
  constructor(
    engine,
    {
      budget = engine.capacity,
      steps = 2000,
      seed = 42,
      isotropic = false,
      directional = true,
      opacity = 0.39,
    } = {},
  ) {
    const { meta, seeds } = engine.pack
    if (meta.split !== "train" || budget > engine.capacity)
      throw new Error("Invalid training pack or budget")
    this.plan = splitPlan(meta.points, budget, steps)
    this.order = cameraOrder(meta.views.length, steps, seed)
    this.directional = directional
    this.isotropic = isotropic
    this.step = 0
    this.steps = steps
    this.engine = engine
    engine.setModel(initialize(seeds, opacity))
  }
  async advance(size = 8) {
    const { engine, steps, order, plan, isotropic } = this
    if (this.step >= steps) return false
    if (!Number.isInteger(size) || size < 1 || size > 16) throw new Error("Invalid batch length")
    const batch = []
    while (batch.length < size && this.step < steps) {
      const index = order[this.step++]
      batch.push({
        index,
        step: this.step,
        steps,
        update: true,
        isotropic,
        directional: this.directional,
      })
      if (plan.has(this.step)) break
    }
    engine.submit(batch)
    if (plan.has(this.step)) {
      const [raw, state, records] = await Promise.all([
        engine.model(),
        engine.read("moments", 2 * FLOATS * engine.count),
        engine.read("records", RECORD * engine.count),
      ])
      const next = redistribute(raw, state, records, plan.get(this.step), isotropic)
      engine.setModel(next.model, next.moments)
    }
    await engine.device.queue.onSubmittedWorkDone()
    return true
  }
}
