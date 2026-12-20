import { parsePack, initialize } from "../docs/engine/pack.mjs"
import { Engine, compile } from "../docs/engine/gpu.mjs"
import { Training } from "../docs/engine/train.mjs"
import { evaluate } from "../docs/engine/metrics.mjs"
import { encode, decode } from "../docs/engine/codec.mjs"
import { FLOATS } from "../docs/engine/layout.mjs"
import { deviceForNode } from "./device.mjs"
import { readFile } from "node:fs/promises"

const display = (n) => Math.round(n * 1000) / 1000
export const loadPack = async (path) => parsePack(await readFile(path))

/** Fit one object, never looking at validation or test pixels during an update. */
export async function fit(pack, options, progress = () => {}) {
  if (pack.meta.split !== "train" || !pack.meta.points)
    throw new Error("Choose a training capture with seeds")
  const {
    budget = 32768,
    steps = 4800,
    seed = 42,
    directional = true,
    isotropic = false,
    validation,
    preview,
  } = options
  if (validation && validation.meta.split !== "validation")
    throw new Error("Only validation views may be monitored")
  const { gpu, device, adapter, code } = await deviceForNode()
  let engine, monitor
  try {
    const program = await compile(device, code)
    engine = new Engine(device, program, pack, budget)
    const training = new Training(engine, { steps, seed, budget, directional, isotropic })
    if (validation) monitor = new Engine(device, program, validation, budget)
    const history = []
    const report = {
      scene: pack.meta.name,
      trainingViews: pack.meta.views.length,
      width: pack.meta.width,
      height: pack.meta.height,
      steps,
      budget,
      seed,
      directional,
      isotropic,
      initial: pack.meta.points,
      adapter: [adapter.info.vendor, adapter.info.architecture].join(" ").trim(),
      node: process.version,
      history,
    }
    let active = 0,
      threshold = 0
    const record = async () => {
      const raw = await engine.model()
      const checkpoint = { step: training.step, points: engine.count, seconds: display(active / 1000) }
      if (monitor) {
        const { foreground, full, iou } = await evaluate(monitor, raw)
        checkpoint.validation = { foreground, full, iou }
      }
      history.push(checkpoint)
      progress(checkpoint)
      if (preview) await preview(raw, training.step)
      threshold += Math.max(1, Math.floor(steps / 12))
    }
    await record()
    while (training.step < steps) {
      const start = performance.now()
      await training.advance(12)
      active += performance.now() - start
      if (training.step >= threshold && training.step !== steps) await record()
    }
    await record()
    const raw = await engine.model()
    const encodeStart = performance.now()
    const post = encode(raw, pack.meta)
    report.encodingSeconds = display((performance.now() - encodeStart) / 1000)
    report.optimizationSeconds = display(active / 1000)
    report.referencesLost = 0
    report.postBytes = post.length
    if (monitor) {
      const { views, ...summary } = await evaluate(monitor, decode(post).raw)
      report.compressedValidation = summary
    }
    if (raw.length !== budget * FLOATS) throw new Error("Fit missed its requested size")
    return { raw, post, report }
  } finally {
    monitor?.destroy()
    engine?.destroy()
    device.destroy()
  }
}
