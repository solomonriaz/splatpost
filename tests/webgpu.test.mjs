import test from "node:test"
import assert from "node:assert/strict"
import { deviceForNode } from "../bin/device.mjs"
import { compile, Engine } from "../docs/engine/gpu.mjs"
import { fixture, scalarRender, perturb, loss } from "./reference.mjs"

test("WebGPU integration", { skip: process.env.SPLATPOST_SKIP_GPU === "1" }, async (t) => {
  const { gpu, device, code } = await deviceForNode()
  t.after(() => device.destroy())
  const program = await compile(device, code)
  const { raw, pack } = fixture()
  const engine = new Engine(device, program, pack, 3)
  t.after(() => engine.destroy())
  await t.test("premultiplied RGBA matches an independent scalar renderer", async () => {
    engine.setModel(raw)
    const actual = await engine.render(0)
    const expected = scalarRender(raw, pack.meta.views[0], 24, 16)
    const max = Math.max(...actual.map((v, i) => Math.abs(v - expected[i])))
    assert.ok(max < 3e-5, "max component error " + max)
  })
  for (const squared of [true, false]) {
    await t.test(
      (squared ? "L2" : "robust") + " gradients match central differences for all 66 parameters",
      async () => {
        engine.setModel(raw)
        engine.submit([{ index: 0, differentiate: true, squared }])
        const actual = await engine.read("records")
        let worst = 0
        const bad = []
        for (let i = 0; i < 3; i++)
          for (const k of [
            0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26,
          ]) {
            const j = i * 28 + k
            const eps = 1e-6
            const numeric =
              (loss(perturb(raw, j, eps), pack, squared) - loss(perturb(raw, j, -eps), pack, squared)) /
              (2 * eps)
            const analytic = actual[i * 32 + k]
            const discrepancy = Math.abs(analytic - numeric) / Math.max(1, Math.abs(numeric))
            if (discrepancy > 0.002) bad.push([i, k, numeric, analytic])
            worst = Math.max(worst, discrepancy)
          }
        assert.deepEqual(bad, [])
        t.diagnostic("Worst scaled derivative error " + worst.toExponential(3))
      },
    )
  }
  await t.test("updating on validation or test images is forbidden", () => {
    const old = pack.meta.split
    for (const split of ["validation", "test"]) {
      pack.meta.split = split
      assert.throws(() => engine.submit([{ index: 0, update: true }]), /training frames/)
    }
    pack.meta.split = old
  })
  await t.test("50 updates decrease the independent loss", async () => {
    engine.setModel(raw)
    for (let i = 0; i < 50; i += 10)
      engine.submit(
        Array.from({ length: 10 }, (_, j) => ({ index: 0, step: i + j + 1, steps: 50, update: true })),
      )
    const now = await engine.model()
    assert.ok(loss(now, pack, false) < loss(raw, pack, false))
  })
  await t.test("tile overflow fails explicitly across submissions", async () => {
    const crowded = new Engine(device, program, pack, 2050)
    try {
      crowded.setModel(Float32Array.from({ length: 2050 * 28 }, (_, i) => raw[i % 28]))
      crowded.submit([{ index: 0 }])
      crowded.setModel(raw)
      crowded.submit([{ index: 0 }])
      await assert.rejects(crowded.check(), /capacity exceeded/)
    } finally {
      crowded.destroy()
    }
  })
})
