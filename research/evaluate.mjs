/** Run the frozen evaluation on every reserved camera, then build the gallery. */
import { readFile, writeFile, mkdir } from "node:fs/promises"
import { createHash } from "node:crypto"
import assert from "node:assert/strict"
import { loadPack } from "../bin/fit.mjs"
import { deviceForNode } from "../bin/device.mjs"
import { renderPNG } from "../bin/png.mjs"
import { compile, Engine } from "../docs/engine/gpu.mjs"
import { encode, decode } from "../docs/engine/codec.mjs"
import { evaluate } from "../docs/engine/metrics.mjs"
import { postcard } from "../docs/engine/export.mjs"
import { initialize } from "../docs/engine/pack.mjs"
import { FLOATS } from "../docs/engine/layout.mjs"
import { profiles } from "./study.mjs"

const cards = { studio: 1000000, medium: 300000, small: 100000 }
const names = { flight: "Flight Helmet", stone: "Buddha Head" }
const hash = (x) => createHash("sha256").update(x).digest("hex")
const json = (dest, val) => writeFile(dest, JSON.stringify(val, null, 2) + "\n")
const shell = await readFile("docs/assets/shell.html", "utf8")
const { gpu, device, code } = await deviceForNode()
const report = { seed: 42, metric: "mean foreground PSNR, dB", scenes: {} }
const gallery = {}
const histories = {}
const blob = (dir) =>
  readFile(dir + ".float").then((v) => new Float32Array(v.buffer, v.byteOffset, v.byteLength / 4))
const log = (name, m) => console.log(name, m.foreground.toFixed(4), m.full.toFixed(4), m.iou.toFixed(5))
try {
  const program = await compile(device, code)
  await mkdir("dist", { recursive: true })
  await mkdir("results", { recursive: true })
  for (const [key, name] of Object.entries(names)) {
    const folder = "docs/scenes/" + key
    const packs = await Promise.all(
      ["train", "validation", "test"].map((split) =>
        loadPack("work/packs/" + key + "-" + split + ".posttrain"),
      ),
    )
    const [train, val, test] = packs
    const { views, width, height, credit } = test.meta
    assert.deepEqual(
      packs.map((v) => v.meta.split),
      ["train", "validation", "test"],
    )
    const ids = packs.flatMap((p) => p.meta.views.map((v) => v.name))
    assert.equal(new Set(ids).size, ids.length)
    assert.deepEqual(
      packs.map((p) => p.meta.views.length),
      key === "stone" ? [47, 6, 14] : [96, 12, 24],
    )
    assert.equal(test.seeds.length, 0)
    assert.equal(val.seeds.length, 0)
    await mkdir(folder + "/source", { recursive: true })
    // Ship a display-only reference for each held-out pose. This array is
    // never passed to an optimizer. The browser training packs have no overlap.
    const cameras = []
    const stride = width * height * 4
    for (const [i, v] of views.entries()) {
      const pixel = test.rgba.subarray(i * stride, (i + 1) * stride)
      const rgba = Float32Array.from(pixel, (x, k) =>
        k % 4 === 3 ? x / 255 : (x * pixel[(k & ~3) + 3]) / 65025,
      )
      const source = folder + "/source/" + i + ".png"
      await writeFile(source, renderPNG(width, height, rgba))
      cameras.push({ ...v, file: i + ".png" })
    }
    const entry = {
      name,
      width,
      height,
      credit,
      trainingViews: train.meta.views.length,
      validationViews: val.meta.views.length,
      cameras,
      tiers: {},
    }
    const summary = {
      trainingViews: entry.trainingViews,
      validationViews: entry.validationViews,
      testViews: views.length,
      width,
      height,
      profiles: {},
    }
    const engine = new Engine(device, program, test, 32768)
    const initial = await evaluate(engine, initialize(train.seeds))
    summary.initial = initial
    entry.initial = initial.foreground
    log(key + " initial", initial)
    for (const [tag, settings] of Object.entries(profiles)) {
      const prefix = "work/study/" + tag + "-" + key
      const raw = await blob(prefix)
      const run = JSON.parse(await readFile(prefix + ".json", "utf8"))
      for (const [k, v] of Object.entries({ directional: true, isotropic: false, ...settings })) {
        assert.equal(run[k], v, key + "/" + tag + "/" + k)
      }
      assert.equal(run.seed, report.seed)
      assert.equal(run.referencesLost, 0)
      assert.equal(raw.length, settings.budget * FLOATS)
      const full = await evaluate(engine, raw)
      const result = {
        ...settings,
        sha256: hash(new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength)),
        fullPrecision: full,
      }
      histories[key + "-" + tag] = run
      log(key + " " + tag, full)
      if (Object.hasOwn(cards, tag)) {
        const post = encode(raw, { name, credit })
        const unpacked = decode(post)
        const compact = await evaluate(engine, unpacked.raw)
        const html = postcard(shell, post)
        const htmlBytes = Buffer.byteLength(html)
        assert.ok(htmlBytes <= cards[tag], "HTML exceeds declared size")
        const model = {
          points: settings.budget,
          steps: settings.steps,
          postBytes: post.length,
          packedFloatBytes: settings.budget * 23 * 4,
          htmlBytes,
          limit: cards[tag],
          sha256: hash(post),
          htmlSha256: hash(html),
        }
        await writeFile(folder + "/" + tag + ".post", post)
        await writeFile("dist/Splatpost-" + key + "-" + tag + ".html", html)
        await writeFile("dist/" + key + "-" + tag + ".post", post)
        result.compact = compact
        result.storage = model
        entry.tiers[tag] = {
          ...model,
          foreground: compact.foreground,
          full: compact.full,
          iou: compact.iou,
          before: full.foreground,
          perView: compact.views.map((v) => v.foreground),
        }
        log("  encoded " + htmlBytes + " bytes", compact)
      }
      summary.profiles[tag] = result
    }
    engine.destroy()
    report.scenes[key] = summary
    gallery[key] = entry
  }
  await json("docs/scenes/index.json", gallery)
  await json("results/benchmark.json", report)
  await json("results/training.json", histories)
} finally {
  device.destroy()
}
