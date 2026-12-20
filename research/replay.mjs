// Recheck the published models with Node alone. No download, device, or npm
// dependency. This uses double precision, explicit 3D covariance matrices
// and back-to-front compositing, independently of the production shaders.
import assert from "node:assert/strict"
import { readFile } from "node:fs/promises"
import { createHash } from "node:crypto"
import { parseArgs } from "node:util"
import { scalarRender } from "../tests/reference.mjs"
import { parsePack, initialize } from "../docs/engine/pack.mjs"
import { decode, encode } from "../docs/engine/codec.mjs"
import { compare } from "../docs/engine/metrics.mjs"
import { postcard } from "../docs/engine/export.mjs"

const { values } = parseArgs({ options: { full: { type: "boolean" } } })
const root = new URL("../", import.meta.url)
const file = (p, encoding) => readFile(new URL(p, root), encoding)
const json = async (p) => JSON.parse(await file(p, "utf8"))
const hash = (v) => createHash("sha256").update(v).digest("hex")
const report = await json("results/benchmark.json")
const catalogue = await json("docs/scenes/index.json")
const template = await file("docs/assets/shell.html", "utf8")
const maxError = { foreground: 0, full: 0, iou: 0 }
let checks = 0

function measure(label, raw, pack, expected) {
  const { views, width, height } = pack.meta,
    stride = 4 * width * height
  assert.equal(expected.views.length, views.length)
  const means = { foreground: 0, full: 0, iou: 0 }
  for (const [index, view] of views.entries()) {
    const target = expected.views[index]
    assert.equal(target.name, view.name)
    const frame = scalarRender(raw, view, width, height)
    const scores = compare(frame, pack.rgba.subarray(index * stride, (index + 1) * stride))
    for (const metric of Object.keys(means)) {
      const delta = Math.abs(scores[metric] - target[metric])
      // Float32 depth ties, hardware math and early termination introduce
      // small differences, especially near a 0.5 mask boundary.
      assert.ok(
        delta <= (metric === "iou" ? 0.0005 : 0.02),
        label + " " + view.name + " " + metric + " gap " + delta,
      )
      maxError[metric] = Math.max(maxError[metric], delta)
      means[metric] += scores[metric] / views.length
    }
    checks++
  }
  for (const metric of Object.keys(means)) {
    const average = expected.views.reduce((s, v) => s + v[metric], 0) / views.length
    assert.ok(Math.abs(average - expected[metric]) < 1e-9, "Incorrect reported mean")
  }
  console.log(
    label.padEnd(24),
    means.foreground.toFixed(4) + " dB",
    means.full.toFixed(4) + " dB",
    means.iou.toFixed(5),
  )
}
console.log("Scene / fit".padEnd(24), "Foreground  Whole image  Mask IoU")
for (const scene of ["stone", "flight"]) {
  const study = report.scenes[scene],
    data = catalogue[scene]
  const train = await parsePack(await file("docs/examples/" + scene + ".posttrain"))
  const test = await parsePack(await file("research/heldout/" + scene + "-test.posttrain"))
  assert.equal(train.meta.split, "train")
  assert.equal(test.meta.split, "test")
  assert.equal(test.seeds.length, 0)
  assert.equal(test.meta.views.length, study.testViews)
  assert.equal(train.meta.views.length, study.trainingViews)
  const ids = [...train.meta.views, ...test.meta.views].map((v) => v.name)
  assert.equal(ids.length, new Set(ids).size)
  assert.deepEqual(
    data.cameras.map(({ file, ...camera }) => camera),
    test.meta.views,
  )
  measure(scene + "/initial", initialize(train.seeds), test, study.initial)
  for (const [tag, fit] of Object.entries(study.profiles)) {
    const label = scene + "/" + tag
    let raw
    if (values.full) {
      const weights = await file("work/study/" + tag + "-" + scene + ".float")
      assert.equal(hash(weights), fit.sha256)
      raw = new Float32Array(weights.buffer, weights.byteOffset, weights.length / 4)
      measure(label + " float", raw, test, fit.fullPrecision)
    }
    if (!fit.compact) continue
    const bytes = await file("docs/scenes/" + scene + "/" + tag + ".post")
    assert.equal(hash(bytes), fit.storage.sha256)
    const card = postcard(template, bytes)
    assert.equal(hash(card), fit.storage.htmlSha256)
    assert.equal(Buffer.byteLength(card), fit.storage.htmlBytes)
    assert.ok(fit.storage.htmlBytes <= fit.storage.limit)
    const decoded = decode(bytes)
    if (raw) assert.equal(hash(encode(raw, decoded.meta)), fit.storage.sha256)
    measure(label, decoded.raw, test, fit.compact)
  }
}
console.log("Checked", checks, "renders. Largest absolute gaps vs. the WebGPU report", maxError)
