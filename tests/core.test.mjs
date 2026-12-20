import { test } from "node:test"
import assert from "node:assert/strict"
import { deflateSync } from "node:zlib"
import { readFile } from "node:fs/promises"
import { createHash } from "node:crypto"
import { prng, cameraOrder } from "../docs/engine/random.mjs"
import { decode, encode, byteBudget } from "../docs/engine/codec.mjs"
import { cardSize, postcard } from "../docs/engine/export.mjs"
import { parsePack, forBudget, initialize } from "../docs/engine/pack.mjs"
import { splitPlan, redistribute } from "../docs/engine/train.mjs"
import { compare } from "../docs/engine/metrics.mjs"
import { Sorter } from "../docs/engine/viewer.mjs"
import { orbitCamera, bounds } from "../docs/engine/orbit.mjs"
import { FLOATS as S, RECORD } from "../docs/engine/layout.mjs"
import { fixture } from "./reference.mjs"

const hash = (b) => createHash("sha256").update(b).digest("hex")
const template = await readFile(new URL("../docs/assets/shell.html", import.meta.url), "utf8")
const meta = { name: "A </script> & 石", credit: "© CC BY 4.0" }
const sample = fixture()
function models(n, directional = false) {
  const m = new Float32Array(n * S)
  const rng = prng(129)
  for (let i = 0; i < n * S; i += S) {
    const q = Array.from({ length: 4 }, () => rng() - 0.5)
    const d = Math.hypot(...q)
    m.set(
      [
        rng() * 2 - 1,
        rng() * 2 - 1,
        0.3,
        -2 + rng() * 6,
        -7 + rng() * 4,
        -4,
        -5,
        0,
        ...q.map((x) => x / d),
        rng(),
        rng(),
        rng(),
      ],
      i,
    )
    if (directional)
      for (let j = 0; j < 3; j++) {
        const t = ((i / S) % 8) / 20
        m.set([t, -0.01, t * 0.2], i + 16 + 4 * j)
      }
  }
  return m
}

function archive(changes = {}, extra = 0) {
  const m = { ...sample.pack.meta, ...meta, points: 3, ...changes }
  const text = Buffer.from(JSON.stringify(m))
  const prefix = Buffer.alloc(12)
  prefix.write("SPOSTPK1")
  prefix.writeUInt32LE(text.length, 8)
  const seed = Float32Array.from({ length: 21 }, () => 0.5)
  return Buffer.concat([
    prefix,
    text,
    deflateSync(
      Buffer.concat([Buffer.from(seed.buffer), Buffer.from(sample.pack.rgba), Buffer.alloc(extra)]),
    ),
  ])
}

test("A postcard preserves geometry and color across 1,000 random rotations", () => {
  const raw = models(1000, true)
  const encoded = encode(raw, meta)
  assert.deepEqual(encoded, encode(raw, meta))
  const { raw: out, meta: info } = decode(encoded)
  assert.deepEqual(info, meta)
  for (let i = 0; i < raw.length; i += S) {
    const dot = raw.slice(i + 8, i + 12).reduce((a, x, j) => a + x * out[i + 8 + j], 0)
    assert.ok(Math.abs(dot) > 0.99999)
    for (let d = 0; d < 3; d++) {
      assert.ok(Math.abs(out[i + d] - raw[i + d]) < 0.00002)
      assert.ok(Math.abs(out[i + 4 + d] - raw[i + 4 + d]) < 0.014)
      assert.ok(Math.abs(out[i + 12 + d] - raw[i + 12 + d]) < 0.002)
    }
    for (let j = 16; j < S; j++) assert.ok(Math.abs(out[i + j] - raw[i + j]) < 0.00002)
  }
})
test("Opening angles survive a round trip, count toward the budget and stay bounded", () => {
  const opening = { ...meta, start: [-2.68, 0.13, 1.16] }
  const count = byteBudget(100000, template, opening, false)
  const card = encode(models(count), opening)
  assert.deepEqual(decode(card).meta, opening)
  assert.ok(cardSize(template, card.length) <= 100000)
  assert.ok(count < byteBudget(100000, template, meta, false))
  for (const start of [null, {}, [1, 2], [Infinity, 1, 1], [1, 2, 1], [0, 1, -1], [0, 0, "1"]])
    assert.throws(() => encode(models(2), { ...meta, start }), /opening view/)
})
test("Quaternion signs encode identically, and a constant axis round-trips", () => {
  const raw = models(17)
  const a = encode(raw)
  for (let i = 0; i < raw.length; i += S) for (let j = 8; j <= 11; j++) raw[i + j] *= -1
  assert.deepEqual(a, encode(raw))
  assert.equal(decode(a).raw[2], raw[2])
})
test("Header, length, coordinate and rotation validation fail closed", () => {
  const data = encode(models(10))
  for (const x of [data.slice(1), data.subarray(0, data.length - 1), new Uint8Array([...data, 0])])
    assert.throws(() => decode(x))
  const nan = data.slice()
  new DataView(nan.buffer).setFloat32(16, Number.NaN, true)
  assert.throws(() => decode(nan), /coordinate/)
  const bad = data.slice()
  bad.fill(255, bad.length - 8, bad.length - 4)
  assert.throws(() => decode(bad), /rotation/)
  assert.throws(() => encode(Float32Array.of(1, 2)), /parameter/)
  const zero = models(1)
  zero.fill(0, 8, 12)
  assert.throws(() => encode(zero), /rotation/)
})

for (const directional of [false, true])
  test(
    "UTF-8 byte ceiling is maximal, including base64 and shell (" +
      (directional ? "angular" : "flat") +
      ")",
    () => {
      const bytes = 100000
      const max = byteBudget(bytes, template, meta, directional)
      const m = encode(models(max, directional), meta)
      const html = postcard(template, m)
      assert.ok(Buffer.byteLength(html) <= bytes)
      assert.equal(cardSize(template, m.length), Buffer.byteLength(html))
      assert.ok(cardSize(template, encode(models(max + 1, directional), meta).length) > bytes)
      assert.ok(!html.includes(meta.name))
      assert.throws(() => byteBudget(800, template, meta))
    },
  )
test("Camera archive is exact-length and separates evaluation data", async () => {
  const p = await parsePack(archive())
  assert.deepEqual(p.rgba, sample.pack.rgba)
  assert.equal(initialize(p.seeds).length, 3 * S)
  await assert.rejects(parsePack(archive({ split: "test" })), /split/)
  await assert.rejects(parsePack(archive({ width: 999 })), /resolution/)
  await assert.rejects(parsePack(archive({}, 8)), /exceeds/)
  await assert.rejects(parsePack(archive().subarray(0, 22)), /header/)
  const cam = structuredClone(p.meta.views)
  cam[0].view[0] = -1
  await assert.rejects(parsePack(archive({ views: cam })))
})
test("Seed downsampling preserves the original pack and adjusts area", () => {
  const seeds = new Float32Array(160 * 7).fill(0.01)
  const small = forBudget({ seeds, meta: { points: 160 } }, 160)
  assert.equal(small.meta.points, 40)
  assert.equal(small.seeds[6], seeds[6] * 2)
  assert.equal(seeds.length, 160 * 7)
})
test("Every training epoch is a reproducible permutation", () => {
  const order = cameraOrder(11, 35, 888)
  assert.deepEqual(order, cameraOrder(11, 35, 888))
  assert.notDeepEqual(order, cameraOrder(11, 35, 887))
  for (let i = 0; i < 33; i += 11) assert.equal(new Set(order.slice(i, i + 11)).size, 11)
})
test("Split schedules reach irregular budgets without overshoot", () => {
  for (const [start, end] of [
    [8192, 32768],
    [4, 3778],
    [793, 901],
    [551, 552],
    [32, 65535],
    [4, 16],
  ]) {
    let n = start
    for (const goal of splitPlan(start, end, 1000).values()) {
      assert.ok(n < goal && goal <= 2 * n)
      n = goal
    }
    assert.equal(n, end)
  }
  assert.throws(() => splitPlan(4, 65536, 600))
  assert.throws(() => splitPlan(8, 16, 2))
})
test("Two child kernels conserve the parent spatial mean and trace", () => {
  const raw = models(2)
  const stats = new Float32Array(2 * RECORD),
    state = new Float32Array(4 * S).fill(1)
  stats[RECORD + S + 1] = 10
  const result = redistribute(raw, state, stats, 3)
  const trace = (m, k) => [4, 5, 6].reduce((a, j) => a + Math.exp(2 * m[k + j]), 0)
  const child = result.model
  let mean = 0
  for (let d = 0; d < 3; d++) {
    assert.ok(Math.abs((child[S + d] + child[2 * S + d]) / 2 - raw[S + d]) < 1e-6)
    mean += (child[S + d] - raw[S + d]) ** 2
  }
  assert.ok(Math.abs(trace(raw, S) - trace(child, S) - mean) < 1e-7)
  assert.deepEqual(child.slice(0, S), raw.slice(0, S))
  assert.equal(result.moments[4 * S], 0)
  assert.equal(result.moments[5 * S], 1)
})

test("Radix ordering matches stable far-to-near sorting, including ties", () => {
  const raw = models(4096)
  const sort = new Sorter(4096)
  for (const v of [
    [0, 0, 1, 3],
    [0.5, 0.2, 0.75, 0],
    [0.55, -0.1, -0.6, 2],
  ]) {
    const ids = [...sort.order(raw, v)]
    const z = (i) =>
      Math.fround(Math.max(0, raw[i * S] * v[0] + raw[i * S + 1] * v[1] + raw[i * S + 2] * v[2] + v[3]))
    const manual = Array.from({ length: 4096 }, (_, i) => i).sort((i, j) => z(j) - z(i) || j - i)
    assert.deepEqual(ids, manual)
  }
})
test("Orbit places the scene center on the principal point", () => {
  const pose = { yaw: 0.7, pitch: -0.34, zoom: 1.1, ...bounds(models(200)) }
  const cam = orbitCamera(580, 720, pose)
  for (let i = 0; i < 3; i++) {
    const p = pose.pivot.reduce((a, x, j) => a + cam.view[4 * i + j] * x, cam.view[4 * i + 3])
    assert.ok(Math.abs(p - (i === 2 ? cam.distance : 0)) < 1e-6)
  }
})
test("Foreground PSNR, background and silhouette are independently measured", () => {
  const truth = Uint8Array.of(255, 0, 0, 255, 0, 0, 0, 0)
  const pixels = Float32Array.of(0.5, 0, 0, 1, 0.5, 0.5, 0.5, 1)
  const scores = compare(pixels, truth)
  assert.equal(scores.iou, 0.5)
  assert.ok(Math.abs(scores.foreground - 10 * Math.log10(12)) < 1e-6)
  assert.ok(Math.abs(scores.full - 10 * Math.log10(24)) < 1e-6)
  assert.throws(() => compare(pixels, new Uint8Array(8)), /Empty/)
})
test("All six shipped artifacts and exact download sizes match the catalogue", async () => {
  const gallery = JSON.parse(
    await readFile(new URL("../docs/scenes/index.json", import.meta.url), "utf8"),
  )
  for (const [scene, details] of Object.entries(gallery)) {
    for (const [level, fields] of Object.entries(details.tiers)) {
      const data = await readFile(
        new URL("../docs/scenes/" + scene + "/" + level + ".post", import.meta.url),
      )
      assert.equal(hash(data), fields.sha256)
      assert.equal(data.length, fields.postBytes)
      assert.equal(decode(data).raw.length / S, fields.points)
      const html = postcard(template, data)
      assert.equal(Buffer.byteLength(html), fields.htmlBytes)
      assert.equal(hash(html), fields.htmlSha256)
      assert.ok(fields.htmlBytes <= fields.limit)
      assert.equal(fields.perView.length, details.cameras.length)
    }
  }
})
