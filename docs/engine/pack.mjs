import { FLOATS } from "./layout.mjs"
// Unpack a bounded, non-executable camera archive. Shared by the browser and Node.
const MAGIC = "SPOSTPK1"
const pixelsLimit = 192 * 1024 * 1024
const reasonable = (v) => Number.isFinite(v) && Math.abs(v) < 1e6
const check = (cond, msg) => {
  if (!cond) throw new Error("Camera archive: " + msg)
}
export function validateMetadata(m) {
  const { width: w, height: h, points: n, views } = m
  check(
    Number.isInteger(w) &&
      Number.isInteger(h) &&
      Math.min(w, h) >= 16 &&
      Math.max(w, h) <= 1024 &&
      w % 8 === 0 &&
      h % 8 === 0,
    "invalid resolution",
  )
  check(Number.isInteger(n) && n >= 0 && n <= 65535, "invalid seed count")
  check(["train", "validation", "test"].includes(m.split) && (!n || m.split === "train"), "bad split")
  check(
    Array.isArray(views) &&
      views.length >= 1 &&
      views.length <= 512 &&
      w * h * 4 * views.length <= pixelsLimit,
    "too much image data",
  )
  check(
    typeof m.name === "string" &&
      m.name.length <= 200 &&
      typeof m.credit === "string" &&
      m.credit.length <= 2048,
    "invalid attribution",
  )
  for (const { view: r, lens: f, name } of views) {
    check(
      Array.isArray(f) &&
        f.length === 4 &&
        f.every(reasonable) &&
        Math.min(f[0], f[1]) > 0 &&
        Math.max(f[0], f[1]) <= 32 * Math.max(w, h),
      "bad focal length",
    )
    check(
      typeof name === "string" && Array.isArray(r) && r.length === 12 && r.every(reasonable),
      "bad pose",
    )
    for (let i = 0; i < 3; i++)
      for (let j = i; j < 3; j++) {
        let dot = 0
        for (let a = 0; a < 3; a++) dot += r[4 * i + a] * r[4 * j + a]
        check(Math.abs(dot - (i === j ? 1 : 0)) < 0.003, "camera rows must be orthonormal")
      }
    const det =
      r[0] * (r[5] * r[10] - r[6] * r[9]) -
      r[1] * (r[4] * r[10] - r[6] * r[8]) +
      r[2] * (r[4] * r[9] - r[5] * r[8])
    check(det > 0, "reflected camera")
  }
  return m
}

export async function parsePack(input) {
  const data = input instanceof Uint8Array ? input : new Uint8Array(input)
  const decoder = new TextDecoder("utf-8", { fatal: true })
  check(
    data.length >= 12 &&
      data.length <= pixelsLimit + 4 * 1024 ** 2 &&
      decoder.decode(data.subarray(0, 8)) === MAGIC,
    "invalid magic or size",
  )
  const len = new DataView(data.buffer, data.byteOffset + 8, 4).getUint32(0, true)
  check(len <= 1024 ** 2 && len + 12 < data.length, "invalid header")
  const m = validateMetadata(JSON.parse(decoder.decode(data.subarray(12, 12 + len))))
  const seedBytes = m.points * 28
  const payload = new Uint8Array(seedBytes + 4 * m.width * m.height * m.views.length)
  const reader = new Blob([data.subarray(12 + len)])
    .stream()
    .pipeThrough(new DecompressionStream("deflate"))
    .getReader()
  let at = 0
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    if (at + value.length > payload.length) {
      await reader.cancel()
      throw new Error("Camera payload exceeds declared size")
    }
    payload.set(value, at)
    at += value.length
  }
  check(at === payload.length, "truncated payload")
  const seeds = new Float32Array(payload.buffer, 0, 7 * m.points)
  for (let i = 0; i < seeds.length; i += 7) {
    const row = seeds.subarray(i, i + 7)
    check(
      row.every(reasonable) &&
        row.subarray(0, 3).every((x) => Math.abs(x) < 100) &&
        row.subarray(3, 6).every((x) => x >= 0 && x <= 1) &&
        row[6] > 0 &&
        row[6] <= 1,
      "invalid seed",
    )
  }
  return { meta: m, seeds, rgba: payload.subarray(seedBytes) }
}

export function initialize(seeds, opacity = 0.39) {
  if (!seeds.length || seeds.length % 7 || !(opacity > 0 && opacity < 1))
    throw new Error("Need valid training seeds and opacity")
  const raw = new Float32Array((seeds.length / 7) * FLOATS)
  for (let i = 0; i < seeds.length / 7; i++) {
    raw.set(seeds.subarray(i * 7, i * 7 + 3), FLOATS * i)
    raw[FLOATS * i + 3] = Math.log(opacity / (1 - opacity))
    raw.fill(Math.log(seeds[7 * i + 6]), FLOATS * i + 4, FLOATS * i + 7)
    raw[FLOATS * i + 11] = 1
    raw.set(seeds.subarray(7 * i + 3, 7 * i + 6), FLOATS * i + 12)
  }
  return raw
}

export function forBudget(pack, budget) {
  const old = pack.meta.points
  if (!Number.isInteger(budget) || budget < 16 || budget > 65535 || !old)
    throw new Error("Invalid seed budget")
  const n = Math.min(old, Math.max(4, Math.floor(budget / 4)))
  if (n === old) return pack
  // The initializer stores a uniform sample in randomized order. Its average
  // surface area per point increases in inverse proportion to the count.
  const seeds = pack.seeds.slice(0, n * 7)
  for (let i = 6; i < seeds.length; i += 7) seeds[i] = Math.min(0.095, seeds[i] * Math.sqrt(old / n))
  return { ...pack, meta: { ...pack.meta, points: n }, seeds }
}
