import { FLOATS } from "./layout.mjs"
import { palette, BOOK_BYTES } from "./palette.mjs"
// .post v1 — fixed stride, little endian. Header and all lengths are checked
// before allocating geometry. No executable code or arbitrary viewer settings.
const MAGIC = "SPOST001"
const HEADER = 40
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x))
function fail(unless, message) {
  if (!unless) throw new Error("Postcard: " + message)
}

function metadata(meta) {
  const { name = "", credit = "" } = meta ?? {}
  fail(
    typeof name === "string" &&
      typeof credit === "string" &&
      name.length <= 200 &&
      credit.length <= 2048,
    "invalid metadata",
  )
  const start = meta?.start
  if (start === undefined) return { name, credit }
  fail(
    Array.isArray(start) &&
      start.length === 3 &&
      start.every(Number.isFinite) &&
      Math.abs(start[0]) <= 2 * Math.PI &&
      Math.abs(start[1]) <= 1.48 &&
      start[2] >= 0.52 &&
      start[2] <= 2.65,
    "invalid opening view",
  )
  return { name, credit, start }
}

function packQuaternion(m, i) {
  let biggest = 0,
    norm = 0
  for (let j = 0; j < 4; j++) {
    norm += m[i + j] ** 2
    if (Math.abs(m[i + j]) > Math.abs(m[i + biggest])) biggest = j
  }
  fail(norm > 0.98 && norm < 1.02, "non-unit rotation")
  const sign = m[i + biggest] < 0 ? -1 : 1
  let bits = biggest
  let shift = 2
  for (let j = 0; j < 4; j++) {
    if (j === biggest) continue
    const u = 0.5 + (sign * m[i + j]) / Math.sqrt(2 * norm)
    bits |= clamp(Math.round(u * 1023), 0, 1023) << shift
    shift += 10
  }
  return bits >>> 0
}

function unpackQuaternion(bits, m, i) {
  const biggest = bits & 3
  let total = 0
  bits >>>= 2
  for (let j = 0; j < 4; j++) {
    if (j === biggest) continue
    const value = ((bits & 1023) / 1023 - 0.5) * Math.SQRT2
    m[i + j] = value
    total += value * value
    bits >>>= 10
  }
  fail(total <= 0.755, "invalid rotation")
  m[i + biggest] = Math.sqrt(1 - total)
}

export function encode(raw, meta = {}) {
  const n = raw.length / FLOATS
  fail(
    raw instanceof Float32Array &&
      n > 0 &&
      n <= 65535 &&
      Number.isInteger(n) &&
      raw.every(Number.isFinite),
    "invalid parameter array",
  )
  const text = new TextEncoder().encode(JSON.stringify(metadata(meta)))
  fail(text.length <= 8192, "metadata is too long")
  let directional = false
  for (let i = 0; i < raw.length; i += FLOATS)
    for (let j = 16; j < FLOATS; j++) {
      fail(Math.abs(raw[i + j]) <= 0.5, "angular coefficient out of range")
      if (raw[i + j] !== 0) directional = true
    }
  const stride = directional ? 20 : 17
  const start = HEADER + text.length + (directional ? BOOK_BYTES : 0)
  const bytes = new Uint8Array(start + n * stride)
  const view = new DataView(bytes.buffer)
  bytes.set(new TextEncoder().encode(MAGIC))
  view.setUint16(8, n, true)
  view.setUint16(10, directional ? 1 : 0, true)
  view.setUint32(12, text.length, true)
  bytes.set(text, HEADER)
  const lo = [Infinity, Infinity, Infinity],
    hi = [-Infinity, -Infinity, -Infinity]
  for (let k = 0; k < raw.length; k += FLOATS) {
    for (let d = 0; d < 3; d++) {
      lo[d] = Math.min(lo[d], raw[k + d])
      hi[d] = Math.max(hi[d], raw[k + d])
    }
  }
  for (let d = 0; d < 3; d++) {
    fail(Math.max(Math.abs(lo[d]), Math.abs(hi[d])) < 100, "scene exceeds normalized bounds")
    view.setFloat32(16 + d * 4, lo[d], true)
    view.setFloat32(28 + d * 4, hi[d], true)
  }
  for (let t = 0; t < n; t++) {
    const i = t * FLOATS,
      k = start + t * stride
    for (let d = 0; d < 3; d++) {
      const u = (raw[i + d] - lo[d]) / (hi[d] - lo[d] || 1)
      view.setUint16(k + 2 * d, Math.round(65535 * u), true)
      const sigma = raw[i + 4 + d]
      fail(sigma >= -8 && sigma <= -1, "log scale outside [-8,-1]")
      bytes[k + 6 + d] = Math.round((sigma + 8) * (255 / 7))
      bytes[k + 13 + d] = Math.round(clamp(raw[i + 12 + d], 0, 1) * 255)
    }
    view.setUint32(k + 9, packQuaternion(raw, i + 8), true)
    bytes[k + 16] = clamp(Math.round(255 / (1 + Math.exp(-raw[i + 3]))), 1, 254)
  }
  if (directional)
    for (let a = 0; a < 3; a++) {
      const data = new Float32Array(n * 3)
      for (let j = 0; j < n; j++)
        for (let d = 0; d < 3; d++) data[3 * j + d] = raw[j * FLOATS + 16 + 4 * a + d]
      const { centers, codes } = palette(data)
      for (let j = 0; j < centers.length; j++)
        view.setInt16(HEADER + text.length + 2 * (a * 768 + j), Math.round(65534 * centers[j]), true)
      for (let j = 0; j < n; j++) bytes[start + j * stride + 17 + a] = codes[j]
    }
  return bytes
}

export function decode(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input)
  const read = new TextDecoder("utf8", { fatal: true })
  fail(bytes.length >= HEADER && read.decode(bytes.subarray(0, 8)) === MAGIC, "unsupported file")
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const n = view.getUint16(8, true),
    flags = view.getUint16(10, true),
    len = view.getUint32(12, true)
  fail(flags === 0 || flags === 1, "unrecognized flags")
  const stride = flags ? 20 : 17
  const start = HEADER + len + (flags ? BOOK_BYTES : 0)
  fail(n > 0 && n <= 65535 && len <= 8192 && bytes.length === start + stride * n, "inconsistent size")
  const meta = metadata(JSON.parse(read.decode(bytes.subarray(HEADER, HEADER + len))))
  const lo = [],
    hi = []
  for (let j = 0; j < 3; j++) {
    lo.push(view.getFloat32(16 + 4 * j, true))
    hi.push(view.getFloat32(28 + 4 * j, true))
    fail(lo[j] <= hi[j] && Math.max(Math.abs(lo[j]), Math.abs(hi[j])) < 100, "bad coordinate range")
  }
  const raw = new Float32Array(n * FLOATS)
  for (let t = 0; t < n; t++) {
    const i = t * FLOATS,
      k = start + t * stride
    for (let d = 0; d < 3; d++) {
      const u = view.getUint16(k + 2 * d, true) / 65535
      raw[i + d] = lo[d] + u * (hi[d] - lo[d])
      raw[i + 4 + d] = bytes[k + 6 + d] * (7 / 255) - 8
      raw[i + 12 + d] = bytes[k + 13 + d] / 255
    }
    if (flags)
      for (let a = 0; a < 3; a++) {
        const idx = a * 768 + 3 * bytes[k + 17 + a]
        for (let d = 0; d < 3; d++)
          raw[i + 16 + 4 * a + d] = view.getInt16(HEADER + len + 2 * (idx + d), true) / 65534
      }
    unpackQuaternion(view.getUint32(k + 9, true), raw, i + 8)
    const alpha = bytes[k + 16]
    fail(alpha > 0 && alpha < 255, "invalid opacity")
    raw[i + 3] = Math.log(alpha / (255 - alpha))
  }
  return { raw, meta }
}

// Exact byte ceiling, including the HTML shell, UTF-8 attribution, Base64
// padding and all angular dictionaries. Counts are independent of texture.
export function byteBudget(maxBytes, template, meta, directional = true) {
  const size = (s) => new TextEncoder().encode(s).length
  const token = "__MODEL_DATA__"
  if (!Number.isSafeInteger(maxBytes) || template.split(token).length !== 2)
    throw new Error("Bad size limit or HTML shell")
  const payloadBytes = 3 * Math.floor((maxBytes - size(template) + token.length) / 4)
  const fixed = HEADER + size(JSON.stringify(metadata(meta))) + (directional ? BOOK_BYTES : 0)
  const n = Math.min(65535, Math.floor((payloadBytes - fixed) / (directional ? 20 : 17)))
  if (n < 16) throw new Error("The byte limit cannot fit this viewer and scene metadata")
  return n
}
