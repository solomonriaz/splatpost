// Deliberately scalar CPU oracle. Build the covariance in camera space
// explicitly and draw far to near to check the GPU's front-to-back recurrence.
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0)
const mul = (a, b) =>
  a.map((row) =>
    b[0].map((_, j) =>
      dot(
        row,
        b.map((x) => x[j]),
      ),
    ),
  )
const transpose = (m) => m[0].map((_, i) => m.map((row) => row[i]))
export function screen(m, cam) {
  const [x, y, z, w] = m.slice(8, 12)
  const R = [
    [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
    [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
    [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
  ]
  const S = R.map((row) => row.map((v, j) => v * Math.exp(2 * m[4 + j])))
  const W = [0, 4, 8].map((i) => cam.view.slice(i, i + 3))
  const cov = mul(mul(W, mul(S, transpose(R))), transpose(W))
  const [X, Y, Z] = W.map((row, j) => dot(row, m) + cam.view[4 * j + 3])
  const [fx, fy, cx, cy] = cam.lens
  const J = [
    [fx / Z, 0, (-fx * X) / Z ** 2],
    [0, fy / Z, (-fy * Y) / Z ** 2],
  ]
  const [[xx, b], [, yy]] = mul(mul(J, cov), transpose(J))
  const a = xx + 0.2,
    c = yy + 0.2,
    det = a * c - b * b
  return {
    cx: (fx * X) / Z + cx,
    cy: (fy * Y) / Z + cy,
    z: Z,
    cov: [c / det, -b / det, a / det],
    rx: 3.5 * Math.sqrt(a),
    ry: 3.5 * Math.sqrt(c),
    opacity: 1 / (1 + Math.exp(-m[3])),
    rgb: colors(m, cam),
  }
}

export function scalarRender(model, cam, width, height) {
  const layers = Array.from({ length: model.length / 28 }, (_, i) =>
    screen(Array.from(model.slice(28 * i, 28 * i + 28)), cam),
  )
    .reverse()
    .sort((a, b) => b.z - a.z)
  const out = new Float64Array(width * height * 4)
  for (const {
    cx,
    cy,
    z,
    cov: [a, b, c],
    rx,
    ry,
    opacity,
    rgb,
  } of layers) {
    if (z <= 0.05) continue
    // A conservative rectangular bound keeps full-size CPU replay practical.
    const hi = Math.min(width, Math.ceil(cx + rx))
    const end = Math.min(height, Math.ceil(cy + ry))
    for (let y = Math.max(0, Math.floor(cy - ry)); y < end; y++)
      for (let x = Math.max(0, Math.floor(cx - rx)); x < hi; x++) {
        const u = x + 0.5 - cx,
          v = y + 0.5 - cy
        const r2 = a * u * u + 2 * b * u * v + c * v * v
        if (r2 > 12.25) continue
        const alpha = opacity * Math.exp(-r2 * 0.5)
        for (let j = 0; j < 4; j++) {
          const off = 4 * (y * width + x) + j
          out[off] = (1 - alpha) * out[off] + alpha * (j === 3 ? 1 : rgb[j])
        }
      }
  }
  return out
}

export function fixture() {
  const c = Math.cos(0.13),
    s = Math.sin(0.13)
  const view = [c, 0, s, 0.012, 0, 1, 0, -0.028, -s, 0, c, 1.4]
  const lens = [36, 32, 11.3, 8.4]
  const width = 24,
    height = 16
  const rgba = Uint8Array.from({ length: 4 * width * height }, (_, k) => (13 + 47 * k) % 256)
  const seeds = [
    [0.048, 0.032, 0.01, 0.35, -2.62, -3.31, -3.19, 0, 0.15, 0.3, 0.24, 0.93, 0.7, 0.11, 0.32, 0],
    [-0.012, -0.006, -0.16, -0.23, -2.99, -2.41, -3.03, 0, 0.31, -0.1, 0.35, 0.76, 0.11, 0.65, 0.92, 0],
    [-0.11, 0.038, 0.21, 0.7, -2.85, -3.33, -2.4, 0, -0.47, 0.32, 0.07, 0.81, 0.35, 0.1, 0.71, 0],
  ]
  for (const arr of seeds) {
    arr.push(0.11, 0.045, -0.02, 0, -0.1, -0.053, 0.03, 0, 0.03, 0.08, -0.039, 0)
    const l = Math.hypot(...arr.slice(8, 12))
    for (let k = 8; k < 12; k++) arr[k] /= l
  }
  return {
    pack: { meta: { views: [{ view, lens, name: "a" }], split: "train", width, height }, rgba },
    raw: new Float32Array(seeds.flat()),
  }
}

export function perturb(raw, index, delta) {
  const m = Float64Array.from(raw)
  const start = index - (index % 28)
  const k = index % 28
  if (k < 8 || k >= 11) {
    m[index] += delta
    return m
  }
  // Exact left multiplication by exp(delta*e_k/2).
  const [x, y, z, w] = m.slice(start + 8, start + 12)
  const diff = [
    [w, -z, y, -x],
    [z, w, -x, -y],
    [-y, x, w, -z],
  ][k - 8]
  for (let j = 0; j < 4; j++)
    m[start + 8 + j] = Math.cos(delta / 2) * m[start + 8 + j] + Math.sin(delta / 2) * diff[j]
  return m
}

export function loss(model, pack, squared = true, epsilon = 0.06) {
  const { views, width, height } = pack.meta
  const image = scalarRender(model, views[0], width, height)
  let error = 0
  for (let i = 0; i < image.length; i++) {
    const a = pack.rgba[(i & ~3) + 3] / 255
    const r = image[i] - (i % 4 === 3 ? a : (pack.rgba[i] / 255) * a)
    error += squared ? (r * r) / 2 : (i % 4 === 3 ? 0.48 : 1 / 3) * Math.hypot(r, epsilon)
  }
  return error
}

function colors(m, cam) {
  const d = m
    .slice(0, 3)
    .map((val, k) => val + [0, 4, 8].reduce((s, i) => s + cam.view[i + k] * cam.view[i + 3], 0))
  const n = Math.hypot(...d)
  return m
    .slice(12, 15)
    .map((x, j) =>
      Math.max(0, Math.min(1, x + d.reduce((s, v, i) => s + (v * m[16 + i * 4 + j]) / n, 0))),
    )
}
