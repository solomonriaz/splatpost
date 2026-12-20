// Product quantization of the 3x3 angular color matrix. Each axis gets its
// own 256xRGB dictionary. Median splits initialize deterministic Lloyd passes.
const SIZE = 256
export const BOOK_BYTES = 3 * SIZE * 3 * 2

export function palette(data, iterations = 5) {
  const n = data.length / 3
  if (!Number.isInteger(n) || n < 1) throw new Error("Need at least one RGB vector")
  const order = Uint32Array.from({ length: n }, (_, i) => i)
  const centers = new Float32Array(3 * SIZE)
  const codes = new Uint8Array(n)
  function partition(lo, hi, base, num) {
    if (hi <= lo) return
    if (num === 1 || hi - lo === 1) {
      for (let d = 0; d < 3; d++) {
        let total = 0
        for (let i = lo; i < hi; i++) total += data[3 * order[i] + d]
        centers[3 * base + d] = total / (hi - lo)
      }
      return
    }
    let axis = 0,
      best = -1
    for (let d = 0; d < 3; d++) {
      let sum = 0,
        sum2 = 0
      for (let i = lo; i < hi; i++) {
        const x = data[3 * order[i] + d]
        sum += x
        sum2 += x * x
      }
      const variance = sum2 - (sum * sum) / (hi - lo)
      if (variance > best) {
        best = variance
        axis = d
      }
    }
    order.subarray(lo, hi).sort((i, j) => data[3 * i + axis] - data[3 * j + axis] || i - j)
    const mid = (lo + hi) >> 1
    partition(lo, mid, base, num / 2)
    partition(mid, hi, base + num / 2, num / 2)
  }
  partition(0, n, 0, SIZE)
  const sums = new Float64Array(3 * SIZE),
    counts = new Uint32Array(SIZE)
  for (let pass = 0; pass <= iterations; pass++) {
    sums.fill(0)
    counts.fill(0)
    for (let i = 0; i < n; i++) {
      const x = data[3 * i],
        y = data[3 * i + 1],
        z = data[3 * i + 2]
      let winner = 0,
        best = Infinity
      for (let j = 0; j < 3 * SIZE; j += 3) {
        const a = x - centers[j],
          b = y - centers[j + 1],
          c = z - centers[j + 2]
        const err = a * a + b * b + c * c
        if (err < best) {
          best = err
          winner = j
        }
      }
      const index = winner / 3
      codes[i] = index
      counts[index]++
      sums[winner] += x
      sums[winner + 1] += y
      sums[winner + 2] += z
    }
    if (pass < iterations)
      for (let j = 0; j < centers.length; j++) {
        const count = counts[Math.floor(j / 3)]
        if (count) centers[j] = sums[j] / count
      }
  }
  return { centers, codes }
}
