// Fixed-order epochs are independent of device speed and preview refreshes.
export function prng(seed) {
  let value = seed >>> 0
  return () => {
    value = (Math.imul(1664525, value) + 1013904223) >>> 0
    return value / 4294967296
  }
}
export function cameraOrder(n, steps, seed) {
  const rng = prng(seed)
  const indices = Array.from({ length: n }, (_, i) => i)
  const order = []
  while (order.length < steps) {
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1))
      ;[indices[i], indices[j]] = [indices[j], indices[i]]
    }
    order.push(...indices)
  }
  return order.slice(0, steps)
}
