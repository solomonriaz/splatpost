export function compare(pixels, truth) {
  if (pixels.length !== truth.length || !pixels.length || pixels.length % 4)
    throw new Error("Mismatched render")
  let full = 0,
    inside = 0,
    count = 0,
    intersection = 0,
    union = 0
  for (let i = 0; i < pixels.length; i += 4) {
    const a = truth[i + 3] / 255
    const da = pixels[i + 3]
    const delta = 0.5 * (a - da)
    let sq = 0
    for (let c = 0; c < 3; c++) sq += (pixels[i + c] - (truth[i + c] / 255) * a + delta) ** 2
    if (a >= 0.5) {
      count++
      inside += sq
    }
    if (da >= 0.5 || a >= 0.5) union++
    if (da >= 0.5 && a >= 0.5) intersection++
    full += sq
  }
  if (!count || !Number.isFinite(full)) throw new Error("Empty reference mask or non-finite render")
  const db = (mse) => -10 * Math.log10(Math.max(1e-16, mse))
  return {
    foreground: db(inside / (3 * count)),
    full: db(full / (0.75 * pixels.length)),
    iou: intersection / union,
  }
}

export async function evaluate(engine, raw, visit) {
  const { meta, rgba } = engine.pack
  const stride = meta.width * meta.height * 4
  engine.setModel(raw)
  const views = []
  for (const [index, cam] of meta.views.entries()) {
    const result = await engine.render(index)
    const truth = rgba.subarray(index * stride, (index + 1) * stride)
    const metrics = compare(result, truth)
    views.push({ name: cam.name, ...metrics })
    if (visit) await visit(index, result, truth, metrics)
  }
  const average = (key) => views.reduce((t, x) => t + x[key], 0) / views.length
  return { foreground: average("foreground"), full: average("full"), iou: average("iou"), views }
}
