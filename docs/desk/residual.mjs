// Measure the pixels produced by this browser, including its WebGL blending
// precision. The published benchmark uses floating-point WebGPU renders.
const stops = [
  [17, 20, 32],
  [59, 53, 123],
  [153, 54, 131],
  [246, 91, 58],
  [255, 218, 111],
  [255, 254, 233],
]
const ramp = new Uint8ClampedArray(256 * 3)
for (let i = 0; i <= 255; i++) {
  const x = (i * (stops.length - 1)) / 255
  const j = Math.min(stops.length - 2, Math.floor(x))
  for (let c = 0; c < 3; c++) ramp[3 * i + c] = stops[j][c] + (x - j) * (stops[j + 1][c] - stops[j][c])
}

// Read the images at their original resolution. CSS clipping and high-DPI
// scaling have no influence on these values. White denotes MAE >= 64/255.
export function residual(reference, estimate, output) {
  const { width: w, height: h } = estimate
  if (reference.naturalWidth !== w || reference.naturalHeight !== h)
    throw new Error("The reference and reconstruction have different dimensions.")
  output.width = w
  output.height = h
  const ctx = output.getContext("2d", { willReadFrequently: true, alpha: false })
  ctx.drawImage(reference, 0, 0)
  const truth = ctx.getImageData(0, 0, w, h).data
  ctx.fillStyle = "rgb(128,128,128)"
  ctx.fillRect(0, 0, w, h)
  ctx.drawImage(estimate, 0, 0)
  const predicted = ctx.getImageData(0, 0, w, h)
  const rgb = predicted.data
  for (let i = 0; i < rgb.length; i += 4) {
    const distance =
      Math.abs(rgb[i] - truth[i]) +
      Math.abs(rgb[i + 1] - truth[i + 1]) +
      Math.abs(rgb[i + 2] - truth[i + 2])
    const code = 3 * Math.min(255, Math.round((distance * 255) / 192))
    rgb[i] = ramp[code]
    rgb[i + 1] = ramp[code + 1]
    rgb[i + 2] = ramp[code + 2]
  }
  ctx.putImageData(predicted, 0, 0)
}

export function wireResidual({ panel, reference, estimate, output, button, divider, legend, onError }) {
  let active = false,
    version = 0
  async function refresh() {
    const request = ++version
    panel.classList.toggle("mapped", false)
    output.hidden = legend.hidden = true
    if (!active) return
    try {
      await reference.decode()
      if (request !== version) return
      residual(reference, estimate, output)
      panel.classList.add("mapped")
      output.hidden = legend.hidden = false
    } catch (e) {
      if (request === version) {
        toggle(false)
        onError(e)
      }
    }
  }
  function toggle(value) {
    active = value
    divider.disabled = active
    button.setAttribute("aria-pressed", String(active))
    refresh()
  }
  button.onclick = () => toggle(!active)
  return refresh
}
