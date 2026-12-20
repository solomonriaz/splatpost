// Evaluated in the comparison tab by Playwright. Exercise the public controls
// and measure the WebGL framebuffer independently of the training renderer.
;async (count) => {
  const slider = document.querySelector("#camera")
  const image = document.querySelector("#reference")
  const canvas = document.querySelector("#estimate")
  const { width: w, height: h } = canvas
  const gl = canvas.getContext("webgl2")
  const scratch = document.createElement("canvas")
  scratch.width = w
  scratch.height = h
  const ctx = scratch.getContext("2d", { willReadFrequently: true })
  const result = [],
    pixels = new Uint8Array(w * h * 4)
  for (let i = 1; i <= count; i++) {
    slider.value = i
    slider.dispatchEvent(new Event("input"))
    await image.decode()
    if (
      w !== image.naturalWidth ||
      h !== image.naturalHeight ||
      !image.src.endsWith("/" + (i - 1) + ".png")
    )
      throw new Error("Comparison image is out of sync with the test camera")
    ctx.drawImage(image, 0, 0)
    const reference = ctx.getImageData(0, 0, w, h).data
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels)
    let sum = 0
    for (let y = 0; y < h; y++) {
      let a = 4 * y * w,
        b = 4 * (h - y - 1) * w
      for (let x = 0; x < w; x++, a += 4, b += 4) {
        const gray = 0.5 * (255 - pixels[b + 3])
        for (let c = 0; c < 3; c++) sum += (reference[a + c] - pixels[b + c] - gray) ** 2
      }
    }
    result.push(-10 * Math.log10(sum / (w * h * 3 * 255 ** 2)))
  }
  return result
}
