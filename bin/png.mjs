import { deflateSync, crc32 } from "node:zlib"

function chunk(type, buffer) {
  const data = Buffer.alloc(buffer.length + 12)
  data.writeUInt32BE(buffer.length, 0)
  data.write(type, 4, 4, "ascii")
  data.set(buffer, 8)
  data.writeUInt32BE(crc32(data.subarray(4, -4)), data.length - 4)
  return data
}

// Minimal non-interlaced RGB writer for reproducible GPU diagnostics.
export function renderPNG(width, height, premultiplied, bg = 0.5) {
  if (premultiplied.length !== 4 * width * height) throw new Error("Wrong framebuffer size")
  const header = Buffer.alloc(13)
  header.writeUInt32BE(width)
  header.writeUInt32BE(height, 4)
  header[8] = 8
  header[9] = 2
  const pixels = Buffer.alloc((3 * width + 1) * height)
  let at = 0
  for (let y = 0; y < height; y++) {
    at++
    for (let x = 0; x < width; x++) {
      const off = (y * width + x) * 4
      const back = (1 - premultiplied[off + 3]) * bg
      for (let k = 0; k < 3; k++)
        pixels[at++] = Math.max(0, Math.min(255, Math.round((premultiplied[off + k] + back) * 255)))
    }
  }
  return Buffer.concat([
    Buffer.from("89504e470d0a1a0a", "hex"),
    chunk("IHDR", header),
    chunk("IDAT", deflateSync(pixels)),
    chunk("IEND", Buffer.alloc(0)),
  ])
}
