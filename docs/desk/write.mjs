// Learn the per-axis palettes away from the event loop.
import { encode } from "../engine/codec.mjs"
import { postcard } from "../engine/export.mjs"
self.onmessage = ({ data: { model, metadata, shell } }) => {
  try {
    const html = postcard(shell, encode(model, metadata))
    self.postMessage({ html })
  } catch (e) {
    self.postMessage({ error: e.message })
  }
}
