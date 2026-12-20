import { create, globals } from "webgpu"
import { readFile } from "node:fs/promises"

export async function deviceForNode() {
  Object.assign(globalThis, globals)
  const gpu = create([])
  const adapter = await gpu.requestAdapter()
  if (!adapter) throw new Error("No WebGPU adapter. Install a GPU driver or use the browser edition.")
  const device = await adapter.requestDevice()
  device.addEventListener("uncapturederror", (e) => {
    console.error(e.error.message)
    process.exitCode = 1
  })
  return {
    gpu,
    device,
    adapter,
    code: await readFile(new URL("../docs/engine/fit.wgsl", import.meta.url), "utf8"),
  }
}
