import { FLOATS, RECORD } from "./layout.mjs"
// A single device program serves training, validation, and gradient tests.
// Each queue submission can hold several views without a host/device round trip.
const STRIDE = 256,
  BATCH = 16
export const maxSplats = 65535

export async function compile(device, code) {
  const mod = device.createShaderModule({ code, label: "Splatpost fit" })
  const info = await mod.getCompilationInfo()
  const errors = info.messages.filter((m) => m.type === "error")
  if (errors.length) throw new Error(errors.map((m) => m.lineNum + " · " + m.message).join("\n"))
  const entries = Array.from({ length: 9 }, (_, binding) => ({
    binding,
    visibility: GPUShaderStage.COMPUTE,
    buffer: {
      type: binding === 0 ? "uniform" : binding === 6 ? "read-only-storage" : "storage",
      hasDynamicOffset: binding === 0,
    },
  }))
  const groupLayout = device.createBindGroupLayout({ entries })
  const layout = device.createPipelineLayout({ bindGroupLayouts: [groupLayout] })
  const pipelines = await Promise.all(
    ["project", "raster", "step"].map((entryPoint) =>
      device.createComputePipelineAsync({
        label: entryPoint,
        layout,
        compute: { module: mod, entryPoint },
      }),
    ),
  )
  return { groupLayout, pipelines }
}

export function schedule(step, steps) {
  const t = Math.min(1, (step - 1) / Math.max(steps - 1, 1))
  const decay = 0.12 + 0.88 * (1 + Math.cos(t * Math.PI)) * 0.5
  return [
    0.0016 * Math.pow(0.075, t), // position
    0.038 * decay, // opacity logit
    0.019 * decay, // log scale
    0.035 * decay, // tangent
    0.012 * decay, // color
    1 / (1 - Math.pow(0.9, step)),
    1 / (1 - Math.pow(0.999, step)),
    0.02 + 0.04 * decay,
  ]
}

export class Engine {
  constructor(device, program, pack, capacity) {
    this.device = device
    this.pack = pack
    this.program = program
    const { width: w, height: h } = pack.meta
    if (!Number.isInteger(capacity) || capacity < 1 || capacity > maxSplats)
      throw new Error("Invalid capacity")
    this.capacity = capacity
    this.tiles = (w * h) / 64
    this.tileCapacity = Math.min(
      2048,
      Math.floor((device.limits.maxStorageBufferBindingSize / 4 - 1) / this.tiles) - 1,
    )
    this.count = 0
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    const uniforms = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    const cameraBytes = w * h * 4
    // Large packs are streamed through the batch ring rather than binding
    // more bytes than the adapter allows in a single storage binding.
    this.stream =
      pack.rgba.byteLength > Math.min(128 * 1024 ** 2, device.limits.maxStorageBufferBindingSize)
    const photoBytes = this.stream ? cameraBytes * BATCH : pack.rgba.byteLength
    const specs = [
      ["frame", BATCH * STRIDE, uniforms],
      ["model", capacity * FLOATS * 4],
      ["moments", capacity * FLOATS * 8],
      ["projected", capacity * 48],
      ["bins", 4 * (1 + this.tiles * (1 + this.tileCapacity))],
      ["gradient", capacity * 48],
      ["photos", photoBytes],
      ["image", w * h * 16],
      ["records", capacity * RECORD * 4],
    ]
    this.buffers = {}
    const entries = specs.map(([label, size, usage = storage], binding) => {
      const buffer = device.createBuffer({ label, size, usage })
      this.buffers[label] = buffer
      return { binding, resource: { buffer, size: binding === 0 ? 128 : size } }
    })
    this.group = device.createBindGroup({ layout: program.groupLayout, entries })
    if (!this.stream) device.queue.writeBuffer(this.buffers.photos, 0, pack.rgba)
  }
  setModel(raw, moments = null) {
    if (
      !(raw instanceof Float32Array) ||
      raw.length % FLOATS ||
      !raw.length ||
      raw.length > FLOATS * this.capacity ||
      !raw.every(Number.isFinite)
    )
      throw new Error("Invalid model")
    if (moments !== null && moments.length !== 2 * raw.length)
      throw new Error("Mismatched optimizer state")
    this.count = raw.length / FLOATS
    const { queue } = this.device,
      b = this.buffers
    queue.writeBuffer(b.model, 0, raw)
    if (moments) queue.writeBuffer(b.moments, 0, moments)
    const c = this.device.createCommandEncoder()
    if (!moments) c.clearBuffer(b.moments)
    c.clearBuffer(b.records)
    c.clearBuffer(b.gradient)
    queue.submit([c.finish()])
  }
  submit(batch) {
    if (!this.count || !batch.length || batch.length > BATCH)
      throw new Error("Load a model and submit between 1 and 16 views")
    const { device, pack, program, group, buffers: b } = this
    const { width: w, height: h, views } = pack.meta
    const encoder = device.createCommandEncoder()
    const bytes = new ArrayBuffer(batch.length * STRIDE)
    for (const [slot, task] of batch.entries()) {
      const {
        index,
        step = 1,
        steps = 1,
        update = false,
        differentiate = update,
        squared = false,
        isotropic = false,
        directional = true,
      } = task
      if (!Number.isInteger(index) || !views[index]) throw new Error("Camera index out of range")
      if (update && (!differentiate || pack.meta.split !== "train"))
        throw new Error("Only training frames may update the model")
      const { view, lens } = views[index]
      const f = new Float32Array(bytes, slot * STRIDE, 32)
      const u = new Uint32Array(bytes, slot * STRIDE, 32)
      f.set(view, 0)
      f.set(lens, 12)
      u.set([w, h, this.count, w * h * (this.stream ? slot : index)], 16)
      u.set([+differentiate, +update, +squared, +isotropic | (+directional << 1)], 20)
      f.set(schedule(step, steps), 24)
      if (this.stream)
        device.queue.writeBuffer(
          b.photos,
          slot * w * h * 4,
          pack.rgba.subarray(index * w * h * 4, (index + 1) * w * h * 4),
        )
      encoder.clearBuffer(b.bins, 4, this.tiles * 4)
      const pass = encoder.beginComputePass()
      pass.setBindGroup(0, group, [slot * STRIDE])
      pass.setPipeline(program.pipelines[0])
      pass.dispatchWorkgroups(Math.ceil(this.count / 128))
      pass.setPipeline(program.pipelines[1])
      pass.dispatchWorkgroups(w / 8, h / 8)
      if (differentiate) {
        pass.setPipeline(program.pipelines[2])
        pass.dispatchWorkgroups(Math.ceil(this.count / 128))
      }
      pass.end()
    }
    device.queue.writeBuffer(b.frame, 0, bytes)
    device.queue.submit([encoder.finish()])
  }
  async read(which, words, Type = Float32Array) {
    const src = this.buffers[which]
    const size = words === undefined ? src.size : words * 4
    const out = this.device.createBuffer({
      size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    try {
      const c = this.device.createCommandEncoder()
      c.copyBufferToBuffer(src, 0, out, 0, size)
      this.device.queue.submit([c.finish()])
      await out.mapAsync(GPUMapMode.READ)
      return new Type(out.getMappedRange().slice(0))
    } finally {
      out.destroy()
    }
  }
  async check() {
    const [lost] = await this.read("bins", 1, Uint32Array)
    if (lost)
      throw new Error(
        "Tile capacity exceeded by " + lost + " references. Lower point count or reduce seed sizes.",
      )
  }
  async model() {
    await this.check()
    const model = await this.read("model", FLOATS * this.count)
    if (!model.every(Number.isFinite)) throw new Error("Optimization diverged")
    return model
  }
  async render(index) {
    this.submit([{ index }])
    const image = await this.read("image")
    await this.check()
    return image
  }
  destroy() {
    for (const b of Object.values(this.buffers)) b.destroy()
  }
}
