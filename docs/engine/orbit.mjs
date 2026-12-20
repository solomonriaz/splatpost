import { Viewer } from "./viewer.mjs"
import { FLOATS } from "./layout.mjs"

const clamp = (x, a, b) => Math.max(a, Math.min(b, x))
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
export function orbitCamera(width, height, pose) {
  const { yaw, pitch, zoom, pivot, radius } = pose
  const dist = (radius * 3.8) / zoom
  const s = Math.sin(yaw),
    c = Math.cos(yaw),
    u = Math.sin(pitch),
    v = Math.cos(pitch)
  const right = [c, 0, -s],
    down = [s * u, -v, c * u],
    forward = [-s * v, -u, -c * v]
  const fx = Math.min(width * 1.46, height * 1.35)
  return {
    view: [
      ...right,
      -dot3(pivot, right),
      ...down,
      -dot3(pivot, down),
      ...forward,
      dist - dot3(pivot, forward),
    ],
    lens: [fx, fx, width * 0.5, height * 0.5],
    distance: dist,
  }
}

export function bounds(raw) {
  const n = raw.length / FLOATS
  const pivot = [0, 0, 0]
  let radius = 0.05
  const coords = new Float32Array(n)
  for (let j = 0; j < 3; j++) {
    for (let i = 0; i < n; i++) coords[i] = raw[i * FLOATS + j]
    coords.sort()
    const drop = Math.floor(n * 0.002)
    const lo = coords[drop],
      hi = coords[n - 1 - drop]
    pivot[j] = (lo + hi) / 2
    radius = Math.max(radius, (hi - lo) * 0.5)
  }
  return { pivot, radius }
}

export class Orbit {
  constructor(
    canvas,
    { onChange = () => {}, onError = () => {}, spin = false, yaw = 0.51, pitch = 0.13, zoom = 1 } = {},
  ) {
    this.el = canvas
    this.viewer = new Viewer(canvas)
    this.onChange = onChange
    this.onError = onError
    this.home = { yaw, pitch, zoom, pivot: [0, 0, 0], radius: 1 }
    this.pose = { ...this.home }
    this.shape = 1
    this.mode = 0
    this.spin = spin
    this.pointers = new Map()
    this.events = new AbortController()
    this.visible = true
    this.last = 0
    this.frame = 0
    this.fixed = null
    this.bind()
    this.resize = new ResizeObserver(() => this.invalidate())
    this.resize.observe(canvas)
    this.intersection = new IntersectionObserver((entries) => {
      this.visible = entries[0].isIntersecting
      if (this.visible) this.invalidate()
    })
    this.intersection.observe(canvas)
  }
  setModel(raw, center = true) {
    if (center) {
      Object.assign(this.home, bounds(raw))
      this.pose = { ...this.home }
    }
    this.viewer.setModel(raw)
    this.invalidate()
  }
  setSpin(active) {
    this.spin = active
    if (active) this.fixed = null
    this.invalidate()
    this.onChange(this)
  }
  change(dYaw = 0, dPitch = 0, ratio = 1) {
    this.spin = false
    this.fixed = null
    this.pose.yaw += dYaw
    this.pose.pitch = clamp(this.pose.pitch + dPitch, -1.48, 1.48)
    this.pose.zoom = clamp(this.pose.zoom * ratio, 0.52, 2.65)
    this.onChange(this)
    this.invalidate()
  }
  reset() {
    this.pose = { ...this.home }
    this.change()
  }
  invalidate() {
    if (!this.frame && this.visible && !this.events.signal.aborted) {
      this.frame = requestAnimationFrame((t) => {
        this.frame = 0
        if (!this.visible || document.hidden) return
        if (this.spin && !this.fixed) {
          this.pose.yaw += 0.22 * clamp((t - this.last) / 1000, 0, 0.05)
          this.invalidate()
        }
        this.last = t
        this.render()
      })
    }
  }
  render() {
    const { el, viewer, pose } = this
    if (!el.clientWidth || !el.clientHeight || !viewer.raw) return
    const dpr = Math.min(devicePixelRatio || 1, 2, 1750 / Math.max(el.clientWidth, el.clientHeight))
    const w = Math.max(1, Math.round(el.clientWidth * dpr))
    const h = Math.max(1, Math.round(el.clientHeight * dpr))
    viewer.resize(w, h)
    const cam = this.fixed ?? orbitCamera(w, h, pose)
    if (this.fixed) {
      const { width, height, lens, view } = this.fixed
      const ratio = Math.min(w / width, h / height)
      const adjusted = {
        view,
        lens: [
          lens[0] * ratio,
          lens[1] * ratio,
          (lens[2] - width / 2) * ratio + w / 2,
          (lens[3] - height / 2) * ratio + h / 2,
        ],
      }
      viewer.draw(adjusted, {
        shape: this.shape,
        mode: this.mode,
        radius: pose.radius,
        pointSize: 0.45 * dpr * dpr,
      })
    } else
      viewer.draw(cam, {
        shape: this.shape,
        mode: this.mode,
        distance: cam.distance,
        radius: pose.radius,
        pointSize: 0.45 * dpr * dpr,
      })
  }
  bind() {
    const el = this.el,
      pointers = this.pointers
    const on = (target, key, fn, opts) =>
      target.addEventListener(key, fn, { ...opts, signal: this.events.signal })
    const separation = () => {
      const [a, b] = pointers.values()
      return Math.max(1, Math.hypot(a.x - b.x, a.y - b.y))
    }
    on(document, "visibilitychange", () => this.invalidate())
    on(el, "webglcontextlost", (e) => {
      e.preventDefault()
      this.setSpin(false)
      this.onError("Graphics paused. Restoring your scene…")
    })
    on(el, "webglcontextrestored", () => {
      const raw = this.viewer.raw
      this.viewer = new Viewer(el)
      if (raw) this.viewer.setModel(raw)
      this.onError("")
      this.invalidate()
    })
    on(el, "pointerdown", (e) => {
      if (e.button !== 0) return
      el.setPointerCapture(e.pointerId)
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY })
      this.setSpin(false)
      el.classList.add("grab")
    })
    on(el, "pointermove", (e) => {
      const prev = pointers.get(e.pointerId)
      if (!prev) return
      const dist = pointers.size === 2 ? separation() : 1
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY })
      const scale = 4.2 / Math.min(el.clientHeight, el.clientWidth)
      if (pointers.size === 1) this.change((prev.x - e.clientX) * scale, (e.clientY - prev.y) * scale)
      if (pointers.size === 2) this.change(0, 0, separation() / dist)
    })
    const up = (e) => {
      pointers.delete(e.pointerId)
      if (!pointers.size) el.classList.remove("grab")
    }
    on(el, "lostpointercapture", up)
    on(el, "pointercancel", up)
    on(el, "pointerup", up)
    on(
      el,
      "wheel",
      (e) => {
        if (!e.ctrlKey && el !== document.activeElement && innerWidth < 820) return
        e.preventDefault()
        this.change(0, 0, Math.exp(clamp(-e.deltaY * (e.deltaMode ? 0.05 : 0.002), -0.4, 0.4)))
      },
      { passive: false },
    )
    on(el, "dblclick", () => this.reset())
    on(el, "keydown", (e) => {
      const keys = {
        ArrowLeft: [0.13],
        ArrowRight: [-0.13],
        ArrowUp: [0, 0.1],
        ArrowDown: [0, -0.1],
        "+": [0, 0, 1.14],
        "=": [0, 0, 1.14],
        "-": [0, 0, 0.88],
      }
      if (Object.hasOwn(keys, e.key)) this.change(...keys[e.key])
      else if (e.key === "Home" || e.key === "0") this.reset()
      else if (e.key === " ") this.setSpin(!this.spin)
      else return
      e.preventDefault()
    })
  }
  destroy() {
    this.events.abort()
    this.resize.disconnect()
    this.intersection.disconnect()
    cancelAnimationFrame(this.frame)
    this.viewer.destroy()
  }
}
