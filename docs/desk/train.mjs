import { $, all, fetchFile, icon, number, pressed, template } from "./common.mjs"
import { save } from "../engine/export.mjs"
import { Orbit } from "../engine/orbit.mjs"
import { parsePack, forBudget, initialize } from "../engine/pack.mjs"
import { compare } from "../engine/metrics.mjs"
import { Engine, compile } from "../engine/gpu.mjs"
import { Training } from "../engine/train.mjs"
import { FLOATS } from "../engine/layout.mjs"

const presets = {
  quick: { steps: 800, budget: 8192, label: "800 steps · 8,192 Gaussians" },
  studio: { steps: 8000, budget: 32768, label: "8,000 steps · 32,768 Gaussians" },
}
let preset = "quick",
  key = "flight",
  loaded,
  local,
  graphics,
  pending,
  orbit,
  job,
  token = 0,
  started = false
let stage = "idle",
  lastRaw,
  active = 0,
  writer = false
const say = (message) => ($("fit-status").textContent = message)

async function gpu() {
  if (graphics) return graphics
  if (pending) return pending
  pending = (async () => {
    const adapter = await navigator.gpu?.requestAdapter()
    if (!adapter)
      throw new Error(
        "This device has no WebGPU adapter. Try an updated browser with hardware acceleration, or explore Gallery instead.",
      )
    const device = await adapter.requestDevice()
    const code = await (await fetchFile("./engine/fit.wgsl")).text()
    const program = await compile(device, code)
    device.lost.then(() => {
      if (graphics?.device === device) {
        graphics = null
        problem(new Error("WebGPU disconnected. Reset to reconnect."))
      }
    })
    device.addEventListener("uncapturederror", (e) => {
      if (graphics?.device === device) problem(new Error(e.error.message))
    })
    graphics = { device, program }
    return graphics
  })()
  try {
    return await pending
  } finally {
    pending = null
  }
}

function setStage(next) {
  stage = next
  const running = stage === "running",
    busy = running || stage === "preparing" || stage === "pausing"
  const locked = busy || stage === "paused" || writer
  $("phase").textContent = {
    idle: "Training preview",
    preparing: "Preparing",
    ready: "Initial shape",
    running: "Fitting",
    paused: "Paused",
    pausing: "Pausing",
    done: "Trained",
    failed: "Unavailable",
  }[stage]
  $("run").innerHTML = running
    ? icon("pause") + "Pause training"
    : stage === "paused"
      ? icon("play") + "Resume training"
      : stage === "done"
        ? icon("reset") + "Train again"
        : stage === "pausing"
          ? "Pausing…"
          : icon("play") + "Start training"
  $("run").disabled = writer || !["ready", "running", "paused", "done"].includes(stage)
  $("start-over").disabled = busy || writer || stage === "ready"
  $("save-fit").disabled = writer || !["paused", "done"].includes(stage) || !lastRaw
  $("upload").disabled = locked
  $("drop").setAttribute("aria-disabled", String(locked))
  $("capture").disabled = locked
  for (const el of all("[data-preset]")) el.disabled = locked
  if (writer) $("save-fit").textContent = "Packing…"
  else $("save-fit").innerHTML = icon("download") + "Export HTML"
}

function problem(e) {
  token++
  job?.engine.destroy()
  job = null
  $("wait").textContent = ""
  setStage("failed")
  say(e.message)
}

function drawStats(step, score, values) {
  $("progress").max = presets[preset].steps
  $("progress").value = step
  $("progress-val").value = number(step) + " / " + number(presets[preset].steps)
  $("cloud").textContent = number(lastRaw.length / FLOATS) + " Gaussians"
  $("elapsed").textContent = (active / 1000).toFixed(1) + " s"
  $("metric").textContent = score === null ? "—" : score.toFixed(2) + " dB"
  if (values.length > 1) {
    let lo = Infinity,
      hi = -Infinity
    for (const [, v] of values) {
      lo = Math.min(lo, v)
      hi = Math.max(hi, v)
    }
    $("line").setAttribute(
      "points",
      values
        .map(([step, v]) =>
          [(step / presets[preset].steps) * 156 + 2, 33 - (30 * (v - lo)) / Math.max(0.1, hi - lo)]
            .map((x) => x.toFixed(2))
            .join(","),
        )
        .join(" "),
    )
  } else $("line").setAttribute("points", "")
}

async function monitor(ref) {
  const { engine, training, history } = ref
  const { width, height, views } = engine.pack.meta
  const index = Math.max(
    0,
    views.findIndex((v) => v.name === "00033"),
  )
  const stride = width * height * 4
  const pixels = await engine.render(index)
  const metric = compare(pixels, engine.pack.rgba.subarray(index * stride, (index + 1) * stride))
  const raw = await engine.model()
  if (job !== ref) return
  lastRaw = raw
  orbit.setModel(raw, false)
  history.push([training.step, metric.foreground])
  drawStats(training.step, metric.foreground, history)
}

async function prepare(id) {
  const seq = ++token
  setStage("preparing")
  job?.engine.destroy()
  job = null
  lastRaw = null
  active = 0
  $("wait").textContent = "Preparing training views…"
  $("capture").value = id
  $("preset-text").textContent = presets[preset].label
  pressed("[data-preset]", "preset", preset)
  say("All computation stays in this browser.")
  try {
    let data = loaded
    if (id !== key || !data || id === "own") {
      data =
        id === "own"
          ? local
          : await parsePack(await (await fetchFile("./examples/" + id + ".posttrain")).arrayBuffer())
    }
    if (seq !== token) return
    loaded = data
    key = id
    const pack = forBudget(data, presets[preset].budget)
    lastRaw = initialize(pack.seeds)
    orbit.setModel(lastRaw)
    orbit.setSpin(false)
    drawStats(0, null, [])
    $("wait").textContent = ""
    const { device, program } = await gpu()
    if (seq !== token) return
    const engine = new Engine(device, program, pack, presets[preset].budget)
    job = { engine, training: new Training(engine, presets[preset]), history: [] }
    await monitor(job)
    if (seq !== token) return
    setStage("ready")
    say("Track foreground PSNR on one fixed training image. Higher is better.")
  } catch (e) {
    if (seq === token) problem(e)
  }
}
async function play() {
  if (stage === "done") await prepare(key)
  if (!job || !["ready", "paused"].includes(stage)) return
  const ref = job
  setStage("running")
  say("Training on your GPU. Pause at any time to export a checkpoint.")
  let last = performance.now()
  try {
    while (job === ref && stage === "running" && ref.training.step < ref.training.steps) {
      const start = performance.now()
      await ref.training.advance(8)
      active += performance.now() - start
      const now = performance.now()
      if (now - last >= 190 && ref.training.step < ref.training.steps) {
        await monitor(ref)
        last = performance.now()
      }
    }
    if (job !== ref) return
    await monitor(ref)
    if (job !== ref) return
    if (ref.training.step === ref.training.steps) {
      setStage("done")
      say("Training complete. Set the opening view by dragging and zooming, then export.")
    } else {
      setStage("paused")
      say("Paused. Resume training or export with the current opening view.")
    }
  } catch (e) {
    if (job === ref) problem(e)
  }
}
export function pause() {
  if (stage === "running") {
    setStage("pausing")
    say("Finishing this batch…")
  }
}
async function importFile(file) {
  if (!file || $("upload").disabled) return
  const before = stage
  try {
    if (file.size > 196 * 1024 ** 2 || !file.name.toLowerCase().endsWith(".posttrain"))
      throw new Error("Choose a .posttrain file smaller than 196 MiB.")
    setStage("preparing")
    const data = await parsePack(await file.arrayBuffer())
    if (data.meta.split !== "train" || !data.meta.points)
      throw new Error("That is an evaluation pack. Open a training capture with a seed cloud.")
    local = data
    $("own").textContent = data.meta.name.slice(0, 50) + " · " + data.meta.views.length + " images"
    $("own").hidden = false
    await prepare("own")
  } catch (e) {
    setStage(before)
    say(e.message)
  } finally {
    $("upload").value = ""
  }
}
async function download() {
  if (writer || !lastRaw || !loaded) return
  writer = true
  setStage(stage)
  let worker
  try {
    const model = lastRaw.slice()
    const { yaw, pitch, zoom } = orbit.pose
    const start = [Math.atan2(Math.sin(yaw), Math.cos(yaw)), pitch, zoom].map((x) =>
      Number(x.toFixed(5)),
    )
    const shell = await template()
    const html = await new Promise((resolve, reject) => {
      worker = new Worker(new URL("./write.mjs", import.meta.url), { type: "module" })
      worker.onerror = (e) => reject(new Error(e.message || "Cannot start encoder"))
      worker.onmessage = (e) => (e.data.error ? reject(new Error(e.data.error)) : resolve(e.data.html))
      worker.postMessage(
        { model, metadata: { name: loaded.meta.name, credit: loaded.meta.credit, start }, shell },
        [model.buffer],
      )
    })
    save(html, "Splatpost-fit-" + job.training.step + ".html", "text/html")
    say("Exported " + number(new Blob([html]).size) + " bytes, including the offline viewer.")
  } catch (e) {
    say(e.message)
  } finally {
    worker?.terminate()
    writer = false
    setStage(stage)
  }
}
export async function start(initial) {
  if (started) return
  orbit = new Orbit($("live"), { onError: say })
  started = true
  $("zero").onclick = () => orbit.reset()
  $("run").onclick = () => (stage === "running" ? pause() : play())
  $("start-over").onclick = () => prepare(key)
  $("save-fit").onclick = download
  $("capture").onchange = () => prepare($("capture").value)
  $("upload").onchange = () => importFile($("upload").files[0])
  for (const el of all("[data-preset]")) {
    el.onclick = () => {
      preset = el.dataset.preset
      prepare(key)
    }
  }
  $("drop").ondragover = (e) => {
    e.preventDefault()
    $("drop").classList.add("hover")
  }
  $("drop").ondragleave = () => $("drop").classList.remove("hover")
  $("drop").ondrop = (e) => {
    e.preventDefault()
    $("drop").classList.remove("hover")
    importFile(e.dataTransfer.files[0])
  }
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause()
  })
  await prepare(initial)
}
