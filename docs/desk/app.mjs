import { wireResidual } from "./residual.mjs"
import { Orbit } from "../engine/orbit.mjs"
import { Viewer } from "../engine/viewer.mjs"
import { decode } from "../engine/codec.mjs"
import { save, postcard } from "../engine/export.mjs"
import {
  $,
  all,
  icon,
  number,
  human,
  pressed,
  range,
  error,
  fetchFile,
  template,
  hookDialogs,
} from "./common.mjs"

const data = await fetchFile("./scenes/index.json")
  .then((r) => r.json())
  .catch((e) => {
    error(e)
    throw e
  })
const cache = new Map()
const initial = { flight: 0, stone: 7 }
const reduced = matchMedia("(prefers-reduced-motion: reduce)")
let scene = "flight",
  tier = "studio",
  tab = "gallery",
  gallery,
  proof,
  preview,
  card,
  trainer
let epoch = 0,
  anim = 0,
  display = 0,
  index = 0

async function load(key, limit) {
  const path = "./scenes/" + key + "/" + limit + ".post"
  if (!cache.has(path)) {
    const bytes = new Uint8Array(await (await fetchFile(path)).arrayBuffer())
    const meta = data[key].tiers[limit]
    if (bytes.length !== meta.postBytes)
      throw new Error("The scene and its catalogue disagree. Refresh the page.")
    if (crypto.subtle) {
      const hash = await crypto.subtle.digest("SHA-256", bytes)
      const digest = Array.from(new Uint8Array(hash), (x) => x.toString(16).padStart(2, "0")).join("")
      if (digest !== meta.sha256)
        throw new Error("The scene did not pass its integrity check. Reload the page.")
    }
    cache.set(path, { bytes, ...decode(bytes) })
  }
  return cache.get(path)
}

function locationState() {
  const [page, qs] = location.hash.slice(1).split("?")
  const p = new URLSearchParams(qs)
  const newTab = ["gallery", "train", "results"].includes(page) ? page : "gallery"
  const key = Object.hasOwn(data, p.get("scene")) ? p.get("scene") : scene
  const limit = Object.hasOwn(data[key].tiers, p.get("size")) ? p.get("size") : tier
  const view = p.has("camera") ? Number(p.get("camera")) - 1 : initial[key]
  return {
    page: newTab,
    key,
    limit,
    view: Number.isInteger(view) && view >= 0 && view < data[key].cameras.length ? view : initial[key],
  }
}
function syncURL() {
  const params = new URLSearchParams({ scene, size: tier })
  if (tab === "results") params.set("camera", String(index + 1))
  history.replaceState(null, "", "#" + tab + "?" + params)
}
function showSize(v) {
  if (!gallery) return
  gallery.shape = v
  gallery.invalidate()
  $("size").value = Math.round(100 * v)
  $("size-display").value = $("size").value + "%"
  range($("size"))
}
function changeMode(mode) {
  display = mode
  pressed("[data-mode]", "mode", mode)
  if (gallery) {
    gallery.mode = mode
    gallery.invalidate()
  }
}
function assemble(automatic = false) {
  cancelAnimationFrame(anim)
  if (automatic && reduced.matches) {
    showSize(1)
    return
  }
  const t0 = performance.now(),
    duration = automatic ? 1100 : 2400
  function draw(t) {
    const a = Math.min(1, Math.max(0, (t - t0) / (duration * 0.88) - 0.12))
    showSize(a * a * (3 - 2 * a))
    if (a < 1 && tab === "gallery") anim = requestAnimationFrame(draw)
  }
  draw(t0)
}
function spinState(orb) {
  $("rotate").innerHTML =
    icon(orb.spin ? "pause" : "play") + "<span>" + (orb.spin ? "Pause" : "Rotate") + "</span>"
  $("rotate").setAttribute("aria-pressed", orb.spin)
  if (orb.spin) $("hint").style.opacity = "0"
}
function zoomStage(on) {
  $("stage").classList.toggle("big", on)
  $("expand").innerHTML = icon(on ? "back" : "expand")
  $("expand").title = on ? "Exit expanded view" : "Expand scene"
  $("expand").setAttribute("aria-label", $("expand").title)
  $("expand").setAttribute("aria-expanded", on)
  for (const sel of [".mast", ".footer", "#gallery .inspector", ".stage-foot"])
    document.querySelector(sel).inert = on
  if (on) $("expand").focus()
}
async function showGallery(reset) {
  const current = ++epoch
  const record = data[scene],
    config = record.tiers[tier]
  $("serial").textContent = scene === "flight" ? "01 / 02" : "02 / 02"
  $("scene-name").textContent = record.name
  $("intro").textContent =
    scene === "flight"
      ? "A 3D postcard learned from 96 studio renders. Turn it around to see the light move across the goggles."
      : "A sculpture reconstructed from 47 photographs. Look closely at the curls and the weathering on the face."
  $("file-size").textContent = human(config.htmlBytes) + " HTML"
  $("render-state").textContent = number(config.points) + " Gaussians"
  pressed("[data-scene]", "scene", scene)
  pressed("#budgets [data-tier]", "tier", tier)
  $("loading").textContent = "Opening postcard…"
  $("download").disabled = true
  const result = await load(scene, tier)
  if (current !== epoch) return
  card = result
  if (!gallery) {
    gallery = new Orbit($("scene"), {
      onChange: spinState,
      onError: (t) => ($("loading").textContent = t),
    })
  }
  gallery.setModel(card.raw, reset)
  gallery.mode = display
  if (reset) {
    gallery.setSpin(false)
    $("hint").style.opacity = ""
    changeMode(0)
    assemble(true)
  }
  $("loading").textContent = ""
  $("download").disabled = false
}

const refreshErrorMap = wireResidual({
  panel: $("comparison"),
  reference: $("reference"),
  estimate: $("estimate"),
  output: $("residual"),
  button: $("show-errors"),
  divider: $("split"),
  legend: $("legend"),
  onError: error,
})
function updateCamera() {
  const entry = data[scene],
    model = entry.tiers[tier],
    camera = entry.cameras[index]
  $("camera").max = entry.cameras.length
  $("camera").value = index + 1
  $("camera-label").textContent = index + 1 + " / " + entry.cameras.length
  range($("camera"))
  $("reference").src = "./scenes/" + scene + "/source/" + camera.file
  $("reference").alt = entry.name + " reference, camera " + (index + 1)
  if (proof && preview === scene + "/" + tier) {
    proof.resize(entry.width, entry.height)
    proof.draw(camera)
    refreshErrorMap()
  }
  const metrics = [
    ["This view", model.perView[index].toFixed(2), "dB"],
    ["Mean across views", model.foreground.toFixed(2), "dB"],
    ["Silhouette IoU", (100 * model.iou).toFixed(2), "%"],
    ["Complete file", (model.htmlBytes / 1000).toFixed(1), "KB"],
  ]
  $("numbers").innerHTML = metrics
    .map(
      ([key, val, unit]) =>
        "<div><span>" + key + "</span><strong>" + val + " <small>" + unit + "</small></strong></div>",
    )
    .join("")
}
async function showResults() {
  const current = ++epoch
  $("case").value = scene
  pressed("#limits [data-tier]", "tier", tier)
  const info = data[scene],
    item = info.tiers[tier]
  $("score-note").textContent =
    "Foreground PSNR averaged over " +
    info.cameras.length +
    " held-out views. The starting cloud scored " +
    info.initial.toFixed(2) +
    " dB. The " +
    (scene === "stone"
      ? "photo masks are estimates, and the supplied calibration used all views."
      : "helmet was rendered in Blender. The optimizer received no mesh or depth data.")
  $("rows").innerHTML = ["small", "medium", "studio"]
    .map((id) => {
      const v = info.tiers[id]
      return (
        '<tr class="' +
        (v === item ? "selected" : "") +
        '">' +
        [
          v.limit === 1e6 ? "1 MB" : v.limit / 1000 + " KB",
          number(v.points),
          number(v.htmlBytes),
          v.before.toFixed(3) + " dB",
          v.foreground.toFixed(3) + " dB",
          (v.iou * 100).toFixed(2) + "%",
        ]
          .map((x, k) => '<td data-label="' + all("thead th")[k].textContent + '">' + x + "</td>")
          .join("") +
        "</tr>"
      )
    })
    .join("")
  const result = await load(scene, tier)
  if (current !== epoch) return
  proof ??= new Viewer($("estimate"))
  proof.setModel(result.raw)
  preview = scene + "/" + tier
  updateCamera()
  $("estimate").dataset.model = preview
  $("estimate").dataset.precision = proof.fbo ? (proof.full ? "32" : "16") : "8"
}
function setSplit() {
  $("comparison").style.setProperty("--split", $("split").value + "%")
}
function moveView(idx) {
  index = (idx + data[scene].cameras.length) % data[scene].cameras.length
  updateCamera()
  syncURL()
}
async function refresh(reset = false) {
  error("")
  try {
    if (tab === "gallery") await showGallery(reset)
    else if (tab === "results") await showResults()
    else {
      if (!trainer) trainer = await import("./train.mjs")
      if (tab === "train") await trainer.start(scene)
    }
  } catch (e) {
    error(e)
    $("loading").textContent = ""
  }
}
function route() {
  const nav = locationState()
  if (nav.page !== "train") trainer?.pause()
  if (nav.page !== "gallery") {
    cancelAnimationFrame(anim)
    if (gallery) {
      gallery.setSpin(false)
      showSize(1)
    }
    zoomStage(false)
  }
  epoch++
  tab = nav.page
  scene = nav.key
  tier = nav.limit
  index = nav.view
  for (const key of ["gallery", "train", "results"]) $(key).hidden = key !== tab
  for (const a of all("nav a")) {
    if (a.hash === "#" + tab) a.setAttribute("aria-current", "page")
    else a.removeAttribute("aria-current")
  }
  window.scrollTo(0, 0)
  refresh(true)
}
function switchScene(key) {
  if (key === scene) return
  scene = key
  index = initial[key]
  syncURL()
  refresh(true)
}
for (const button of all("[data-scene]")) button.onclick = () => switchScene(button.dataset.scene)
for (const button of all("[data-switch]"))
  button.onclick = () => {
    const keys = Object.keys(data)
    switchScene(keys[(keys.indexOf(scene) + keys.length + Number(button.dataset.switch)) % keys.length])
  }
for (const button of all("[data-tier]"))
  button.onclick = () => {
    if (button.dataset.tier !== tier) {
      tier = button.dataset.tier
      syncURL()
      refresh()
    }
  }
for (const button of all("[data-mode]")) button.onclick = () => changeMode(+button.dataset.mode)
$("rotate").onclick = () => gallery?.setSpin(!gallery.spin)
$("zoom-out").onclick = () => gallery?.change(0, 0, 1 / 1.24)
$("zoom-in").onclick = () => gallery?.change(0, 0, 1.24)
$("reset").onclick = () => gallery?.reset()
$("expand").onclick = () => zoomStage(!$("stage").classList.contains("big"))
$("scene").addEventListener("pointerdown", () => {
  $("hint").style.opacity = "0"
})
$("reveal").onclick = () => {
  changeMode(0)
  assemble()
}
$("size").oninput = () => {
  cancelAnimationFrame(anim)
  showSize(+$("size").value / 100)
}
$("as-points").onclick = () => {
  cancelAnimationFrame(anim)
  showSize(0)
}
$("as-surface").onclick = () => {
  cancelAnimationFrame(anim)
  showSize(1)
}
$("download").onclick = async () => {
  try {
    const key = scene,
      limit = tier,
      bytes = card.bytes
    const html = postcard(await template(), bytes)
    if (new Blob([html]).size !== data[key].tiers[limit].htmlBytes)
      throw new Error("The viewer has changed. Reload before exporting.")
    save(html, "Splatpost-" + key + "-" + limit + ".html", "text/html")
  } catch (e) {
    error(e)
  }
}
$("case").onchange = () => switchScene($("case").value)
$("split").oninput = setSplit
$("camera").oninput = () => moveView(+$("camera").value - 1)
$("prev").onclick = () => moveView(index - 1)
$("next").onclick = () => moveView(index + 1)
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && $("stage").classList.contains("big")) zoomStage(false)
})
window.addEventListener("hashchange", route)
hookDialogs()
route()
