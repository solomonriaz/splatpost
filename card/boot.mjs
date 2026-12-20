import { decode } from "../docs/engine/codec.mjs"
import { Orbit } from "../docs/engine/orbit.mjs"
import { FLOATS } from "../docs/engine/layout.mjs"

const $ = (id) => document.getElementById(id)
const say = (t) => ($("message").textContent = t)
$("info").onclick = () => $("about").showModal()
try {
  const bytes = Uint8Array.from(atob($("data").textContent), (c) => c.charCodeAt(0))
  const { raw, meta } = decode(bytes)
  $("name").textContent = meta.name || "3D postcard"
  document.title = $("name").textContent + " · Splatpost"
  $("credit").textContent = meta.credit
  $("count").textContent = (raw.length / FLOATS).toLocaleString("en-US") + " Gaussians"
  const sync = (orb) => {
    $("toggle").setAttribute("d", orb.spin ? "M8 5v14M16 5v14" : "M7 5l11 7-11 7z")
    $("play").setAttribute("aria-pressed", orb.spin)
  }
  const [yaw, pitch, zoom] = meta.start ?? []
  const orb = new Orbit($("scene"), {
    yaw,
    pitch,
    zoom,
    spin: !matchMedia("(prefers-reduced-motion: reduce)").matches,
    onChange: sync,
    onError: say,
  })
  sync(orb)
  orb.setModel(raw)
  $("play").onclick = () => orb.setSpin(!orb.spin)
  $("home").onclick = () => orb.reset()
  $("out").onclick = () => orb.change(0, 0, 1 / 1.22)
  $("in").onclick = () => orb.change(0, 0, 1.22)
  $("points").onclick = () => {
    orb.shape = 1 - orb.shape
    $("points").setAttribute("aria-pressed", !orb.shape)
    orb.invalidate()
  }
  say("")
} catch (e) {
  say(e.message)
}
