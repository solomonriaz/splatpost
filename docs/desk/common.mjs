export const $ = (id) => document.getElementById(id)
export const all = (s, parent = document) => Array.from(parent.querySelectorAll(s))
export const icon = (name) => `<svg aria-hidden="true"><use href="#i-` + name + `"/></svg>`
export const number = (n) => n.toLocaleString("en-US")
export const human = (bytes) => (bytes / 1000).toFixed(1) + " KB"
export const pressed = (selector, key, value) => {
  for (const b of all(selector))
    b.setAttribute("aria-pressed", String(b.dataset[key] === String(value)))
}
export function range(el) {
  el.style.setProperty("--pct", (100 * (+el.value - +el.min)) / (+el.max - +el.min) + "%")
}
export function error(e) {
  const el = $("error")
  el.hidden = !e
  el.textContent = e?.message || String(e || "")
}
export async function fetchFile(url) {
  const r = await fetch(url)
  if (!r.ok) throw new Error("Could not load " + url + " (" + r.status + "). Reload to try again.")
  return r
}
let shell
export async function template() {
  if (!shell) shell = await (await fetchFile("./assets/shell.html")).text()
  return shell
}
export function show(html) {
  $("body").innerHTML = html
  $("dialog").showModal()
}
export function hookDialogs() {
  $("dialog").onclick = (e) => {
    if (e.target === $("dialog")) {
      const r = e.target.getBoundingClientRect()
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
        e.target.close()
    }
  }
  $("close").onclick = () => $("dialog").close()
  $("help").onclick = () =>
    show(`
 <h2>3D in one file</h2>
 <p>Each postcard carries a learned 3D scene and its own viewer. Download it and open it offline, with no account or plug-ins.</p>
 <h3>Explore the shape</h3>
 <p>Drag to orbit, scroll or pinch to zoom, and double-click to reset. The arrow keys, plus, minus and Home work on a focused scene. Space toggles rotation.</p>
 <p>Move <b>Gaussian size</b> toward zero to see the individual points. Depth colors nearby surfaces yellow and distant ones blue. Axes shows the orientation of each Gaussian’s shortest axis. The shortest axis can differ from a true surface normal.</p>
 <h3>How the scene is learned</h3>
 <p>A set of calibrated silhouettes gives a rough starting shape. WebGPU renders a training image and differentiates the image error to update position, shape, color and opacity. Regions with high residual error receive more Gaussians.</p>
 <p>Choose <b>Train a scene</b> to run the optimizer locally. Visit <b>Results</b> to evaluate the saved postcards on withheld camera views.</p>
 <p><a href="https://github.com/solomonriaz/splatpost/blob/main/METHOD.md" target="_blank" rel="noopener">Read the implementation notes ↗</a></p>`)
  $("credits").onclick = () =>
    show(`
 <h2>Data &amp; credits</h2>
 <h3>Flight Helmet</h3>
 <p>Studio renders of the <a href="https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/FlightHelmet" target="_blank" rel="noopener">CC0 glTF sample</a> from Khronos. Splatpost used Blender to make a set of training and evaluation images.</p>
 <h3>Buddha Head</h3>
 <p><a href="https://doi.org/10.5281/zenodo.1203283" target="_blank" rel="noopener">Buddha Dataset</a> by Simone Gasparini, Fabien Castan and Yann Lanthony, 2017, <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a>. Splatpost masked, resized and reconstructed the subject.</p>
 <h3>Splatpost</h3>
 <p>Open-source code by Solomon under the MIT license. The method builds on Kerbl et al., <a target="_blank" rel="noopener" href="https://arxiv.org/abs/2308.04079">3D Gaussian Splatting</a>.</p>
 <p><a href="https://github.com/solomonriaz/splatpost/blob/main/NOTICE.md" target="_blank" rel="noopener">Sources and licenses ↗</a></p>`)
  $("instructions").onclick = () =>
    show(`
 <h2>Bring your own photos</h2>
 <p>Use 20–80 overlapping photos of one stationary, textured object. Walk around it at two heights under steady light. Keep the lens, orientation and resolution fixed.</p>
 <p>Use Python 3.11 or 3.12 in a virtual environment. The photo utility estimates camera poses on your computer. It accepts transparent PNGs, separate masks, or a local segmentation model.</p>
 <pre>git clone https://github.com/solomonriaz/splatpost.git
cd splatpost
python -m pip install ".[photos]"
splatpost photos ./cutouts -o scan.posttrain</pre>
 <p>For regular photos, follow the <a href="https://github.com/solomonriaz/splatpost/blob/main/CAPTURE.md" target="_blank" rel="noopener">masking instructions</a>. Drag the resulting .posttrain file here. The browser reads it locally.</p>
 <p><b>Sharing tip</b> · A training pack contains your source pixels. The exported HTML contains the fitted scene and credits. Inspect it before sharing.</p>`)
}
