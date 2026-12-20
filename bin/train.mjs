#!/usr/bin/env node
import { parseArgs } from "node:util"
import { readFile, writeFile, mkdir, access } from "node:fs/promises"
import { dirname } from "node:path"
import { fit, loadPack } from "./fit.mjs"
import { byteBudget } from "../docs/engine/codec.mjs"
import { forBudget } from "../docs/engine/pack.mjs"
import { postcard } from "../docs/engine/export.mjs"

const help = `Usage: node bin/train.mjs capture.posttrain --out scene [options]

Writes scene.html, scene.post and scene.json (training history).
  --max-kb N      Decimal kilobytes for the entire HTML, including the viewer
  --points N      Explicit Gaussian budget instead of --max-kb (default 32768)
  --steps N       Optimizer updates (default 4800)
  --seed N        Shuffle seed (default 42)
  --view A,B,Z    Opening yaw, pitch in degrees and zoom, e.g. --view=45,8,1
  --isotropic     Tie all three axis lengths
  --flat          Disable view-dependent color
  --force         Replace existing outputs
`
const string = { type: "string" },
  flag = { type: "boolean" }
const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    help: flag,
    out: string,
    "max-kb": string,
    points: string,
    steps: string,
    seed: string,
    view: string,
    isotropic: flag,
    flat: flag,
    force: flag,
  },
})
function integer(value, min, max) {
  const n = Number(value)
  if (!Number.isSafeInteger(n) || n < min || n > max)
    throw new Error("Expected an integer between " + min + " and " + max)
  return n
}

async function main() {
  if (values.help) {
    console.log(help)
    return
  }
  if (positionals.length !== 1 || !values.out) throw new Error(help)
  const base = values.out.replace(/\.(post|html)$/i, "")
  if (!base) throw new Error("Specify a filename prefix with --out")
  if (!values.force)
    for (const ext of [".post", ".json", ".html"]) {
      try {
        await access(base + ext)
      } catch (e) {
        if (e.code === "ENOENT") continue
        throw e
      }
      throw new Error("Already exists: " + base + ext + " (use --force to overwrite)")
    }
  const options = {
    steps: integer(values.steps ?? 4800, 1, 100000),
    seed: integer(values.seed ?? 42, 0, 0xffffffff),
    directional: !values.flat,
    isotropic: !!values.isotropic,
  }
  const pack = await loadPack(positionals[0])
  if (values.view !== undefined) {
    const fields = values.view.split(",")
    const [yaw, pitch, zoom] = fields.map(Number)
    if (
      fields.length !== 3 ||
      fields.some((x) => !x.trim() || !Number.isFinite(Number(x))) ||
      Math.abs(yaw) > 360 ||
      Math.abs(pitch) > 84 ||
      zoom < 0.52 ||
      zoom > 2.65
    )
      throw new Error("Use --view=yaw,pitch,zoom with angles in ±360°, ±84° and zoom 0.52–2.65")
    pack.meta.start = [(yaw * Math.PI) / 180, (pitch * Math.PI) / 180, zoom]
  }
  const shell = await readFile(new URL("../docs/assets/shell.html", import.meta.url), "utf8")
  if (values["max-kb"] !== undefined && values.points !== undefined)
    throw new Error("Choose --points or --max-kb")
  const limit = values["max-kb"] === undefined ? null : integer(values["max-kb"], 1, 2000) * 1000
  options.budget =
    limit === null
      ? integer(values.points ?? 32768, 16, 65535)
      : byteBudget(limit, shell, pack.meta, options.directional)
  console.log(pack.meta.views.length + " cameras, " + options.budget + " Gaussians")
  const { post, report } = await fit(forBudget(pack, options.budget), options, (x) =>
    console.log(
      x.step +
        "/" +
        options.steps +
        " steps | " +
        x.points +
        " splats | " +
        x.seconds.toFixed(2) +
        " s",
    ),
  )
  const html = postcard(shell, post)
  if (pack.meta.start) report.start = pack.meta.start
  report.htmlBytes = Buffer.byteLength(html)
  if (limit && report.htmlBytes > limit) throw new Error("Unexpected byte budget overrun")
  const flag = values.force ? "w" : "wx"
  await mkdir(dirname(base), { recursive: true })
  await writeFile(base + ".post", post, { flag })
  await writeFile(base + ".json", JSON.stringify(report, null, 2) + "\n", { flag })
  await writeFile(base + ".html", html, { flag })
  console.log("Open " + base + ".html (" + report.htmlBytes.toLocaleString("en-US") + " bytes)")
}
main().catch((err) => {
  console.error(err.message)
  process.exitCode = 1
})
