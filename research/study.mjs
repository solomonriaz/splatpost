import { pathToFileURL } from "node:url"
import { fit, loadPack } from "../bin/fit.mjs"
import { forBudget } from "../docs/engine/pack.mjs"
import { writeFile, mkdir } from "node:fs/promises"

// All published comparisons use the same masks, rig and deterministic camera order.
export const profiles = {
  studio: { budget: 32768, steps: 8000 },
  medium: { budget: 9984, steps: 6000 },
  small: { budget: 2560, steps: 4800 },
  control: { budget: 32768, steps: 4800 },
  flat: { budget: 32768, steps: 4800, directional: false },
  iso: { budget: 32768, steps: 4800, isotropic: true },
}

async function run() {
  const selected = process.argv.slice(2)
  await mkdir("work/study", { recursive: true })
  for (const tag of selected.length ? selected : Object.keys(profiles)) {
    if (!Object.hasOwn(profiles, tag)) throw new Error("Unknown profile " + tag)
    for (const key of ["flight", "stone"]) {
      const dest = "work/study/" + tag + "-" + key
      const options = profiles[tag]
      const train = forBudget(await loadPack("work/packs/" + key + "-train.posttrain"), options.budget)
      const validation = await loadPack("work/packs/" + key + "-validation.posttrain")
      console.log("Fitting", dest)
      const { raw, post, report } = await fit(train, { ...options, validation }, (v) =>
        console.log(v.step, v.seconds, v.validation.foreground.toFixed(3)),
      )
      await writeFile(dest + ".float", Buffer.from(raw.buffer))
      await writeFile(dest + ".post", post)
      await writeFile(dest + ".json", JSON.stringify(report, null, 2) + "\n")
    }
  }
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await run()
