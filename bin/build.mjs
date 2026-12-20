import { fileURLToPath } from "node:url"
import { build } from "esbuild"
import { readFile, writeFile } from "node:fs/promises"

const read = (path) => readFile(new URL("../" + path, import.meta.url), "utf8")
const js = await build({
  entryPoints: [fileURLToPath(new URL("../card/boot.mjs", import.meta.url))],
  format: "iife",
  bundle: true,
  write: false,
  minify: true,
  target: "es2021",
  charset: "utf8",
})
const logo = (await read("docs/mark.svg")).trim()
const html = (await read("card/card.html"))
  .replace("__LOGO__", () => logo)
  .replace("__JS__", () => js.outputFiles[0].text)
const license = await read("LICENSE")
const output = html + "\n<!--\n" + license + "-->\n"
if (process.argv.includes("--check")) {
  if ((await read("docs/assets/shell.html")) !== output)
    throw new Error("Regenerate the postcard with npm run build")
} else await writeFile(new URL("../docs/assets/shell.html", import.meta.url), output)
