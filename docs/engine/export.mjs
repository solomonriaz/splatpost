const TOKEN = "__MODEL_DATA__"

export function cardSize(template, bytes) {
  return new TextEncoder().encode(template).length - TOKEN.length + Math.ceil(bytes / 3) * 4
}

export function postcard(template, bytes) {
  if (template.split(TOKEN).length !== 2) throw new Error("Bad postcard template")
  let copy = ""
  for (let i = 0; i < bytes.length; i += 12288)
    copy += String.fromCharCode(...bytes.subarray(i, i + 12288))
  return template.replace(TOKEN, btoa(copy))
}
export function save(data, filename, type = "application/octet-stream") {
  const url = URL.createObjectURL(new Blob([data], { type }))
  const a = document.createElement("a")
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 15000)
}
