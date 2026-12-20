"""Render the two catalogue thumbnails from the released .post files in WebGL."""

import argparse
import base64
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="http://localhost:8090/")
    parser.add_argument("--channel", default=None)
    args = parser.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel)
        page = browser.new_page()
        page.goto(args.root.rstrip("/") + "/mark.svg")
        for scene in ["flight", "stone"]:
            data = page.evaluate(
                """async key=>{
                const {Viewer}=await import('./engine/viewer.mjs')
                const {orbitCamera,bounds}=await import('./engine/orbit.mjs')
                const {decode}=await import('./engine/codec.mjs')
                const raw=decode(await (await fetch('./scenes/'+key+'/studio.post')).arrayBuffer()).raw
                const canvas=document.createElementNS('http://www.w3.org/1999/xhtml','canvas')
                const viewer=new Viewer(canvas)
                viewer.setModel(raw)
                viewer.resize(268,280)
                viewer.draw(orbitCamera(268,280,{...bounds(raw),yaw:key==='flight'?.59:.50,pitch:.09,zoom:1.05}))
                const output=document.createElementNS('http://www.w3.org/1999/xhtml','canvas')
                output.width=268;output.height=280
                const ctx=output.getContext('2d')
                ctx.fillStyle=key==='flight'?'#b6c6c5':'#bfa588'
                ctx.fillRect(0,0,268,280)
                ctx.drawImage(canvas,0,0)
                viewer.destroy()
                return output.toDataURL('image/webp',.92).split(',')[1]
            }""",
                scene,
            )
            Path(f"docs/assets/{scene}.webp").write_bytes(base64.b64decode(data))
        browser.close()


if __name__ == "__main__":
    main()
