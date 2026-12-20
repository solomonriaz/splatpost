"""Record the real web gallery for the README. Run the server first."""

import argparse
import math
import subprocess
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8090/")
    parser.add_argument("--channel")
    args = parser.parse_args()
    dest = Path("work/frames")
    dest.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel)
        page = browser.new_page(viewport={"width": 1240, "height": 780}, reduced_motion="reduce")
        page.goto(args.url + "#gallery")
        expect(page.locator("#download")).to_be_enabled(timeout=20000)
        page.evaluate("document.fonts.ready")
        page.wait_for_timeout(280)
        page.screenshot(path="results/preview.png")
        page.locator("#scene").evaluate("""el=>{
            window.pose=(yaw,size)=>{
              const r=el.getBoundingClientRect()
              const input=document.getElementById("size")
              input.value=Math.round(size*100)
              input.dispatchEvent(new Event("input"))
              return [r.x+r.width/2-yaw*Math.min(r.width,r.height)/4.2,r.y+r.height/2]
            }
        }""")
        c = 0
        for key in ("flight", "stone"):
            page.locator('[data-scene="' + key + '"]').click()
            expect(page.locator("#download")).to_be_enabled(timeout=12000)
            page.wait_for_timeout(120)
            box = page.locator("#scene").bounding_box()
            x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            page.mouse.move(x, y)
            page.mouse.down()
            for i in range(90):
                # Animate only visible controls. Every image is a fresh 3D render.
                t = i / 89
                yaw = -1.22 * (0.5 - 0.5 * math.cos(t * 2 * math.pi))
                fade = min(1, max(0, (0.22 - abs(t - 0.55)) / 0.16))
                size = 0.5 + 0.5 * math.cos(math.pi * fade)
                px, py = page.evaluate("v=>window.pose(...v)", [yaw, size])
                page.mouse.move(px, py)
                page.evaluate(
                    "()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(ok)))"
                )
                page.screenshot(path=dest / f"f{c:03}.png")
                c += 1
            page.mouse.up()
        browser.close()
    base = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        "18",
        "-i",
        str(dest / "f%03d.png"),
        "-frames:v",
        str(c),
    ]
    subprocess.run(
        base
        + [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "17",
            "-movflags",
            "+faststart",
            "work/Splatpost.mp4",
        ],
        check=True,
    )
    palette = "fps=12,scale=960:-2:flags=lanczos,split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    subprocess.run(
        base + ["-filter_complex", palette, "-loop", "0", "results/gallery.gif"], check=True
    )


if __name__ == "__main__":
    main()
