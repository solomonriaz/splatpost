"""Exercise the real gallery, downloads, browser training and the offline viewer."""

import argparse
import base64
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


def assert_bounds(page):
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
    assert not page.locator("#error").is_visible(), page.locator("#error").inner_text()


def render_hash(page, selector):
    return page.locator(selector).evaluate("""canvas=>{
      const gl=canvas.getContext('webgl2')
      const w=canvas.width,h=canvas.height,buf=new Uint8Array(w*h*4)
      gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,buf)
      let hash=17,area=0
      for(let j=0;j<buf.length;j+=4){
        hash=Math.imul(hash^buf[j]^buf[j+1],16777619)
        if(buf[j+3]>120)area++
      }
      if(gl.getError()!==0||area<w*h*.008)throw Error("No visible geometry")
      return hash
    }""")


def offline(browser, file, errors, small=False):
    page = browser.new_page(
        viewport={"width": 390 if small else 1024, "height": 800 if small else 704},
        reduced_motion="reduce",
    )
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request", lambda r: errors.append(r.url[:80]) if not r.url.startswith("file:") else None
    )
    page.context.set_offline(True)
    page.goto(file.resolve().as_uri())
    expect(page.locator("#message")).to_have_text("")
    page.wait_for_timeout(180)
    original = render_hash(page, "#scene")
    page.locator("#scene").press("ArrowRight")
    page.wait_for_timeout(160)
    assert original != render_hash(page, "#scene")
    page.locator("#points").click()
    expect(page.locator("#points")).to_have_attribute("aria-pressed", "true")
    page.locator("#info").click()
    expect(page.locator("#about")).to_be_visible()
    page.keyboard.press("Escape")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    page.close()


def gallery(page, directory, browser, errors):
    q = page.locator
    expect(q("#download")).to_be_enabled(timeout=30000)
    for width, height in [(320, 684), (390, 844), (768, 1024), (1024, 700), (1440, 900)]:
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_timeout(160)
        assert_bounds(page)
        render_hash(page, "#scene")
    for item in ["help", "credits"]:
        q("#" + item).click()
        expect(q("#dialog")).to_be_visible()
        page.keyboard.press("Escape")
    q("#expand").click()
    expect(q("#stage")).to_have_class(re.compile("big"))
    page.keyboard.press("Escape")
    expect(q("#stage")).not_to_have_class(re.compile("big"))
    for mode in [1, 2, 0]:
        q(f'[data-mode="{mode}"]').click()
        page.wait_for_timeout(100)
        render_hash(page, "#scene")
    q("#as-points").click()
    expect(q("#size")).to_have_value("0")
    q("#as-surface").click()
    q("#rotate").click()
    expect(q("#rotate")).to_have_attribute("aria-pressed", "true")
    q("#reset").click()
    for scene in ["flight", "stone"]:
        q(f"[data-scene={scene}]").click()
        for tier, cap in [("small", 100000), ("medium", 300000), ("studio", 1000000)]:
            q(f"#budgets [data-tier={tier}]").click()
            expect(q("#download")).to_be_enabled(timeout=30000)
            with page.expect_download() as dl:
                q("#download").click()
            target = directory / dl.value.suggested_filename
            dl.value.save_as(target)
            assert target.name == f"Splatpost-{scene}-{tier}.html"
            assert 20000 < target.stat().st_size <= cap
            local = Path("dist") / target.name
            if local.exists():
                assert target.read_bytes() == local.read_bytes(), target.name
            offline(browser, target, errors, small=tier == "small")
            page.bring_to_front()
        print(f"Verified {scene} at all three sizes online and offline", flush=True)


def results(page):
    repo = Path(__file__).resolve().parents[1]
    study = json.loads((repo / "results/benchmark.json").read_text())["scenes"]
    measure = (repo / "tests/readback.mjs").read_text().strip().rstrip(";")
    differences = []
    q = page.locator
    q('nav [href="#results"]').click()
    expect(q("#numbers strong")).to_have_count(4)
    for scene in ["stone", "flight"]:
        q("#case").select_option(scene)
        for tier in ["small", "medium", "studio"]:
            q(f"#limits [data-tier={tier}]").click()
            expect(q(f"#limits [data-tier={tier}]")).to_have_attribute("aria-pressed", "true")
            expect(q("#estimate")).to_have_attribute("data-model", f"{scene}/{tier}", timeout=30000)
            render_hash(page, "#estimate")
            expected = study[scene]["profiles"][tier]["compact"]["views"]
            precision = q("#estimate").get_attribute("data-precision")
            # The canvas and the reference PNG are both 8-bit. Intermediate
            # blend precision depends on WebGL extensions on the device.
            tolerance = {"32": 0.15, "16": 0.6, "8": 1.5}[precision]
            actual = page.evaluate(measure, len(expected))
            for camera, (score, target) in enumerate(zip(actual, expected, strict=True)):
                gap = abs(score - target["full"])
                assert gap < tolerance, (scene, tier, camera, score, target["full"], precision)
                differences.append(gap)
        q("#show-errors").click()
        expect(q("#residual")).to_be_visible()
        expect(q("#split")).to_be_disabled()
        q("#next").click()
        expect(q("#residual")).to_be_visible()
        expect(q("#legend")).to_be_visible()
        q("#show-errors").click()
        expect(q("#residual")).to_be_hidden()
        q("#next").click()
        q("#prev").click()
        q("#split").press("Home")
        expect(q("#split")).to_have_value("0")
        q("#split").press("End")
        expect(q("#split")).to_have_value("100")
    page.set_viewport_size({"width": 320, "height": 700})
    assert_bounds(page)
    print(
        f"Verified split and error map. Across {len(differences)} views × tiers the largest full-image PSNR gap between WebGL and WebGPU was {max(differences):.4f} dB",
        flush=True,
    )


def training(page, directory, browser, errors, own=None, studio=False):
    q = page.locator
    page.set_viewport_size({"width": 1280, "height": 820})
    q('nav [href="#train"]').click()
    expect(q("#phase")).to_have_text("Initial shape", timeout=60000)
    assert_bounds(page)
    q("#instructions").click()
    expect(q("#dialog")).to_be_visible()
    page.keyboard.press("Escape")
    q("#run").click()
    expect(q("#phase")).to_have_text("Fitting")
    page.wait_for_function("document.getElementById('progress').value>0", timeout=30000)
    q("#run").click()
    expect(q("#phase")).to_have_text("Paused", timeout=15000)
    print("Paused at", q("#progress-val").inner_text(), flush=True)
    q("#run").click()
    expect(q("#phase")).to_have_text("Trained", timeout=180000)
    assert q("#progress").evaluate("p=>p.max===800&&p.value===800")
    render_hash(page, "#live")
    for key in ("Home", "ArrowRight", "ArrowUp", "="):
        q("#live").press(key)
    with page.expect_download(timeout=20000) as dl:
        q("#save-fit").click()
    target = directory / "fresh.html"
    dl.value.save_as(target)
    encoded = target.read_text().split('id="data">', 1)[1].split("<", 1)[0]
    binary = base64.b64decode(encoded, validate=True)
    length = int.from_bytes(binary[12:16], "little")
    meta = json.loads(binary[40 : 40 + length])
    assert meta["start"] == [0.38, 0.23, 1.14]
    offline(browser, target, errors, small=True)
    page.bring_to_front()
    print(
        "Trained 800 updates, exported and opened",
        target.stat().st_size,
        "bytes offline",
        flush=True,
    )
    q("#start-over").click()
    expect(q("#phase")).to_have_text("Initial shape", timeout=30000)
    q("#capture").select_option("stone")
    expect(q("#phase")).to_have_text("Initial shape", timeout=60000)
    q("[data-preset=studio]").click()
    expect(q("#phase")).to_have_text("Initial shape", timeout=30000)
    expect(q("#progress-val")).to_have_text("0 / 8,000")
    if studio:
        q("#run").click()
        expect(q("#phase")).to_have_text("Trained", timeout=600000)
        print("Studio complete", q("#metric").inner_text(), flush=True)
    if own is not None:
        q("[data-preset=quick]").click()
        expect(q("#phase")).to_have_text("Initial shape", timeout=30000)
        q("#upload").set_input_files(own)
        expect(q("#own")).to_contain_text("47 images", timeout=30000)
        expect(q("#phase")).to_have_text("Initial shape", timeout=30000)
        q("#run").click()
        expect(q("#phase")).to_have_text("Trained", timeout=180000)
        print("Loaded local capture and trained", q("#metric").inner_text(), flush=True)
    page.set_viewport_size({"width": 350, "height": 740})
    assert_bounds(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8090/")
    parser.add_argument("--channel")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-gallery", action="store_true")
    parser.add_argument("--studio", action="store_true")
    parser.add_argument("--own", type=Path)
    args = parser.parse_args()
    errors = []
    with TemporaryDirectory() as temp, sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel)
        page = browser.new_page(reduced_motion="reduce", accept_downloads=True)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console", lambda msg: errors.append(msg.text[:300]) if msg.type == "error" else None
        )
        page.on(
            "request",
            lambda r: (
                errors.append(r.url[:100])
                if r.url.startswith("http") and urlsplit(r.url).netloc != urlsplit(args.url).netloc
                else None
            ),
        )
        page.goto(args.url)
        try:
            if not args.skip_gallery:
                gallery(page, Path(temp), browser, errors)
                results(page)
            if not args.skip_training:
                training(page, Path(temp), browser, errors, args.own, args.studio)
            assert not errors, errors
            print("No runtime errors or third-party requests", flush=True)
        except Exception:
            print("Page", page.url, "Errors", errors)
            print(page.locator("#fit-status").text_content(), page.locator("#error").text_content())
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    main()
