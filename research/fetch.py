"""Fetch the exact public inputs for the two reconstruction recipes."""

import argparse
import hashlib
import json
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from splatpost.matte import WEIGHTS

BUDDHA = "https://raw.githubusercontent.com/alicevision/dataset_buddha/9067f679eb5a772c3e818b7a12dc35882c071858/buddha/"
FLIGHT = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/6927e3f720516e33929f0361d564a2c075f4b3d2/Models/FlightHelmet/glTF/"
MANIFEST = Path(__file__).with_name("inputs.json")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def source(path):
    folder, name = path.parent.name, path.name
    if folder == "buddha":
        return BUDDHA + name
    if folder == "helmet":
        return FLIGHT + name
    if name == "isnet.onnx":
        return WEIGHTS
    raise ValueError("Unknown source")


def fetch(root, file, expected, verify):
    out = root / file
    if not out.resolve().is_relative_to(root.resolve()):
        raise ValueError("Unexpected output path")
    if out.exists():
        if digest(out) != expected:
            raise ValueError(f"Mismatch at {out}. Check your inputs before replacing the file.")
        return
    if verify:
        raise FileNotFoundError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    url = source(out)
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=out.parent) as temp:
                download = Path(temp) / "data"
                req = Request(url, headers={"User-Agent": "Splatpost dataset fetcher"})
                with urlopen(req, timeout=90) as response, download.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                if digest(download) != expected:
                    raise ValueError(f"Checksum mismatch for {file}")
                download.replace(out)
                return
        except OSError:
            if attempt == 2:
                raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("work"))
    p.add_argument("--scene", choices=["flight", "stone", "all", "weights"], default="all")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    groups = {
        "flight": ("helmet/",),
        "stone": ("buddha/", "isnet."),
        "weights": ("isnet.",),
        "all": ("",),
    }
    files = {
        k: v for k, v in json.loads(MANIFEST.read_text()).items() if k.startswith(groups[args.scene])
    }

    def download(k):
        fetch(args.root, k, files[k], args.verify_only)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(pool.map(download, files), 1):
            if i % 10 == 0 or i == len(files):
                print(f"{i}/{len(files)} inputs verified", flush=True)


if __name__ == "__main__":
    main()
