"""Generate separate foreground annotations for the AliceVision capture."""

import argparse
from pathlib import Path

from PIL import Image

from splatpost.matte import Segmenter


def annotate(folder, weights):
    segmenter = Segmenter(weights)
    for path in sorted(folder.glob("*._c.png")):
        out = path.with_name(path.name.replace("._c.png", "_mask.png"))
        if out.exists():
            continue
        with Image.open(path) as image:
            mask = segmenter.mask(image)
        print(path.name, round(float(mask.mean()) / 255, 3), flush=True)
        Image.fromarray(mask).save(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    annotate(args.folder, args.weights)
