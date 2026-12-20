"""Create isolated packs from each benchmark's original camera files."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from splatpost.hull import sample_hull
from splatpost.matte import remove_islands
from splatpost.pack import View, load_transforms, write_pack

CREDITS = {
    "stone": "Buddha Dataset · S. Gasparini, F. Castan & Y. Lanthony (2017) · CC BY 4.0 · doi.org/10.5281/zenodo.1203283 · Masked and reconstructed",
    "flight": "Flight Helmet · Khronos glTF Sample Assets · CC0 · Cycles render rig by Splatpost",
}


def split_for(i):
    return "test" if i % 5 == 1 else "validation" if i % 10 == 8 else "train"


def stone(folder, width, split):
    # The capture is Y-down. Put the near side of the face roughly along +Z.
    angle = 0.45
    c, s = np.cos(angle), np.sin(angle)
    axes = np.array([[c, 0, -s], [0, -1, 0], [-s, 0, -c]])
    origin = np.array([0.0, -0.08, 2.25])
    views = []
    for i in range(1, 68):
        if split_for(i) != split:
            continue
        p = np.loadtxt(folder / f"{i:05d}_P.txt")
        k, r, cam = cv2.decomposeProjectionMatrix(p)[:3]
        center = cam[:3, 0] / cam[3, 0]
        rt = np.column_stack([r @ axes, r @ (origin - center)])
        with Image.open(folder / f"{i:05d}._c.png") as photo:
            w, h = photo.size
            height = round(width * 9 / 16)
            rgb = photo.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        lens = k[[0, 1, 0, 1], [0, 1, 2, 2]] * np.array([width / w, height / h] * 2)
        alpha = cv2.imread(str(folder / f"{i:05d}_mask.png"), cv2.IMREAD_GRAYSCALE)
        a = cv2.resize(remove_islands(alpha), (width, height), interpolation=cv2.INTER_AREA)
        rgba = np.dstack((np.asarray(rgb), a))
        rgba[a == 0, :3] = 0
        view = View(f"{i:05d}", rt, lens, rgba)
        view.validate()
        views.append(view)
    return views


def prepare(scene, root, width, points, out, splits, resolution):
    for split in splits:
        if scene == "stone":
            views = stone(root / "buddha", width, split)
        else:
            views = load_transforms(root / "flight" / "transforms.json", width, width, split)
        initial = None
        if split == "train":
            initial = sample_hull(
                views, points, resolution=resolution, tolerance=0.036 if scene == "stone" else 0.002
            )
            print("Bounds", np.round(np.percentile(initial[:, :3], [0, 50, 100], axis=0), 3))
            print("Radius quantiles", np.percentile(initial[:, 6], [10, 50, 90]))
        path = out / f"{scene}-{split}.posttrain"
        write_pack(path, views, initial, name=scene.title(), credit=CREDITS[scene], split=split)
        print(path, len(views), path.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", choices=["stone", "flight"])
    parser.add_argument("--root", type=Path, default=Path("work"))
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--points", type=int, default=8192)
    parser.add_argument("--out", type=Path, default=Path("work/packs"))
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument("--resolution", type=int, default=112)
    args = parser.parse_args()
    prepare(**vars(args))
