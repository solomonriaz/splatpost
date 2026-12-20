"""Test the photo importer using just the designated training PNGs, without supplied poses."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from splatpost.__main__ import main as capture


def solve(root, out):
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        for frame in range(1, 68):
            if frame % 10 in (1, 6, 8):
                continue
            image = root / "buddha" / f"{frame:05d}._c.png"
            shutil.copyfile(image, folder / image.name)
        if len(list(folder.iterdir())) != 47:
            raise RuntimeError("Unexpected capture size")
        capture(
            [
                "photos",
                str(folder),
                "--pinhole",
                "--weights",
                str(root / "isnet.onnx"),
                "--name",
                "AliceVision scan",
                "--credit",
                "Buddha Dataset · S. Gasparini, F. Castan & Y. Lanthony (2017) · CC BY 4.0 · doi.org/10.5281/zenodo.1203283 · Masked and reconstructed",
                "--out",
                str(out),
            ]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, default=Path("work/unposed.posttrain"))
    solve(**vars(parser.parse_args()))
