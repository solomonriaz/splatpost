"""Command line entry for creating a local Splatpost training pack."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from .hull import sample_hull
from .pack import load_transforms, write_pack


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="splatpost", description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    poses = modes.add_parser("posed", help="Read an OpenGL transforms.json and RGBA views")
    photos = modes.add_parser("photos", help="Recover poses for a folder of overlapping photos")
    for mode in [poses, photos]:
        mode.add_argument("input", type=Path)
        mode.add_argument("-o", "--out", type=Path, required=True)
        mode.add_argument("--name", default="Personal collection")
        mode.add_argument("--credit", default="")
        mode.add_argument("--points", type=int, default=4096)
        mode.add_argument("--width", type=int, default=384)
        mode.add_argument("--radius", type=float, default=1.4)
        mode.add_argument("--tolerance", type=float, default=0.055)
        mode.add_argument("--resolution", type=int, default=96)
    poses.add_argument("--height", type=int, help="Same as width if omitted")
    mask = photos.add_mutually_exclusive_group()
    mask.add_argument("--weights", type=Path, help="Local isnet-general-use.onnx file")
    mask.add_argument("--masks", type=Path, help="One grayscale PNG per input, same stem")
    photos.add_argument("--threads", type=int, default=4)
    photos.add_argument(
        "--pinhole",
        action="store_true",
        help="Disable radial distortion fitting for pre-corrected images",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"Output already exists. Choose another file: {args.out}")
    if args.out.suffix.lower() != ".posttrain":
        raise SystemExit("Use a .posttrain output path")
    if len(args.name) > 200 or len(args.credit) > 2048:
        raise SystemExit("Use up to 200 characters in the name and 2048 in the credit.")
    dims = [args.width, getattr(args, "height", None) or args.width]
    if any(n % 8 or not 16 <= n <= 1024 for n in dims):
        raise SystemExit("Use dimensions divisible by 8 from 16 through 1024.")
    if args.mode == "posed":
        views = load_transforms(args.input, *dims)
    else:
        from .photos import calibrate, from_reconstruction, sources

        paths = sources(args.input)
        with TemporaryDirectory(prefix="splatpost-") as tmp:
            rig = calibrate(
                paths,
                Path(tmp),
                threads=args.threads,
                model="SIMPLE_PINHOLE" if args.pinhole else "SIMPLE_RADIAL",
            )
            views = from_reconstruction(paths, rig, args.width, args.weights, args.masks)
    for i, v in enumerate(views):
        v.name = f"frame-{i:04d}"
    print(f"Carving {len(views)} silhouettes...", flush=True)
    points = sample_hull(
        views, args.points, radius=args.radius, resolution=args.resolution, tolerance=args.tolerance
    )
    write_pack(args.out, views, points, name=args.name, credit=args.credit)
    print(f"Wrote {args.out} with {len(points):,} seeds. Open it in the Train tab.")


if __name__ == "__main__":
    main()
