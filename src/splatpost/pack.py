"""Validate calibrated image arrays and write the portable training archive."""

import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class View:
    """OpenCV camera. Rows of world_to_cam are right, down and forward."""

    name: str
    world_to_cam: np.ndarray
    intrinsics: np.ndarray
    rgba: np.ndarray

    def metadata(self):
        return {
            "name": self.name,
            "view": self.world_to_cam.ravel().tolist(),
            "lens": self.intrinsics.tolist(),
        }

    def project(self, points):
        xyz = points @ self.world_to_cam[:, :3].T + self.world_to_cam[:, 3]
        fx, fy, cx, cy = self.intrinsics
        h, w = self.rgba.shape[:2]
        z = xyz[:, 2]
        d = z.clip(min=1e-6)
        u = fx * xyz[:, 0] / d + cx
        v = fy * xyz[:, 1] / d + cy
        keep = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        return np.flatnonzero(keep), u[keep].astype(int), v[keep].astype(int), z[keep]

    def validate(self):
        rt = self.world_to_cam
        if rt.shape != (3, 4) or not np.isfinite(rt).all():
            raise ValueError(f"{self.name}: invalid extrinsics")
        r = rt[:, :3]
        if np.linalg.det(r) < 0 or not np.allclose(r @ r.T, np.eye(3), atol=0.002):
            raise ValueError(f"{self.name}: expected a right handed rigid camera")
        k = self.intrinsics
        if k.shape != (4,) or min(k[:2]) <= 0 or not np.isfinite(k).all():
            raise ValueError(f"{self.name}: invalid intrinsics")
        if self.rgba.ndim != 3 or self.rgba.shape[2] != 4 or self.rgba.dtype != np.uint8:
            raise ValueError(f"{self.name}: expected RGBA bytes")


def load_transforms(path, width, height, split="train"):
    """Read a NeRF-style pinhole rig with OpenGL camera-to-world matrices."""
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    views = []
    for frame in config["frames"]:
        if frame.get("split", "train") != split:
            continue
        file = (path.parent / frame["file_path"]).resolve()
        if not file.suffix:
            file = file.with_suffix(".png")
        if not file.is_relative_to(path.parent):
            raise ValueError("Frame paths must stay inside the capture folder")
        with Image.open(file) as im:
            image = im.convert("RGBA")
            w, h = image.size
            rgba = np.asarray(image.resize((width, height), Image.Resampling.LANCZOS))
        f = {**config, **frame}
        if any(f.get(key, 0) for key in ("k1", "k2", "k3", "k4", "p1", "p2")):
            raise ValueError("Undistort the source before using a pinhole capture.")
        if "fl_x" in f:
            fx = f["fl_x"]
        else:
            fx = w * 0.5 / np.tan(f["camera_angle_x"] * 0.5)
        k = np.array([fx, f.get("fl_y", fx), f.get("cx", w / 2), f.get("cy", h / 2)])
        k *= np.array([width / w, height / h] * 2)
        rt = np.linalg.inv(np.asarray(f["transform_matrix"], dtype=float))[:3]
        rt[1:3] *= -1
        view = View(file.name, rt, k, rgba)
        view.validate()
        views.append(view)
    if not views:
        raise ValueError(f"No {split} views")
    return views


def write_pack(path, views, seeds=None, *, name="Capture", credit="", split="train"):
    """Write compressed payload after a bounded metadata header. No executable contents."""
    if not 1 <= len(views) <= 512:
        raise ValueError("Need 1 through 512 images")
    h, w = views[0].rgba.shape[:2]
    if not 16 <= min(h, w) or max(h, w) > 1024 or (w % 8 or h % 8):
        raise ValueError("Dimensions must be multiples of 8 in [16,1024]")
    if w * h * len(views) * 4 > 192 * 1024**2:
        raise ValueError(
            "Capture exceeds 192 MiB decoded. Lower the resolution or use fewer images."
        )
    for view in views:
        view.validate()
        if view.rgba.shape != (h, w, 4):
            raise ValueError("All views must have the same output size")
    if seeds is None:
        seeds = np.empty((0, 7))
    seeds = np.asarray(seeds, dtype="<f4")
    if (
        seeds.ndim != 2
        or seeds.shape[1] != 7
        or len(seeds) > 65535
        or not np.isfinite(seeds).all()
        or (seeds[:, 6] <= 0).any()
        or (seeds[:, 3:6] < 0).any()
        or (seeds[:, 3:6] > 1).any()
    ):
        raise ValueError("Invalid XYZ, RGB, size initialization")
    if split != "train" and len(seeds):
        raise ValueError("Evaluation packs cannot initialize a model")
    meta = {
        "name": name,
        "credit": credit,
        "split": split,
        "width": w,
        "height": h,
        "points": len(seeds),
        "views": [v.metadata() for v in views],
    }
    text = json.dumps(meta, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    if len(text) > 1024**2:
        raise ValueError("Metadata exceeds one MiB")
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    encoder = zlib.compressobj(6)
    with path.open("wb") as f:
        f.write(struct.pack("<8sI", b"SPOSTPK1", len(text)))
        f.write(text)
        f.write(encoder.compress(seeds.tobytes()))
        for view in views:
            f.write(encoder.compress(view.rgba.tobytes()))
        f.write(encoder.flush())
