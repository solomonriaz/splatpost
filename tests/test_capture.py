"""Analytic camera rigs isolate geometry and archive errors from GPU training."""

import json
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from splatpost.__main__ import main
from splatpost.hull import sample_hull
from splatpost.pack import View, load_transforms, write_pack


def rig(root, side=48):
    # A unit sphere at the origin subtends a disk of radius f/sqrt(d²-1).
    root.mkdir(exist_ok=True)
    frames = []
    f, d = 50, 3.0
    x, y = np.meshgrid(np.arange(side) + 0.5 - side / 2, np.arange(side) + 0.5 - side / 2)
    alpha = x * x + y * y < f * f / (d * d - 1)
    for i in range(13):
        yaw = 2 * np.pi * i / 12
        s, c = np.sin(yaw), np.cos(yaw)
        matrix = np.array([[c, 0, s, s * d], [0, 1, 0, 0], [-s, 0, c, c * d], [0, 0, 0, 1]])
        data = np.zeros((side, side, 4), np.uint8)
        data[alpha] = [110, 190, 205, 255] if i < 12 else [255, 0, 0, 255]
        file = f"frame-{i}.png"
        Image.fromarray(data).save(root / file)
        frames.append(
            {
                "file_path": file,
                "transform_matrix": matrix.tolist(),
                "split": "train" if i < 12 else "test",
            }
        )
    path = root / "transforms.json"
    path.write_text(json.dumps({"frames": frames, "fl_x": f}))
    return path


def test_projection_and_pixel_centers(tmp_path):
    views = load_transforms(rig(tmp_path), 48, 48)
    assert len(views) == 12
    ids, x, y, z = views[0].project(np.array([[0, 0, 0], [0, 0.9, 0], [0, 0, 4], [5, 0, 0]]))
    assert ids.tolist() == [0, 1]
    np.testing.assert_allclose(z, [3, 3])
    assert x.tolist() == [24, 24] and y.tolist() == [24, 9]
    for v in views:
        assert np.isclose(np.linalg.det(v.world_to_cam[:, :3]), 1)
        assert v.rgba.shape == (48, 48, 4)


def test_hull_and_seed_color(tmp_path):
    views = load_transforms(rig(tmp_path), 48, 48)
    seeds = sample_hull(views, count=256, resolution=42)
    np.testing.assert_allclose(seeds, sample_hull(views, count=256, resolution=42))
    radii = np.linalg.norm(seeds[:, :3], axis=1)
    assert 0.89 < np.median(radii) < 1.09
    np.testing.assert_allclose(
        seeds[:, 3:6].mean(axis=0), np.array([110, 190, 205]) / 255, atol=0.01
    )
    assert np.all(seeds[:, 6] > 0)


def test_held_out_pixels_cannot_enter_seeds(tmp_path):
    path = rig(tmp_path)

    def build():
        views = load_transforms(path, 48, 48)
        out = tmp_path / "test.posttrain"
        write_pack(out, views, sample_hull(views, 64, resolution=32))
        return out.read_bytes()

    a = build()
    Image.new("RGBA", (48, 48), "black").save(tmp_path / "frame-12.png")
    assert a == build()
    assert len(load_transforms(path, 48, 48, "test")) == 1


def test_archive_cli(tmp_path):
    path = rig(tmp_path)
    out = tmp_path / "result.posttrain"
    args = [
        "posed",
        str(path),
        "--out",
        str(out),
        "--width",
        "48",
        "--resolution",
        "32",
        "--points",
        "64",
        "--name",
        "雪",
    ]
    main(args)
    raw = out.read_bytes()
    tag, length = struct.unpack_from("<8sI", raw)
    assert tag == b"SPOSTPK1"
    meta = json.loads(raw[12 : 12 + length])
    assert meta["name"] == "雪" and meta["points"] == 64
    assert [v["name"] for v in meta["views"]] == [f"frame-{i:04d}" for i in range(12)]
    assert str(tmp_path).encode() not in raw
    body = zlib.decompress(raw[12 + length :])
    assert len(body) == 64 * 28 + 12 * 4 * 48 * 48
    with pytest.raises(SystemExit, match="exists"):
        main(args)


@pytest.mark.parametrize("bad", ["rotation", "lens", "pixel", "left-handed"])
def test_invalid_inputs(bad):
    view = View(
        "a", np.eye(3, 4), np.array([4.0, 4.0, 1.0, 1.0]), np.zeros((16, 16, 4), dtype=np.uint8)
    )
    if bad == "rotation":
        view.world_to_cam[1, 0] = 0.5
    elif bad == "lens":
        view.intrinsics[0] = np.nan
    elif bad == "pixel":
        view.rgba = view.rgba[:, :, 0]
    else:
        view.world_to_cam[2, 2] = -1
    with pytest.raises(ValueError):
        view.validate()


def test_missing_alpha_and_validation_seeds(tmp_path):
    views = load_transforms(rig(tmp_path), 48, 48)
    for v in views:
        v.rgba = np.full((48, 48, 4), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="silhouettes"):
        sample_hull(views)
    with pytest.raises(ValueError, match="Evaluation"):
        write_pack(tmp_path / "oops", views, np.ones((4, 7)), split="test")


def test_no_external_frame_paths(tmp_path):
    sub = tmp_path / "inside"
    path = rig(sub)
    doc = json.loads(path.read_text())
    doc["frames"][0]["file_path"] = "../private.png"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="stay inside"):
        load_transforms(path, 48, 48)


def test_no_silent_radial_distortion(tmp_path):
    path = rig(tmp_path)
    doc = json.loads(path.read_text())
    doc["k1"] = 0.1
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Undistort"):
        load_transforms(path, 48, 48)


def test_segmenter_rejects_unknown_weights(tmp_path):
    pytest.importorskip("onnxruntime")
    from splatpost.matte import Segmenter

    path = tmp_path / "unrecognized.onnx"
    path.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="Expected"):
        Segmenter(path)


def test_masks_remove_disconnected_regions():
    pytest.importorskip("cv2")
    from splatpost.matte import remove_islands

    alpha = np.zeros((48, 48), dtype=np.uint8)
    alpha[:4, :4] = 255
    alpha[12:32, 16:36] = 255
    clean = remove_islands(alpha)
    assert np.sum(clean) == 400 * 255
    with pytest.raises(ValueError, match="empty"):
        remove_islands(alpha * 0)


def test_radial_camera_center_matches_colmap():
    pytest.importorskip("cv2")
    pc = pytest.importorskip("pycolmap")
    from splatpost.photos import pinhole

    cam = pc.Camera.create_from_model_name(1, "SIMPLE_RADIAL", 57.0, 81, 49)
    photo = Image.new("RGBA", (81, 49), (128, 60, 20, 255))
    pixels, k = pinhole(photo, cam, 64, 40)
    np.testing.assert_allclose(k, [57 * 64 / 81, 57 * 40 / 49, 32, 20])
    assert pixels[20, 32].tolist() == [128, 60, 20, 255]
