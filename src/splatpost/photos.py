"""Local camera recovery for a stationary, foreground-masked subject."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}


def sources(folder):
    paths = sorted(
        p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS
    )
    if not 8 <= len(paths) <= 180:
        raise ValueError(f"Use 8 to 180 overlapping images, found {len(paths)}")
    return paths


def calibrate(paths, cache, *, threads=4, model="SIMPLE_RADIAL"):
    """Use anonymous file names so no original names or metadata enter the output."""
    import pycolmap as pc

    pc.logging.minloglevel = pc.logging.WARNING
    images = cache / "images"
    sparse = cache / "sparse"
    database = cache / "features.db"
    images.mkdir(parents=True)
    sparse.mkdir()
    shape = None
    for i, path in enumerate(paths):
        with Image.open(path) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
            image.thumbnail((1680, 1680), Image.Resampling.LANCZOS)
            if shape and image.size != shape:
                raise ValueError(
                    "Use one lens, one resolution and one orientation for the entire capture."
                )
            shape = image.size
            image.save(images / f"{i:04d}.jpg", quality=95, exif=b"")
    reader = pc.ImageReaderOptions(camera_model=model)
    extract = pc.FeatureExtractionOptions(num_threads=threads, max_image_size=1680)
    match = pc.FeatureMatchingOptions(num_threads=threads)
    print(f"Matching {len(paths)} views on CPU...", flush=True)
    pc.extract_features(
        database,
        images,
        camera_mode=pc.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=extract,
        device=pc.Device.cpu,
    )
    pc.match_exhaustive(database, matching_options=match, device=pc.Device.cpu)
    mapping = pc.IncrementalPipelineOptions(num_threads=threads, random_seed=71, min_model_size=6)
    parts = pc.incremental_mapping(database, images, sparse, options=mapping)
    if not parts:
        raise ValueError(
            "Could not align the object. Add intermediate views and keep the camera lens fixed."
        )
    best = max(parts.values(), key=lambda part: part.num_reg_images())
    count = best.num_reg_images()
    print(
        f"Recovered {count}/{len(paths)} cameras, {best.num_points3D()} tracks, "
        f"mean reprojection error {best.compute_mean_reprojection_error():.3f} px",
        flush=True,
    )
    if count < max(6, len(paths) * 0.6):
        raise ValueError(
            "Insufficient camera overlap. Use a stationary textured object under consistent light."
        )
    return best


def pinhole(image, camera, width, height):
    """Resample a radial camera to a pinhole rig at the requested resolution."""
    import cv2

    fx, fy = camera.focal_length_x, camera.focal_length_y
    cx, cy = camera.principal_point_x, camera.principal_point_y
    k = np.array([fx, fy, cx, cy]) * np.array([width / camera.width, height / camera.height] * 2)
    x = (np.arange(width) + 0.5 - k[2]) / k[0]
    y = (np.arange(height) + 0.5 - k[3]) / k[1]
    u, v = np.meshgrid(x, y)
    if camera.model_name == "SIMPLE_RADIAL":
        distortion = 1.0 + camera.params[-1] * (u * u + v * v)
        u, v = u * distortion, v * distortion
    elif camera.model_name not in ("PINHOLE", "SIMPLE_PINHOLE"):
        raise ValueError("Expected a pinhole or simple radial camera")
    # Handle edge rays with transparent padding. Pixel centers in COLMAP are
    # offset by half a pixel from OpenCV's array sampling coordinates.
    base = np.array(image.resize((width, height), Image.Resampling.LANCZOS))
    if camera.model_name == "SIMPLE_RADIAL":
        base = cv2.remap(
            base,
            np.float32(u * k[0] + k[2] - 0.5),
            np.float32(v * k[1] + k[3] - 0.5),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
    base[base[:, :, 3] == 0, :3] = 0
    return base, k


def normalize(views, points):
    """Use mask-consistent tracks for center, camera ring for up and first camera for front."""
    keep = np.zeros(len(points), np.int32)
    seen = np.zeros_like(keep)
    centers = []
    for view in views:
        ids, x, y, _ = view.project(points)
        keep[ids] += view.rgba[y, x, 3] > 127
        seen[ids] += 1
        rt = view.world_to_cam
        centers.append(-rt[:, :3].T @ rt[:, 3])
    obj = points[(seen >= 3) & (keep >= 0.79 * seen)]
    if len(obj) < 20:
        raise ValueError("Too few multiview foreground matches. Check masks and image overlap.")
    center = np.median(obj, axis=0)
    distance = np.linalg.norm(obj - center, axis=1)
    obj = obj[distance < np.percentile(distance, 98.5)]
    # Robust bounds avoid pulling the pivot toward the most textured side.
    lo, hi = np.percentile(obj, [0.5, 99.5], axis=0)
    center = (lo + hi) / 2
    scale = float(np.percentile(np.linalg.norm(obj - center, axis=1), 99))
    if not np.isfinite(scale) or scale < 1e-6:
        raise ValueError("Degenerate camera geometry")
    centers = np.asarray(centers)
    mean_up = -np.mean([v.world_to_cam[1, :3] for v in views], axis=0)
    if np.linalg.norm(mean_up) > 0.58:
        up = mean_up / np.linalg.norm(mean_up)
    else:
        up = np.linalg.svd(centers - centers.mean(axis=0), full_matrices=False)[2][-1]
        if up @ (centers.mean(axis=0) - center) < 0:
            up = -up
    for front in centers - center:
        right = np.cross(up, front)
        if np.linalg.norm(right) > 0.25 * scale:
            break
    if np.linalg.norm(right) < 1e-6:
        raise ValueError("Insufficient camera baseline")
    right /= np.linalg.norm(right)
    basis = np.column_stack([right, up, np.cross(right, up)])
    for view in views:
        rt = view.world_to_cam
        view.world_to_cam = np.column_stack(
            [rt[:, :3] @ basis, (rt[:, :3] @ center + rt[:, 3]) / scale]
        )
        view.validate()
    return views


def from_reconstruction(paths, reconstruction, width, weights=None, masks=None):
    from .matte import Segmenter, remove_islands
    from .pack import View

    segmenter = Segmenter(weights) if weights else None
    views = []
    for image in sorted(reconstruction.images.values(), key=lambda im: im.name):
        if not image.has_pose:
            continue
        i = int(Path(image.name).stem)
        path = paths[i]
        with Image.open(path) as source:
            im = ImageOps.exif_transpose(source).convert("RGBA")
        if masks:
            with Image.open(Path(masks) / (path.stem + ".png")) as mask:
                im.putalpha(mask.convert("L").resize(im.size, Image.Resampling.LANCZOS))
        elif segmenter:
            alpha = remove_islands(segmenter.mask(im))
            im.putalpha(Image.fromarray(alpha).resize(im.size, Image.Resampling.LANCZOS))
        elif im.getchannel("A").getextrema()[0] >= 128:
            raise ValueError(
                "Provide transparent PNGs, a folder of masks, or --weights for automatic segmentation."
            )
        w, h = im.size
        size = np.clip(np.rint(np.asarray([w, h]) * width / max(w, h) / 8).astype(int) * 8, 16, 1024)
        rgba, k = pinhole(im, image.camera, int(size[0]), int(size[1]))
        views.append(View(f"frame-{i:04d}", image.cam_from_world().matrix(), k, rgba))
    tracks = np.array(
        [
            pt.xyz
            for pt in reconstruction.points3D.values()
            if pt.track.length() >= 3 and pt.error < 3.0
        ]
    )
    if len(tracks) < 20:
        raise ValueError("Too few 3D tracks for a reliable reconstruction.")
    return normalize(views, tracks)
