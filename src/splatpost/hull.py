"""Deterministic, camera-aware initialization from training silhouettes alone."""

import numpy as np
from scipy.ndimage import binary_erosion, minimum_filter
from scipy.spatial import cKDTree


def sample_hull(views, count=8192, *, radius=1.28, resolution=96, tolerance=0.035, seed=721):
    """Carve a robust visual hull, then collect colors only near its visible surface.

    A camera contributes no vote outside its frame. This matters for photographs
    where the subject extends past one edge of the sensor.
    """
    if not 1 <= count <= 65535 or not 0.01 <= radius <= 100 or not 16 <= resolution <= 192:
        raise ValueError("Invalid initialization dimensions")
    if len(views) < 3 or not 0 <= tolerance < 0.5:
        raise ValueError("Need at least three views and a tolerance in [0,0.5)")
    if not any(np.any(v.rgba[:, :, 3] < 64) for v in views):
        raise ValueError("A visual hull requires silhouettes. Supply RGBA frames or use SfM points.")
    step = 2 * radius / resolution
    rng = np.random.default_rng(seed)
    shape = (resolution,) * 3
    coords = (np.indices(shape, dtype=np.float32).reshape(3, -1).T + 0.5) * step - radius
    inside = np.zeros(len(coords), dtype=np.int16)
    seen = np.zeros_like(inside)
    # Drop impossible voxels in batches. An unseen voxel can still earn one hit
    # for every remaining camera, so early removal cannot change the final vote.
    ids = np.arange(len(coords))
    for i, v in enumerate(views):
        keep, x, y, _ = v.project(coords[ids])
        loc = ids[keep]
        inside[loc] += v.rgba[y, x, 3] >= 112
        seen[loc] += 1
        if i % 4 == 3:
            ids = ids[seen[ids] - inside[ids] <= tolerance * len(views)]
    cover = (seen >= max(3, len(views) // 5)) & (seen - inside <= tolerance * seen)
    vol = cover.reshape(shape)
    surface = (vol & ~binary_erosion(vol)).ravel()
    points = coords[surface]
    if len(points) < max(16, count // 20):
        raise ValueError("Too little consistent foreground. Check camera frame, radius and masks.")
    s = step
    sums = np.zeros((len(points), 3))
    weights = np.zeros(len(points))
    for view in views:
        keep, x, y, z = view.project(points)
        if not len(keep):
            continue
        pixels = view.rgba[y, x]
        # A low-resolution depth buffer rejects colors from the opposite wall.
        d = max(1, round(view.intrinsics[0] * s / max(float(np.median(z)), s) * 0.7))
        h, w = view.rgba.shape[:2]
        depth = np.full(((h + d - 1) // d, (w + d - 1) // d), np.inf)
        np.minimum.at(depth, (y // d, x // d), z)
        closest = minimum_filter(depth, size=3)[y // d, x // d]
        weight = (pixels[:, 3] / 255.0) ** 4 * np.clip(1 - (z - closest) / (s * 2.7), 0, 1)
        sums[keep] += weight[:, None] * (pixels[:, :3] / 255.0)
        weights[keep] += weight
    valid = weights > 0.03
    if valid.sum() < 12:
        raise ValueError("Couldn't find enough visible points")
    points = points[valid]
    colors = sums[valid] / weights[valid, None]
    ids = rng.choice(len(points), count, replace=len(points) < count)
    xyz = points[ids].astype(float) + rng.uniform(-0.33, 0.33, (count, 3)) * s
    return seed_points(xyz, colors[ids])


def seed_points(xyz, colors):
    """Estimate a local length from the nearest distinct neighbors."""
    if len(xyz) < 4:
        raise ValueError("At least four surface samples are required")
    dist = cKDTree(xyz).query(xyz, k=4)[0][:, 1:]
    sizes = np.clip(np.sqrt((dist**2).mean(axis=1)) * 0.83, 0.002, 0.085)
    return np.column_stack((xyz, colors, sizes)).astype(np.float32)
