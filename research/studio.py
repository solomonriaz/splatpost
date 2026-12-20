"""Run with Blender in background mode. Render the CC0 Flight Helmet as a camera rig test."""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

source, output, *limit = sys.argv[sys.argv.index("--") + 1 :]
out = Path(output).resolve()
out.mkdir(exist_ok=True, parents=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(Path(source).resolve()))
scene = bpy.context.scene
bpy.context.view_layer.update()

corners = [
    ob.matrix_world @ Vector(corner)
    for ob in scene.objects
    if ob.type == "MESH"
    for corner in (v.co for v in ob.data.vertices)
]
lo = Vector(min(p[j] for p in corners) for j in range(3))
hi = Vector(max(p[j] for p in corners) for j in range(3))
center, scale = (lo + hi) / 2, 1.88 / max(hi - lo)
print("size", lo, hi, scale, "max r", max((v - center).length * scale for v in corners))
for ob in list(scene.objects):
    if ob.parent is None:
        ob.location = (ob.location - center) * scale
        ob.scale *= scale

# Keep the studio small enough to render on a laptop CPU.
scene.render.engine = "CYCLES"
scene.cycles.samples = 12
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 5
scene.cycles.transparent_max_bounces = 4
scene.cycles.sample_clamp_indirect = 5
scene.render.resolution_x = scene.render.resolution_y = 576
scene.render.resolution_percentage = 100
scene.render.threads_mode = "FIXED"
scene.render.threads = 6
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.use_persistent_data = True
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.world = bpy.data.worlds.new("Studio")
scene.world.use_nodes = True
scene.world.node_tree.nodes.get("Background").inputs[0].default_value = (0.24, 0.26, 0.31, 1)


def softbox(name, xyz, watt, size, tint):
    data = bpy.data.lights.new(name, "AREA")
    data.shape = "DISK"
    data.size = size
    data.energy = watt
    data.color = tint
    ob = bpy.data.objects.new(name, data)
    scene.collection.objects.link(ob)
    ob.location = xyz
    ob.rotation_euler = (-ob.location).to_track_quat("-Z", "Y").to_euler()


softbox("Key", (-3, -3.5, 4.1), 500, 3.3, (1.0, 0.82, 0.61))
softbox("Strip", (2.5, 1.8, 1.8), 400, 1.6, (0.53, 0.76, 1.0))
softbox("Top", (-0.8, 2, 3), 340, 1.8, (1, 0.63, 0.34))
softbox("Bounce", (1.9, -3, 0.35), 95, 2.8, (0.63, 0.79, 1.0))
softbox("Floor", (-2, -1, -3.2), 85, 3, (1, 0.73, 0.55))

lens = bpy.data.cameras.new("Camera")
lens.lens, lens.sensor_width = 55, 36
cam = bpy.data.objects.new("Camera", lens)
scene.collection.objects.link(cam)
scene.camera = cam
to_y_up = Matrix.Rotation(-math.pi / 2, 4, "X")
frames = []
for split, n, offset in [("train", 96, 0.45), ("validation", 12, 0.24), ("test", 24, 0.68)]:
    for i in range(n):
        # Offset spherical Fibonacci rigs keep the view sets distinct.
        yaw = math.radians(27) + (i + offset - 0.45) * math.pi * (3 - math.sqrt(5))
        z = ((i + n // 2) % n + offset) / n * 1.68 - 0.72
        r = math.sqrt(1 - z * z)
        cam.location = Vector((r * math.sin(yaw), -r * math.cos(yaw), z)) * 4.04
        cam.rotation_euler = (-cam.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        mat = to_y_up @ cam.matrix_world
        name = f"{split}_{i:03d}.png"
        frames.append(
            {"file_path": name, "transform_matrix": [list(row) for row in mat], "split": split}
        )
        if not (out / name).exists():
            scene.render.filepath = str(out / name)
            bpy.ops.render.render(write_still=True)
        if limit and len(frames) >= int(limit[0]):
            break
    if limit and len(frames) >= int(limit[0]):
        break
(out / "transforms.json").write_text(
    json.dumps({"camera_angle_x": lens.angle_x, "frames": frames}, indent=2)
)
