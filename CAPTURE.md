# Make a postcard from your own photos

Splatpost works best with a single, stationary object that has visible surface detail. A textured sculpture is a good starting point. Glass, mirrors, loose hair, moving objects and large blank surfaces make camera recovery or silhouette carving difficult.

## 1. Take the pictures

* Walk around the object at two heights. Aim for 20–80 views with ample overlap between neighbors. The importer accepts 8–180 JPEG, PNG, WebP or TIFF files.
* Keep the lens, zoom, orientation and image dimensions fixed. Let the subject fill most of the frame and leave a margin around it. Avoid digital portrait blur and changing light.
* Keep the room and the object still. Moving the object against a stationary background can cause the camera solver to track the room.
* Use a separate folder for masks and output files. Orient any manual masks to match the photos after applying EXIF orientation.

## 2. Install the local importer

Use Python 3.11 or 3.12. The commands below assume a macOS or Linux shell. Start in the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[photos]"
splatpost photos --help
```

If you already have transparent images and camera poses, the core package (`python -m pip install .`) is enough. For a source-free install of the photo importer, download the Python wheel from [Releases](https://github.com/solomonriaz/splatpost/releases/latest) and use `python -m pip install "./splatpost-1.0.0-py3-none-any.whl[photos]"`. The optional download and research scripts live in the Git repository.

## 3. Choose a source

### Ordinary photos with automatic masks

The first command downloads and checks an optional [IS-Net ONNX model](https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx) for local foreground segmentation. The importer checks its SHA-256 digest before loading it. Review the [sources](NOTICE.md) if distributing derived material.

```sh
python research/fetch.py --scene weights
splatpost photos ./photos --weights work/isnet.onnx \
  --name "Clay owl" --credit "Photos by the maker" --out work/owl.posttrain
```

The pipeline estimates a shared focal length and radial distortion with CPU COLMAP, then computes a mask for each registered view. The automatic path keeps the largest connected component, so thin or detached parts sometimes need manual masks. Use `--pinhole` if the input photos are already undistorted.

### Ordinary photos with hand-made masks

For `photos/0001.jpg` provide `masks/0001.png`. White means foreground, black means background. The importer uses grayscale values as alpha. Keep stems unique.

```sh
splatpost photos ./photos --masks ./masks --name "Clay owl" -o work/manual.posttrain
```

### Cutouts with transparency

Leave each cutout in its original full frame. Do not crop or independently recenter the subject. Each image must include transparent background. For this route the camera solver still needs image features that overlap between frames.

```sh
splatpost photos ./cutouts --name "Clay owl" -o work/cutouts.posttrain
```

### Posed RGBA images

```sh
splatpost posed capture/transforms.json --width 384 --height 384 \
  --name "Clay owl" -o work/posed.posttrain
```

Use undistorted RGBA PNGs with NeRF-style OpenGL camera-to-world transforms. The object should be centered near the origin in a Y-up world with radius around one. The default carving cube extends to ±1.4 in each dimension. This fragment shows the format for a camera three units along +Z facing the origin. Include at least three distinct cameras and enough views to constrain the shape.

```json
{
  "fl_x": 520,
  "fl_y": 520,
  "cx": 256,
  "cy": 256,
  "frames": [
    {
      "file_path": "frame-00.png",
      "transform_matrix": [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 3],
        [0, 0, 0, 1]
      ]
    }
  ]
}
```

Intrinsics use original image pixels. `camera_angle_x` in radians can replace `fl_x`. Each frame can override global intrinsics. Paths must stay inside the capture directory. The loader inverts the camera transform and flips its Y and Z rows to obtain right/down/forward coordinates. Frames default to the training split. The importer skips frames marked with other splits.

## 4. Fit and export

In the [browser trainer](https://solomonriaz.github.io/splatpost/#train), open the `.posttrain` file. Start with Quick, orbit the fitted scene and inspect the result before a longer Studio fit. After pausing or finishing, drag and zoom to set your opening angle. **Export HTML** saves a self-contained viewer that starts from that view. You can also run a local copy of the site with `npm run serve` and open [localhost](http://127.0.0.1:8090/).

For an exact file ceiling, use Node.js 22+ with a WebGPU adapter.

```sh
npm ci
node bin/train.mjs work/owl.posttrain --steps 4800 --max-kb 300 --out work/owl
```

The CLI produces `work/owl.html`, `work/owl.post` and `work/owl.json`. A kB means 1,000 bytes. Use `--points 32768` to specify a count directly. The two budget options are mutually exclusive. The first registered view defines the front of an unposed scan. To start at a different angle, add `--view=180,8,1` (yaw and pitch in degrees, then zoom). This opening view counts toward the byte budget. The home button returns to it. The CLI will refuse to overwrite outputs without `--force`.

## Troubleshooting

| Symptom | First things to check |
| --- | --- |
| Too few registered cameras | Add intermediate viewpoints, reduce motion blur and use one lens. The largest connected reconstruction must cover at least 60% of the input and at least six cameras. |
| Few foreground tracks | Inspect masks for reversed alpha and check alignment with image orientation. Supply unedited photos plus masks for better matching. |
| Missing surfaces in the initial cloud | Inspect silhouettes and camera poses first. A larger `--radius` expands the box. A small increase in `--tolerance` permits inconsistent mask votes. |
| Large capture | Use `--width 256` or fewer views. Dimensions must be multiples of eight from 16 to 1,024. The decoded image limit is 192 MiB. For photos, width sets the longer edge. |
| WebGPU unavailable | Use an up-to-date hardware-accelerated browser on HTTPS or localhost. Downloaded postcards and the gallery only need WebGL 2. |
| Tile overflow | Try fewer points or a wider camera framing. The trainer stops if its bounded lists lose splats. |

## Privacy

The Python importer processes images locally. It replaces filenames with frame IDs in the training archive. The archive still contains image pixels, poses, the initial cloud and metadata. The viewer includes the fitted appearance, geometry, title and credit, which can also reveal private details. Review the reconstruction from all sides before sharing. To keep the entire workflow local, download dependencies first and serve the repository's `docs` folder on localhost.

[Format and optimizer notes](METHOD.md) · [Reproduce the published examples](research/README.md)
