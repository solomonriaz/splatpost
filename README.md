# Splatpost

**Turn a ring of photos into a 3D postcard you can open offline.** Each HTML file carries a learned scene and a WebGL 2 renderer. The small editions fit in 100 kB.

[Open the gallery](https://solomonriaz.github.io/splatpost/) &nbsp;·&nbsp; [Train in your browser](https://solomonriaz.github.io/splatpost/#train) &nbsp;·&nbsp; [Compare a real photo](https://solomonriaz.github.io/splatpost/#results?scene=stone&size=studio&camera=8) &nbsp;·&nbsp; [Download the files](https://github.com/solomonriaz/splatpost/releases/latest)

[![Two interactive reconstructions. Dragging the size slider separates the surfaces into their individual Gaussians.](results/gallery.gif)](https://solomonriaz.github.io/splatpost/)

Try dragging **Gaussian size** to zero. Then open **Results** and turn on **Error map**. The bright edges show where the model struggles with highlights, silhouettes and fine detail.

## What fits in a postcard?

For each subject, Splatpost learns a collection of oriented, translucent 3D Gaussians. A custom WebGPU rasterizer differentiates the rendered image with respect to position, opacity, shape, orientation and view-dependent color. The exporter works backward from a file limit to decide how many Gaussians will fit, including the viewer and credits.

| Complete file limit | Gaussians | Buddha Head · real photos | Flight Helmet · Cycles renders |
| --- | ---: | ---: | ---: |
| 100 kB | 2,560 | [95,214 bytes](https://solomonriaz.github.io/splatpost/#gallery?scene=stone&size=small) · 23.54 dB | [95,146 bytes](https://solomonriaz.github.io/splatpost/#gallery?scene=flight&size=small) · 22.26 dB |
| 300 kB | 9,984 | [293,190 bytes](https://solomonriaz.github.io/splatpost/#gallery?scene=stone&size=medium) · 24.47 dB | [293,122 bytes](https://solomonriaz.github.io/splatpost/#gallery?scene=flight&size=medium) · 24.46 dB |
| 1 MB | 32,768 | [900,762 bytes](https://solomonriaz.github.io/splatpost/#gallery?scene=stone&size=studio) · 24.96 dB | [900,694 bytes](https://solomonriaz.github.io/splatpost/#gallery?scene=flight&size=studio) · 25.82 dB |

Scores are mean foreground PSNR on 14 withheld photos and 24 withheld renders, respectively. Higher is better. Each row is a separate training run with its own point count and step budget.

**How much does compression cost?** For the 32,768-Gaussian models, packing rotations, quantizing geometry and learning three color dictionaries cut parameter storage by **78.1%** against tightly packed float32. The complete binary models occupy 660,179 and 660,128 bytes. Encoding changed mean foreground PSNR by +0.0025 dB on the photos and −0.0521 dB on the renders. The HTML sizes above also include Base64 and the entire viewer.

| Held-out views | Initial cloud | Trained, float | Decoded | Silhouette IoU |
| --- | ---: | ---: | ---: | ---: |
| Buddha Head · 14 | 20.397 dB | 24.955 dB | 24.958 dB | 98.76% |
| Flight Helmet · 24 | 17.991 dB | 25.873 dB | 25.821 dB | 99.61% |

The decoded Studio models beat their initial clouds on every test camera. This is a two-object study. The real capture uses estimated masks and supplied calibration from the full acquisition. The helmet is a controlled rendering experiment. Its geometry never enters training.

[Method and ablations](METHOD.md) · [Evaluation protocol](research/PROTOCOL.md) · [Per-view scores](results/benchmark.json) · [Training histories](results/training.json)

## Check the numbers with Node alone

A second renderer uses double-precision JavaScript, explicit covariance matrices and back-to-front blending. It loads the six shipped binary models, reconstructs all 38 test cameras at each size, scores both starting clouds and checks the downloadable HTML byte for byte. The masked test frames are in the repository.

```sh
git clone https://github.com/solomonriaz/splatpost.git
cd splatpost
node research/replay.mjs
```

Requires Node.js 22 or later. Works offline after cloning, with no package install or GPU. [Replay all 380 renders](research/README.md) with the optional training checkpoints.

## Make one

**In a browser** — Open [Train a scene](https://solomonriaz.github.io/splatpost/#train) on a WebGPU-capable device. Choose an example and start a fit. Drag and zoom to frame your opening shot, then export your own HTML. The optimizer runs locally and can be paused. The gallery and exported cards only need WebGL 2.

**At the command line** — From the clone above, use a WebGPU-capable computer and run

```sh
npm ci
node bin/train.mjs docs/examples/stone.posttrain --max-kb 100 --steps 1600 --out work/first
```

Open `work/first.html`. The neighboring `.post` holds the binary scene and `.json` records the run. A short fit is a quick check. Use the [study commands](research/README.md) to repeat the table.

**With your photos** — The [capture guide](CAPTURE.md) covers ordinary photos, manual masks and posed RGBA images. Python prepares a `.posttrain` file using local camera recovery and silhouette carving. Open it in the browser or pass it to the same CLI. A training pack contains source pixels. Share the exported postcard after reviewing it.

**Can it start with just the photos?** In a separate [camera recovery test](research/README.md#separate-camera-recovery-check), the importer registered 47 of 47 training images with 0.294 px mean reprojection error. [Download that reconstruction](https://github.com/solomonriaz/splatpost/releases/download/v1.0.0/Splatpost-unposed.html) to inspect the result without supplied poses.

## Inside the implementation

| Start here | What to look for |
| --- | --- |
| [Capture](src/splatpost/photos.py) and [initialization](src/splatpost/hull.py) | CPU structure from motion, radial correction, silhouette voting and visibility-aware colors |
| [WGSL kernels](docs/engine/fit.wgsl) | Tile sorting, differentiable alpha compositing, perspective derivatives, tangent-space rotations and Adam |
| [Density control](docs/engine/train.mjs) | How the optimizer allocates a fixed number of Gaussians to difficult regions |
| [Codec](docs/engine/codec.mjs) and [palettes](docs/engine/palette.mjs) | A 20-byte directional Gaussian plus shared per-scene dictionaries |
| [Viewer](docs/engine/viewer.mjs) and [HTML template](card/card.html) | Stable radix sorting and instanced drawing without a runtime dependency |
| [Derivative tests](tests/webgpu.test.mjs) | Central differences for all 66 active parameters in a three-Gaussian fixture, under two losses |

[Contributing and tests](CONTRIBUTING.md) · [Build the study from source](research/README.md) · [Sources and licenses](NOTICE.md)

The code is [MIT licensed](LICENSE). The [AliceVision Buddha Dataset](https://doi.org/10.5281/zenodo.1203283) by Simone Gasparini, Fabien Castan and Yann Lanthony (2017) is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The images were masked, resized and reconstructed. The [Khronos Flight Helmet](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/FlightHelmet) is CC0. The renderer builds on [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079) by Kerbl et al.
