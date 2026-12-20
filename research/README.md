# Reproducing Splatpost

[Protocol](PROTOCOL.md) · [Model](../METHOD.md) · [Per-camera scores](../results/benchmark.json) · [Training histories](../results/training.json) · [Inputs](inputs.json)

Run these commands from the repository root. Use a fresh checkout for each experiment. The evaluation and training recipes overwrite their own generated outputs.

## A. Recompute the six shipped models on a CPU

```sh
node research/replay.mjs
```

With Node.js 22+, this needs no packages, GPU or network. It reads both `docs/examples` training packs and the separate `research/heldout` test packs. It renders the two initial clouds and all six decoded postcards with an independent scalar implementation. That is 38 initial views plus 114 postcard views.

The script checks test IDs, disjoint splits, the binary and HTML hashes, file limits, and every view's foreground PSNR, whole-image PSNR and mask IoU. It reports the largest absolute differences from the WebGPU evaluation. The reference performs full back-to-front blending in double precision, while WebGPU uses float32, depth tie-breaking and a small transmittance cutoff. The allowed per-camera differences are 0.02 dB and 0.0005 IoU.

## B. Check the uncompressed fits and ablations

Use the matching [v1.0.0 release](https://github.com/solomonriaz/splatpost/releases/tag/v1.0.0) and source tag. Download `Splatpost-replay.zip` and `SHA256SUMS` into the repository root. The ZIP holds all six split packs, twelve aligned little-endian float32 parameter arrays, run logs and credits. The checkpoint arrays contain seven four-float groups per Gaussian. See [the shader](../docs/engine/fit.wgsl) for the layout. These are end-of-run parameters for evaluation, without Adam state.

```sh
grep '  Splatpost-replay.zip$' SHA256SUMS | shasum -a 256 -c -
unzip -n Splatpost-replay.zip
shasum -a 256 -c work/REPLAY-SHA256SUMS
node research/replay.mjs --full
```

Full CPU replay checks 380 images. This covers the two starting clouds, all twelve uncompressed fits and all six decoded models. It also re-encodes the six directional models and verifies their hashes. On the reference run, the largest discrepancy from the WebGPU scores was below 0.003 dB for both PSNR metrics and below 0.00003 for IoU.

To generate the website and standalone files directly from these parameters, use a machine with a WebGPU adapter.

```sh
npm ci
npm run build
node research/evaluate.mjs
```

This writes `dist/Splatpost-*.html`, `dist/*.post`, the scene catalogue and comparison images under `docs/scenes/`, and both JSON files under `results/`. The script uses the final parameters from each run. It never selects a checkpoint based on test scores.

## C. Train from prepared images

The archive above supplies the exact inputs under `work/packs`. For the complete reference study run

```sh
npm ci
node research/study.mjs
node research/evaluate.mjs
```

To rerun individual profiles, pass their names, for example `node research/study.mjs small`. Scoring the complete report requires every profile. The training loop reads only training and validation packs. The separate evaluation entry point reads the test packs.

| Profile | Gaussians | Updates | Appearance | Shape |
| --- | ---: | ---: | --- | --- |
| small | 2,560 | 4,800 | directional | anisotropic |
| medium | 9,984 | 6,000 | directional | anisotropic |
| studio | 32,768 | 8,000 | directional | anisotropic |
| control | 32,768 | 4,800 | directional | anisotropic |
| flat | 32,768 | 4,800 | constant | anisotropic |
| iso | 32,768 | 4,800 | directional | isotropic |

The last three share the same starting cloud and shuffled camera schedule. For timing context, the Studio optimization loop on an Apple M4 with Node 26.15.0 and Dawn via `webgpu` 0.6.2 took 74.7 s for the sculpture and 55.2 s for the helmet. These single observations exclude capture, shader setup, validation snapshots, compression and export. They do not predict browser or other device performance.

## D. Rebuild the input packs from the original sources

Start in a clean clone. The reference environment used Python 3.12, NumPy 2.5.5, SciPy 1.18.1, Pillow 13.0.0, OpenCV 5.1.0.95, ONNX Runtime 1.32.0, pycolmap 4.2.1 and Blender 5.2.3 LTS. Node dependencies are locked in `package-lock.json`.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[photos,browser]"
python research/fetch.py
python research/fetch.py --verify-only
python research/masks.py work/buddha work/isnet.onnx
blender --background --factory-startup --python-exit-code 1 \
  --python research/studio.py -- work/helmet/FlightHelmet.gltf work/flight
python research/prepare.py stone
python research/prepare.py flight
```

On macOS, the Blender executable is usually `/Applications/Blender.app/Contents/MacOS/Blender`. The download script checks 152 inputs against [pinned hashes](inputs.json). It accepts `--scene stone`, `--scene flight` or `--scene weights`. The two source datasets and the optional mask weights have [different terms](../NOTICE.md).

* **Buddha Head** uses 67 real photos and supplied projection matrices. IS-Net produces masks independently. Image IDs ending in 1 or 6 go to test and those ending in 8 go to validation. The remaining 47 images initialize and train the scene. Output resolution is 512×288.
* **Flight Helmet** uses 132 Cycles renders under fixed lights. The script generates separate camera rigs with 96 training, 12 validation and 24 test views. It renders at 576×576 and prepares 512×512 RGBA frames. No geometry, depth or material labels enter fitting.

Use section C after rebuilding. Deterministic camera shuffles and input manifests help repeat the experiment. GPU math, sorting near depth ties, library versions and render noise can change a fresh run. For exact stored weights and files, use section B.

### Separate camera recovery check

You can discard all the calibration files and exercise the ordinary importer on just the 47 training PNGs. After fetching the stone inputs, run

```sh
python research/unposed.py
node bin/train.mjs work/unposed.posttrain --points 32768 --steps 8000 \
  --view=144,7,1 --out work/Splatpost-unposed
```

The first script copies only those training images into a temporary directory. It uses the pinhole option because the input images are already corrected. Two CPU runs each registered 47/47 cameras and reported 0.294 px mean reprojection error at the 1,680×946 matching resolution. Their sparse reconstructions contained 10,397 and 10,404 tracks. Matching and bundle adjustment can vary between runs. The [extra postcard](https://github.com/solomonriaz/splatpost/releases/download/v1.0.0/Splatpost-unposed.html) comes from the 10,404-track run. This diagnostic measures feature alignment. The appearance benchmark above uses the supplied cameras.

## Publishing updated artifacts

After intentional changes to the input packs, copy `work/packs/{scene}-train.posttrain` to `docs/examples/{scene}.posttrain` and `work/packs/{scene}-test.posttrain` to `research/heldout/{scene}-test.posttrain` for both scene keys, `flight` and `stone`. Regenerate the study and keep the evaluation protocol with the results. The checkpoint packager rejects inconsistencies with the public data and reports.

```sh
python research/bundle.py
npm run serve
```

In another terminal, with the Python environment active, run the following against the local gallery. The recording step also needs FFmpeg and an installed Chrome browser.

```sh
python research/previews.py --channel chrome
python research/demo.py --channel chrome
python tests/check_site.py --channel chrome --studio
```

The recording drives the actual orbit and size controls. **Replay assembly** animates Gaussian size in the learned model. The **Train a scene** tab runs the real optimization loop.
