# Contributing to Splatpost

Small, reproducible experiments are welcome. For rendering bugs, give the browser, device, scene, file size and camera number. The Results tab stores the selected view in the URL. For a private capture, try to reduce the issue to a small artificial rig before sharing files.

## Development setup

Use Node.js 22 or later and Python 3.12. Work from the repository root.

```sh
npm ci
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[photos,test,browser]" build
python -m playwright install chromium
npm run serve
```

Open http://127.0.0.1:8090/ and keep that terminal running for browser tests. In another terminal, activate the same environment.

```sh
source .venv/bin/activate
npm run format:check
node bin/build.mjs --check
npm test
npm run replay
ruff check src tests research
ruff format --check src tests research
python -m pytest -q
python tests/check_site.py --skip-training
python -m build
```

A machine without a WebGPU adapter can run `node --test tests/core.test.mjs` and `npm run replay`. The full `npm test` compiles and exercises the actual WGSL. To exercise browser training on a local GPU, use `python tests/check_site.py --channel chrome --studio` with desktop Chrome installed. The test checks both presets, pause/resume, fresh export, six saved HTML downloads in offline contexts, and the independently rendered WebGL images. The optional `--own work/unposed.posttrain` adds the known 47-photo importer fixture. The browser test compares local files in `dist` when available. Use a clean checkout or matching study outputs.

## Changes to the viewer

The gallery and offline postcard share the renderer. Edit `card/` and `docs/engine/`, then run `npm run build` to regenerate `docs/assets/shell.html`. The byte totals and hashes in the catalogue include the embedded viewer. If the generated shell changes, [load the checkpoints](research/README.md) and run `node research/evaluate.mjs` to regenerate the affected exports. Confirm that every file remains under budget.

For capture changes, check the mask alignment and regenerate the relevant training and evaluation packs. For new optimization ideas, compare at the same camera order, point budget and update count. Keep test images away from training, initialization and parameter tuning. Include the comparison code and disclose any changes to the protocol.

## Files to keep local

Keep private captures, downloaded weights, intermediate checkpoints and generated builds in `work/` or `dist/`. Both directories are ignored by Git. The two example and two held-out packs are explicit exceptions for the public, attributed datasets. A training pack includes source image data.

Please include a test for a bug fix or a reproducible measurement for a performance claim. Contributions to the code use the [MIT license](LICENSE). Retain the [data and font notices](NOTICE.md).
