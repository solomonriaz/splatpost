# Sources and licenses

The Splatpost code and the viewer bundled in each export use the [MIT license](LICENSE). The code implements Gaussian splatting in JavaScript, WGSL and GLSL. The data and fonts below retain their own terms.

## Included examples

**Buddha Head.** Simone Gasparini, Fabien Castan and Yann Lanthony (2017), [Buddha Dataset, version 1.0](https://doi.org/10.5281/zenodo.1203283), Zenodo. [AliceVision source](https://github.com/alicevision/dataset_buddha) · [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The photos were masked and resized, the camera matrices converted and the subject reconstructed as 3D Gaussians. These credits cover the stone training and evaluation packs, source comparison images, reconstructions, postcards, previews, recordings and corresponding checkpoints. Preserve the attribution, license link and indication of changes when redistributing the example. The project is independent of the dataset authors.

**Flight Helmet.** [Flight Helmet](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/FlightHelmet) from Khronos glTF Sample Assets, 2018, Public, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Splatpost renders the asset in Blender, resamples the resulting images and reconstructs the helmet from those images and camera parameters. The meshes and material textures are downloaded separately for reproduction.

## Typography

* [Geist](https://github.com/vercel/geist-font) by the Geist Project Authors. The gallery includes a variable Latin WOFF2 under the [SIL Open Font License 1.1](docs/assets/geist-LICENSE.txt).
* [IBM Plex Mono](https://github.com/IBM/plex) by IBM. The gallery includes a Latin WOFF2 under the [SIL Open Font License 1.1](docs/assets/plex-mono-LICENSE.txt).

The exported HTML uses system fonts.

## Methods and tools

* Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler and George Drettakis (2023), [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://arxiv.org/abs/2308.04079). The WebGPU kernels, optimization loop, codec and WebGL viewer here are independent implementations. No original CUDA rasterizer is included.
* [COLMAP](https://github.com/colmap/colmap) supplies feature matching and incremental camera reconstruction through the optional `pycolmap` package.
* [Highly Accurate Dichotomous Image Segmentation](https://github.com/xuebinqin/DIS) provides the IS-Net architecture. The optional [IS-Net general-use ONNX weights distributed by rembg](https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx) are fetched separately and verified against the digest in [the input manifest](research/inputs.json). They were used for the Buddha masks. Users may provide their own masks.
* [Dawn's Node WebGPU bindings](https://github.com/dawn-gpu/node-webgpu) run the CLI and GPU tests. [Blender](https://www.blender.org/) generates the controlled captures. The deployed site needs neither application.

The repository does not grant rights to third-party inputs supplied by a user. Titles and credits entered during capture travel with the exported file.
