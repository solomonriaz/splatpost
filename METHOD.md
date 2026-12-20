# How Splatpost learns a postcard

[Gallery](https://solomonriaz.github.io/splatpost/) · [Repeat the experiments](research/README.md) · [View all scores](results/benchmark.json)

The design constraint is the number of bytes someone can take away. A file should display offline, work on a machine without a training GPU, and include credits. That constraint reaches back into training. It determines how many primitives the optimizer can allocate.

This is an implementation of ideas from [Kerbl, Kopanas, Leimkühler and Drettakis (2023)](https://arxiv.org/abs/2308.04079). Splatpost implements its own WebGPU forward and reverse passes, a fixed-budget splitting rule, first-order directional color, a compact format and a second renderer for the recipient.

## 1. Get an initial surface from silhouettes

For unposed photos, [the Python importer](src/splatpost/photos.py) runs local feature extraction, exhaustive matching and incremental structure from motion with [COLMAP](https://github.com/colmap/colmap). It solves one shared camera model, resamples each image to a pinhole view, uses foreground tracks to center and scale the scene, and estimates an upright direction from the camera rig. Supplied cameras can bypass this step.

[Carving](src/splatpost/hull.py) projects a regular voxel grid into the training masks. A voxel must be in frame in at least three cameras and one fifth of the rig, rounded down. It must clear a silhouette vote in the cameras that see it. A tolerance absorbs small errors at the mask boundaries. Remove interior voxels by erosion. For the surviving surface voxels, accumulate colors with a per-view depth buffer to avoid sampling the back of the object through its front.

Sample the candidates in random order, jitter them inside their voxels and estimate scale from three neighbors. With the Studio settings this gives 8,192 round, partially opaque Gaussians. All angular color coefficients start at zero. Carving cannot recover a concavity hidden in every silhouette. The photo loss gives the model a chance to move geometry into those recesses.

## 2. Render a training camera

Each Gaussian carries a mean $m$, a logit for peak opacity, log standard deviations $s$, a unit quaternion $q$, base RGB $c$ and a 3×3 matrix $H$ of angular coefficients. The aligned GPU layout occupies seven `vec4` records. There are 23 stored scalars before padding, with 22 independent degrees of freedom since rotation has three.

For a camera with world-to-camera rotation $W$, translation $t$ and center $o$, let $p=Wm+t$. The camera frame points right, down and forward. Project its center with a pinhole camera. The two rows of $J$ are the derivatives of this projection with respect to $m$.

$$
E=R(q)\,\mathrm{diag}(\exp s),\qquad
C=(JE)(JE)^T+0.20 I,\qquad
d=\frac{m-o}{\lVert m-o\rVert}.
$$

The diagonal term gives a minimum footprint in pixel units. A ray sees color $\mathrm{clamp}(c+Hd,0,1)$. This inexpensive appearance model can represent broad directional changes. Sharp moving highlights are harder.

The [project kernel](docs/engine/fit.wgsl) creates tile lists for 8×8 pixel blocks. An ellipse–box test trims the axis-aligned candidate region to tiles touching the 3.5-standard-deviation support. Each workgroup sorts its list by positive depth bits and then by ID. Workgroup memory holds up to 2,048 entries, further limited by the device storage-buffer limit. An overflow counter survives the whole batch and aborts the run if any references were lost.

## 3. Differentiate the blend without a per-pixel tape

At pixel $x$, Gaussian $i$ has projected center $u_i$, opacity logit $a_i$ and RGBA color $v_i=(\mathrm{RGB}_i,1)$. Inside the footprint,

$$
\alpha_i=\mathrm{sigmoid}(a_i)\exp\left(-\frac{1}{2}(x-u_i)^T C_i^{-1}(x-u_i)\right),
\qquad
T_i=\prod_{j<i}(1-\alpha_j),\qquad
P=\sum_i T_i\alpha_i v_i.
$$

The forward pass stops when transmittance drops to $10^{-4}$. The training target is premultiplied sRGB and alpha. We sum a smooth absolute penalty $\sqrt{r^2+\epsilon^2}$ per component of the residual, weighting each RGB channel by 1/3 and alpha by 0.48. A mass-weighted quadratic penalty damps the directional coefficients.

Store the final pixel and replay the sorted list in the same order. Subtract each contribution from the pixel as we go. The remainder $S_i$ after subtracting layer $i$ contains all layers behind it, already attenuated by the front layers. Changing $\alpha_i$ changes every one of those contributions through the factor $1-\alpha_i$.

$$
\frac{\partial P}{\partial\alpha_i}=T_i v_i-\frac{S_i}{1-\alpha_i},
\qquad
\frac{\partial P}{\partial v_i}=T_i\alpha_i I.
$$

This trades a second walk over the tile for avoiding an array of pixel–Gaussian pairs. An adaptive fixed-point scale lets integer atomics sum per-Gaussian derivatives. A second kernel propagates them through the covariance, perspective Jacobian, ray normalization and color clamp. A small world-space rotation vector updates the quaternion, followed by normalization. The derivative treats depth order, support membership and the early-stop boundary as fixed.

[Tests](tests/webgpu.test.mjs) run the real WGSL against an [independent scalar renderer](tests/reference.mjs). For the robust and squared losses they perturb each of 66 active parameters in a three-Gaussian fixture, including tangent rotations. The reference uses explicit 3D covariance matrices, double precision and back-to-front compositing. This probes local derivatives away from discontinuities.

## 4. Spend the remaining points

One camera drives each Adam update. The camera order is reshuffled with seed 42. The [learning-rate schedule](docs/engine/gpu.mjs) gives different rates to position, orientation, log scale, opacity and appearance. During the first two thirds of a normal run, [eight growth rounds](docs/engine/train.mjs) rank Gaussians using accumulated visible residual, projected center gradient and contribution mass.

For a selected Gaussian with largest standard deviation $\sigma$, displace the two children by $\pm 0.76\sigma$ along that axis. Set the new standard deviation on that axis to $\sigma\sqrt{1-0.76^2}$. Before the scale floor, the equal-weight mixture preserves the spatial mean and covariance. This is a geometric argument. Alpha compositing is nonlinear, so the image can change. The children start with lower peak opacity, zero first moments and inherited second moments. Continue optimization at the final count after growth stops.

## 5. Fit the entire viewer into the file limit

[The binary codec](docs/engine/codec.mjs) uses little-endian fields. A 40-byte header contains `SPOST001`, a uint16 count, uint16 flags, uint32 metadata length and six float32 bounding-box coordinates. The UTF-8 JSON title and credits follow the header. A custom opening view adds a validated `start` array of yaw and pitch in radians and a zoom factor. Directional models then store three dictionaries with 256 signed 16-bit RGB triplets each, 4,608 bytes total.

| Per Gaussian | Bytes | Encoding |
| --- | ---: | --- |
| Center | 6 | Three 16-bit coordinates relative to the scene bounds |
| Shape | 3 | Three bytes over log scales in [−8, −1] |
| Rotation | 4 | Omit the largest component after fixing its sign. Pack the index and three 10-bit coordinates |
| RGB and opacity | 4 | Unsigned normalized bytes with opacity kept inside (0, 1) |
| Directional color | 3 | One dictionary index per world axis |

The [product quantizer](docs/engine/palette.mjs) groups the nine angular coefficients into three RGB vectors. Recursive median splits initialize each codebook, followed by five Lloyd updates and a final assignment. Each directional record is 20 bytes. Constant color uses 17 bytes and omits the dictionaries.

Let $B$ be the file limit, $V$ the UTF-8 length of the HTML shell with the placeholder removed, $F$ the fixed binary overhead and $r$ the record size. A Base64 block needs four characters for at most three bytes. The exporter can therefore plan the count before training.

$$
N=\min\left(65535,\left\lfloor\frac{3\lfloor(B-V)/4\rfloor-F}{r}\right\rfloor\right).
$$

The tool rejects a budget too small for 16 Gaussians and checks the final encoded byte length. The reported 78.1% reduction compares complete Studio binary payloads with $32768\times23\times4=3014656$ unpadded parameter bytes. GPU training also requires alignment, optimizer state, bins and images. The model size is not a memory-use estimate.

## 6. Check what the recipient sees

The [WebGL 2 viewer](docs/engine/viewer.mjs) sorts IDs with three stable radix passes and draws instanced quads back to front. When available it blends into a 32-bit floating-point target. It falls back to half precision and finally the regular canvas. Accumulated rounding can be visible on deep layers. The gallery's **Error map** compares the browser output to the displayed reference on gray. It shows the mean absolute difference across RGB channels on an 8-bit scale, with the brightest color at 64 or more.

The reported benchmark uses floating-point WebGPU images of the decoded model. It composites both reference and prediction over gray 0.5, computes RGB MSE inside the reference alpha ≥ 0.5 region and converts each view to PSNR. Each camera contributes one equal-weight dB value. Whole-image PSNR and mask IoU are separate metrics. The live training monitor uses a training image. It is not a held-out score.

## What did the extra parameters buy?

All three comparisons below start from the same seed cloud with 32,768 final Gaussians, use 4,800 updates and the same camera order, and measure foreground PSNR **before** encoding. The 8,000-step Studio results are a separate experiment.

| Model | Buddha Head | Flight Helmet |
| --- | ---: | ---: |
| Full architecture | 24.732 dB | 25.316 dB |
| Constant color | 24.451 dB | 24.096 dB |
| Isotropic shape, frozen rotation | 24.274 dB | 23.606 dB |

Removing directional color costs 1.22 dB on the helmet and 0.28 dB on the sculpture. Tying the scales costs 1.71 and 0.46 dB respectively. These are single-seed comparisons on two particular objects. The pattern is consistent with the shiny helmet benefiting from angular color, but material, capture geometry and image formation also differ between the scenes.

[Inspect the lowest-scoring photo](https://solomonriaz.github.io/splatpost/#results?scene=stone&size=studio&camera=2) and [the lowest-scoring helmet view](https://solomonriaz.github.io/splatpost/#results?scene=flight&size=studio&camera=14). Look for mask errors, highlights and thin structures. The learned scene is meant for nearby viewpoints of a static object. It does not establish metric geometry, recover unseen surfaces reliably or provide relighting.

[Return to README](README.md) · [Experiment plan](research/PROTOCOL.md) · [Per-camera evidence](results/benchmark.json)
