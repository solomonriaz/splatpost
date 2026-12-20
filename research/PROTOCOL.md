# Experiment plan

Can a single small HTML file preserve an interactive 3D reconstruction? Compare the actual trained parameters with their encoded and decoded equivalents at identical cameras. Also measure where the quality came from by evaluating the initializer before gradient descent.

## Fixed splits

* **AliceVision Buddha** uses all 67 photos with the supplied projection matrices. Frame IDs ending in 1 or 6 go to test, those ending in 8 go to validation, and all others go to training. This gives 47 / 6 / 14 views. IS-Net makes each foreground mask independently. Keep the largest connected component to remove table markers. The original camera calibration used the full acquisition. This is a test of held-out appearance conditional on supplied camera geometry.
* **Flight Helmet** is a separate controlled experiment. Render the CC0 asset with three distinct camera rigs in Cycles. Use 96 / 12 / 24 views. The reconstruction receives images, alpha masks and camera poses. The source geometry, depth, materials and renderer are unavailable to the optimizer.

Build the initial shape, colors and scale using only the training frames. Tune optimization on training and validation data. Keep test renders out of the product design and model selection loop. Save per-view scores and any overflow diagnostics. Do not report synthetic and real captures as one aggregate.

## Metrics

Use sRGB intensities in [0,1] and a fixed gray background of 0.5 for both render and reference. Calculate PSNR from mean squared RGB error within each reference silhouette (alpha at least 0.5), then average decibels over views with equal weight. Also report whole-image PSNR and silhouette intersection over union at alpha 0.5. The latter penalizes missing foreground and stray geometry. Keep the real capture's exposure and white balance differences. No test-time exposure fit is allowed.

Report separately the size of a tightly packed float representation (14 floats per constant-color Gaussian, 23 with directional color), the encoded geometry, and the complete standalone HTML including the viewer. Include every byte of each deliverable. Timing observations belong to a particular device, runtime and resolution. They cannot establish a general speed advantage.

## Frozen study

The headline is the 32,768-Gaussian directional model after 8,000 updates. Train two additional file-size tiers, 2,560 after 4,800 updates and 9,984 after 6,000. These are separate fits with different starting clouds. Treat them as a storage versus quality comparison. They do not isolate training time. Each tier must fit its stated decimal HTML budget of 100, 300 or 1,000 kB.

At 4,800 updates compare three 32,768-Gaussian controls with identical camera order and initial cloud. In one, disable the angular color coefficients. In another, tie the three scales and freeze rotation. Compare both with the full architecture at the same step count before compression. Use seed 42 for training. Report the results on all test views, including unfavorable results. No post-hoc selection among variants or test-time adaptation.
