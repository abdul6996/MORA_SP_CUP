# From noisy pixels to a competition submission

**A teaching guide to the VISION_HUNTERS denoising project**
Written for a reader who knows basic Python but may be new to machine learning (ML) and computer vision (CV). Work through the sections in order: each section introduces the ideas needed by the next. The final section is a copyable Windows PowerShell runbook for a new set of competition images.

The companion [model guide](scripts/reports/final/MODEL_GUIDE.md) contains every recorded score, width, step, noise-level table, and source evidence. This document explains **why the project is built this way and what each part does**. The [source code](scripts) is the authority when an implementation detail matters.

## 1. The task in one picture

Suppose a camera should record a clean color image (x), but the available file contains a noisy observation (y). The project constructs a function (f) that estimates (hat x=f(y)). The hat means “our estimate”; it is not the unknown original. On competition day, only (y) is supplied. During development, paired examples ((y,x)) are available, so we can train and measure the estimator.

```mermaid
flowchart LR
    A[Noisy RGB PNG] --> B[Noise estimates and wavelet estimate]
    A --> C[Original RGB retained]
    B --> D[9-channel input]
    C --> D
    D --> E[Trained neural network]
    B --> F[Classical estimate as anchor]
    E --> G[Predicted correction]
    F --> H[Add correction]
    G --> H
    H --> I[Protect mild/clean regions]
    I --> J[Clip, round, save RGB PNG]
```

The competition's public set has 460 paired 992 × 992 images. Our development split is 340 training images, 60 validation images, and 60 historically locked test images. The preliminary images 461–480 have no supplied clean targets. The original project README says final-round IDs 481–500 are hidden until the physical final, but **check the organizer's instructions on the day** for the actual count, size, and required names.

**The key separation:** learning a model requires clean targets; using an already trained model on new noisy files does not. The competition-day runbook below is inference. It does not retrain or require ground truth.

## 2. Image fundamentals before denoising

### 2.1 What a digital image is

An RGB image is an array with shape `(height, width, 3)`. The last dimension holds red, green, and blue values. A standard 8-bit PNG stores integer values from 0 to 255. The code reads them into floating-point numbers in `[0,1]` by dividing by 255. For example, a channel value of 128 becomes approximately 0.502. Computation happens on floating-point arrays; the final estimate is clipped into `[0,1]`, multiplied by 255, rounded, and saved as an 8-bit PNG.

**Why this matters:** calculations must use consistent units. A noise standard deviation of 0.01 on the `[0,1]` scale is about 2.55 of the 255 integer levels. Also, clipping and rounding can change measured quality by a small amount, so validation scores are computed on the saved PNG values rather than only on the network's floating-point output.

The code works on the stored RGB numbers. It does not implement an inverse camera tone curve or claim that those numbers are linear photon counts. That is why the synthetic noise model below is a training approximation, not a calibrated physical camera simulator.

### 2.2 Signal, noise, residual, and error

In the simplest model, (y=x+n), where (n) is unwanted variation. If both (x) and (y) are known, the **observed residual** (y-x) lets us study the corruption. On competition day (x) is missing, so this exact residual cannot be computed. We estimate noise strength from (y) itself instead.

Real low-light corruption is not always a single independent Gaussian number added to every pixel. Useful categories are:

| Type | What it means | Visual example |
|---|---|---|
| Read noise | Electronics add variation even where the signal is dark | Speckles in a shadow |
| Signal-dependent or shot-like noise | Variation changes with brightness | Brighter areas have a different noise scale |
| Impulses or outliers | A few pixels are unusually wrong | Bright colored dots |
| Spatially varying noise | Noise strength changes across the frame | One side looks grainier |
| Correlated noise | Nearby pixels or color channels move together | Bands, shared gray grain |

This project includes examples of several of these patterns in training augmentation and stress tests. The organizer's exact corruption recipe is not assumed known. **Denoising is an estimation problem:** if a tiny detail looks just like noise, no method can guarantee it will preserve that detail without additional evidence.

### 2.3 Why local image structure helps

Neighboring pixels in a real scene are often related: a wall changes slowly, while an edge changes sharply. A denoiser uses this structure, but a simple blur loses thin edges and texture. The project therefore combines a cautious classical estimate with a learned correction that can look at wider context and the original pixel values.

## 3. The classical CV front end

This section explains [classical.py](scripts/classical.py). It runs both when training features are prepared and when new images are denoised.

### 3.1 Estimating local noise without the clean image

For each roughly 64 × 64 block, the code takes diagonal differences among nearby pixels. A smooth patch has small high-frequency differences; noisy pixels often make them larger. Strong edges can also make them larger, so the code uses a **median absolute deviation** (MAD) around the median instead of a plain mean. A median is resistant to a minority of extreme values. Dividing the MAD by about 0.67449 converts it to a Gaussian-standard-deviation-like scale under the usual idealized assumptions.

The block estimates are smoothed and resized to a full-resolution, three-channel noise map. This tells later stages *where* and *in which channel* noise seems strong. It is an estimate, not the true noise map: fine texture can fool it, and correlated noise may violate the ideal assumptions. [noise_maps](scripts/classical.py) contains the exact differences and clipping limits.

### 3.2 Repairing isolated outliers

A 3 × 3 median filter gives a cautious alternative value for an extreme pixel. The code moves a pixel toward that median only if its deviation exceeds `max(4 × estimated_noise, 0.20)` on the `[0,1]` scale, and then blends gradually. The relatively high threshold avoids automatically erasing a narrow bright edge. The network still receives the untouched noisy RGB, so this branch does not permanently hide the original observation.

### 3.3 Separating brightness and color differences

The code multiplies each RGB vector by an orthonormal **opponent-color transform**. One axis is roughly shared brightness; the other two describe color differences. “Orthonormal” means the axes have unit length and are perpendicular. This preserves the total squared length of a vector; ideal equal-variance white noise is especially easy to reason about under such a rotation. The transform is inverted after filtering. It is a change of coordinates, not a change in the displayed color space of the saved PNG.

### 3.4 Wavelets and soft thresholding

A wavelet transform separates an image into coarse structure plus detail at several scales and orientations. Think of it as asking, at each location: “How much horizontal, vertical, or diagonal detail is present at this scale?” A broad wall and a thin leaf occupy different parts of that representation.

The project uses the `db2` wavelet with symmetric boundaries and up to three decomposition levels. Coarse approximation coefficients are kept. For each detail band, the code estimates local coefficient energy over a 5 × 5 neighborhood, subtracts the estimated noise variance, and uses the remainder as a signal-strength estimate. The threshold is approximately `strength × noise_variance / signal_strength`. A detail coefficient (c) becomes `sign(c) × max(|c| − threshold, 0)`; this is **soft thresholding**. Weak coefficients vanish, while stronger detail is reduced more gently. The inverse transform reconstructs the classical RGB estimate.

The classical branch is useful as an initial answer and as one of the network's inputs. Its 60-image validation composite was about **0.39046**, compared with about **0.23826** for the provided baseline. The trained network improves on this estimate because fixed rules cannot adapt perfectly to every structure and noise pattern.

## 4. What the network learns

### 4.1 Supervised learning and features

In supervised learning, examples contain an input and a desired target. Here an input is a noisy crop; its target is the corresponding clean crop. The network changes its parameters to make its predictions closer to targets over many sampled crops.

The hybrid network receives **nine channels** at every pixel:

1. Three original noisy RGB channels.
2. Three channels of the classical wavelet estimate.
3. Three estimated noise-strength channels.

The original input provides evidence the classical estimate may have removed. The classical estimate provides a sensible starting point. The maps tell the network where a correction is likely needed. The network produces **three correction channels**. The final raw prediction is `classical estimate + learned correction`.

This is **residual learning**: the network learns what to change in a reasonable initial answer rather than learning the entire clean image from zero. The output convolution is initialized to zero, so the initial model returns the classical anchor. A separate RGB-only control receives three input channels and anchors its correction to the noisy image; the comparisons help determine whether classical features add value.

### 4.2 How a convolutional encoder–decoder sees context

A convolution applies small learned filters over the image. Its weights are shared across positions, so the same detector can recognize a pattern anywhere. A single small filter sees only a local neighborhood. Stacking filters and reducing spatial resolution increases the **receptive field**, the region of input that can affect an output pixel.

The model in [model.py](scripts/model.py) is an encoder–decoder. With base width (w), its encoder channel counts are (w,2w,4w,8w), followed by a (16w) middle. Four downsampling stages enlarge context. The decoder uses pixel shuffle to increase spatial resolution. **Skip connections** pass fine spatial features from encoder stages to matching decoder stages, making it easier to reconstruct edges after downsampling. Inputs are padded to a multiple of 16 because of the four reductions, then cropped back to the original size.

Each NAF-style block includes channel normalization, pointwise expansion, a depthwise spatial convolution, a simple multiplicative gate, channel attention, another pointwise projection, and a feed-forward path. Here are the prerequisites:

- **Normalization** recenters and rescales feature channels so their numerical range is easier to train.
- **Depthwise convolution** applies a spatial filter independently to each channel, reducing computation.
- **Pointwise convolution** is a 1 × 1 filter that mixes channels at a pixel.
- **Gate** multiplies two learned feature halves, allowing one half to modulate the other.
- **Channel attention** uses global pooling to let the block adjust channel importance for the current image content.
- **Residual paths** add a block's change to its input, helping gradients and information flow through many blocks.

The implementation uses ordinary PyTorch operations and trains from scratch. The block design is attributed to [NAFNet](https://github.com/megvii-research/NAFNet); this code is a compact local variant, not the authors' published checkpoint.

### 4.3 Width is capacity, not image size

The widths 16, 32, 48, 64, 96, and 128 refer to the base feature count (w). They do **not** mean a 16-pixel or 128-pixel output. All models process the same competition image resolution. More channels let the network represent more patterns but require more parameters, memory, and computation. Several convolutional parameter counts grow roughly with (w^2), so doubling width can be much more than twice as expensive.

The first experiments compared narrow hybrid and RGB-only models. Width 32 improved enough to extend. Widths 48 and 64 qualified after 4,000-step comparisons. Widths 96 and 128 were each trained to 20,000 steps. The highest measured base score was width 128 at 20,000 steps, **0.627013204** before mild-noise protection. The protected export actually used for the images scored **0.626890096** on the same 60 validation images. The small difference is expected because protection changes pixels. Width 96's gain gap is small enough that a paired scene-group uncertainty interval for width 128 versus 96 crosses zero; the largest model is the best measured choice, not a proven universal winner. The detailed scores and CPU costs are in [the model guide](scripts/reports/final/MODEL_GUIDE.md).

## 5. How training works, one update at a time

### 5.1 Preparing data and avoiding leakage

The image IDs are divided into fixed train, validation, and original locked-test groups **before any crops are sampled**. Related scene views are kept together as far as the visual and duplicate audit could identify them. Otherwise, a crop of nearly the same photo could enter training while another crop appears in validation, inflating the score.

[prepare_cache.py](scripts/prepare_cache.py) computes the classical features and stores a compact 12-channel uint8 array for each permitted public image: nine feature channels plus three clean-target channels. The cache speeds repeated crop sampling; it is not a learned model. The cache manifest includes hashes for the split and classical code to detect stale preprocessing. The training loader in [training_data.py](scripts/training_data.py) selects **image IDs uniformly** from the permitted training IDs and then samples a random crop. It does not sample scene groups uniformly despite an old source comment.

The development trainer uses only 340 training IDs for gradients. It measures on 60 validation IDs. The historical width-32 selection was tested once on the 60-image original locked set. A separate earlier width-32 model was subsequently trained on all 460 pairs, which means none of those 460 is held out for *that* model. The final delivered width-128 model is the 340-image development model; it was **not** the all-460 width-32 model. This distinction matters when interpreting reported scores.

### 5.2 Crops and data augmentation

For the first 1,000 optimizer updates, crops are 128 × 128; later they are 256 × 256. This is a crop-size warmup. It is **not a learning-rate warmup**. Crops receive rotations by 0°, 90°, 180°, or 270° and an optional horizontal flip. This teaches the same structure in multiple orientations and makes each training image yield many examples.

The default mixture samples the provided noisy/clean pair about 70% of the time. About 20% uses a new synthetic corruption of a clean crop, combining read-like noise, signal-dependent noise, spatial scaling, and sometimes sparse outliers. About 10% uses a clean identity input. The latter teaches the model not to alter an already clean image unnecessarily. Synthetic examples broaden the kinds of errors seen in training; they are not an exact reconstruction of the organizers' private noise generator.

Each sample's random generator is derived from seed 20260908 plus an absolute sample index. This makes the crop choices reproducible under the same run recipe. It does not mean different hardware or every floating-point operation will be byte-identical.

### 5.3 Loss, gradients, optimizer, and the meaning of a step

Let (hat x) be a predicted crop and (x) the clean crop. **Mean squared error (MSE)** is the mean of ((hat x-x)^2) over pixels and channels. Squaring makes larger errors more costly. Training computes a loss, uses backpropagation to find how each model weight affects it, and takes an optimizer update in the direction that reduces expected loss. AdamW adapts update sizes for individual parameters and applies weight decay.

One **step** in this project is one optimizer update. It is not one image and not one pass through all images. The effective batch is 16 sampled crops per step. Large widths may fit only one or two crops at once on the GPU, so the trainer accumulates gradients over several **microbatches** before updating: for width 128, `batch 1 × accumulate 16 = effective batch 16`. At 20,000 steps this means 320,000 sampled crops, with replacement from 340 images. Calling that “941 epochs” would be misleading because there is no fixed pass through each image.

The base learning rate starts at 0.0002 and follows a cosine schedule defined over 30,000 steps; it is still above its minimum when training stops at 20,000. The trainer clips gradient norm to 1.0, uses AdamW weight decay 0.0001, and on CUDA uses float16 mixed precision with a gradient scaler. Mixed precision saves memory and time, while the scaler reduces the chance that small gradients disappear through underflow. For stability, key normalization and loss calculations use float32.

### 5.4 EMA, checkpoints, and optional SSIM fine-tuning

An **exponential moving average (EMA)** of weights is a smoothed copy of the model: each update combines the previous EMA weights with a small share of the newest weights. The validation and deployed inference paths use EMA. This often avoids choosing a noisy single optimizer state. `last.pt` stores the current raw and EMA weights plus optimizer/scaler state so an interrupted run can resume. `best.pt` stores the state when the validation score sets a new best. The release `.pt` is an **inference export**: it contains EMA and configuration but omits optimizer state, making it much smaller. Use `--init` to start a *new* fine-tune from that export; exact `--resume` requires a full training checkpoint.

SSIM is introduced in §6. A historical width-32 experiment started from its 20,000-step EMA and fine-tuned for 2,000 more updates with `MSE + 0.05 × (1 − SSIM)` or `MSE + 0.1 × (1 − SSIM)`. The 0.05 result was slightly better in validation. No width-128 SSIM fine-tune was run, so do not describe the delivered width-128 checkpoint as one. Competition day is usually too late for a trustworthy new training and validation cycle; the runbook uses the selected, tested weights.

## 6. How quality is measured

### 6.1 MSE, PSNR, and SSIM

MSE averages squared pixel differences. **Peak signal-to-noise ratio (PSNR)** turns MSE into decibels. For values in `[0,1]`, `PSNR = 10 × log10(1 / MSE)`. Higher means less pixel error. Decibels are logarithmic: reducing MSE by a factor of ten raises PSNR by 10 dB. PSNR is undefined/infinite for an exact match unless an evaluator applies a finite floor.

**Structural similarity (SSIM)** compares local brightness, contrast, and structure rather than only pixelwise error. The official evaluator uses a 7 × 7 window and averages color-channel results. Higher is better, with 1 indicating an exact match under this calculation. An image can gain PSNR yet look oversmoothed; SSIM provides a second view, though neither metric perfectly represents human judgment.

The organizer's composite is based on *improvement over the supplied noisy input*, for each image:

```text
delta_PSNR = PSNR(output, clean) - PSNR(noisy, clean)
delta_SSIM = SSIM(output, clean) - SSIM(noisy, clean)
score = 0.6 × clip(delta_PSNR / 15, 0, 1) + 0.4 × max(delta_SSIM, 0)
final validation number = arithmetic mean of image scores
```

The normalization caps the PSNR contribution after a 15 dB improvement. Using only the mean PSNR and mean SSIM in this formula can differ from averaging per-image scores because clipping happens **before** averaging. [metrics.py](scripts/metrics.py) calls the unmodified [official evaluator](evaluation/evaluate.py) to avoid reimplementing its details. Training-time validation quantizes predictions to 8-bit values in memory before scoring. Standalone checkpoint evaluation saves and reloads PNGs. Both measure the format actually delivered.

### 6.2 Validation, selection, and overfitting

The 60 validation images determine width, stopping step, and protection settings. The trainer checks full images every 1,000 updates and replaces the best checkpoint only on a strict composite improvement. A falling crop-training loss alone is not proof that the result improves on new scenes. **Overfitting** means learning the training examples' peculiarities at the expense of generalization; it is best supported by continuing training improvement alongside sustained deterioration on an independent validation set. One validation dip could simply be noise.

The six hybrid base-width runs all ended at their best measured validation point, so the width-128 step 20,000 checkpoint shows **no terminal validation deterioration** within the observed run. This does not prove it cannot overfit or that later steps would help. The same validation set was consulted repeatedly for many choices, which also creates **selection overfitting** risk. The original locked-test score of about 0.64765 belongs only to an earlier width-32 checkpoint on a different partition; it must not be assigned to width 128 or directly ranked against its validation result.

The report's Low/Medium/High noise groups are **retrospective analytical bins** based on training-image quantiles of actual noisy-minus-clean residual standard deviation. The organizer supplied no authoritative per-image severity labels in this repository. Those bins help interpret validation results but cannot be computed for hidden competition images without clean targets and are not used to route inference.

## 7. Why the output has a protection stage

For a clean or barely noisy input, an aggressive denoiser may replace real texture with a smooth guess. The project therefore computes a confidence that the image really needs denoising. It first looks at estimated noise in opponent-color difference channels. It also examines low-variance luminance patches so grayscale or correlated noise is not completely missed. The delivered threshold is **0.03**. Where confidence is low, the final output stays closer to the original input; where confidence is high, it stays closer to the network prediction.

Mathematically, `protected = input + confidence × (network_prediction − input)`. Confidence lies between 0 and 1. This protection was stress-tested on clean, mildly noisy, strong Gaussian, signal-dependent, spatially mixed, grayscale, and correlated-color examples, then measured on the full original validation set. It is a heuristic, not a guarantee that every new image is improved. [inference.py](scripts/inference.py) implements it.

## 8. The complete historical project flow

1. **Inspect the task and data.** The starter README defines required names and image shape. [audit.py](scripts/audit.py) measures brightness, residuals, duplicates, and likely related scene views. It writes a fixed split and training-only noise statistics. This is measurement, not model fitting.
2. **Build simple references.** The provided baseline and classical wavelet path establish whether extra complexity actually helps. Both are evaluated with the same scoring code.
3. **Prepare features.** [prepare_cache.py](scripts/prepare_cache.py) runs the classical front end once over paired images and records hashes so training can sample crops quickly and consistently.
4. **Run controlled comparisons.** The first queue compares RGB-only, hybrid widths 16/32, and a real-pairs-only control. Width 32 wins that phase and extends to 20,000 steps. Separate width queues compare 48/64 and train 96/128. Memory probes select microbatches while holding effective batch at 16. These are sequential experiments, not six models ensembled at inference.
5. **Select with full-image validation.** At each recorded checkpoint, EMA predictions are converted to PNG and scored on the 60 validation images. Paired scene-group comparisons and CPU/stress diagnostics inform the choice. The raw width-128 model at 20,000 steps has the best recorded base composite, 0.627013204.
6. **Check deployed behavior.** Export the width-128 EMA with threshold 0.03; re-evaluate that exact protected configuration on all 60 validation images. Its score is 0.626890096, PSNR 30.947021 dB, SSIM 0.910539. Test clean/mild cases and CPU/CUDA consistency. The original locked-test result remains historical width-32 evidence.
7. **Generate final preliminary outputs.** [denoise.py](scripts/denoise.py) processes 461–480 without clean targets. [The image inventory](final_output/IMAGE_LIST.md) lists exact PNG hashes. The image-only ZIP and inference weights are on [the GitHub release](https://github.com/abdul6996/MORA_SP_CUP/releases/tag/denoising-final-2026-09-13).

At inference, an image is read once, converted to float RGB, transformed into the nine features, processed in overlapping **512 × 512 tiles** with **64 pixels of overlap**, combined by smooth positive Hann weights, protected, quantized, and saved. Tiling keeps memory bounded. Overlap reduces visible seams: a pixel near a tile edge can benefit from a neighboring tile's less edge-constrained prediction. The default output filename removes a trailing `_noise` from the input stem, so `481_noise.png` becomes `481.png`. An ordinary name such as `night_scene.jpg` becomes `night_scene.png`. Input files are not renamed.

## 9. Competition-day runbook for newly supplied noisy images

These commands assume **Windows PowerShell**, a terminal opened in this repository root, and organizer inputs already downloaded into a new directory. The commands are for new data, including likely 481–500 final-round IDs; adjust the expected count and dimensions only when the organizer specifies something different. Do not use [package_submission.py](scripts/package_submission.py) for 481–500: that older script requires exactly 461–480.

### Before competition day: prepare a working environment

Keep a local copy of the repository, a Python 3.12 virtual environment, and the selected model. If a virtual environment already exists and works, reuse it. These one-time commands create one on a fresh Windows checkout:

```powershell
py -3.12 -m venv scripts\.venv
$Python = ".\scripts\.venv\Scripts\python.exe"
& $Python -m pip install -r scripts\requirements-gpu.txt
& $Python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

The GPU requirements specify the recorded CUDA PyTorch build. If no compatible NVIDIA GPU is available, install `scripts\requirements-cpu.txt` into a fresh environment instead and use `--device cpu` below. A CPU run can take substantially longer; benchmark it before the event. The complete selected inference checkpoint can be downloaded from [the release](https://github.com/abdul6996/MORA_SP_CUP/releases/download/denoising-final-2026-09-13/VISION_HUNTERS_w128_s20000.pt) and placed at `scripts\checkpoints\VISION_HUNTERS_w128_s20000.pt`. It is **734,541,793 bytes**, SHA-256:

```text
5bbd0b133f98603a72ab3b4679627dcbc9c2a2d1e3166e30d46130131f61287c
```

Verify it locally before relying on it:

```powershell
Get-FileHash .\scripts\checkpoints\VISION_HUNTERS_w128_s20000.pt -Algorithm SHA256
```

The displayed hash should match the text above. The repository's default `selected.pt` is the older width-32 development selection, so the commands **explicitly** name the width-128 checkpoint. Inference loads weights locally and does not need network access once this setup is complete.

### On the day: inspect and copy the new noisy files

Create `competition_day\noisy` and place only the newly supplied noisy PNG/JPEG files there. Keep the organizer's originals with their given names; do not add old 461–480 inputs to this folder. Inspect the count and names:

```powershell
$Python = ".\scripts\.venv\Scripts\python.exe"
Get-ChildItem .\competition_day\noisy -File | Sort-Object Name | Select-Object Name,Length
```

For the announced 20-image, 992 × 992 final-round format, expect 20 supported input files. The inference script accepts PNG or JPEG and converts RGB/grayscale to RGB; an alpha channel would be preserved and rejected by the competition package verifier, so investigate any nonstandard organizer input. The script detects output-name collisions. If the organizer changes its required output naming rule, update the commands and verify against its published rule before submission.

### Run the trained model

Use a **fresh output directory**; the script refuses to overwrite existing predictions unless `--overwrite` is explicitly given. On a GPU prepared as above:

```powershell
& $Python scripts\denoise.py `
  --noise_dir competition_day\noisy `
  --denoised_dir competition_day\denoised `
  --checkpoint scripts\checkpoints\VISION_HUNTERS_w128_s20000.pt `
  --device cuda `
  --manifest competition_day\inference_manifest.json
```

PowerShell's trailing backtick continues the command on the next line; it must be the final character on each continued line. For CPU, replace `cuda` with `cpu`. `--device auto` also exists, but an explicit choice makes the execution log clearer. The script prints one input-to-output mapping and duration per image. Its manifest records the checkpoint hash, per-image output hashes, tile settings, and total time.

Do not run `train.py`, `prepare_cache.py`, or `evaluate_checkpoint.py` on hidden images. There are no clean targets, so no honest PSNR, SSIM, or competition score can be computed for them locally.

### Verify and make an image-only ZIP

For the expected 20 final-round images at 992 × 992, use the new general packager:

```powershell
& $Python scripts\package_image_collection.py `
  --noise-dir competition_day\noisy `
  --denoised-dir competition_day\denoised `
  --inference-manifest competition_day\inference_manifest.json `
  --checkpoint scripts\checkpoints\VISION_HUNTERS_w128_s20000.pt `
  --output-dir competition_day\package `
  --expected-count 20 `
  --expected-size 992 992
```

This compares input and output names one-for-one, checks the inference manifest against actual PNG hashes and checkpoint, requires unchanged dimensions and RGB PNG mode, and verifies the ZIP contents. It writes:

```text
competition_day/package/VISION_HUNTERS.zip
competition_day/package/IMAGE_LIST.md
competition_day/package/package_manifest.json
```

The ZIP contains **only the denoised PNGs at the archive root**. If the organizer provides another count or resolution, replace `20` or `992 992` with the actual requirements. If image sizes legitimately vary, omit `--expected-size`; the packager still checks that each output preserves its input's dimensions. Check the organizer's allowed archive name and required file layout before uploading. If an existing `competition_day\package\VISION_HUNTERS.zip` is present, choose a new package directory for a new run so the previous artifact remains available for comparison.

Open several denoised images at full size, especially dark flat areas and fine edges. Look for severe smearing, color changes, tile seams, and missing files. Visual inspection cannot give an objective hidden score, but it can catch an obvious failure. Submit the **new** ZIP from `competition_day\package`, not the older preliminary ZIP in `final_output` or the entire `competition_day` folder. Keep the input, inference manifest, image list, package manifest, and checkpoint hash for traceability.

## 10. If something goes wrong

| Symptom | Likely cause | What to check |
|---|---|---|
| `Missing local checkpoint` | Release weight was not placed at the explicit path | File location, size, SHA-256 |
| `CUDA requested but unavailable` | CPU-only PyTorch or unavailable/incompatible GPU | `torch.cuda.is_available()`; use CPU build and `--device cpu` if needed |
| Output exists | Reused a previous output folder | Use a fresh `denoised` and `package` directory for the new attempt |
| Name collision | Two inputs map to the same stem after `_noise` removal | Inspect incoming names; resolve based on organizer rules before inference |
| Count or name mismatch | Mixed old and new inputs, missing file, or stray output | Compare `noisy`, `denoised`, and `IMAGE_LIST.md`; rerun from clean folders |
| Wrong size or mode | Incoming file does not match the expected format, or alpha was preserved | Confirm organizer specification and inspect the flagged image |
| Slow inference | CPU path or other heavy processes | Use the prepared GPU environment if available; budget time based on a rehearsal |

Most package errors should be fixed by finding the *cause* in inputs, outputs, or manifest and then rerunning in a new folder. Avoid renaming supplied inputs just to satisfy a command: the final names must follow the organizer's current rule.

## 11. Code map and next learning steps

| Question | File to read next |
|---|---|
| How are scene groups and splits made? | [audit.py](scripts/audit.py), [split.json](scripts/data/split.json) |
| How are noise maps and wavelets computed? | [classical.py](scripts/classical.py) |
| Where do the nine feature channels come from? | [classical.py](scripts/classical.py), [prepare_cache.py](scripts/prepare_cache.py) |
| How are crops and synthetic examples sampled? | [training_data.py](scripts/training_data.py) |
| What is the exact network? | [model.py](scripts/model.py) |
| How do updates, EMA, and validation work? | [train.py](scripts/train.py) |
| What score does the evaluator compute? | [evaluate.py](evaluation/evaluate.py), [metrics.py](scripts/metrics.py) |
| How are tiles and mild-noise protection applied? | [inference.py](scripts/inference.py) |
| How are new files turned into PNGs and a ZIP? | [denoise.py](scripts/denoise.py), [package_image_collection.py](scripts/package_image_collection.py) |
| What happened at each measured width and step? | [MODEL_GUIDE.md](scripts/reports/final/MODEL_GUIDE.md), [validation_steps.csv](scripts/reports/final/validation_steps.csv), [validation_levels.csv](scripts/reports/final/validation_levels.csv) |

To deepen understanding, try tracing **one pixel** through its three RGB values, three classical-estimate values, three noise-map values, the network's three-channel correction, the protection blend, and the final uint8 rounding. Then trace **one training example** from image ID selection through crop, augmentation, loss, optimizer update, EMA update, and full-image validation. If those two paths are clear, the project architecture and its measured results should become much easier to reason about.
