# MORA_SP_CUP (Mora SP Cup 2026) — Project Knowledge Base

> **Team**: `VISION_HUNTERS`  
> **Challenge**: IEEE / Mora Signal Processing Cup 2026 — Low-Light Image Denoising & Enhancement Challenge  
> **Final Model Selection**: `VISION_HUNTERS_w128_s20000.pt` (Hybrid NAFNet, Base Width 128, 20,000 EMA Steps, Mild Protection 0.03)  
> **Measured Validation Score**: **Composite 0.626890** (PSNR 30.9470 dB, SSIM 0.910539) vs Official Baseline **0.238257**  

---

## 1. Executive Summary & Challenge Overview

The **Mora SP Cup 2026** is a low-light digital image restoration challenge focusing on mobile camera sensor degradation under limited illumination. When camera sensors capture low-light scenes, they suffer from complex, signal-dependent noise mixtures: photon shot noise, sensor read noise, thermal noise, row/column banding, and defective/hot pixels.

Participants are provided with clean mobile photographs degraded by a synthetic low-light noise model designed to realistically reproduce these sensor artifacts. All images are standard **992 × 992 RGB PNGs**.

### Dataset Partitioning & Scope
* **Public Set (460 image pairs)**: `001_noise.png`–`460_noise.png` with clean ground truths `001.png`–`460.png`. Used for development, training, and validation.
* **Preliminary Test Set (20 images)**: `461_noise.png`–`480_noise.png` provided without ground truth. Teams submit denoised outputs `461.png`–`480.png` packaged as `<TeamName>.zip`.
* **Final-Round Set (20 images)**: `481_noise.png`–`500_noise.png` withheld by organizers for the physical final round.

### Official Scoring Metric
The competition evaluation uses the unweighted arithmetic mean of per-image composite scores:
$$\Delta\text{PSNR} = \text{PSNR}(\text{output}, \text{clean}) - \text{PSNR}(\text{noisy}, \text{clean})$$
$$\Delta\text{SSIM} = \text{SSIM}(\text{output}, \text{clean}) - \text{SSIM}(\text{noisy}, \text{clean})$$
$$\Delta\text{PSNR}_{\text{norm}} = \text{clip}\left(\frac{\Delta\text{PSNR}}{15.0}, 0.0, 1.0\right)$$
$$\Delta\text{SSIM}_{\text{pos}} = \max(\Delta\text{SSIM}, 0.0)$$
$$\text{Composite Score} = 0.6 \cdot \Delta\text{PSNR}_{\text{norm}} + 0.4 \cdot \Delta\text{SSIM}_{\text{pos}}$$

* **SSIM Settings**: Evaluated on uint8-quantized PNGs in $[0, 1]$, using a $7 \times 7$ uniform box filter window, sample covariance ($N-1$ normalization), channel-axis=-1, $K_1=0.01, K_2=0.03$.

---

## 2. Codebase Provenance: Boilerplate vs. Custom Code

The codebase clearly demarcates the original competition boilerplate from the extensive custom ML/DSP engineering developed by the teammate:

```
MORA_SP_CUP/
├── baseline/                  # [BOILERPLATE] Starter classical baseline pipeline
├── evaluation/                # [BOILERPLATE] Official evaluation script & requirements
├── competition_data/          # [BOILERPLATE] Canonical dataset directory structure specification
├── scripts/                   # [TEAMMATE CUSTOM] Complete training, DSP, architecture & testing suite
├── final_output/              # [TEAMMATE CUSTOM] Final delivered PNGs, manifests, checksums, contact sheet
├── GITHUB_UPLOAD.md           # [TEAMMATE CUSTOM] Publication breakdown & Git / release distribution plan
└── README.md                  # [UPDATED ROOT] Project overview, reproducing commands & final links
```

### 2.1. Boilerplate Repository Elements (Starter Commit `6fe15af9`)
* [baseline/denoise.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/baseline/denoise.py): A simple classical pipeline running on CPU with OpenCV:
  1. `correct_defect_pixels()`: Channel-wise $3 \times 3$ median filter replacing pixels deviating by $>0.25$.
  2. Non-Local Means (NLM) via `cv2.fastNlMeansDenoisingColored()` ($h=10$) or bilateral filtering.
* [baseline/README.md](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/baseline/README.md): Instructions for running the baseline (achieved mean PSNR 24.34 dB, SSIM 0.6717, Composite 0.2633 on the public set; 0.2383 on the 60-image validation split).
* [evaluation/evaluate.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/evaluation/evaluate.py): Official self-check evaluation script implementing PSNR, SSIM, and composite metric calculations.
* [competition_data/README.md](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/competition_data/README.md): Layout instructions for organizing raw images.

### 2.2. Teammate's Custom Work (`scripts/` and Delivery)
The teammate built an end-to-end, reproducible scientific workflow including:
* **Hybrid Signal Processing + Deep Learning Architecture**: Orthonormal opponent-color wavelet front-end combined with a custom NAFNet CNN that predicts residual corrections to the wavelet estimate.
* **Leakage-Free Validation Split**: Scene-grouped 340-train / 60-val / 60-locked-test split preventing visual scene correlation leaks.
* **Feature Cache & Dataset Augmentations**: Memory-mapped uint8 feature caching, dynamic mixed real/synthetic corruption training, and deterministic seeded cropping.
* **Multi-Stage Experimentation Pipeline**: Automated queues probing widths ($16 \to 32 \to 48 \to 64 \to 96 \to 128$), tuning losses (MSE vs. SSIM fine-tuning), and testing CPU/GPU determinism.
* **Mild-Noise Protection Heuristic**: Low-noise protection safeguarding clean/mild images from neural over-smoothing.
* **Auditing, Monitoring, and Packaging**: Real-time terminal watcher, automated PDF/guide builders, verification suite with 17 tests, and exact SHA-256 provenance tracking.

---

## 3. Technical Architecture: Hybrid DSP + Deep Learning

```
                       ┌────────────────────────────────────────────────────────┐
                       │                     Input Noisy RGB                    │
                       └───────────┬────────────────────────────────┬───────────┘
                                   │                                │
                                   ▼                                │
            ┌──────────────────────────────────────────────┐        │
            │  1. Classical DSP Front-End                  │        │
            │     - Diagonal MAD Noise Maps (sigma)        │        │
            │     - Conservative Outlier Median Repair     │        │
            │     - Orthonormal Opponent Wavelet Shrinkage │        │
            └──────────────┬───────────────────────────────┘        │
                           │                                        │
                           │ Wavelet Estimate                       │
                           │ + Noise Maps                           │
                           ▼                                        │
            ┌──────────────────────────────────────────────┐        │
            │  2. Hybrid Concatenation [9 Channels]        │        │
            │     [RGB (3), Wavelet Base (3), Sigma (3)]   │        │
            └──────────────┬───────────────────────────────┘        │
                           │                                        │
                           ▼                                        │
            ┌──────────────────────────────────────────────┐        │
            │  3. Neural Residual Denoiser (NAFNet U-Net)   │        │
            │     - Encoder-Decoder with NAFBlocks         │        │
            │     - Predicts: Delta to Wavelet Base        │        │
            │     - Zero-Initialized Ending Layer          │        │
            └──────────────┬───────────────────────────────┘        │
                           │                                        │
                           │ Corrected Prediction                   │
                           ▼                                        │
            ┌──────────────────────────────────────────────┐        │
            │  4. Mild-Noise Protection Blending           │◄───────┘
            │     - Chroma Noise Confidence                │
            │     - Low-Eigenvalue Luma Covariance Guard   │
            │     - Threshold: 0.03                        │
            └──────────────┬───────────────────────────────┘
                           │
                           ▼
                    Denoised Output
```

### 3.1. Classical Front-End ([scripts/classical.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/classical.py))
1. **Local Noise Map Estimation (`noise_maps`)**:
   * Evaluates $64 \times 64$ patches using diagonal finite differences:
     $$hf = \frac{1}{2} (I_{y,x} - I_{y+1,x} - I_{y,x+1} + I_{y+1,x+1})$$
   * Computes Median Absolute Deviation (MAD) scaled by $1 / 0.6745$ to estimate Gaussian standard deviation $\sigma$.
   * Smooths grid estimates with a Gaussian blur ($\sigma=0.8$) and resizes back to image dimensions.
2. **Conservative Outlier Repair (`repair_outliers`)**:
   * Runs $3 \times 3$ median filter; repairs only extreme deviations ($> \max(4\sigma, 0.20)$). Original pixel data is strictly preserved as a direct input to the network.
3. **Orthonormal Opponent Wavelet Shrinkage (`wavelet_estimate`)**:
   * Converts RGB into orthonormal opponent color space $[Y, C_1, C_2]$ (preserving white noise variance across color channels):
     $$\text{Opponent} = \begin{bmatrix} 1/\sqrt{3} & 1/\sqrt{3} & 1/\sqrt{3} \\ 1/\sqrt{2} & 0 & -1/\sqrt{2} \\ 1/\sqrt{6} & -2/\sqrt{6} & 1/\sqrt{6} \end{bmatrix}$$
   * Performs 3-level 2D Discrete Wavelet Transform with Daubechies 2 (`db2`) wavelets.
   * Applies empirical Bayes adaptive soft shrinkage on detail subbands based on local signal energy vs. noise variance.
4. **9-Channel Feature Representation (`features`)**:
   * Concatenates: original RGB (3 channels) + wavelet estimate (3 channels) + noise maps (3 channels).

### 3.2. Deep Residual Denoiser ([scripts/model.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/model.py))
* **NAFNet Architecture**: Based on Chen et al. (*Simple Baselines for Image Restoration*, ECCV 2022). Employs activation-free blocks using `ChannelNorm`, Element-wise Gating (`Gate`: $A \odot B$), Simplified Channel Attention, and Feed-Forward Networks with depthwise convolutions ($3 \times 3$).
* **U-Net Topology**:
  * Encoder: 4 stages with $[1, 1, 2, 4]$ NAFBlocks, downsampling via stride-2 conv ($w \to 2w \to 4w \to 8w$).
  * Bottleneck: 4 NAFBlocks at $16w$ channels.
  * Decoder: 4 stages with PixelShuffle upsamplers and skip connections.
* **Residual Anchor to Classical Wavelet Estimate**:
  * Unlike standard networks that predict a residual over the noisy input, the hybrid network's anchor is channels `[3:6]` (the classical wavelet estimate).
  * The final conv layer (`ending`) is initialized to **all zeros**. At initialization (step 0), the model outputs the classical wavelet estimate, ensuring training starts from an already solid baseline rather than random noise.

### 3.3. Mild-Noise Protection & Luma Covariance Guard ([scripts/inference.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/inference.py))
Deep denoisers trained on heavy noise often over-smooth subtle textures in clean or mild-noise images. To eliminate this penalty:
* **Opponent Chroma Noise**: Calculates noise variance on opponent chroma channels (where textures are shared across channels while sensor noise is independent).
* **Weak-Texture Luma Safeguard (`weak_texture_luma_sigma`)**: Analyzes $7 \times 7$ sliding windows in the lowest 25% variance quartile. Computes the covariance matrix and measures the mean of the smallest 8 eigenvalues. This accurately estimates residual high-frequency sensor noise even if noise is pure grayscale/correlated.
* **Adaptive Blending**:
  $$\text{output} = \text{noisy} + \text{confidence} \cdot (\text{pred} - \text{noisy})$$
  Calibrated to a conservative threshold of **0.03**.

### 3.4. Overlapping Tiled Inference Engine ([scripts/inference.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/inference.py))
* **Memory-bounded Inference**: Handles full $992 \times 992$ inputs using overlapping $512 \times 512$ tiles with $64\text{px}$ overlap.
* **2D Hanning Window Weighting**: Uses smooth cosine/Hanning window weights ($w_y \times w_x$) to blend overlapping boundaries without edge artifacts or grid seams.
* **Cross-Platform Determinism**: Supports CPU and CUDA, strictly float32 execution, bit-exact across CPU runs, and within $\le 1$ LSB of CUDA results.

---

## 4. Dataset Partitioning, Auditing, and Leakage Prevention

### 4.1. Split Design ([scripts/data/split.json](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/data/split.json))
The 460 public pairs are partitioned into:
* **Train**: 340 images (used for model fitting and noise statistics).
* **Validation**: 60 images (used for all iterative model selection, width tuning, and checkpoint picking).
* **Locked Test**: 60 images (reserved for a single historical held-out assessment; never reused for model selection).

### 4.2. Scene Grouping ([scripts/data/scene_groups.json](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/data/scene_groups.json))
* Mobile photo datasets often contain near-duplicate shots of identical scenes taken in rapid succession.
* Teammate conducted an image audit ([scripts/audit.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/audit.py)) and visual review to cluster 38 multi-image scene groups (e.g., identical statues, rooms, night street scenes).
* The split guarantees that **all images of a scene group reside strictly within the same partition**, preventing spatial/scene data leakage.

### 4.3. Analytical Noise Levels
The competition data lacks explicit organizer noise labels. The teammate established analytical noise terciles using training-set residual standard deviation:
* **Low**: residual $\text{std} < 0.09548$ (20 validation images)
* **Medium**: $0.09548 \le \text{std} < 0.12091$ (18 validation images)
* **High**: $\text{std} \ge 0.12091$ (22 validation images)

---

## 5. Training Pipeline & Optimization Methodology

### 5.1. Data Augmentation & Sampling ([scripts/training_data.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/training_data.py))
* **Two-Phase Crop Warmup**: First 1,000 steps use $128 \times 128$ crops; steps $1,001 \to 20,000$ use $256 \times 256$ crops. (Controls patch resolution, not learning rate).
* **Sample Mixture**:
  * **70% Real Pairs**: Sampled from the cached 340 training pairs.
  * **20% Synthetic Corruptions**: Clean targets corrupted on-the-fly using a physical noise generator:
    $$\sigma = \sqrt{\sigma_{\text{read}}^2 + \sigma_{\text{shot}} \cdot \max(I_{\text{clean}}, 0)}$$
    with read noise $\mathcal{U}(0.003, 0.07)$, shot coefficient $\mathcal{U}(0, 0.025)$, horizontal spatial gradients, and random impulse noise.
  * **10% Clean Identity**: Prevents hallucination on clean patches.
* **Deterministic Seeding**: NumPy random state is seeded per sample index ($20260908 + \text{index}$), ensuring reproducible crop batches across training resumes.

### 5.2. Hyperparameters & Training Loop ([scripts/train.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/train.py))
* **Optimizer**: AdamW ($\beta_1=0.9, \beta_2=0.999$, weight decay $10^{-4}$).
* **Learning Rate**: Initial $2 \times 10^{-4}$ following a cosine decay schedule over 30,000 steps down to $5\%$ ($10^{-5}$).
* **Effective Batch Size**: Fixed at 16 (microbatch and gradient accumulation steps dynamically matched per width: e.g., $w16 \to 8 \times 2$, $w64 \to 4 \times 4$, $w96 \to 2 \times 8$, $w128 \to 1 \times 16$).
* **Precision**: CUDA FP16 automatic mixed precision (`torch.amp.autocast`) with `GradScaler`.
* **Model Averaging (EMA)**: Exponential Moving Average maintained with decay $\min(0.999, 1 - 1/(step+1))$. Evaluated every 1,000 updates.
* **Loss Function**: MSE loss during base training; optional SSIM loss fine-tuning ($\mathcal{L} = \text{MSE} + \lambda (1 - \text{SSIM})$).

---

## 6. Experimental Results & Progression

Comprehensive experiments progressed across three queues, leading from baseline verification to large-width scaling:

### 6.1. Full Model Comparison Table (60-Image Validation Set)

| Run / Model | Width | Total Updates | Mean PSNR (dB) | Mean SSIM | Composite Score | Low Noise Score | Med Noise Score | High Noise Score |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Starter Baseline (NLM)** | — | — | 23.7885 | 0.626926 | **0.238257** | 0.183213 | 0.234965 | 0.290990 |
| **Classical Wavelet Only** | — | — | 26.1453 | 0.771209 | **0.390463** | 0.329375 | 0.429808 | 0.413805 |
| **RGB-Only Control (`rgb16`)** | 16 | 4,000 | 28.0974 | 0.812128 | **0.484915** | 0.407644 | 0.532515 | 0.516215 |
| **Hybrid-16 (Real Only)** | 16 | 4,000 | 28.5822 | 0.842446 | **0.516432** | 0.427570 | 0.577203 | 0.547493 |
| **Hybrid-16** | 16 | 4,000 | 28.5959 | 0.843417 | **0.517370** | 0.431462 | 0.576959 | 0.546713 |
| **Hybrid-32** | 32 | 20,000 | 30.3544 | 0.902484 | **0.604383** | 0.513722 | 0.669345 | 0.633651 |
| **Hybrid-32 + SSIM 0.1** | 32 | 22,000 | 30.3945 | 0.906564 | **0.606818** | 0.515479 | 0.674939 | 0.634118 |
| **Hybrid-32 + SSIM 0.05** | 32 | 22,000 | 30.4000 | 0.906383 | **0.606984** | 0.515770 | 0.674474 | 0.634687 |
| **Hybrid-48** | 48 | 20,000 | 30.5370 | 0.904992 | **0.611368** | 0.520838 | 0.682541 | 0.635437 |
| **Hybrid-64** | 64 | 20,000 | 30.7336 | 0.907315 | **0.618567** | 0.528162 | 0.689838 | 0.642442 |
| **Hybrid-96** | 96 | 20,000 | 30.8826 | 0.910725 | **0.625354** | 0.538437 | 0.695637 | 0.646867 |
| **Hybrid-128 (Raw EMA)** | 128 | 20,000 | 30.9495 | 0.910601 | **0.627013** | 0.539464 | 0.697661 | 0.648801 |
| **Delivered Selection (w128 + mild 0.03)** | 128 | 20,000 | **30.9470** | **0.910539** | **0.626890** | — | — | — |

### 6.2. Key Architectural Insights
1. **Hybrid vs. RGB-only**: At identical step count (4k) and width (16), the hybrid design scored **0.5174** vs **0.4849** for RGB-only ($+0.0325$ composite gain, $+0.50\text{ dB}$ PSNR, $+0.031$ SSIM).
2. **Synthetic Data Contribution**: Training with the $20\%$ synthetic noise mixture yielded a consistent edge over real-pairs-only training ($0.5174$ vs $0.5164$).
3. **Scaling Law**: Score scaled monotonically with channel width ($16 \to 32 \to 48 \to 64 \to 96 \to 128$). Paired bootstrap testing ($10,000$ iterations) verified statistically significant improvements across every width jump.
4. **No Terminal Overfitting**: Base validation curves monotonically improved across all 20,000 steps without validation loss divergence or metric drops.

---

## 7. Submission Package & Delivery Artifacts

### 7.1. Delivered Files ([final_output/](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/final_output))
* [images/](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/final_output/images): Exactly 20 denoised RGB PNG images (`461.png`–`480.png`), dimensions $992 \times 992$.
* `VISION_HUNTERS.zip`: Compressed archive of the 20 PNGs ($30,804,119\text{ bytes}$, SHA-256: `7f939c8f9b8001ad7c7934495a7ce5ebc6d2fe81f311d0544c735e2fca03d592`).
* [submission_manifest.json](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/final_output/submission_manifest.json) & [inference_manifest.json](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/final_output/inference_manifest.json): Exact mapping of input noisy files, outputs, per-image execution times, code commit hashes, and SHA-256 digests.
* [IMAGE_LIST.md](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/final_output/IMAGE_LIST.md) & `contact_sheet.jpg`: Visual review catalog of all 20 preliminary outputs.
* [runtime_checks.json](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/final_output/runtime_checks.json): Verification certifying bit-exact repeatability on CPU and CUDA/CPU consistency ($\le 1\text{ LSB}$).

### 7.2. Release & Weights Strategy ([GITHUB_UPLOAD.md](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/GITHUB_UPLOAD.md))
* Code, manifests, test suites, and final PNGs reside in Git.
* Model checkpoint `VISION_HUNTERS_w128_s20000.pt` ($734.5\text{ MB}$) and `VISION_HUNTERS.zip` are distributed via GitHub Release [denoising-final-2026-09-13](https://github.com/abdul6996/MORA_SP_CUP/releases/tag/denoising-final-2026-09-13) to avoid GitHub's 100 MB Git file limits without requiring Git LFS.

---

## 8. Developer Quick Reference: How to Run Everything

All commands are designed to be run from the repository root.

### 8.1. Environment Setup
```bash
# 1. Create and activate a Python 3.12 virtual environment
python -m venv scripts/.venv
.\scripts\.venv\Scripts\Activate.ps1

# 2. Install baseline and evaluation dependencies
pip install -r baseline/requirements.txt
pip install -r evaluation/requirements.txt

# 3. Install core denoising runtime dependencies
pip install -r scripts/requirements.txt

# 4. For GPU acceleration (CUDA PyTorch)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 8.2. Running Denoising Inference
To denoise a directory of noisy images (`<id>_noise.png` $\to$ `<id>.png`):
```powershell
# Using the final selected model on CUDA:
python scripts/denoise.py `
  --noise_dir submissions/noisy `
  --denoised_dir reproduced_images `
  --checkpoint scripts/checkpoints/VISION_HUNTERS_w128_s20000.pt `
  --device cuda `
  --manifest reproduced_manifest.json

# Using CPU fallback:
python scripts/denoise.py `
  --noise_dir submissions/noisy `
  --denoised_dir reproduced_images `
  --checkpoint scripts/checkpoints/VISION_HUNTERS_w128_s20000.pt `
  --device cpu

# Using the standalone classical wavelet method (no neural weights required):
python scripts/denoise.py `
  --noise_dir submissions/noisy `
  --denoised_dir wavelet_outputs `
  --method wavelet
```

### 8.3. Running Official Self-Evaluation
```powershell
python evaluation/evaluate.py `
  --noisy_dir competition_data/public/noisy `
  --pred_dir reproduced_images `
  --gt_dir competition_data/public/ground_truth
```

### 8.4. Running Verification & Unit Tests
To run the automated test suite (verifying metric parity, model equivariance, lack of partition leaks, and tile edge blending):
```powershell
python -m pytest scripts/tests -v
```

### 8.5. Training & Experiment Execution
```powershell
# Step 1: Precompute and cache feature maps (9-channel uint8 arrays)
python scripts/prepare_cache.py --workers 4

# Step 2: Run an individual training experiment (e.g. width 16 for 4000 steps)
python scripts/train.py --run hybrid16 --width 16 --steps 4000 --device cuda

# Step 3: Resume training or evaluate a checkpoint
python scripts/evaluate_checkpoint.py --checkpoint scripts/runs/hybrid16/best.pt --output scripts/runs/eval_out --device cuda

# Step 4: Monitor live training progress
python scripts/status.py --watch
```

---

## 9. File Directory Map & Role Index

| Path | Author / Source | Primary Purpose |
|:---|:---:|:---|
| [baseline/denoise.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/baseline/denoise.py) | Starter Boilerplate | Outlier repair + OpenCV NLM baseline |
| [evaluation/evaluate.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/evaluation/evaluate.py) | Starter Boilerplate | Ground truth PSNR, SSIM & Composite evaluation |
| [scripts/classical.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/classical.py) | Teammate Custom | MAD noise estimation, outlier clipping, opponent wavelet shrinkage |
| [scripts/model.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/model.py) | Teammate Custom | NAFNet U-Net implementation with wavelet residual anchor |
| [scripts/inference.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/inference.py) | Teammate Custom | Overlapping 2D Hanning tiled predictor & mild-noise protection |
| [scripts/denoise.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/denoise.py) | Teammate Custom | Main offline CLI entry point for neural / wavelet restoration |
| [scripts/train.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/train.py) | Teammate Custom | Resumable AdamW training loop with EMA and quantized validation |
| [scripts/training_data.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/training_data.py) | Teammate Custom | Memory-mapped crop dataset with synthetic noise injection |
| [scripts/calibrate_protection.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/calibrate_protection.py) | Teammate Custom | Grid search for mild-noise protection threshold on validation set |
| [scripts/robustness.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/robustness.py) | Teammate Custom | Stress suite across Gaussian, shot, grayscale, and spatial corruptions |
| [scripts/run_experiments.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/run_experiments.py) | Teammate Custom | Automated multi-stage development queue (width 16/32, ablation, SSIM) |
| [scripts/run_width_experiments.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/run_width_experiments.py) | Teammate Custom | Width 48 and 64 qualification and 20k scaling queue |
| [scripts/run_large_width_experiments.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/run_large_width_experiments.py) | Teammate Custom | Width 96 and 128 scaling queue |
| [scripts/audit.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/audit.py) | Teammate Custom | Public image statistical analysis and scene clustering |
| [scripts/status.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/status.py) | Teammate Custom | Live training watcher and process monitor |
| [scripts/package_submission.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/package_submission.py) | Teammate Custom | Verifies 20 output PNGs and produces submission ZIP + manifest |
| [scripts/verify_final_delivery.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/verify_final_delivery.py) | Teammate Custom | End-to-end sanity audit, contact sheet generator, and runtime checker |
| [scripts/data/split.json](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/data/split.json) | Teammate Custom | 340 train / 60 val / 60 locked-test partition IDs |
| [scripts/data/scene_groups.json](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/data/scene_groups.json) | Teammate Custom | Visual scene clustering groups for leakage avoidance |
| [scripts/reports/final/MODEL_GUIDE.md](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/reports/final/MODEL_GUIDE.md) | Teammate Custom | 49 KB comprehensive documentation of all models, steps, and metrics |
| [final_output/IMAGE_LIST.md](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/final_output/IMAGE_LIST.md) | Teammate Custom | Inventory, image preview table, and SHA-256 digests for `461`–`480` |
| [GITHUB_UPLOAD.md](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/GITHUB_UPLOAD.md) | Teammate Custom | Upload size calculation and GitHub release distribution guide |
| [README.md](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/README.md) | Teammate Custom / Updated | Project overview, team summary, and quickstart commands |
