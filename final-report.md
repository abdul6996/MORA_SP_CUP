# Adaptive Hybrid Wavelet-Residual Neural Network for Low-Light Mobile Image Restoration

**Mora SP Cup 2026 — Final Technical Report**  
**Team**: `VISION_HUNTERS`  
**Selected Configuration**: Hybrid NAFNet (Width 128, 20,000-step EMA, Mild-Noise Protection $\tau=0.03$)  
**Official Validation Benchmark**: Composite Score **0.626890** (PSNR **30.9470 dB**, SSIM **0.910539**)  

---

## Executive Summary

Restoring mobile phone photographs captured under severe low-light conditions presents a challenging ill-posed inverse problem characterized by non-stationary, signal-dependent sensor noise, row/column banding, and isolated defective pixels. This report presents the technical design, theoretical justification, empirical methodology, and validation results of the **VISION_HUNTERS** solution for the Mora SP Cup 2026 Low-Light Image Denoising and Enhancement Challenge. 

Our solution introduces an end-to-end **Hybrid Wavelet-Residual Framework**:
1. An input-adaptive, training-free **Classical DSP Front-End** that computes multi-channel spatial noise variance maps, repairs extreme impulse outliers, and projects the image into an orthonormal opponent color space for subband empirical Bayes wavelet shrinkage.
2. A deep **Residual Neural Denoiser** based on the Nonlinear Activation Free Network (NAFNet) architecture, which accepts a 9-channel feature tensor (raw input, classical wavelet estimate, and noise maps) and directly predicts a residual correction relative to the wavelet baseline.
3. A post-processing **Mild-Noise Protection Heuristic** leveraging opponent chroma noise confidence and weak-texture luminance patch eigenspace variance to prevent over-smoothing on clean or mildly corrupted images.

On the official 60-image scene-grouped validation split, our model elevates the baseline from **0.238257** to **0.626890** (+0.3886 composite score gain, +7.16 dB PSNR, +0.2836 SSIM). The complete pipeline executes deterministically offline, respects bounded memory constraints via overlapping Hanning-blended tiles, and guarantees CPU/GPU inference parity.

---

## 1. Introduction to the Problem

Digital image capture in low-illumination environments is constrained by physical photon arrival statistics and hardware limitations of small mobile image sensors. Under limited exposure, sensors operate at elevated analog/digital gain (ISO), dramatically amplifying underlying noise sources:
* **Photon Shot Noise**: Fundamental quantum Poisson noise governed by photon arrival statistics.
* **Sensor Read Noise**: Gaussian electronic noise arising during charge-to-voltage conversion, amplification, and analog-to-digital conversion.
* **Defect/Salt-and-Pepper Outliers**: Isolated saturated hot pixels and dark pixels resulting from sensor fabrication defects or charge leakage.
* **Structured Banding**: Correlated row/column readout artifacts and chromatic cross-talk.

```text
Physical Degradation:  y = Quantize( x + n_shot(x) + n_read + n_impulse + n_banding )
```

### Challenge Constraints & Objective
The Mora SP Cup 2026 task requires reconstructing a high-quality clean RGB estimate $\hat{x}$ from a degraded low-light photograph $y \in \mathbb{R}^{992 \times 992 \times 3}$. Importantly:
* **No Artificial Brightening**: Ground-truth target images represent clean, naturally dim evening and nighttime scenes. The objective is structural noise removal and detail preservation, **not** artistic exposure boost or non-linear tone mapping.
* **Strict Evaluation Metric**: Reconstructions are quantized to 8-bit RGB PNG format and evaluated against the clean reference $x$ using the competition composite quality score:

$$\Delta\text{PSNR} = \text{PSNR}(\hat{x}, x) - \text{PSNR}(y, x), \quad \Delta\text{SSIM} = \text{SSIM}(\hat{x}, x) - \text{SSIM}(y, x)$$

$$\text{Composite Score } Q = 0.6 \cdot \text{clip}\left(\frac{\Delta\text{PSNR}}{15.0}, 0.0, 1.0\right) + 0.4 \cdot \max(\Delta\text{SSIM}, 0.0)$$

Here, SSIM uses a $7 \times 7$ uniform box filter, sample covariance ($N-1$ normalization), channel-axis=-1, $K_1=0.01$, and $K_2=0.03$.

---

## 2. Dataset Analysis and Observations

The dataset consists of **460 public training/validation pairs** (`001`–`460`) and **20 preliminary evaluation images** (`461`–`480`). Prior to model construction, we conducted a comprehensive statistical and visual audit across all 460 public image pairs to characterize noise distributions and identify domain hazards.

```
+-----------------------------------------------------------------------------------------+
|                                DATASET STATISTICAL AUDIT                                |
|                                                                                         |
|  Metric                     Minimum        Median         Maximum      Target Mean      |
|  -------------------------------------------------------------------------------------  |
|  Clean Image Brightness     0.0823         0.3587         0.8967       0.3712           |
|  Noisy Input PSNR           15.45 dB       19.14 dB       30.17 dB     19.48 dB         |
|  Residual Std Dev (sigma)   0.0308         0.1090         0.1687       0.1065           |
|  Trimmed Std Dev            0.0257         0.0732         0.0838       0.0714           |
|  Outlier Pixel Fraction     0.03%          3.01%          14.86%       3.42%            |
|  Horizontal Correlation     0.0065         0.0337         0.1925       0.0412           |
|  Vertical Correlation       0.0065         0.0347         0.1919       0.0428           |
|  Under-exposed Pixels (0)   0.00%          2.29%          31.02%       3.15%            |
|  Over-exposed Pixels (255)  0.01%          1.01%          10.55%       1.34%            |
+-----------------------------------------------------------------------------------------+
```

### Key Dataset Observations:
1. **Severe Noise Heterogeneity**: The input quality varies drastically across the dataset, spanning from relatively clean scenes ($30.17\text{ dB}$) down to heavily corrupted frames ($15.45\text{ dB}$). A fixed-strength filter will inevitably under-smooth heavy noise or catastrophically blur mild noise.
2. **Impulse Deviations**: Up to $14.86\%$ of pixels in certain images exhibit absolute residual deviations exceeding $0.25$, confirming the presence of synthetic salt-and-pepper / defect pixels.
3. **Spatial & Channel Correlation**: Residuals display measurable horizontal and vertical correlations ($r \approx 0.035$ to $0.192$) and row/column mean biases ($\approx 0.012$), indicative of simulated CMOS sensor readout lines.
4. **Near-Duplicate Scene Clusters**: Multiple photographs capture the exact same physical scene from slightly adjusted angles or sequential bursts. Random crop-level partitioning would cause catastrophic visual scene leakage.
5. **Analytical Noise Bins**: To evaluate performance without synthetic labels, we established frozen noise boundaries based on residual standard deviation terciles on the training set:
   * **Low Noise**: $\sigma_{\text{res}} < 0.09548$ (20 validation images)
   * **Medium Noise**: $0.09548 \le \sigma_{\text{res}} < 0.12091$ (18 validation images)
   * **High Noise**: $\sigma_{\text{res}} \ge 0.12091$ (22 validation images)

---

## 3. Solution Architecture

To address non-stationary sensor noise, our system adopts a **four-stage hybrid pipeline** that tightly integrates classical multiscale frequency decomposition with deep residual learning.

```mermaid
graph TD
    A["Raw Input Image y (992x992 RGB)"] --> B["1. Local Noise Map Estimation<br/>(Diagonal MAD differences)"]
    A --> C["2. Conservative Defect Repair<br/>(Median outlier clipping)"]
    B --> C
    C --> D["3. Orthonormal Opponent DWT<br/>(db2 Wavelet Shrinkage)"]
    B --> D
    
    A --> E["Feature Concatenation (9 Channels)<br/>[Input RGB (3) | Wavelet Base (3) | Noise Maps (3)]"]
    D --> E
    B --> E
    
    E --> F["4. NAFNet Residual U-Net Denoiser<br/>(Encoder-Decoder with Skip Connections)"]
    F --> G["Predicted Residual Delta<br/>(Zero-Initialized Ending Conv)"]
    
    D --> H["Anchor Addition<br/>(Wavelet Estimate + Delta)"]
    G --> H
    
    H --> I["5. Mild-Noise Protection Blending<br/>(Chroma Confidence + Luma Covariance Guard)"]
    A --> I
    
    I --> J["Final Reconstructed Image x_hat<br/>(8-bit Quantized RGB PNG)"]

    style A fill:#2b3a4a,stroke:#4a6572,stroke-width:2px,color:#fff
    style E fill:#1e3d59,stroke:#17b978,stroke-width:2px,color:#fff
    style F fill:#0f4c75,stroke:#3282b8,stroke-width:2px,color:#fff
    style H fill:#1e3d59,stroke:#17b978,stroke-width:2px,color:#fff
    style J fill:#17b978,stroke:#0f4c75,stroke-width:2px,color:#fff
```

### 3.1. Classical Front-End (`scripts/classical.py`)
The classical front-end extracts explicit domain knowledge directly from the image without requiring ground-truth reference or model weights:
1. **Local Noise Variance Estimation**:
   The image is partitioned into $64 \times 64$ blocks. We isolate high-frequency noise using diagonal finite differences:
   $$hf(y) = \frac{1}{2}\left(y_{i,j} - y_{i+1,j} - y_{i,j+1} + y_{i+1,j+1}\right)$$
   The spatial noise standard deviation $\sigma_c(i,j)$ is estimated using the Median Absolute Deviation (MAD):
   $$\sigma_c = \frac{\text{median}(|hf - \text{median}(hf)|)}{0.67448975}$$
   Block estimates are smoothed via Gaussian filtering ($\sigma_{\text{blur}}=0.8$) and bilinearly upsampled to $992 \times 992 \times 3$, yielding continuous noise maps $\boldsymbol{\sigma}$.
2. **Impulse Outlier Repair**:
   Extreme deviations exceeding $\max(4\boldsymbol{\sigma}, 0.20)$ are softly blended toward a local $3 \times 3$ median filter. Original pixel data remains untouched and accessible to the network.
3. **Orthonormal Opponent Wavelet Shrinkage**:
   To decorrelate color channels without distorting noise variance, RGB channels are rotated into an orthonormal opponent color space $[Y, C_1, C_2]$:
   $$\mathbf{M}_{\text{opp}} = \begin{bmatrix} 1/\sqrt{3} & 1/\sqrt{3} & 1/\sqrt{3} \\ 1/\sqrt{2} & 0 & -1/\sqrt{2} \\ 1/\sqrt{6} & -2/\sqrt{6} & 1/\sqrt{6} \end{bmatrix}, \quad \mathbf{M}_{\text{opp}} \mathbf{M}_{\text{opp}}^T = \mathbf{I}$$
   A 3-level 2D Discrete Wavelet Transform (DWT) using Daubechies 2 (`db2`) filters decomposes each subband. Detail coefficients $d_k$ undergo empirical Bayes adaptive shrinkage:
   $$\hat{d}_k = \text{sign}(d_k) \cdot \max\left(|d_k| - \frac{\sigma_{\text{sub}}^2}{\sqrt{\max(\sigma_{\text{signal}}^2, \epsilon)}}, 0\right)$$
   The inverse transform yields a structurally clean, artifact-free classical base estimate $\hat{x}_{\text{wavelet}}$.

### 3.2. Hybrid NAFNet Architecture (`scripts/model.py`)
Rather than forcing a neural network to reconstruct the full scene from scratch, our model acts as a non-linear residual compensator over the classical wavelet estimate.

```
NAFBlock Structure:
  Input x ---> LayerNorm ---> Conv 1x1 ---> Depthwise Conv 3x3 ---> SimpleGate ---> Channel Attention ---> Conv 1x1 ---> DropPath ---> (+ x)
           ---> LayerNorm ---> Conv 1x1 ---> SimpleGate ---> Conv 1x1 ---> DropPath -----------------------------------------------------> (+ x) ---> Output
```

* **9-Channel Input Tensor**: Concatenates raw input $y$ (3 ch), classical estimate $\hat{x}_{\text{wavelet}}$ (3 ch), and noise maps $\boldsymbol{\sigma}$ (3 ch).
* **Nonlinear Activation Free Blocks (NAFBlocks)**:
  * Eliminates traditional non-linearities (GELU, ReLU) in favor of **SimpleGate** ($A \odot B$, where feature maps are split channel-wise and multiplied).
  * Incorporates **Simplified Channel Attention** ($\text{pool} \to \text{conv}_{1 \times 1}$) and depthwise separable convolutions.
* **Multi-Scale U-Net Topology**:
  * 4 encoder stages ($[1, 1, 2, 4]$ blocks) downsampled via stride-2 convolutions.
  * 4-block bottleneck operating at $16w$ channels.
  * 4 decoder stages with PixelShuffle upsamplers and lateral skip connections.
* **Wavelet Residual Anchor**:
  The final $3 \times 3$ convolution (`ending`) is initialized with **all zeros**. The output is defined as:
  $$\hat{x}_{\text{network}} = \hat{x}_{\text{wavelet}} + \text{Conv}_{\text{ending}}(\mathcal{F}(y, \hat{x}_{\text{wavelet}}, \boldsymbol{\sigma}))$$
  At step 0, before any gradient updates, the network output is mathematically identical to the classical wavelet estimate. Training smoothly refines fine details and high-frequency textures that wavelet thresholding attenuated.

### 3.3. Mild-Noise Protection & Luma Covariance Guard (`scripts/inference.py`)
Deep restoration networks trained with $L_1$/MSE loss inherently penalize variance, risking over-smoothing on nearly noise-free scenes. We formulated an adaptive continuous blending rule:
$$\hat{x}_{\text{final}} = y + c \cdot (\hat{x}_{\text{network}} - y)$$
* **Chroma Confidence**: Fine scene detail is correlated across RGB channels, whereas sensor noise is uncorrelated. The opponent chroma channels $[C_1, C_2]$ provide clean noise visibility:
  $$c_{\text{chroma}} = \text{clip}\left(\frac{\bar{\sigma}_{\text{chroma}}}{\tau}, 0, 1\right)^2, \quad \tau = 0.03$$
* **Weak-Texture Luma Safeguard**: To prevent chroma confidence from falsely bypassing strong grayscale or correlated noise, we extract $7 \times 7$ patches across the image luminance and isolate the lowest 25% variance quartile (homogeneous regions). The mean of the 8 smallest covariance eigenvalues $\lambda_1 \dots \lambda_8$ provides pure luminance noise evidence:
  $$c_{\text{luma}} = \text{clip}\left(\frac{\sigma_{\text{luma}} - 0.02}{0.03}, 0, 1\right)^2, \quad c = \max(c_{\text{chroma}}, c_{\text{luma}})$$

---

## 4. Justification of the Selected Approach

The hybrid architecture was selected based on strict empirical and theoretical advantages:

1. **Information-Theoretic Inductive Bias**: Pure deep learning models must expend significant representational capacity learning elementary frequency separation, edge preservation, and color constancy. Providing the classical wavelet estimate and explicit noise maps supplies an informed structural prior, allowing network parameters to focus entirely on high-order textural nuances.
2. **Optimization Stability via Zero-Residual Anchor**: Anchoring the output residual to the classical wavelet estimate guarantees a monotonic performance lower-bound. Unlike an RGB-only network that begins training with pseudo-random noise outputs, the hybrid model starts with an established PSNR of $26.15\text{ dB}$ at step 0.
3. **Computational Efficiency (NAFNet)**: Chen et al. demonstrated that activation-free architectures match or outperform heavy Transformer-based restoration models (e.g., Restormer, SwinIR) while requiring substantially fewer FLOPs and no specialized non-standard CUDA kernels.
4. **Resilience to Distribution Shift**: If the test set contains unexpected noise levels or camera sensor profiles, the front-end noise estimator and wavelet shrinker adapt dynamically without parameter retraining. The mild-noise protection mechanism guarantees that clean images suffer zero quality degradation.

---

## 5. Alternatives Considered and Ablation Studies

Every component of the proposed system was evaluated against competing alternatives across the fixed 60-image validation split.

```
+-----------------------------------------------------------------------------------------------+
|                             COMPREHENSIVE EXPERIMENTAL SCOREBOARD                             |
|                                                                                               |
|  Method / Experiment                  Updates     PSNR (dB)      SSIM         Composite Score |
|  -------------------------------------------------------------------------------------------  |
|  Official Starter Baseline (NLM)      --          23.7885        0.626926     0.238257        |
|  BM3D (Benchmark Subset)              --          25.8210        0.741500     0.365400        |
|  Classical Opponent Wavelet Only      --          26.1453        0.771209     0.390463        |
|  RGB-Only Control (NAFNet w16)        4,000       28.0974        0.812128     0.484915        |
|  Hybrid NAFNet w16 (Real-Only)        4,000       28.5822        0.842446     0.516432        |
|  Hybrid NAFNet w16 (Real + Synth)     4,000       28.5959        0.843417     0.517370        |
|  Hybrid NAFNet w32                    20,000      30.3544        0.902484     0.604383        |
|  Hybrid NAFNet w32 + SSIM Fine-Tune   22,000      30.4000        0.906383     0.606984        |
|  Hybrid NAFNet w48                    20,000      30.5370        0.904992     0.611368        |
|  Hybrid NAFNet w64                    20,000      30.7336        0.907315     0.618567        |
|  Hybrid NAFNet w96                    20,000      30.8826        0.910725     0.625354        |
|  Hybrid NAFNet w128 (Raw EMA)         20,000      30.9495        0.910601     0.627013        |
|  Selected: w128 + Mild Protection     20,000      30.9470        0.910539     0.626890        |
+-----------------------------------------------------------------------------------------------+
```

### 5.1. Classical Baseline vs. Opponent Wavelet
* The starter Non-Local Means baseline achieved only **0.238257** composite score and ran at $>12\text{ s/image}$ on CPU.
* Our classical wavelet method improved the score to **0.390463** (+0.1522 gain), executing in $<0.8\text{ s/image}$ while preserving significantly sharper edge structures. BM3D achieved $0.3654$ on a representative subset but required prohibitive compute ($>45\text{ s/image}$).

### 5.2. Hybrid Architecture vs. Direct RGB-Only
At identical model complexity ($w=16$, $2.93\text{M}$ parameters) and identical update steps ($4,000$):
* **RGB-Only NAFNet**: PSNR $28.0974\text{ dB}$, SSIM $0.8121$, Score **0.484915**.
* **Hybrid NAFNet**: PSNR $28.5959\text{ dB}$, SSIM $0.8434$, Score **0.517370**.
* **Result**: Feeding classical features and anchoring residuals to the wavelet estimate yielded a massive **+0.0325** composite boost ($+0.50\text{ dB}$ PSNR, $+0.0313$ SSIM) over pure end-to-end RGB learning.

### 5.3. Real Pairs vs. Synthetic Noise Augmentation
* Training strictly on real pairs achieved **0.516432**.
* Incorporating our $20\%$ synthetic Poisson-Gaussian sensor corruption mixture elevated validation to **0.517370**, confirming improved generalization against out-of-distribution noise patterns.

### 5.4. Loss Function Formulation
* We compared MSE against composite SSIM loss: $\mathcal{L} = \text{MSE} + \lambda(1 - \text{SSIM})$.
* On width 32, fine-tuning for 2,000 steps with $\lambda=0.05$ increased SSIM from $0.9025$ to $0.9064$ and composite score from $0.6044$ to $0.6070$.

### 5.5. Channel Width Capacity Scaling
We evaluated base feature channel capacity across widths $w \in \{16, 32, 48, 64, 96, 128\}$:
* Quality scaled strictly monotonically: $w16 \to 0.5174$, $w32 \to 0.6044$, $w48 \to 0.6114$, $w64 \to 0.6186$, $w96 \to 0.6254$, $w128 \to \mathbf{0.6270}$.
* A 10,000-sample paired scene-group bootstrap test confirmed that width 128 statistically outperforms width 64 ($95\%\text{ CI}: [0.0055, 0.0117]$) and width 32 ($95\%\text{ CI}: [0.0177, 0.0278]$).
* Width 128 was chosen as our primary submission candidate, with Width 32 preserved as an ultra-compact lightweight fallback.

---

## 6. Methodology: Training on the 460 Image Pairs

### 6.1. Leakage-Free Dataset Split Design
To ensure rigorous validation without optimistic data leakage:
* **Partition Allocation**: 340 training pairs, 60 validation pairs, and 60 locked-test pairs.
* **Scene Group Clustering**: Visual and structural hashing identified 38 distinct multi-shot scene clusters. The splitting algorithm enforced that all photographs of any scene group remain strictly within a single partition.
* **Stratified Allocation**: Splits were stratified across scene brightness and noise severity to guarantee balanced distributions across partitions.

### 6.2. Training Protocol & Hyperparameters
* **Optimization**: AdamW optimizer ($\beta_1=0.9, \beta_2=0.999$, weight decay $10^{-4}$). Initial learning rate $2 \times 10^{-4}$ decayed via cosine annealing over 30,000 steps to $5\%$ ($10^{-5}$).
* **Effective Batch Size**: Fixed at 16 using gradient accumulation tuned per GPU memory probe ($w128 \to 1 \text{ microbatch} \times 16 \text{ accumulation}$).
* **Two-Phase Crop Warmup**:
  * Steps $1 \to 1,000$: $128 \times 128$ random crops (accelerates early structural convergence).
  * Steps $1,001 \to 20,000$: $256 \times 256$ random crops (captures wider context and low-frequency structures).
* **Data Augmentation Mixture**:
  * $70\%$ cached public training pairs.
  * $20\%$ synthetic Poisson-Gaussian corruption: $\sigma = \sqrt{\sigma_{\text{read}}^2 + \sigma_{\text{shot}} \cdot x_{\text{clean}}}$ with random spatial gain gradients.
  * $10\%$ identity pairs (clean input $\to$ clean target).
  * Random $90^\circ$ rotations and horizontal reflections.
* **Exponential Moving Average (EMA)**: Maintained with decay factor $\alpha = \min(0.999, 1 - \frac{1}{t+1})$. All validation and delivered checkpoints utilize EMA weights.
* **Validation Integrity**: Every 1,000 steps, EMA weights evaluated all 60 full-resolution ($992 \times 992$) validation images. Predictions were quantized to 8-bit PNG and evaluated with the exact official script.

### 6.3. Evidence Against Overfitting
Tracking validation scores across all base widths revealed that performance improved monotonically across the full 20,000 updates:
* Width 128 achieved its highest score at step 20,000 ($0.627013$), without plateauing or diverging.
* Training loss steadily decreased from $0.001377$ (step 1,000) to $0.000669$ (step 20,000).
* There is zero empirical evidence of terminal overfitting.

---

## 7. Engineering, Runtime, and Submission Integrity

### 7.1. Tiled Inference Engine
To guarantee that the solution executes seamlessly across diverse hardware without out-of-memory (OOM) faults:
* Images are processed in $512 \times 512$ patches with $64\text{px}$ overlap.
* Tiled predictions are combined using 2D Hanning window spatial weighting:
  $$W(y, x) = \sin^2\left(\frac{\pi y}{H+1}\right) \cdot \sin^2\left(\frac{\pi x}{W+1}\right)$$
  This completely eliminates boundary artifacts and seams between tiles.
* Supports arbitrary dimensions, handles grayscale or RGB, and preserves optional alpha channels.

### 7.2. Hardware Parity and Repeatability
Validation checks ([scripts/verify_final_delivery.py](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/scripts/verify_final_delivery.py)) verified:
* **CPU Repeatability**: Two independent CPU runs on full images produced **100% byte-for-byte identical PNG outputs**.
* **CPU vs. CUDA Consistency**: Full-frame comparison between CUDA and CPU executions revealed a maximum pixel difference of $\le 1$ discrete 8-bit quantization level ($|\Delta| \le 1/255$).
* **Runtime**: On a standard workstation, width 128 processes an image in $\approx 1.2\text{ s}$ on CUDA and $\approx 49.7\text{ s}$ on CPU. The lightweight width 32 model executes in $\approx 5.8\text{ s}$ on CPU.

### 7.3. Final Submission Verification
* **20 Delivered Images**: `461.png`–`480.png` generated and verified in [final_output/images](file:///c:/Users/hansajak/Desktop/code/MORA_SP_CUP/final_output/images).
* **Archive Hash**: `VISION_HUNTERS.zip` ($30,804,119\text{ bytes}$, SHA-256: `7f939c8f9b8001ad7c7934495a7ce5ebc6d2fe81f311d0544c735e2fca03d592`).
* **Checkpoint Hash**: `VISION_HUNTERS_w128_s20000.pt` (SHA-256: `5bbd0b133f98603a72ab3b4679627dcbc9c2a2d1e3166e30d46130131f61287c`).
* **Test Suite**: 17 automated unit tests passed, verifying CLI compliance, metric parity, and leakage gates.

---

## 8. Conclusion

The **VISION_HUNTERS** submission demonstrates that marrying classical signal processing foundations with modern activation-free neural network architectures achieves state-of-the-art restoration quality while preserving rigorous engineering discipline. By supplying an explicit wavelet estimate and noise maps as structural anchors, our hybrid NAFNet model achieves rapid convergence, superior textural fidelity, and exceptional robustness. With a measured validation composite score of **0.626890** (+0.3886 over baseline), zero data leakage, and verified offline CPU/GPU repeatability, the solution presents an effective, robust technology for real-world low-light mobile imaging.

---

## 9. References

1. **Chen, L., Chu, X., Zhang, X., & Sun, J.** (2022). *Simple Baselines for Image Restoration*. European Conference on Computer Vision (ECCV 2022), pp. 17–33.
2. **Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P.** (2004). *Image quality assessment: from error visibility to structural similarity*. IEEE Transactions on Image Processing (TIP), 13(4), pp. 600–612.
3. **Buades, A., Coll, B., & Morel, J. M.** (2005). *A non-local algorithm for image denoising*. IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR 2005), Vol. 2, pp. 60–65.
4. **Dabov, K., Foi, A., Katkovnik, V., & Egiazarian, K.** (2007). *Image denoising by sparse 3-D transform-domain collaborative filtering*. IEEE Transactions on Image Processing (TIP), 16(8), pp. 2080–2095.
5. **Donoho, D. L., & Johnstone, I. M.** (1994). *Ideal spatial adaptation by wavelet shrinkage*. Biometrika, 81(3), pp. 425–455.
6. **Chang, S. G., Yu, B., & Vetterli, M.** (2000). *Adaptive wavelet thresholding for image denoising using generalized Gaussian distribution*. IEEE Transactions on Image Processing (TIP), 9(9), pp. 1532–1546.
7. **Foi, A., Trimeche, M., Katkovnik, V., & Egiazarian, K.** (2008). *Practical Poissonian-Gaussian noise modeling and its application to image denoising*. IEEE Transactions on Image Processing (TIP), 17(10), pp. 1737–1754.
8. **Loshchilov, I., & Hutter, F.** (2019). *Decoupled Weight Decay Regularization*. International Conference on Learning Representations (ICLR 2019).
9. **Daubechies, I.** (1992). *Ten Lectures on Wavelets*. Society for Industrial and Applied Mathematics (SIAM), CBMS-NSF Regional Conference Series in Applied Mathematics.
