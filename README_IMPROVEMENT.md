# Compact-3DGS Improvement Branch

This repository is based on Compact-3DGS. The project uses the original training pipeline as the baseline and adds two method-level changes for controlled experiments on the same scenes and settings.

## Paper And Assignment Fit

- Paper: Compact 3D Gaussian Representation for Radiance Field.
- Venue/date: CVPR 2024, after January 2024.
- Area: 3D Gaussian Splatting compression, inside the NeRF/3DGS scope.
- Code: open-source Compact-3DGS repository with runnable CUDA extensions.
- Selected scenes: `E:\Zuoye\data\lego` and `E:\Zuoye\data\chair`, converted from Synthetic_NeRF NSVF format to NeRF-Blender format.

This satisfies the assignment scope: post-2024 paper, 3DGS system, runnable code, at least two scenes, and method-level source-code modification instead of pure hyperparameter tuning.

## Improvements

### 1. Adaptive Mask Sparsity

Flag: `--adaptive_mask`

Original Compact-3DGS applies the same sparsity pressure to all Gaussian masks. This can over-prune Gaussians in high-gradient regions such as object boundaries and thin structures. The improvement tracks an exponential moving average of each Gaussian's position-gradient norm and applies weaker sparsity pressure to high-gradient Gaussians.

Falsifiable hypothesis: if mask sparsity is weighted by per-Gaussian gradient saliency, then PSNR/SSIM should improve at similar compression, especially on boundary-heavy scenes.

### 2. Gradient-Preserved Mask Pruning

Flag: `--gradient_preserve`

During mask pruning, this change prevents the top-gradient Gaussians from being removed even if their learned mask is temporarily low. This directly modifies the pruning mechanism and is independent from the loss weighting above.

Falsifiable hypothesis: if pruning preserves the top-gradient Gaussians, then LPIPS should decrease and boundary artifacts should be reduced, but storage may increase slightly.

## Environment

Verified local environment:

```text
Python: 3.10.20
CUDA Toolkit: 11.8
PyTorch: 2.1.2+cu118
GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB
tinycudann: 2.0
```

If `tinycudann` must be rebuilt, use the local clone:

```bat
conda activate gsplat
set TCNN_CUDA_ARCHITECTURES=89
pip install E:\Zuoye\tiny-cuda-nn\bindings\torch --no-build-isolation --no-deps
```

After installing `tiny-cuda-nn`, verify:

```bat
F:\Anaconda\envs\gsplat\python.exe E:\Zuoye\Compact-3DGS\check_env.py
```

## Training Commands

The baseline is the original Compact-3DGS method. The new flags are disabled by default, so the baseline command below runs the original pruning and mask loss. The Pillow and rasterizer edits are compatibility fixes only and are not part of the proposed method.

Run the original baseline on both scenes:

```bat
cd /d E:\Zuoye\Compact-3DGS
F:\Anaconda\envs\gsplat\python.exe run_training.py --iters 30000 --method baseline
```

Run Improvement 1, Adaptive Mask:

```bat
cd /d E:\Zuoye\Compact-3DGS
F:\Anaconda\envs\gsplat\python.exe run_training.py --iters 30000 --method adaptive
```

Run Improvement 2, Adaptive Mask + Gradient-Preserved Pruning:

```bat
cd /d E:\Zuoye\Compact-3DGS
F:\Anaconda\envs\gsplat\python.exe run_training.py --iters 30000 --method adaptive_preserve
```

Run all controlled experiments in one command:

```bat
cd /d E:\Zuoye\Compact-3DGS
F:\Anaconda\envs\gsplat\python.exe run_training.py --iters 30000
```

The script runs:

- Lego baseline
- Chair baseline
- Lego adaptive mask
- Chair adaptive mask
- Lego adaptive mask + gradient-preserved pruning
- Chair adaptive mask + gradient-preserved pruning

For quick environment smoke tests, reduce the training budget:

```bat
F:\Anaconda\envs\gsplat\python.exe run_training.py --iters 10000
```

## Modified Files

| File | Change |
| --- | --- |
| `arguments/__init__.py` | Adds `--adaptive_mask`, `--ema_window`, `--gradient_preserve`, `--preserve_grad_quantile`. |
| `scene/gaussian_model.py` | Adds gradient EMA tracking, adaptive mask loss, and gradient-preserved pruning. |
| `train.py` | Calls the new loss/pruning logic while preserving baseline behavior when flags are absent. |
| `scene/dataset_readers.py` | Uses `np.uint8` for Blender image loading to match current Pillow behavior. |
| `gaussian_renderer/__init__.py` | Adds compatibility with the installed rasterizer API. |
| `train_all.bat` | Runs fair baseline/improvement/ablation experiments on the same scenes. |
| `run_training.py` | Preferred one-command GPU training entry point. |

## Logs And Metrics

Training outputs are written to:

```text
E:\Zuoye\Compact-3DGS\output
```

Result directories:

```text
output\lego_baseline
output\chair_baseline
output\lego_adaptive
output\chair_adaptive
output\lego_adaptive_preserve
output\chair_adaptive_preserve
```

Each result directory contains:

- `results.json`: aggregate PSNR, SSIM, and LPIPS.
- `per_view.json`: per-view metrics.
- `storage`: compressed model storage breakdown.
- `test\ours_30000\renders`: rendered test PNGs.
- `test\ours_30000\gt`: ground-truth PNGs.

After training, run:

```bat
cd /d E:\Zuoye\Compact-3DGS
set TORCH_HOME=E:\Zuoye\.cache\torch
F:\Anaconda\envs\gsplat\python.exe metrics.py -m output\lego_baseline output\chair_baseline output\lego_adaptive output\chair_adaptive output\lego_adaptive_preserve output\chair_adaptive_preserve
```

Measured 30,000-iteration results:

| Scene | Method | PSNR | SSIM | LPIPS | Storage (MB) |
| --- | --- | ---: | ---: | ---: | ---: |
| lego | Baseline | 32.342 | 0.9710 | 0.0283 | 25.634 |
| lego | Adaptive Mask | 32.312 | 0.9709 | 0.0291 | 25.629 |
| lego | Adaptive + Preserve | 32.388 | 0.9718 | 0.0277 | 25.639 |
| chair | Baseline | 32.728 | 0.9699 | 0.0389 | 25.318 |
| chair | Adaptive Mask | 33.127 | 0.9727 | 0.0352 | 25.328 |
| chair | Adaptive + Preserve | 32.857 | 0.9705 | 0.0377 | 25.321 |

Summary: Adaptive Mask improves `chair` but not `lego`. Adaptive + Preserve improves `lego`, but on `chair` it is weaker than Adaptive Mask alone. Therefore, the proposed mechanisms are partially supported, not universally successful.

Approximate efficiency results:

| Method | Scene | Train Time (min) | Render FPS | VRAM |
| --- | --- | ---: | ---: | --- |
| Baseline | lego | 9.06 | 44.26 | <= 8 GB |
| Baseline | chair | 8.42 | 51.63 | <= 8 GB |
| Adaptive Mask | lego | 8.91 | 42.74 | <= 8 GB |
| Adaptive Mask | chair | 7.97 | 50.52 | <= 8 GB |
| Adaptive + Preserve | lego | 9.25 | 50.52 | <= 8 GB |
| Adaptive + Preserve | chair | 7.82 | 60.04 | <= 8 GB |

Training time and render FPS are approximated from output file timestamps. Exact peak VRAM was not logged during the long runs; all runs completed on an RTX 4060 Laptop GPU with 8 GB VRAM at `-r 2`.
