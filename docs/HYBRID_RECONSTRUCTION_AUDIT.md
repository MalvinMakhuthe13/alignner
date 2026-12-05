# Hybrid reconstruction engine — main-branch audit

Audit baseline: `main` at `50f7f0f41a6d75ee21c6c02ec9be22f3470641c9` (2026-12-05).

## What is present

- Incremental CPU Structure-from-Motion in `src/sfm.py`, with RootSIFT/SIFT matching, MAGSAC verification, tracks, PnP registration and Schur-complement bundle adjustment.
- Dense reconstruction in `src/dense.py`: stereo path plus plane-sweep multi-view depth, inverse-depth sampling, NCC confidence, multi-view fusion and optional plain-area filling.
- COLMAP export and a Brush-ready dense-cloud path.
- Gaussian construction in `src/splat_make.py`: point-neighbour normals, spacing-derived anisotropic discs, photo-sampled colour with a visibility test, and whole-scene floor/backdrop splats.
- CPU EWA-style rasterisation and PLY loading/scoring in `src/splat_eval.py`.
- CPU NumPy polishing in `src/splat_polish.py`: colour, opacity, scale, position and degree-1 view-dependent colour; adaptive splitting; Adam-like updates; learning-rate settling.
- Held-out scoring in `src/splat_eval.py`: every eighth image, PSNR, SSIM, covered-region PSNR and alpha coverage.

## Verified baseline evidence

The latest merged commit records the real cap capture results on seven held-out photos:
- Default whole-scene result: 19.58 dB / 0.542 SSIM at 480 px; 19.01 dB / 0.517 SSIM at 960 px.
- The 1,500-step, 960 px, higher-splitting experiment scored worse in PSNR (19.21 dB at 480 px; 18.23 dB at 960 px) despite a small SSIM increase at 960 px.
- The 1.5M-splat scoring memory failure motivated the current bounded-memory scoring path.

These are dataset-specific measurements, not a universal quality guarantee or proof of parity with other trainers.

## Main technical gaps found

1. **Training objective is colour-only L1.** The polish loop computes `sign(render-target)` and does not optimise a structural term. This underweights edge/texture alignment and directly matches the known softness complaint.
2. **The rasteriser/backward pass is CPU NumPy.** The README and UI explicitly describe CPU-only operation. There is no optional compute backend or device selection in the current polish API.
3. **Geometry is largely frozen after dense fusion.** The current position update moves splats in their own-size units using image-space alpha gradients, but there is no explicit depth/normal/surface-consistency regulariser in the splat objective. This risks trading geometry for view-specific colour fit.
4. **Dense depth confidence is heuristic.** Plane sweep uses fixed plane count, NCC thresholds, texture gating and a simple peak test. Confidence and uncertainty are not retained as first-class per-point attributes into splat initialisation.
5. **Whole-scene completion is a rendering aid, not recovered geometry.** The floor plane and distant backdrop fill pixels; the backdrop is not a metrically correct room reconstruction away from the capture path.
6. **Evaluation needs stronger controls.** The every-eighth-view split is useful but can be biased by capture order. Current aggregate PSNR/SSIM/coverage should be supplemented by per-view distributions, crop/foreground/object-region metrics and geometry checks where ground truth exists.

## First implementation slice on this branch

- Keep the tested NumPy rasteriser and analytic parameter gradients as the CPU reference.
- Add an optional PyTorch image-space objective: blended L1 + D-SSIM, with autograd producing the image gradient that chains into the existing analytic splat gradients. Select CUDA when available, otherwise Torch CPU; fall back to NumPy L1 when Torch is absent.
- Add tests for exact L1 behaviour, finite structural gradients, edge sensitivity and invalid inputs.
- Preserve held-out photos; never use evaluation views for optimisation.
- Next slices: surface-aware geometry regularisation, confidence-aware initialisation/pruning, capture-order-robust evaluation, and a true GPU rasterisation/training backend only after profiling and numerical parity tests.

## Scope and safeguards

This is an additive hybrid path. CPU-only installs remain supported. No required Torch dependency is added to the default requirements. No change is made to `main`; all work remains on `feat/hybrid-photo-finish-engine`. No merge is authorised.
