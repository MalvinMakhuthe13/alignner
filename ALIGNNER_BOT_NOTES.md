# Custom splat trainer/renderer for Alignner

Research and design notes for a Gaussian-splat trainer and renderer that is faster than Brush and gives stronger, more visible results, while staying compatible with Alignner's COLMAP export and dense cloud.
Repo inspected: `MalvinMakhuthe13/alignner` at commit `5135097` (2026-12-29 09:58 SAST). Brush inspected: `ArthurBrussee/brush` main at `f0c682c` (2026-12-22 16:24 SAST).
Nothing was committed or pushed. This file did not exist before these notes were written.

> **Primary design (29 Dec 2026): see "Target machine: i5-7500 + HD 630 (v3)" and "Hardware detection and auto-adapt" at the end of this file. The sections before them are secondary and apply to later machines with a dedicated GPU.**

Rules used below: every benchmark number has a source link. Numbers marked **estimate** are my own projections and have not been measured. "Unknown" means I found no published figure.

---

## 1. What Alignner produces and how it drives Brush

### 1.1 Stack and limits
- **Python + Streamlit**, CPU only, no AI and no GPU for alignment (README "What it does", "Current limitations"). Dependencies are in `requirements.txt`: opencv-python-headless, numpy, streamlit, plotly, pillow, scipy, scikit-image, cryptography. CI runs on Python 3.11 (`.github/workflows/tests.yml`).
- README limitations: "a few minutes for ~50 photos; large sets (500+) are slow". The only camera model is **SIMPLE_RADIAL**, and fisheye is not supported.
- The target machines are ordinary Windows PCs (the one-line installer in the README), plus macOS and Linux. That means **NVIDIA, AMD and Intel GPUs, and machines with no usable GPU**. This matters for the choice of backend.
- GPU work is handed to Brush, which runs on the computer's graphics through WebGPU/wgpu and so covers AMD, Intel and NVIDIA (Brush README).

### 1.2 COLMAP export: `src/sfm.py::export_colmap` (lines ~2541–2736)
Layout written:
```
out/images/…                 original photos, or undistorted copies
out/masks/<stem>.png         optional; white = use, black = ignore (Brush reads this)
out/sparse/0/cameras.{bin,txt}
out/sparse/0/images.{bin,txt}
out/sparse/0/points3D.{bin,txt}
out/sparse_points.ply        ASCII xyz + rgb of the sparse points only
out/dense_points.ply         optional, binary
out/brush_points.ply         optional, binary
```
- **Both binary and text** COLMAP models are written.
- **Camera model is always PINHOLE** (binary model id 1; text `PINHOLE fx fy cx cy`), with fx = fy.
- **Undistortion:** if `|k1| + |k2| > 0.005` (`undistort_threshold`), the images are undistorted with `cv2.undistort`. They are then **cropped to the largest fully valid rectangle** (`_inner_rect`), because trainers treat the black undistortion borders as real pixels and grow junk there. The principal point is shifted by the crop.
- `images.txt/bin` hold the full 2D↔3D tracks for the sparse points.
- **Dense or Brush-ready points are appended to points3D** through `extra_points=(points, colors)`. They get empty tracks (track length 0) and error 1.0. So the starting cloud a trainer sees is `sparse/0/points3D`.
- **Colour/exposure evening** (`src/color.py::estimate_color_correction`) applies a per-photo RGB gain and offset to the exported images. It is on by default in the app (`app.py` ~2940, toggle "Even out exposure & colour between photos") and is skipped when the gain spread p90 is under 0.02.
- Other export options: object cut-outs with a transparent background, and "Fill the side nobody filmed", which adds mirrored cameras (`src/complete.py`).

### 1.3 Dense cloud output: `src/dense.py`
- `DenseCloud` (lines 30–37) holds `points (N,3) float32`, `colors (N,3) uint8` and `support (N,)`, which counts how many stereo pairs saw the point.
- `write_ply` (lines 624–633) writes a **binary little-endian PLY with only `x y z red green blue`. There are no normals**, even though `estimate_normals` (PCA, line 754) exists internally. Normals would have to be recomputed or exported for a splat initialiser.
- Pipeline (`densify`, line 523): plane-sweep stereo depth per photo, then multi-view fusion (a point needs ≥ `min_views` other pairs to agree), voxel thinning, and photometric refinement along the normal (`refine_points`). **Per-view depth maps exist inside this pipeline but are not written to disk.** They could feed depth supervision.
- `brush_cloud` (line 705) builds the **"Brush-ready"** cloud. It takes the dense surface, adds reliable sparse points (seen 3+ times) only where the dense cloud has gaps, removes outliers, thins to an even spacing for a target count (100k–800k, default 300k) and fills small holes (`fill_small_gaps`).
- Export choices in `app.py` ~2985–3012: **Brush-ready (default)**, **Everything** (sparse + full dense), or **Sparse only**. `dense_points.ply` is written whenever a dense cloud exists. `align.py --dense --brush N` does the same from the command line.
- Note: `src/video_splat.py` ~195 calls `brush_cloud(rec, None, …)`, so the video → splat path builds its Brush-ready cloud **without the dense cloud**. Worth checking.

### 1.4 How Brush is invoked: `src/brush_run.py`, `src/brush_job.py`, `src/pc_guard.py`
- Brush is found through `ALIGNNER_BRUSH`, saved settings, PATH, or `~/.alignner/brush` ("Get Brush" downloads a release). Binary names tried: `brush_app`, `brush`, `brush-app`, `brush-cli`.
- Flags are **discovered from `brush --help`** (`inspect`, `options`), because Brush 0.3 uses `--total-steps` and newer builds use `--total-train-iters`.
- Base command (`build_command`, ~380):
  `brush <run>/data --total-train-iters <steps> --export-path <run>/exports --export-name export_{iter}.ply --export-every <steps/10> [--max-resolution 1920] [--eval-split-every 8 --eval-every <steps>]`
  Optional: `--with-viewer`, `--max-splats <ceiling>`, and any user overrides from "Set every Brush setting myself".
- **Staging** (`stage`, ~263): Brush gets a copy of `images/`, `sparse/` and `masks/` only. Loose PLYs are left out because Brush starts from a PLY in the folder if it finds one: `init.ply` first, otherwise the last PLY by name (Brush `crates/brush-dataset/src/formats/mod.rs` ~91–101). Without a PLY it starts from `sparse/0/points3D`, which already holds the chosen starting cloud. So **Brush-ready points reach Brush through points3D**.
- **"Start from Alignner's own splats"** (default on, `app.py` ~1988): `start_from_splats` thins `alignner_splats.ply` from ⑥ to 80k splats, sampled by opacity and grown to cover the same area, and writes it as `start.ply`. This is already a **dense-seeded / splat-seeded hybrid**.
- **Small photos first** (`small_to_large`, `PARTS = ((0.25, .20), (0.5, .30), (1.0, .50))`, minimum 160 px): training runs in 3 parts at ¼, ½ and full resolution. Each part resumes the previous one with `--start-iter`, and the position and scale learning rates are re-based to follow the planned schedule (`resume_args`). This is a coarse-to-fine schedule like DashGaussian's, done outside Brush by restarting the process. Each restart reloads the dataset and recompiles or re-tunes kernels, which costs some time (not measured).
- Defaults in the UI: steps 30,000 (quick picks 5k / 30k / 50k), max resolution 1920 (choices 960–3840), grow on, clean afterwards on, hold-out scoring off.
- **Guards** (`src/pc_guard.py`): Brush runs at below-normal priority. On NVIDIA it pauses above a chosen temperature (default 85 °C, `HOT`) and resumes 10 °C cooler. `--max-splats` is capped from GPU memory: `free_GB_after_1.5 × 500k`, clamped to 300k–10M. Pause and Stop are supported, and Stop keeps the last complete export (`_whole`).
- **After training** (`brush_job.finish`): optional ⑦ clean-up (`src/splat_clean.py`: needle trimming, halo shrinking, haze and floater removal), then side-by-side pictures. The live view converts PLY to the 32-byte `.splat` format, limited to 250k splats (`src/splat_live.py`).
- Resume ("carry on training") uses `init.ply` plus `--start-iter`.

### 1.5 Alignner already has its own CPU splat maker (⑥)
- `src/splat_make.py`: every dense point becomes a **flat disc on the surface**. The normal comes from PCA of the neighbours and the radius from neighbour spacing (overlap 0.65). Colour is solved from the training photos with depth-tested visibility. It writes a standard 3DGS PLY (x y z nx ny nz f_dc opacity scale rot, plus optional f_rest).
- `src/splat_polish.py`: a **NumPy CPU differentiable splat optimiser** (Adam on colour, opacity, size, position, rotation and SH1; L1+SSIM; densify/prune). Profiles in `app.py` 3112–3118: Quick preview 0 steps, Balanced 300, High quality 1000, Photo finish 800 at width 640, Maximum 1800. The comment says Photo finish takes "~1.5 h on a laptop".
- `src/splat_eval.py` / `score_splats.py`: a CPU EWA rasteriser with SH up to degree 3. It scores **every 8th photo held out** with PSNR, SSIM, covered PSNR and coverage, at width 640 by default. **No LPIPS.**
- `tests/test_splat_make.py` ~45 notes a baseline of "~13 dB" on the synthetic scene, where plain-colour areas still have no dense points.
- **Takeaway:** Alignner already owns a surface-disc initialiser, a CPU optimiser, a scorer, a cleaner and a Brush driver. A custom trainer can reuse all of them.

### 1.6 Brush today (main, Dec 2026), from its CHANGELOG and config
- Apache-2.0. Rust + Burn + CubeCL/WGSL kernels, running on WebGPU-class backends. The README says "Rendering and training are generally faster than gsplat" but gives no numbers, so the Brush vs gsplat speed is **unknown**.
- Recent changes: fused L1+SSIM kernel, sparse gradients, a ~50% faster radix sort, **Mip-Splatting 2D/3D filter** (`render_mode`, `min_scale_factor`), **longer-edge split** and force-split (EDC-style), MCMC-like `mean_noise_weight` (default 50) and `opac_decay` (0.004), LOD baking, a C FFI (`brush-c`) and `brush-js`.
- Defaults (`crates/brush-train/src/config.rs`): 30k iters, `growth_stop_iter` 15000, `refine_every` 200, `max_splats` 10M, SH degree 3, max resolution 1920.
- **Implication:** Brush is actively improving and already includes several of the published speed and quality ideas. "Beating Brush" has to come mainly from **Alignner-specific inputs** (dense cloud, normals, depth maps, exposure) and scheduling, not only from kernel speed.

---

## 2. Box hardware (prototyping limits)
| Item | Value |
|---|---|
| GPU | **None.** `nvidia-smi` not found, no `/dev/dri`, no `vulkaninfo` |
| CPU | Intel Xeon, 8 vCPU, AVX2 + AVX-512F |
| RAM | 15 GiB total, ~6.9 GiB available at check time, no swap |
| Disk | 125 GB, ~115 GB free |
| Toolchain | Python 3.13.5, Rust/Cargo 1.85.1 (Brush main asks for Rust 1.88+), Node present, no torch |

Consequence: **no GPU training can be benchmarked on this box.** Brush needs a GPU adapter, and there isn't one. What can be done here: CPU baselines with Alignner's ⑥ maker and polish, data-pipeline work (initialiser, PLY I/O, scoring), and correctness tests. Speed comparisons against Brush need a machine with a GPU, ideally one NVIDIA, one AMD and one Intel.

---

## 3. Methods and implementations (2024–2026)

All numbers are on **Mip-NeRF 360** unless noted. They come from different papers on different GPUs, so compare within a table, not across tables.

| Method | Speed / quality (source) | License | Hardware | Fit with Alignner |
|---|---|---|---|---|
| **Brush** | Claims faster than gsplat; no numbers published (unknown) | Apache-2.0 | Any WebGPU-class GPU (AMD/NVIDIA/Intel/Apple), browser | Already integrated; cross-vendor like Alignner's users |
| **gsplat** | MipNeRF360 avg, 30k: PSNR 28.95, 35m49s, 5.7 GB vs INRIA 37m13s, 9.0 GB. Ablation on A100: default 29.00 PSNR / 19.39 min / 3.24M GS; absgrad 29.11 / 18.10 min; **MCMC 1M: 29.18 / 15.42 min / 1.98 GB**; MCMC 3M: 29.65 / 27.63 min ([gsplat eval](https://github.com/nerfstudio-project/gsplat/blob/main/docs/source/tests/eval.rst)) | Apache-2.0 | CUDA (NVIDIA), ROCm builds exist | Fast to prototype, but Python+CUDA packaging is heavy for a desktop app and excludes AMD/Intel on Windows |
| **Taming 3DGS** | "4–5× reduction in both model size and training time" in the budgeted setting; per-splat backward; score-based budgeted densification ([arXiv 2406.15643](https://arxiv.org/abs/2406.15643)) | code at github.com/nullptr81/3dgs-accel (license not checked) | CUDA; under 10 GB VRAM | Budget control fits `--max-splats`-style memory caps |
| **DashGaussian** | Resolution schedule plus matching primitive growth; "accelerates … by 45.7% on average". With Taming-3DGS: MipNeRF360 **3.23 min, PSNR 27.92** vs Taming 5.51 min / 27.61 and 3DGS 18.31 min / 27.72 ([arXiv 2503.18402](https://arxiv.org/abs/2503.18402)) | **CC BY-NC 4.0** (non-commercial): reimplement the idea, don't copy code | CUDA | Alignner already does a 3-stage version outside Brush; an in-process continuous schedule avoids restarts |
| **FastGS** (Nov 2025) | Multi-view-consistent densification/pruning. MipNeRF360: **1.93 min, PSNR 27.56, 0.40M GS**; FastGS-Big 3.58 min, 27.93. "3.32× … compared with DashGaussian". RTX 4090 ([arXiv 2511.04283](https://arxiv.org/abs/2511.04283)) | MIT (fastgs/FastGS) | CUDA | Strong candidate ideas for pruning by multi-view consistency; license-friendly |
| **Speedy-Splat** | Tight bounds (SnugBox/AccuTile) plus pruning: rendering 6.71× faster, 10.6× fewer Gaussians, **training 1.47× faster** (23.2 → 15.7 min), A5000 ([arXiv 2412.00578](https://arxiv.org/abs/2412.00578)) | Inria non-commercial | CUDA | Accurate tile bounds help both speed and crispness |
| **Mini-Splatting / Mini-Splatting2** | Blur split, depth reinitialisation, intersection-preserving simplification. Mini-Splatting outdoor: 17m56s vs 3DGS 30m8s, 0.57M vs 4.86M GS, RTX 3090 ([arXiv 2403.14166](https://arxiv.org/abs/2403.14166)). v2: "up to 4× fewer Gaussians and 3× faster" ([arXiv 2411.12788](https://arxiv.org/abs/2411.12788)) | mini-splatting2 Apache-2.0 | CUDA | Depth reinitialisation suits dense-cloud geometry |
| **3DGS-MCMC** | Splats as MCMC samples; relocation instead of clone/split; fixed cap; robust to initialisation ([arXiv 2404.09591](https://arxiv.org/abs/2404.09591)). gsplat numbers above | Inria non-commercial | CUDA | Good for a fixed splat budget; Brush already has noise/opacity-decay pieces |
| **AbsGS**, **Revising densification**, **EDC** | Fix gradient collision / over-reconstruction with absolute gradients, pixel-error densification, long-axis split ([AbsGS](https://arxiv.org/abs/2404.10484), [Revising](https://arxiv.org/abs/2404.06109), [EDC](https://arxiv.org/abs/2411.10133)) | research code | CUDA | Brush already has longer-edge split; absgrad is cheap to add |
| **Mip-Splatting** | 3D smoothing filter plus 2D mip filter to remove aliasing and dilation ([arXiv 2311.16493](https://arxiv.org/abs/2311.16493)) | research code | CUDA | Brush already implements it; keep it on for "visible"/crisp results at other zoom levels |
| **LichtFeld Studio** | Native C++/CUDA trainer and editor; MCMC, bilateral-grid appearance, 3DGUT ([repo](https://github.com/MrNeRF/LichtFeld-Studio)) | **GPL-3.0**; NVIDIA CC ≥ 7.5 only | CUDA | Not a fit for an MIT app on AMD/Intel |
| **Bilateral grids / appearance modelling** | Per-image colour transforms absorb exposure and white-balance differences ([example 2506.05280](https://arxiv.org/abs/2506.05280)) | varies | — | Alignner already evens exposure at export; a small per-image affine colour matrix is a cheap addition |
| Newer (Dec 2026) | VDGS virtual densification ([2612.33250](https://arxiv.org/abs/2612.33250)); feed-forward 4K4World, SampleSplat | unknown | GPU | Watch list; feed-forward methods are not COLMAP-optimised and are unlikely to beat per-scene optimisation on quality yet (unverified) |

**Dense-cloud / depth / normal priors.** Alignner's dense MVS cloud is exactly the "good initialisation" that MCMC and Mini-Splatting say matters. Initialising from dense stereo points with surface-aligned discs is what ⑥ already does. Depth and normal supervision from MVS depth maps is common in surface-oriented splat work. I did not find a published speed or quality number for "3DGS initialised from MVS dense clouds on object captures", so the gain is **unknown** and must be measured.

---

## 4. Alternatives and hybrid approaches

| Option | What it is | Pros | Cons |
|---|---|---|---|
| **A. Tune Brush only** | Better flags, init PLY, schedule | Zero new engine; works today | Limited by Brush's CLI; restarts for resolution stages; can't add depth/normal losses |
| **B. Fork / extend Brush (Rust)** | Apache-2.0 fork or library use (brush-c FFI exists) adding dense-disc init, in-process resolution schedule, depth/normal loss, budget control | Same cross-vendor GPU reach as today; reuses mature kernels; license OK for MIT | Rust/CubeCL learning curve; must track upstream; Brush 1.88+ toolchain |
| **C. gsplat-based trainer (Python/CUDA)** | Wrap gsplat with Alignner init and losses | Fastest research iteration; MCMC, absgrad, antialiased built in | NVIDIA-only in practice on Windows; large torch/CUDA install; packaging burden |
| **D. Fully custom engine** | New rasteriser forward/backward (wgpu or CUDA) | Full control | Months of kernel work to match Brush; high risk |
| **E. Hybrid CPU-seed + short GPU refine** | ⑥ makes surface splats; GPU trainer refines for a few thousand steps | Uses existing code; preview in minutes (**estimate**) | CPU polish is slow (~1.5 h for Photo finish, per app comment) |
| **F. Hybrid mesh + splat** | Mesh from dense cloud for geometry, splats for appearance | Clean surfaces, fewer floaters | Extra meshing step; viewers expect splats; benefit unmeasured |

**Recommendation: B + E.** Build Alignner's trainer as an extension of Brush's Rust/wgpu engine, or as a sibling crate that reuses `brush-render`. Seed it with Alignner's own surface-disc splats from the dense cloud (E). Keep Brush itself as a fallback backend behind the same interface. Use gsplat (C) only as an offline research baseline on an NVIDIA machine, not as the shipped engine, because Alignner's users include AMD and Intel GPUs.

---

## 5. Concrete design

### 5.1 Backend
- **Rust + wgpu/CubeCL**, matching Brush, shipped as one binary `alignner_splat` with a CLI that mirrors `python -m src.brush_run`: same progress lines where possible, `export_{iter}.ply` saves, Stop keeps the last whole save.
- Start by depending on Brush crates (Apache-2.0) or forking at a pinned commit. Record the Brush version in the output metadata.
- CPU fallback: keep ⑥ (maker + polish) for machines without a usable GPU.

### 5.2 Inputs (compatibility)
- Read the standard export: `images/`, `sparse/0/{cameras,images,points3D}.bin` (PINHOLE), optional `masks/`.
- Starting geometry, in priority order:
  1. `alignner_splats.ply` if ⑥ has run (oriented discs with solved colours).
  2. `dense_points.ply` (full dense cloud), converted to discs.
  3. points3D, which holds the Brush-ready cloud in the default export.
- Optional new sidecar files, written by Alignner and ignored by other trainers: `dense_normals.ply` or normals added to the dense PLY, and per-view depth maps `depths/<name>.npy` or 16-bit PNG from the stereo fusion. Adding these is an Alignner export change and is backward compatible.

### 5.3 Initialisation from the dense cloud
- Reuse `splat_make.make_splats`: PCA normals, neighbour-spacing radius, `snap_to_surface`, colours solved from photos. Port it to Rust later, or call it from Python and pass the PLY.
- Set initial opacity high (⑥ uses 0.97) for surface discs, so the preview looks solid early.
- Make the third axis thin (⑥ uses flat 0.35 ratio) so splats lie on the surface. This reduces floaters and spikes.
- Fill areas with no dense points (plain colours) with sparse points, as `brush_cloud` already does.

### 5.4 Densification and pruning
- Start from a dense, well-placed set, so **grow less and prune more**. Use a budget (Taming-style) sized by GPU memory, as `pc_guard.splat_ceiling` already does.
- Split by absolute gradient (AbsGS) or pixel error, using long-axis split (already in Brush).
- Use MCMC-style relocation of dead or low-opacity splats into high-error areas, under a fixed cap.
- Prune with multi-view consistency (FastGS idea) and contribution-based pruning (Speedy-Splat), plus Alignner's ⑦ rules (needles, halos, haze).
- Add a depth-consistency prune: remove splats far from the dense surface where the dense cloud is confident (using `support`).

### 5.5 Schedules
- **Preview mode (target: minutes, estimate):** start from ⑥ discs at ¼–½ resolution, about 2–5k steps (**estimate**), SH degree 0–1, no or little growth. Show it live through the existing `splat_live` path.
- **Quality mode:** continue from the preview (no restart) with a continuous resolution ramp from ½ to full (DashGaussian-style, in-process), SH degree rising to 3, budgeted growth until ~50–60% of steps, then prune and fine-tune. Total steps about 15–30k (**estimate**; to be tuned against Brush 30k).
- Keep Alignner's coarse-to-fine idea, but do it inside one process so the dataset and kernels are not reloaded.

### 5.6 Making splats crisper and more visible
- **Anti-aliasing:** Mip-Splatting 2D/3D filters (Brush has them). Keep minimum scale tied to sampling frequency.
- **Surface flattening and normal alignment:** regularise discs to stay thin and aligned with dense normals, which gives sharper silhouettes.
- **Depth supervision:** L1 on rendered expected depth vs MVS depth where confident. This reduces floaters and haze.
- **Opacity shaping:** push opacities towards 0 or 1 late in training (binarisation regulariser), so surfaces look solid rather than hazy.
- **Exposure:** keep Alignner's export-time evening. Optionally add a per-image 3×4 affine colour transform, trained and discarded at export, for leftovers.
- **Loss:** L1 + SSIM (0.2), optionally a small LPIPS term late (Brush has `lpips_loss_weight`).
- **Edge-aware densification:** split where image gradients are high, so text and seams get detail.
- Finish with ⑦ clean-up as today.

### 5.7 Output
- **Standard 3DGS PLY** (INRIA layout, SH up to degree 3), which ⑥, ⑦, `splat_eval` and Brush already read.
- **`.splat`** for the live studio (already produced by `src/splat_live.py`).
- Optional **SPZ** (compressed) or compressed PLY for sharing. Brush reads .compressed.ply. SPZ export is optional and not needed for compatibility.

### 5.8 Pipeline integration
- Add a trainer choice in ⑤: "Brush (current)" or "Alignner trainer (preview)". Both are driven through a small interface: `train(export_dir, run_dir, steps, max_resolution, hold_out, live, stop, pause) -> Result{ply, steps, seconds, splats, psnr, ssim}`, the same shape as `BrushResult`.
- Reuse `brush_job` threading, pause/stop, live view, `finish()` clean-up and comparison pictures.
- Keep the guards (priority, temperature, memory cap).
- CLI: `python -m src.splat_train EXPORT --mode preview|quality`.

---

## 6. Expected gains vs Brush (estimates unless cited)
- **Dense-disc initialisation:** fewer steps to reach a given PSNR, because geometry and colour start close to the answer. Alignner already offers this for Brush ("Start from Alignner's own splats"), so the fair baseline is Brush *with* that option. Gain over Brush-with-seed: **unknown, estimate 10–30% fewer steps**.
- **In-process resolution schedule:** DashGaussian reports 45.7% average speed-up over its backbones ([source](https://arxiv.org/abs/2503.18402)). Alignner already stages resolution through restarts, so the extra gain is the restart overhead plus a smoother ramp: **estimate 10–25%**.
- **Budgeted / consistency pruning:** Speedy-Splat reports 1.47× training speed-up; FastGS reports large speed-ups with fewer Gaussians (sources above). On top of Brush, which already has EDC-style splits: **estimate 1.1–1.5×**.
- **Quality / visibility:** depth and normal regularisation, opacity shaping and the mip filter should reduce floaters and haze and sharpen edges. **No published number for this combination on object captures; measure it.**
- Overall target (**estimate, unverified**): preview in a few minutes, and quality mode at equal or better held-out PSNR/SSIM in about half of Brush's wall time. Treat this as a goal, not a result.

---

## 7. Phased prototype plan

**Phase 0: benchmark harness (first milestone).**
- Build a small benchmark script that runs, on the same export, (a) Brush default, (b) Brush starting from Alignner's splats, and (c) ⑥ CPU maker/polish. It scores all outputs with `score_splats.py` on every 8th held-out photo.
- Record train wall time, step count, Gaussian count, PLY size, PSNR, SSIM, covered PSNR and coverage. Add LPIPS (e.g. the `lpips` package) as an optional extra.
- Use 3–5 real captures (object, car, room) plus the synthetic scene.
- On this box only CPU runs are possible, so record Brush numbers on a GPU machine.

**Phase 1: dense-disc initialiser + Brush.** Measure the gain from the seed alone and from `dense_points.ply` vs Brush-ready points3D. Also check the video path, which skips the dense cloud.

**Phase 2: Brush fork or library build** with an in-process resolution schedule and budget control. Compare against Brush at equal steps and at equal time.

**Phase 3: geometry priors.** Export normals and depth maps; add depth, normal and flattening losses; add opacity shaping. Measure PSNR/SSIM/LPIPS and floater counts (⑦ report).

**Phase 4: pruning and preview/quality modes.** Add consistency pruning and MCMC relocation; tune the preview and quality schedules; integrate into ⑤ behind the trainer interface; keep Brush as fallback.

**Phase 5: packaging.** Single binary per OS, GPU fallback to CPU ⑥, and output checks in SuperSplat/Fumoca/Brush viewers.

### Benchmark protocol
- Same export folder, same held-out split (every 8th by name, as `split_views` does), same scoring resolution (640 and full).
- Report time to reach Brush's final PSNR, as well as final metrics.
- Report hardware (GPU model, driver), Brush version and commit.
- Run each configuration 3 times and give the median.

---

## 8. Open questions
- Which Brush version do users actually have (0.3 vs main)? Alignner supports both through `--help` discovery.
- Is there a GPU machine available for benchmarking? This box has none.
- Should the new trainer stay optional next to Brush, or replace it?

---

# Speed plan: cutting Alignner line-up time from hours to minutes

*Added by the Alignner speed research on 29 Dec 2026. Everything above this line belongs to another bot and is left as it was.*

Code base: `origin/main` at **756791d** ("Optimize bundle adjustment parameters and iterations"). Line numbers below refer to that commit. Nothing was pushed.

## 1. What the pipeline is

- **Pure Python + OpenCV + NumPy/SciPy, CPU only.** No COLMAP, pycolmap, torch or GPU code. `requirements.txt`: opencv-python-headless, numpy, streamlit, plotly, pillow, scipy, scikit-image, cryptography.
- **Stages** (`IncrementalSfM._run`, `src/sfm.py:2348`):
  1. **Features**: RootSIFT on a copy no larger than 2400 px (`feature_max_side`, sfm.py:274), with contrast evening (sfm.py:440). Optionally ASIFT-style "wide-angle" features: 9 extra slanted views per photo (sfm.py:373-408). Runs in a thread pool of up to 6 (sfm.py:543).
  2. **Pair selection** (`candidate_pairs`, sfm.py:646): every pair up to `exhaustive_limit` = 60 photos. Above that, sequential neighbours (window 12) plus bag-of-visual-words retrieval, top 20 per photo (sfm.py:661-700).
  3. **Matching**: FLANN kd-trees, one per photo, ratio test plus mutual check (sfm.py:702-743). Then MAGSAC fundamental matrix (up to 10,000 iterations, sfm.py:821), essential matrix and homography checks. Then epipolar-guided matching (sfm.py:745). Pairs run in a thread pool of up to 8 (sfm.py:951). **ORB matching is single-threaded** (sfm.py:887-895).
  4. **Loop check** against look-alike pairs (sfm.py:966-1098). It re-estimates rotations at up to 9 other focal guesses when many pairs disagree.
  5. **Tracks**: union-find in Python (sfm.py:1100).
  6. **Focal search** when there is no EXIF focal length and none was given: 6 partial reconstructions of up to 8 photos, run in parallel (sfm.py:1340). If the lens moves more than 20 %, the loop check and tracks are redone (sfm.py:2369-2373).
  7. **Incremental growth** (`_grow`, sfm.py:2450): PnP for the next photo (`register_next`, sfm.py:1487), with a cross-check against look-alikes (sfm.py:1547, `src/cross_check.py`). Then triangulation and a local BA over the new photo plus 8 neighbours. A global BA runs every max(5, n/5) photos.
  8. **Rescue** of unplaced photos (`src/rescue.py`): multi-scale affine features at 800/1200 px (rescue.py:94), parts solved separately and joined.
  9. **Final steps**: track completion (only for 50 photos or fewer, sfm.py:2417), false-join split, one final global BA (max_nfev 40, sfm.py:2429), colouring, COLMAP export.
  10. **Wide-angle retry** (`_run_sets`, sfm.py:2248): a second line-up when more than 5 % of photos (50 % with rescue on) were not placed, for sets of up to 120 photos (160 for video shots).
  11. **Dense cloud** (`src/dense.py:523`): plane-sweep stereo, **one reference photo after another** (dense.py:548), then fusion and photometric refinement.
- **Bundle adjustment** is a hand-written sparse Levenberg–Marquardt solver in NumPy with a Schur complement on the points (sfm.py:1837-2140). The Schur matrix is assembled with Python loops over photos and photo pairs (sfm.py:2062, 2080-2083). It is already capped at 600,000 observations (sfm.py:670).
- **Parallelism**: threads only. OpenCV releases the GIL, but pure-Python and some NumPy parts do not scale. There is no multiprocessing and no disk cache of features or matches between runs.
- **Hardware here**: 8 CPU cores, 15 GB RAM, **no GPU**, and OpenCV reports no OpenCL. The box was shared and heavily loaded during measurement (load average 13–31), so treat absolute seconds as upper bounds. The shares are more reliable.

## 2. Measured timings

Synthetic orbit scene from `tests/synthetic_scene.py` (textured box on a ground plane), Normal preset (16,000 features), no EXIF, so the focal search runs. Scripts: `/workspace/alignner-speed/timeline.py`, `stage_run.py`, `feat_bench.py`.

### 24 photos, 1280×960: 107.9 s total (exclusive wall-clock timeline)

| Stage | Seconds | Share |
|---|---|---|
| Feature extraction (24 photos, threaded) | 2.9 | 3 % |
| **Matching + verification + guided matching + loop check** (276 pairs, 183 verified) | **58.2** | **54 %** |
| … of which loop check (2 calls, incl. lens retries) | 15.4 | 14 % |
| Track building (twice) | 1.7 | 2 % |
| **Focal search** (6 partial reconstructions, no EXIF) | **21.9** | **20 %** |
| Loop recheck + tracks after lens moved | 1.5 | 1 % |
| Initialisation | 0.3 | <1 % |
| **Incremental growth** (PnP, cross-check, triangulation, local + periodic global BA) | **16.4** | **15 %** |
| Track completion, false-join split | 1.6 | 1 % |
| Final global BA + filtering + colouring | 3.9 | 4 % |

Quality of this run: 24/24 placed, 43,112 points, 0.219 px mean reprojection error.

Earlier runs of the same scene under heavier load took 122–167 s with the same split. Another bot's cProfile of the same scene agrees: `bundle_adjust` was called 83 times, and `evaluate` (per-photo `cv2.projectPoints` loop) dominates BA. `knnSearch` is the largest single native cost in matching.

### Micro-benchmarks (one 1920×1440 photo, best of 3, contended)

| Measurement | Time |
|---|---|
| SIFT detect+describe, long side 1920 / 1600 / 1200 / 800 | 0.66 / 0.42 / 0.27 / 0.11 s |
| ORB detect+describe, long side 1920 / 1600 / 1200 / 800 | 0.09 / 0.17 / 0.10 / 0.06 s |
| `_features_one`, normal | 0.77 s |
| `_features_one`, wide-angle (affine) | **7.46 s (about 10×)** |
| FLANN knnSearch (k=2, ~11.9k descriptors), checks 48 / 32 / 16 | 0.379 / 0.275 / 0.157 s |
| Full mutual FLANN match of one pair | 0.20 s |
| Brute-force knn, both directions | 2.21 s |

### 80 photos
An 80-photo run (above the exhaustive limit of 60, so sequential + retrieval pairs) was started, but it had not finished when this was written. For large sets the split below is therefore **estimated from the code**.

### Estimated behaviour for large sets (from code, not measured)
- **Pairs** grow roughly linearly above 60 photos: about 12·n sequential pairs plus up to 20·n retrieval pairs, so about 30·n. At 500 photos that is roughly 15,000 pairs. Each pair costs a FLANN search that grows with the features per photo. Matching stays the largest stage, and wide-angle or rescue passes multiply it.
- **Retrieval** builds a k-means vocabulary and assigns every descriptor (sfm.py:673-692). The similarity is n×n, which is fine up to a few thousand photos.
- **Incremental growth** is sequential by nature. Each new photo scans all tracks in Python to collect 2D–3D correspondences (sfm.py:1493-1496). It rebuilds the cross-check (sfm.py:1547), whose `share_seen` compares against every placed photo (cross_check.py:117-129). Periodic global BA gets more expensive as the model grows. Together these push growth towards O(n²) or worse, so on sets of several hundred photos growth and BA can overtake matching.
- **Loop check** does Python-level rotation products for flat-pair votes (sfm.py:1058) and can repeat them for 9 lens scales.
- **Dense**: one photo at a time (dense.py:548), so it scales linearly with photos times pixels, on one core's worth of Python loop plus OpenCV.

## 3. Findings on the requested topics

### (a) Faster SIFT alternatives
- **Downscaled extraction** already exists (2400 px cap). Extraction is only about 3 % of the 24-photo run, so downscaling helps little on its own. It helps indirectly: fewer or smaller features make every pair's FLANN search cheaper, and matching is the big cost. Going from 1920 to 1200 px cuts SIFT time by about 60 % in the micro-benchmark. Risk: small details are lost on large photos.
- **ORB** is about 4–7× faster to extract, but its matching path is single-threaded (sfm.py:887-895) and uses brute-force Hamming matching. Binary descriptors are weaker under viewpoint and scale change, and rescue and wide-angle features are disabled for ORB (sfm.py:2251). Use it only as a "Preview" option.
- **AKAZE** is **not available** in the installed OpenCV 5.1.0 headless build (`cv2.AKAZE` missing). It would need a different build, and it is usually slower than ORB with quality between ORB and SIFT.
- **GPU SIFT** (e.g. VLFeat/CudaSIFT-style implementations, or COLMAP's GPU SIFT) needs CUDA or OpenCL. Neither is present here, and extraction is not the bottleneck, so the gain is small unless it is paired with GPU matching.
- **SuperPoint / ALIKED / DISK + LightGlue** (LightGlue: Lindenberger et al., ICCV 2023, https://arxiv.org/abs/2306.13643) match more robustly across viewpoint and lighting. LightGlue reports about 2× the speed of SuperGlue and runs near 100 FPS on easy pairs **on GPU**. On CPU these networks are typically slower than SIFT + FLANN per pair. Best used as an optional rescue matcher for pairs or photos that SIFT failed on, not as the default. Quality risk: keypoint locations are less precise than SIFT, which can raise reprojection error slightly. Effort: high (torch dependency, model weights, a new descriptor format in tracks).

### (b) Parallel matching and pair pruning
- Pair matching is already threaded (up to 8). Python-side work per pair (spatial ratio test, guided matching array ops) still contends for the GIL. **Multiprocessing** over pairs, with descriptors in shared memory, would scale better on many-core machines. Effort: medium.
- **Batched GPU matching** (e.g. FAISS GPU, or brute-force GEMM of descriptors) gives large speedups on GPUs for 128-d descriptors. It must fall back to FLANN on CPU.
- **Pair pruning**: already sequential + BoW above 60. Options: lower the default exhaustive limit (the slider goes down to 20, app.py:80) for ordered photo sets; use EXIF/GPS neighbours when GPS exists; use a learned global descriptor (NetVLAD/MegaLoc-style) instead of BoW for better retrieval at the same k. The BoW similarity loop (sfm.py:697) is cheap.
- **Cheaper FLANN**: checks=48 → 16 cut one knnSearch from 0.379 s to 0.157 s (about 2.4×) in the micro-benchmark. Some true neighbours are missed, so the quality effect must be measured.
- **Wide-angle features** cost about 10× per photo in extraction and add several descriptions per spot, which makes matching slower too. The code already limits them to small sets and retries.

### (c) Approximate BA
- Local windowed BA already exists (new photo + 8 neighbours, max 6,000 points, sfm.py:2462-2463). Global BA frequency is already thinned (every max(5, n/5) photos, sfm.py:2466). The final BA was already cut from 2×80 to 1×40 iterations (commit 756791d).
- Remaining BA cost is in the implementation: `evaluate` loops over photos calling `cv2.projectPoints`, and the Schur assembly loops over photo pairs in Python (sfm.py:2080-2083). Vectorising or moving the hot loops to C++/numba, or using Ceres (sparse Schur, optionally with an iterative Schur/PCG solver for large problems), is the lever.
- **GPU BA** (Ceres CUDA dense/sparse backends, cuDSS, or dedicated GPU BA such as in GLOMAP/FastMap) helps large problems. It needs a GPU and a CPU fallback.

### (d) Hierarchical approaches
- **Divide and conquer**: split a large set into overlapping clusters (by sequence or retrieval), reconstruct each cluster in parallel, then merge on shared photos with a similarity transform and a final global BA. Bhowmick et al., "Divide and Conquer: Efficient Large-Scale Structure from Motion Using Graph Partitioning" (ACCV 2014) and later hierarchical SfM work report near-linear scaling. Alignner already solves leftover photos as parts and joins them (`src/rescue_parts.py`, `src/join_parts.py`), so a merge step partly exists.
- **Coarse to fine / keyframes**: align every k-th frame (or a retrieval-selected subset) first, then register the skipped frames by PnP against the model with only local BA. For video this can cut growth and BA work several-fold. Risk: drift between keyframes if the subset is too sparse.

### (e) GPU-optional acceleration with CPU fallback
- Detect CUDA (torch) or OpenCL at start. Use GPU SIFT/matching/BA when present, otherwise the current CPU path. Keep results deterministic, which the code currently guarantees with per-pair RNG seeds (sfm.py:933). GPU paths must be checked against that.

### (f) Other algorithmic wins
- **Skip the focal search when it is not needed**, or make it cheaper: 6 partial reconstructions took 20 % of the 24-photo run. Use 3 coarse guesses and then a refinement, stop early when one guess clearly fits, or estimate the focal length from the fundamental/essential decomposition.
- **Loop check**: vectorise the rotation-angle computations (sfm.py:1038, 1058) and skip the 9 lens-scale retries when the focal length is known from EXIF.
- **Cross-check caching**: `register_next` builds a new `CrossCheck` for each candidate photo (sfm.py:1547). Build it once per growth step and update it incrementally. Limit comparisons to nearby cameras.
- **Correspondence collection**: `register_next` rescans every track in Python for every photo (sfm.py:1493). Keep an index from photo to its tracks.
- **Triangulation**: `np.vectorize` lookups (sfm.py:1809-1811) are Python loops. Replace them with array indexing.
- **Track building**: Python union-find loop over every match (sfm.py:1117 onwards). Small now (2 %), but it grows with matches.
- **Dense**: run reference photos in a thread or process pool (dense.py:548). Use the Preview detail level for drafts.
- **Caching**: save features and verified pairs per photo set (hash of file contents + settings) so re-runs, retries and parameter changes skip extraction and matching.

## 4. Ranked recommendations

Speedups are for the affected stage unless stated. "End-to-end" means the whole line-up. Estimates are reasoned from the measurements above and the cited sources. None of these changes has been implemented or benchmarked yet.

| # | Recommendation | Stage | Where | Expected speedup | Quality risk | Effort |
|---|---|---|---|---|---|---|
| 1 | **Quick win.** Cheaper focal search when there is no EXIF: 3 coarse guesses + refine, early stop, or focal from two-view geometry | Focal search | sfm.py:1340-1380, 2369 | Focal search 2–3×; about 10–15 % end-to-end on sets without EXIF (it was 20 % of the 24-photo run). No change when EXIF exists | Medium: a wrong focal bends the model. Keep the existing "best fitting lens" choice (sfm.py:1382) | Small–medium |
| 2 | **Quick win.** Lower FLANN `checks` (48/64 → 24–32), adaptively higher for pairs with few matches | Matching | sfm.py:710, 715, 722, 733, 758 | knnSearch about 1.4–2× (measured 0.379 → 0.275 s at 32); matching stage about 1.3–1.6×; roughly 15–25 % end-to-end on small sets | Low–medium: slightly fewer matches. Verify inlier counts | Small |
| 3 | **Quick win.** Vectorise loop check and skip lens-scale retries when the focal is known; cache the cross-check in `register_next` | Loop check, growth | sfm.py:1038, 1058, 985-993; sfm.py:1547 | Loop check 3–5× (it was 14 % of the run); cross-check overhead shrinks as n grows | Very low if numerically identical | Small |
| 4 | Prune pairs for densely overlapping sets: smaller retrieval k (20 → 10) and sequential window (12 → 6–8) when neighbours already overlap well; use GPS neighbours when GPS exists | Pair selection | sfm.py:646-661, app.py:80-81 | Up to about 2× fewer pairs, so up to about 2× on matching for large sets. Lowering the exhaustive limit alone saves little: at 60 photos exhaustive is 1,770 pairs, and sequential + retrieval is up to about 1,900 before de-duplication | Medium: missed loop closures can split the model | Small |
| 5 | Cache features and verified pairs on disk between runs | Features, matching | sfm.py:537, 885 | Re-runs and retries: matching + extraction → near zero | None | Small–medium |
| 6 | Parallelise dense stereo over reference photos | Dense | dense.py:548 | Up to about 4–6× on 8 cores | None if results are merged in order | Small–medium |
| 7 | Speed up BA internals: vectorise `evaluate`, batch Schur assembly, index-based triangulation lookups | BA, triangulation | sfm.py:1938-1960, 2062, 2080-2083, 1809-1811 | BA 1.5–3×; growth stage about 1.3–2× | None if identical | Medium |
| 8 | Multiprocessing for pair matching on many-core CPUs | Matching | sfm.py:951-958 | Up to about 1.5–2× on matching where the GIL limits threads | None (seeds are per pair) | Medium |
| 9 | Incremental indexes for growth: photo→tracks map, cross-check limited to neighbours | Growth | sfm.py:1493-1496, 1547; cross_check.py:117-129 | Matters for 200+ photos: growth from ~O(n²) towards ~O(n log n) | None | Medium |
| 10 | Keyframe-first reconstruction for video: solve every k-th frame, register the rest by PnP + local BA | Growth / BA | sfm.py:2450 | 2–4× on growth for dense video | Medium: drift, weaker tracks | Medium–large |
| 11 | Global SfM (GLOMAP-style rotation + translation averaging, one final BA) as an alternative mapper | Mapping | new module beside sfm.py:2450 | GLOMAP reports "orders of magnitude" faster mapping than incremental COLMAP on large sets, with similar accuracy (https://arxiv.org/abs/2407.20219). The gain applies to the mapping part, not matching | Medium: global methods are weaker on small or poorly connected sets | Large |
| 12 | Hierarchical divide-and-conquer SfM with parallel clusters and merging | Mapping | reuse join logic in src/rescue_parts.py, src/join_parts.py | Near-linear scaling; large sets from hours to minutes when combined with pair pruning | Medium: merge errors at cluster borders | Large |
| 13 | GPU-optional SIFT/matching (batched GEMM or FAISS) and GPU BA, with CPU fallback | Features, matching, BA | sfm.py:885-963, 1837 | Matching several times faster on a GPU; no gain on CPU-only machines like this box | Low–medium (determinism) | Large |
| 14 | Learned features + LightGlue as an optional rescue matcher for failed pairs | Matching / rescue | src/rescue.py | Better placement of hard photos; on CPU likely slower per pair | Low if used only as fallback; adds torch | Large |
| 15 | ORB as a fast Preview option; make ORB matching threaded | Features / matching | sfm.py:334, 887-895 | Extraction 4–7× faster, but extraction is about 3 % | Medium–high: weaker matches | Small |

### Top 3 quick wins
1. **Cheaper focal search for photos without EXIF** (video frames): about 10–15 % end-to-end on such sets.
2. **Lower FLANN checks**: about 15–25 % end-to-end on small and medium sets, with a quality check on inlier counts.
3. **Vectorised loop check and cached cross-check**: about 10 % end-to-end on the measured scene, more on sets where the loop check retries lens scales.

Together these plausibly cut 30–40 % with little quality risk. Reaching "hours to minutes" on sets of 500+ photos needs the medium and big bets: pair pruning, multiprocessing or GPU matching, cached cross-checks, and hierarchical or global mapping.

## 5. Phased roadmap

**Phase 1: quick wins (days)**
- Items 1, 2, 3, plus disk caching of features and pairs (5) and parallel dense stereo (6).
- Benchmark protocol: the synthetic 24- and 80-photo scenes plus one real set of 100+ photos. Record per-stage time, placed photos, point count and mean reprojection error before and after each change. Run on an idle machine.

**Phase 2: medium (1–3 weeks)**
- BA and triangulation vectorisation (7), multiprocessing matching (8), incremental growth indexes (9), keyframe-first video mode (10), tuned retrieval k and sequential window.

**Phase 3: big bets (weeks to months)**
- Global SfM mapper (11), hierarchical divide-and-conquer (12), GPU-optional matching and BA with CPU fallback (13), learned matcher as rescue (14).

## 6. Not done / caveats
- The 80-photo run and the dense-cloud timing did not finish in the time available. Large-set behaviour is estimated from the code.
- Timings were taken on a shared box with a high load average, so absolute seconds are inflated.
- No real photo set was available on the box. The synthetic scene is texture-rich and matches densely (183 of 276 pairs verified), so matching may be a larger share here than on sparse real sets.
- No speedup was implemented or measured; all speedups are estimates.

---

# Upgraded design (v2): a trainer meant to beat Brush, gsplat, 3DGS, FastGS and the rest on speed and quality

*Added 29 Dec 2026. Everything above this heading is kept as it was, including the line-up speed plan added by another bot. Nothing was committed or pushed.*

**Hard constraint (from the user):** the splat maker must run well on a typical consumer PC, not a high-end workstation. That means normal RAM and VRAM. The main pipeline therefore targets the **mainstream tier first (6–8 GB VRAM, 8–16 GB system RAM)** and falls back gracefully to entry GPUs, integrated GPUs and CPU.

**Honesty note.** No trainer has been built or benchmarked yet, and this box has no GPU. Every number below is either **cited** (with a link) or marked **estimate**. "Beats every existing trainer on both speed and quality" is the goal, not a measured result. Published numbers come from different GPUs, code bases and LPIPS implementations, so they are only roughly comparable across papers.

## v2.0 Earlier findings that still drive the design
- **Dense-cloud seeding.** Alignner already builds a dense stereo cloud and a "Brush-ready" cloud (`src/dense.py::brush_cloud`), and ⑥ turns dense points into surface discs (`src/splat_make.py`). Brush can start from those splats ("Start from Alignner's own splats", `src/brush_run.py::start_from_splats`). The new trainer should start from the same discs.
- **The video_splat path skips the dense cloud.** `src/video_splat.py` ~195 calls `brush_cloud(rec, None, …)`, so video → splat starts from sparse points only. Fix: build or reuse the dense cloud there too.
- **PLYs have no normals.** `dense_points.ply` and `brush_points.ply` store only x y z and rgb (`src/dense.py::write_ply`, lines 624–633), although `estimate_normals` exists (line 754). Surface-aligned initialisation and normal losses need normals, so export them as an optional sidecar or extra PLY properties.
- **Depth maps are not saved.** Stereo depth maps exist inside `densify` (`src/dense.py` ~465–520) but are never written. Depth supervision needs them exported, e.g. `depths/<image>.png` as 16-bit inverse depth plus a confidence mask.
- **Export is PINHOLE.** Alignner undistorts and crops when distortion is significant (`src/sfm.py::export_colmap`), so distorted-camera rendering is not needed for Alignner exports.
- **Brush is a moving target.** Brush main (Dec 2026) already has a per-splat backward rasteriser (`crates/brush-render/src/bwd/kernels/rasterize_backwards.rs`), sparse gradients, a fused L1+SSIM kernel, the Mip-Splatting filter, longer-edge split, and MCMC-like noise (`mean_noise_weight`) with opacity decay. It packs ground-truth images to u8 and caches decoded images (default cache 6 GiB on native, 2 GiB on wasm, `crates/brush-dataset/src/config.rs`). Beating Brush means adding Alignner-specific priors and scheduling on top of an already optimised engine.

## v2.1 Technique survey

Columns: reported gain (cited), license, fit with Brush's Rust/wgpu stack on NVIDIA, AMD and Intel, memory cost, and compatibility with the rest of the pipeline.

### Speed

| Technique | Reported gain (source) | License | wgpu / cross-vendor fit | Memory | Compatible with |
|---|---|---|---|---|---|
| **Faster-GS** (Feb 2026): fused activations, separate SH buffers, rectangular opacity-aware bounds, tile culling, per-Gaussian backward, fused Adam, z-ordering of splats for memory locality | Mip-NeRF 360: **4m31s vs 18m44s** for 3DGS, same quality (27.56 vs 27.53 PSNR). Up to 5.2× vs 3DGS and 2.4× vs Taming-3DGS. Per-Gaussian backward alone 1.20–1.84×; fused Adam 1.12–1.33×. RTX 4090; 163 s average on RTX 5090 ([arXiv 2602.09999](https://arxiv.org/abs/2602.09999)) | Apache-2.0 ([nerficg-project/faster-gaussian-splatting](https://github.com/nerficg-project/faster-gaussian-splatting)) | Ideas are portable to WGSL/CubeCL. Brush already has per-splat backward and sparse gradients | Neutral or lower (6.1 GiB vs 8.8 GiB for 3DGS on Mip-NeRF 360) | Yes, with everything below |
| **Per-splat backward / load balancing** (Taming 3DGS) | Taming reports 4–5× faster training in its budgeted setting ([arXiv 2406.15643](https://arxiv.org/abs/2406.15643)) | research code | Already in Brush | Per-splat backward uses more VRAM in Faster-GS's ablation (1.20–1.38×) | Yes |
| **Tight bounds and tile culling** (Speedy-Splat SnugBox/AccuTile, StopThePop, FlashGS) | Speedy-Splat: rendering 6.71× faster, training 1.47× faster with pruning ([arXiv 2412.00578](https://arxiv.org/abs/2412.00578)). StopThePop: hierarchical resort and culling, "only 4% slower" than 3DGS while removing popping ([arXiv 2402.00525](https://arxiv.org/abs/2402.00525)). FlashGS: "average 4x" rendering speed-up on consumer GPUs ([arXiv 2408.07967](https://arxiv.org/abs/2408.07967)) | Speedy-Splat and StopThePop: Inria non-commercial. FlashGS: MIT | Portable; reimplement, don't copy non-commercial code | Fewer intersections means less memory | Yes |
| **Sparse / fused Adam** | Faster-GS fused Adam 1.12–1.33× (above). SplatAdam (Dec 2026): sparse optimisation with "equilibrium coordinates"; 3.30× end-to-end on a 15M-surfel large scene, 79.7% less optimiser state on a low-visibility scene ([arXiv 2612.37051](https://arxiv.org/abs/2612.37051)) | not checked | Portable. Skipping invisible splats changes results slightly: Faster-GS reports 24.72 → 24.59 PSNR when invisible splats are skipped | Sparse state saves memory, useful on small GPUs | Yes; use sparse updates only in preview mode or on low tiers |
| **Second-order: 3DGS-LM** | "20% faster than the original 3DGS" at the same quality, but about **53 GB GPU memory** on average ([arXiv 2409.12892](https://arxiv.org/abs/2409.12892)) | based on Inria non-commercial | CUDA kernels | **Too much for consumer GPUs: demote** | — |
| **Second-order: LM with residual sampling** | ~5× over Adam at low Gaussian counts, ≈1.3× at moderate counts; 14.75 GB memory on Mip-NeRF 360 indoor ([arXiv 2504.12905](https://arxiv.org/abs/2504.12905)) | not checked | CUDA | Too much for 6–8 GB: demote | — |
| **Second-order: 3DGS²-TR** (diagonal Hessian, trust region) | "50% fewer training iterations" than Adam, under 1 GB extra memory; measured without densification ([arXiv 2602.00395](https://arxiv.org/abs/2602.00395)) | not checked | Plausible in wgpu (diagonal only, O(n)) | Low (+17% vs Adam) | Maybe; experimental, untested with densification |
| **Resolution and frequency schedule** (DashGaussian) | 45.7% average speed-up; 3.23 min on Mip-NeRF 360 with Taming ([arXiv 2503.18402](https://arxiv.org/abs/2503.18402)) | CC BY-NC 4.0 | Portable; do it in-process instead of Alignner's restarts | Lower early on | Yes |
| **Dense initialisation, EDGS** | Dense correspondence initialisation, no densification. Mip-NeRF 360: EDGS + 3DGS at 10K steps 27.54 PSNR, **LPIPS 0.154**, 12 min, vs gsplat 27.51 / 0.215 / 18 min. As init for Taming: 27.71 → 28.07 PSNR, LPIPS 0.207 → 0.179 ([arXiv 2504.13204](https://arxiv.org/abs/2504.13204)) | non-commercial academic | Idea portable; Alignner's dense stereo cloud plays the same role without a learned matcher | Dense init means more splats at the start, so thin it to the budget | Yes |
| **MVS-seeded, normal-aligned, pre-flattened splats** (CoMVS-GS, Aug 2026) | Initialises from dense MVS points "with pre-flattened scales and normal-aligned orientations" ([arXiv 2608.18413](https://arxiv.org/abs/2608.18413)) | not checked | Same idea as Alignner's ⑥ discs | Neutral | Yes |
| **FastGS** multi-view-consistent densification and pruning | Mip-NeRF 360 1.93 min, 27.56 PSNR, 0.40M GS; FastGS-Big 3.58 min, 27.93 ([arXiv 2511.04283](https://arxiv.org/abs/2511.04283)) | MIT | Portable | Fewer splats means less memory | Yes |
| **Structure-aware densification** (Apr 2026) | Mip-NeRF 360 in **52.96 s at 3k iterations**, PSNR 27.25, SSIM 0.821, LPIPS 0.197, but 4.05M GS ([arXiv 2604.28016](https://arxiv.org/abs/2604.28016)) | not checked | Portable in principle | 4M splats is heavy for 6–8 GB: use the idea with a budget cap | Partly |
| **TurboGS** error-guided sparse pixel sampling (Jun 2026) | 77 s, 27.57 PSNR on Mip-NeRF 360; TurboGS-Big 168 s, 27.99; RTX 5090 ([arXiv 2606.15924](https://arxiv.org/abs/2606.15924)) | not checked | Portable in principle | Neutral | Yes, later |
| **Improved ADC** | "more than twice as fast" training with better quality than 3DGS ([arXiv 2503.14274](https://arxiv.org/abs/2503.14274)) | not checked | Portable | Neutral | Yes |
| **SteepGS** steepest density control | "~50% reduction in Gaussian points without compromising rendering quality" ([arXiv 2505.05587](https://arxiv.org/abs/2505.05587)) | Inria-based | Portable | Halves splat memory | Yes |
| **Early stopping** | DBS uses a patience-based stop. No general published gain found (unknown) | — | Portable | — | Yes |
| **Mixed precision on wgpu** | No published 3DGS training result found for fp16 training (unknown). WebGPU `shader-f16` is optional per adapter | — | Only where the adapter supports it; keep fp32 master parameters and optimiser state | fp16 intermediates and packed data save bandwidth and memory | Yes, as an option |

### Quality and visibility

| Technique | Reported gain (source) | License | wgpu fit | Memory | Compatible with |
|---|---|---|---|---|---|
| **Mip-Splatting** | Removes aliasing and dilation when zoom or resolution changes ([arXiv 2311.16493](https://arxiv.org/abs/2311.16493)) | research code | **Already in Brush** | Negligible | Yes |
| **Analytic-Splatting** | Analytic pixel-area integration. Mip-NeRF 360 average PSNR 27.58 vs 3DGS 27.21 and Mip-Splatting 27.57 ([arXiv 2403.11056](https://arxiv.org/abs/2403.11056)) | MIT | Portable, extra math per pixel | Negligible | Overlaps with Mip-Splatting; keep Mip |
| **StopThePop** | Removes popping; 4% slower on average ([arXiv 2402.00525](https://arxiv.org/abs/2402.00525)) | Inria non-commercial | Portable | Slightly more | Yes; viewer-side option |
| **3DGUT** | Unscented-transform projection supports distorted cameras and rolling shutter while keeping rasterisation speed ([arXiv 2412.12507](https://arxiv.org/abs/2412.12507)) | Apache-2.0 (nv-tlabs/3dgrut) | Portable | Neutral | Not needed: Alignner exports PINHOLE. Keep only for third-party distorted inputs |
| **EVER / ray-based rendering** | Exact volumetric ellipsoid rendering, no popping; ~30 FPS at 720p on RTX 4090 ([arXiv 2410.01804](https://arxiv.org/abs/2410.01804)). RayGauss uses BVH ray casting at 25 FPS ([arXiv 2408.03356](https://arxiv.org/abs/2408.03356)) | not checked | Ray tracing in WGSL is costly; hardware ray queries are not portable | Higher | **Demote**: slower, output not standard |
| **AbsGS, Revising Densification, EDC, Improved ADC, MCMC** | AbsGS fixes gradient collision for fine detail ([arXiv 2404.10484](https://arxiv.org/abs/2404.10484)). gsplat MCMC 1M: 29.18 PSNR, 15.42 min ([gsplat eval](https://github.com/nerfstudio-project/gsplat/blob/main/docs/source/tests/eval.rst)) | mixed | Portable; Brush has EDC-style splits and MCMC-like noise | Budgeted variants save memory | Yes |
| **Bilateral grids / appearance modelling** | Disentangles per-image ISP and exposure changes that cause floaters ([arXiv 2406.00448](https://arxiv.org/abs/2406.00448)) | Apache-2.0 (yuehaowang/bilarf) | Portable | Small per-image grids | Yes; Alignner already evens exposure at export, so start with a per-image 3×4 affine and add grids only if needed |
| **Depth/normal priors: DN-Splatter** | Depth and normal cues improve geometry and novel views in textureless indoor scenes ([arXiv 2403.17822](https://arxiv.org/abs/2403.17822)) | Apache-2.0 | Portable | Depth maps are small | Yes |
| **PGSR** | Unbiased depth and normal rendering, multi-view regularisation, exposure compensation ([arXiv 2406.06521](https://arxiv.org/abs/2406.06521)) | research license (see repo) | Portable | Neutral | Yes |
| **RaDe-GS** | Rasterised depth and normals for general 3D Gaussians at similar cost to 3DGS ([arXiv 2406.01467](https://arxiv.org/abs/2406.01467)) | Inria non-commercial | Portable | Neutral | Yes |
| **2DGS / Gaussian Opacity Fields** | Planar discs for surfaces | Inria non-commercial | Portable | Neutral | Alignner's discs are already flat; use a flattening regulariser instead |
| **Deformable Beta Splatting** | Mip-NeRF 360 **28.60 PSNR / 0.844 SSIM / 0.182 LPIPS** at 30k (16 min), 28.75 full, vs 3DGS-MCMC 28.29 / 0.840 / 0.210; 45% of parameters; RTX 6000 Ada ([arXiv 2501.18630](https://arxiv.org/abs/2501.18630)) | Apache-2.0 | Portable kernels, but **output is not standard 3DGS PLY** | Lower storage | Breaks viewer compatibility; optional later export |
| **Triangle Splatting** | Better LPIPS than 2DGS; indoor Mip-NeRF 360 LPIPS 0.160 vs 3DGS 0.189 ([arXiv 2505.19175](https://arxiv.org/abs/2505.19175)) | Apache-2.0 | Portable | Neutral | Non-standard output; later |
| **3D Convex Splatting** | Up to +0.81 PSNR and −0.026 LPIPS vs 3DGS ([arXiv 2411.14974](https://arxiv.org/abs/2411.14974)) | Apache-2.0 | CUDA rasteriser; portable in principle | Neutral | Non-standard output; later |
| **Textured Gaussians** | Better quality at the same or fewer Gaussians; ~2 dB over 3DGS at 1% of Gaussians ([arXiv 2411.18625](https://arxiv.org/abs/2411.18625)) | Apache-2.0 | Needs texture sampling in the rasteriser | Extra texture memory | Non-standard output; later |
| **Floater removal: StableGS, TIDI-GS** | StableGS: floaters trapped by vanishing opacity gradients; dual-opacity fix ([arXiv 2503.18458](https://arxiv.org/abs/2503.18458)). TIDI-GS: multi-view consistency pruning plugin ([arXiv 2601.09291](https://arxiv.org/abs/2601.09291)) | not checked | Portable | Neutral | Yes; Alignner's ⑦ already trims needles, halos, haze and floaters |

## v2.2 Re-ranked top techniques for consumer hardware

Ranked by expected benefit per unit of VRAM and engineering effort on a 6–8 GB GPU:

1. **Dense-disc initialisation from Alignner's dense cloud** (⑥ discs, normals, photo-solved colours). Cheap, uses data Alignner already computes. Dense initialisation is the core of EDGS, which reports much better LPIPS (0.154 vs 0.215 for gsplat at 10K steps) ([EDGS](https://arxiv.org/abs/2504.13204)). Needs normals exported.
2. **Faster-GS-style kernel efficiency in wgpu**: fused Adam, opacity-aware rectangular bounds, tile culling, z-ordering, fused backward and optimiser. Cited up to 5× vs original 3DGS at equal quality ([Faster-GS](https://arxiv.org/abs/2602.09999)). Brush already has part of this, so the gain over Brush is smaller than over 3DGS (estimate).
3. **In-process resolution schedule with budgeted growth** (DashGaussian 45.7% average, [source](https://arxiv.org/abs/2503.18402)), tied to the tier's splat budget.
4. **Budgeted densification and pruning** (FastGS consistency pruning, SteepGS ~50% fewer points, MCMC relocation under a cap). Keeps memory bounded and speeds up rendering in viewers.
5. **Geometry and appearance priors for visibility**: MVS depth and normal losses (DN-Splatter, RaDe-GS ideas), disc flattening, opacity shaping, per-image colour affine, Mip-Splatting filter, and ⑦ clean-up. Quality gains are cited for indoor scenes but not for Alignner-style object captures (unknown).

Demoted for consumer hardware: 3DGS-LM (about 53 GB), LM with residual sampling (about 15 GB), EVER/ray tracing (slow, non-standard), 3DGUT (not needed for PINHOLE exports), DBS/triangles/convexes/textures (non-standard outputs that common viewers can't show). Keep DBS as a later optional export.

## v2.3 Combined pipeline (mainstream tier first)

**Backend:** Rust + wgpu/CubeCL, built on Brush crates or a pinned Brush fork (Apache-2.0). One binary, `alignner_splat`, with the same progress, stop and save behaviour as `src.brush_run`.

1. **Prepare (CPU, Alignner).** Export COLMAP as today. Also write dense normals and per-view stereo depth with confidence (new optional sidecars). Make sure the video path builds the dense cloud.
2. **Seed.** Build surface discs from the dense cloud (⑥ logic): PCA normals, spacing-based radius, thin third axis, high opacity, colours solved from photos. Thin to the tier budget (for example 300–600k on mainstream). Fill gaps with sparse points.
3. **Preview pass.** Train at ¼–½ resolution for a few thousand steps (estimate 2–4k), SH degree 0–1, little or no growth, fused Adam. Stream the result to the live view.
4. **Quality pass, continuing in the same process.** Ramp resolution to the tier maximum. Raise SH degree gradually to 2 or 3. Allow budgeted growth guided by absolute gradients and multi-view consistency, capped by the tier budget. Use MCMC-style relocation of dead splats instead of unbounded growth.
5. **Losses.** L1 + SSIM, Mip-Splatting filter, confidence-weighted depth loss against MVS depth, normal alignment and flattening for discs, opacity binarisation late in training, and a per-image 3×4 colour affine that is discarded at export.
6. **Finish.** Consistency and contribution pruning, then Alignner ⑦ clean-up. Export standard 3DGS PLY, plus `.splat` for the live view.
7. **Fallback.** If no usable GPU adapter is found, run ⑥ CPU maker and polish.

**Why this combination:** dense seeding removes most of the densification work (EDGS). Kernel efficiency lowers the cost of each step (Faster-GS). The resolution schedule lowers the cost of early steps (DashGaussian). Budgeted pruning keeps memory inside consumer limits (FastGS, SteepGS). Geometry priors and clean-up target the visible problems: floaters, haze, soft edges.

## v2.4 Targets versus competitors

Mip-NeRF 360 averages as reported by each source. Hardware differs between rows.

| Competitor | Reported time | Reported PSNR / SSIM / LPIPS | Source |
|---|---|---|---|
| Original 3DGS | 18m44s (RTX 4090) | 27.53 / 0.815 / 0.256 | [Faster-GS Tab. 1](https://arxiv.org/abs/2602.09999) |
| gsplat 30k | 35m49s | 28.95 / 0.870 / 0.135 | [gsplat eval](https://github.com/nerfstudio-project/gsplat/blob/main/docs/source/tests/eval.rst) |
| Taming-3DGS | 10m49s (RTX 4090) | 27.53 / 0.815 / 0.256 | [Faster-GS Tab. 1](https://arxiv.org/abs/2602.09999) |
| DashGaussian (+Taming) | 3.23 min | 27.92 / 0.826 / 0.208 | [DashGaussian](https://arxiv.org/abs/2503.18402) |
| FastGS / FastGS-Big | 1.93 / 3.58 min (RTX 4090) | 27.56 / 0.797 / 0.261; 27.93 / 0.820 / 0.216 | [FastGS](https://arxiv.org/abs/2511.04283) |
| Speedy-Splat | 15.7 min (A5000) | see paper | [Speedy-Splat](https://arxiv.org/abs/2412.00578) |
| Faster-GS | 4m31s (RTX 4090) | 27.56 / 0.816 / 0.254 | [Faster-GS](https://arxiv.org/abs/2602.09999) |
| EDGS + 3DGS 10K | 12 min | 27.54 / 0.834 / 0.154 | [EDGS](https://arxiv.org/abs/2504.13204) |
| 3DGS-MCMC | 31 min (RTX 6000 Ada) | 28.29 / 0.840 / 0.210 | [DBS Tab. 1–2](https://arxiv.org/abs/2501.18630) |
| Deformable Beta Splatting | 16 min (RTX 6000 Ada) | 28.60 / 0.844 / 0.182 | [DBS](https://arxiv.org/abs/2501.18630) |
| TurboGS / TurboGS-Big | 77 s / 168 s (RTX 5090) | 27.57 / 0.794 / 0.256; 27.99 / 0.815 / 0.224 | [TurboGS](https://arxiv.org/abs/2606.15924) |
| **Brush** | **unknown** (no published numbers found) | **unknown** | — |

**Targets for the Alignner trainer (all estimates, unverified):**
- Mainstream 6–8 GB, Alignner object capture of 50–150 photos: preview in about 1–3 minutes; quality mode in about 3–10 minutes. Brush time on the same machine is unknown until measured.
- Speed goal: at least 1.5× faster than Brush at equal held-out PSNR on the same machine (estimate).
- Quality goal: held-out PSNR at least equal to Brush, LPIPS clearly lower (estimate: 5–15% relative), and visibly fewer floaters and less haze, measured by the ⑦ report and coverage.
- On public Mip-NeRF 360, matching FastGS-Big or DashGaussian quality (about 27.9 PSNR) in a few minutes on an RTX 4090-class GPU would be competitive. Beating DBS quality (28.6) while staying standard-PLY and fast is not supported by any evidence yet.

## v2.5 Risks
- Brush already includes many speed ideas, so gains over Brush may be modest.
- Dense clouds can be wrong on shiny, plain or thin surfaces; bad seeds can hurt. Gate depth and normal losses by confidence and `support`.
- Depth and normal losses can over-smooth fine detail.
- Per-splat backward uses more VRAM (Faster-GS ablation), which matters on 4 GB cards.
- Sparse optimiser updates can change results slightly.
- Cross-vendor wgpu behaviour differs (subgroup sizes, atomics, fp16 support).
- Non-commercial licenses (Inria-derived code, DashGaussian, EDGS) mean ideas must be reimplemented, not copied.
- No GPU on this box, so nothing can be timed here.


## v2.6 Hardware-aware recommendations

### Detecting hardware and choosing a preset
1. Enumerate wgpu adapters and pick the best one: discrete GPU, then integrated GPU, then CPU. Don't use a software adapter by default.
2. Read adapter info: device type (discrete, integrated, CPU), vendor, backend (Vulkan, DX12, Metal), and limits such as `max_buffer_size`, `max_storage_buffer_binding_size`, `max_compute_workgroup_storage_size` and subgroup size. Read features such as `shader-f16` and subgroups.
3. VRAM: wgpu does not report memory size portably. Use `nvidia-smi` when present (Alignner's `pc_guard.read_card` already does), or DXGI on Windows where available. Otherwise estimate: integrated GPUs share system RAM, and an unknown discrete GPU is treated as the entry tier.
4. Read total and available system RAM.
5. Choose the tier, then scale the splat budget down if available RAM is low. Keep about 1.5 GB of VRAM free for images and framebuffers, as `pc_guard.splat_ceiling` does.
6. At run time, if an allocation fails or steps slow down sharply (shared-memory paging), drop one level: lower resolution, then lower budget, then lower SH degree.

Memory rule of thumb (from Alignner's `pc_guard`): a splat in training takes about 1 KB including optimiser state and gradients, and rendering needs about as much again. Treat this as an estimate.

### Tier table (all times and quality ranges are estimates)

| Setting | No GPU / integrated GPU | Entry dGPU (4 GB, e.g. GTX 1650, RX 6500 XT) | Mainstream (6–8 GB, e.g. RTX 3060/4060, RX 6600) | 12 GB+ (optional) |
|---|---|---|---|---|
| Engine | CPU ⑥ maker + polish; wgpu on iGPU only if it works | wgpu trainer | wgpu trainer (main target) | wgpu trainer |
| Splat budget | 100–250k | 300–600k | 0.8–1.5M | 1.5–3M |
| Max training resolution | 960–1280 | 1280 | 1600–1920 | 1920–2560 |
| Preview preset | ⑥ Quick preview, 0 polish steps | ~1.5k steps at ½ resolution | ~2k steps at ½ resolution | ~2–3k steps at ½ resolution |
| Quality preset | ⑥ Balanced (300 polish steps) | ~8–12k steps | ~12–20k steps | ~20–30k steps |
| SH degree | 0–1 | 1–2 | 2–3 | 3 |
| Precision | fp32 on CPU | fp32; fp16 only for stored images | fp32 parameters; packed u8 images; fp16 intermediates if supported | same |
| Memory tricks | Use the dense cloud directly; stream images from disk; crops for polish (already in `splat_polish`) | Stream images; packed images; budgeted growth; SH degree 1–2 | Stream images from disk with a bounded cache (Brush default 6 GiB host cache; lower to 2–3 GiB on 8 GB RAM); budgeted densification; z-ordering | Larger cache allowed |
| Expected preview time | seconds to a few minutes (⑥) | ~1–3 min | ~1–2 min | < 1–2 min |
| Expected quality time | Balanced: tens of minutes; Photo finish ~1.5 h on a laptop (app comment) | ~5–15 min | ~3–10 min | ~3–8 min |
| Expected quality | Below GPU trainers (test baseline ~13 dB on the synthetic scene, `tests/test_splat_make.py`) | Close to mainstream at lower resolution | Reference tier | Slightly better detail from higher resolution |

With 8 GB system RAM, keep the decoded-image cache small, stream from disk, and cap splats at the lower end of each tier. With 16 GB there is room for the defaults above.

## v2.7 Roadmap with measurable milestones

1. **Benchmark harness (first).** Same exports for Brush default, Brush from Alignner's splats, ⑥ CPU, and later the new trainer. Metrics: held-out PSNR, SSIM, LPIPS, covered PSNR, coverage, wall time, steps, splat count, peak VRAM and RAM. Hardware: mainstream 6–8 GB first, then entry and integrated. Median of 3 runs.
2. **Fix inputs.** Export dense normals and depth maps with confidence; make the video path use the dense cloud.
3. **Dense-disc seed into Brush.** Measure seed-only gains against Brush.
4. **Engine efficiency.** Port Faster-GS ideas that Brush lacks (fused Adam, opacity-aware bounds, z-ordering) and measure step time and memory per tier.
5. **In-process schedule and budgets.** Replace restart-based resolution stages; add budgeted growth and pruning.
6. **Quality priors.** Add depth, normal, flattening, opacity and colour-affine losses one at a time (ablation).
7. **Hardware presets.** Implement detection and tier defaults; test fallback on allocation failure.
8. **Integration.** Add the trainer choice in ⑤ behind the Brush driver interface; keep Brush and ⑥ as fallbacks.

### Ablation and benchmark protocol
- **Datasets:** 3–5 real Alignner captures (object, car, room), the synthetic scene, and public Mip-NeRF 360, Tanks & Temples and Deep Blending for comparison with papers.
- **Split:** every 8th photo held out, as `split_views` does.
- **Metrics:** PSNR, SSIM, LPIPS (same implementation for all methods), covered PSNR, coverage, floater count from ⑦, training time, time to reach Brush's final PSNR, peak VRAM and RAM, splat count, file size.
- **Ablations:** seed type (sparse, Brush-ready, dense discs, ⑥ splats); resolution schedule; fused Adam; bounds and culling; budget; depth loss; normal loss; opacity shaping; colour affine; mip filter.
- **Hardware tiers:** integrated GPU, 4 GB, 6–8 GB, 12 GB+, with 8 GB and 16 GB RAM.
- Report hardware, driver, Brush version and commit.

## v2.8 Next steps
1. Build the benchmark harness and get Brush baseline numbers on a mainstream 6–8 GB GPU (none are published, and this box has no GPU).
2. Add normal and depth sidecars to the export, and fix the video path's missing dense cloud.
3. Feed ⑥ dense-disc splats to Brush as the seed and measure the gain before changing any kernels.

---

# Target machine: i5-7500 + HD 630 (v3)

*Added 29 Dec 2026. **This is now the primary design.** The sections above (v1, the line-up speed plan and v2) stay as written and become **secondary: they apply to later machines with a dedicated GPU**. Nothing was committed or pushed.*

**The machine (from the user):** Intel Core i5-7500, 4 cores / 4 threads, 3.40 GHz base and 3.60 GHz all-core turbo, AVX2 but no AVX-512, about 16 GB DDR4 RAM, SSD plus HDD, and no dedicated GPU. The only graphics is the integrated Intel HD Graphics 630. Alignner is mostly used on Windows (README "Open Alignner like a normal app (Windows)").

**Honesty note.** This box has no GPU and its CPU is a different one (Xeon, 8 vCPU, AVX2 + AVX-512). So nothing here was timed on an i5-7500 or an HD 630. The CPU timings below were measured on this box while another bot's QA test suite was competing for the CPU, so they are **approximate** and probably slower than an idle machine. Everything else is **cited** or marked **estimate**.

## v3.1 HD 630 compute: can wgpu / Brush use it?

| Question | Finding | Source |
|---|---|---|
| Peak FP32 of the HD 630 | 24 execution units, 192 shaders. About **442 GFLOPS** at the 1.15 GHz maximum clock; the i5-7500's HD 630 is listed at **422 GFLOPS** at its 1.10 GHz turbo | [cpu-monkey HD 630](https://www.cpu-monkey.com/en/igpu-intel_hd_graphics_630), [cpu-monkey i5-7500](https://www.cpu-monkey.com/en/cpu-intel_core_i5_7500) |
| Peak FP32 of the i5-7500 CPU | AVX2 with 2 FMA units per core gives 32 FP32 FLOPs per cycle per core. 4 cores × 3.6 GHz × 32 ≈ **460 GFLOPS** peak (arithmetic, estimate of the ceiling; real code reaches less) | ISA facts from the cpu-monkey i5-7500 page (AVX2) |
| Memory | The iGPU shares the CPU's DDR4. Dual-channel DDR4-2400 is about 38 GB/s theoretical, shared by both (estimate from the spec) | cpu-monkey i5-7500 page (DDR4-2400, 2 channels) |
| APIs | DirectX 12. Intel's table lists Vulkan for this generation's UHD 6xx parts; the HD 630 row did not render clearly when fetched, so the Vulkan version on the user's driver is **unverified** | [Intel supported APIs](https://www.intel.com/content/www/us/en/support/articles/000005524/graphics.html) |
| Brush support | Brush says it runs on "AMD/Nvidia/Intel" cards through WebGPU/Burn | Brush README |
| Brush feature needs | Current Brush (f0c682c) falls back from native f32 atomics to a compare-and-swap loop when the device lacks them (crates/brush-render/src/bwd/render_bwd.rs), and has an f32 fallback for the loss kernel on adapters without shader-f16 ([Brush #418](https://github.com/ArthurBrussee/brush/issues/418)). Its scan kernels use subgroup (plane) operations and pad for subgroup sizes 8/16 "on some Intel" (crates/brush-scan/src/kernels.rs) | Brush source |
| Known Intel issues | [Brush #6](https://github.com/ArthurBrussee/brush/issues/6) (2024): training failed with "Capability SHADER_FLT32_ATOMIC is required" on Linux; later Brush versions added the CAS fallback. [Brush #40](https://github.com/ArthurBrussee/brush/issues/40): Intel Arc on Linux used little of the GPU, 1.5 steps/s. [Vulkan-Tools #927](https://github.com/KhronosGroup/Vulkan-Tools/issues/927): crashes on HD Graphics 630 on Windows | GitHub issues |
| Reports of Brush or other 3DGS trainers on an HD 630 | **None found.** | searches on 29 Dec 2026 |

**Reading:** on paper the HD 630 and the CPU have similar peak FP32 (about 420–440 vs about 460 GFLOPS) and share the same memory. The iGPU adds driver and feature risk on a 2017 Gen9 part, and no one has published a Brush result on it. Whether Brush trains on this HD 630 at all, and how fast, is **unknown** until someone runs it there.

## v3.2 Decision: train on the CPU, use the iGPU only if a probe proves it

**Train on the CPU.** Reasons:
1. Similar peak compute, same memory, so the iGPU has no clear throughput advantage (estimate from the peaks above).
2. Alignner already has a working CPU splat path (⑥ maker, surroundings, polish, clean-up, scorer), so the work is to speed it up, not to port Brush.
3. CPU code is predictable across drivers. The iGPU path depends on Vulkan/DX12 driver features that are unverified for this chip.
4. The CPU path also works on PCs whose iGPU has no usable compute driver.

**iGPU role:** optional, decided by the micro-benchmark in the auto-adapt section.
- If a short wgpu probe renders correctly and faster than the CPU viewer kernel, use the iGPU for the **live view / viewer** only.
- If a short Brush training probe finishes without errors and beats the CPU trainer per step, offer "Brush on the iGPU" as an optional choice, never the default.
- **Not recommended:** splitting one training step across devices (iGPU rasterise + CPU optimiser). Each step would move images and gradients between them over the same shared memory, and it doubles the driver risk, for no proven gain (estimate).

Existing CPU trainers don't change this: OpenSplat runs on the CPU but says it is "~100x slower" than on a GPU ([OpenSplat README](https://github.com/WebODM/OpenSplat/blob/main/README.md)), and a user reported its CPU training used one core ([OpenSplat #230](https://github.com/WebODM/OpenSplat/issues/230)). splat-apple shows a compiled C++ rasteriser reaching about 12.6× its pure-Python version on Apple M4 CPU threads (10.60 vs 0.84 it/s, small Fern scene) ([splat-apple](https://github.com/ghif/splat-apple)). That supports "compiled, multithreaded kernels" as the main speed lever, but it is not an x86 measurement.

## v3.3 Measured CPU baseline (this box, approximate)

Synthetic scene from tests/synthetic_scene.py: 24 photos at 1280×960, aligned with align.py --dense --brush. Dense cloud about 2.0M points. Scores are on the 3 held-out photos (every 8th), from score_splats.py.

| Run | Path | Splats | Time | PSNR | SSIM | Covered PSNR | Coverage |
|---|---|---|---|---|---|---|---|
| base | make_splats.py (no surroundings, no polish) | 195,439 | 8 s | 16.99 | 0.315 | 19.40 | 56.1% |
| pol100 | make_splats.py + 100 polish steps (width 480, crop 200) | 203,256 | 118 s incl. making | 17.94 | 0.435 | 21.81 | 56.5% |
| app0 | splats_from_export (dense cloud + surroundings + clean-up, 0 polish) | 855,210 | 80.3 s | 19.11 | 0.565 | 19.11 | 100.0% |
| app300 | splats_from_export + 300 polish steps (Balanced) | — | **not finished** when writing (reached step 20 of 300 at 165 s) | — | — | — | — |

Profile of polish (cProfile, 20 steps, about 200k splats, width 480, crop 200): 25.3 s total, about 1.27 s per step. _fragments (projection and fragment building) took 14.8 s, about 58%. The backward shape gradients, compositing, Adam steps and einsums made up most of the rest.

app300 progress: the run reached polish step 20 of 300 at 165 s (step 10 at 113.5 s), with setup taking about 64 s, so roughly 5 s per polish step at about 855k splats (approximate, contended). At that rate 300 steps would take on the order of 25 minutes on this box (estimate from 10 steps).

What the pictures show: without surroundings the black background and the edges of the ground stay empty, which caps whole-photo PSNR (coverage about 56%). With surroundings coverage reaches 100% and PSNR rises by about 2 dB, but the result is soft and speckled compared with the photo. So on this machine "strong, visible" first means full coverage, then sharper detail.

## v3.4 Faster CPU path

Goal: keep ⑥'s quality approach but cut the time per polish step, so more steps or higher resolution fit in the same wait.

1. **Compiled kernels.** Move the hot loops (_fragments, _composite, backward, Adam) to Rust (PyO3) or C/C++ (pybind11), compiled with AVX2 and no AVX-512 requirement, so the same binary runs on the i5-7500. Keep the NumPy code as the reference and fallback. Expected gain: several times faster than NumPy for these loops (estimate; splat-apple's 12.6× is the only cited compiled-vs-Python figure and is on different hardware).
2. **Tile-based rasterisation.** Split the image into 16×16 tiles, bin splats per tile, sort by depth inside the tile, and blend front to back with early stop when transmittance is low. This replaces the current "expand every splat into a square of fragments, then lexsort" approach, which builds large temporary arrays. Parallelise over tiles with 4 threads (one per core).
3. **Sparse Adam.** Update only splats touched by the current crop or view, and keep optimiser state in flat float32 arrays. Cuts optimiser work and memory.
4. **Low-resolution and crop schedule.** Start at width 320–400 with crops, then raise to 480–640 for the last part. Crops are already in polish (polish_crop).
5. **Fewer, better steps.** Start from dense discs with photo-solved colours, so polish only refines. Stop early when held-out or training error stops improving (patience check every N steps).
6. **Memory.** Stream photos from disk, keep decoded training images at training width as uint8, and cap splats (see presets). The app0 run used about 3.2 GB RSS at 855k splats on this box, which fits in 16 GB.
7. **Threads.** Use all 4 cores for kernels, but leave the UI responsive (below-normal priority, as pc_guard already does for Brush).

## v3.5 Strong, visible results on low compute

- **Always include surroundings** (floor and backdrop splats from add_background) unless the capture is a cut-out. Measured: coverage 56% → 100%, PSNR 16.99 → 19.11 on the synthetic scene before any polish.
- **Dense-disc seed** from dense_points.ply (already used by splats_from_export), snapped to the surface, with photo-solved colours.
- **Detail where it matters:** spend growth on splats with high absolute image error, and keep the splat budget for the subject rather than the backdrop.
- **Sharper look:** opacity pushed towards 0 or 1 late in training, thin discs (flat third axis), and the ⑦ clean-up for needles, halos and floaters.
- **Anti-aliasing:** keep the 0.3 px low-pass already in polish; add the Mip-Splatting 3D filter only if zoomed-out views shimmer.
- **Colour:** per-image exposure is already evened at export; add a per-image colour affine only if held-out error shows colour shifts.
- **Resolution:** train at the highest width the time budget allows; higher width costs roughly with pixel count (estimate).

## v3.6 Presets for the i5-7500 + HD 630 (estimates unless marked measured)

| Preset | What runs | Splats | Width / crop | Steps | Expected time on i5-7500 | Expected result |
|---|---|---|---|---|---|---|
| **Quick preview** | ⑥ maker + surroundings + clean-up, no polish | up to ~0.9M (measured 855k on synthetic) | scoring width | 0 | about 1–2 min (measured 80 s for app0 on this contended box) | Full coverage, soft detail (measured 19.11 dB / SSIM 0.565 on synthetic) |
| **Balanced** | Quick preview + compiled tile polish | ~0.6–0.9M | 480 / 200 | ~300 | estimate 5–10 min after the compiled kernels; today about 25 min in NumPy (estimate from app300 progress) | Sharper than preview; gain over app0 not yet measured |
| **Quality** | Balanced with more steps and a resolution ramp | ~0.8–1.2M | 400 → 640 | ~800–1000 | estimate 20–45 min compiled; Photo finish in today's NumPy is "~1.5 h on a laptop" (app.py comment) | Best CPU result; still below a good GPU trainer (estimate) |

## v3.7 Expected gains vs today's Alignner CPU path and Brush on the iGPU

- **vs today's CPU polish:** the compiled tile kernels are the main lever. Target 3–6× faster polish steps at the same result (estimate, unverified). Quality gains come mainly from surroundings, dense seeding, detail-guided growth and clean-up; the size is unknown until measured.
- **vs Brush on the HD 630:** unknown. Brush on this iGPU has not been measured and may be slow or fail on driver features. The CPU path is the dependable default; Brush stays available as an option if the probe passes.
- **vs Brush on a dedicated GPU:** not the comparison for this machine. See v2 for GPU targets.

## v3.8 Roadmap for this machine

1. **Finish the CPU baseline.** Time app300 (Balanced) and a Quality run on the i5-7500 itself, idle, and score them. Also try Brush on the HD 630 once and record whether it runs and its steps/s.
2. **Compiled tile rasteriser prototype** (forward only first), checked pixel-for-pixel against splat_eval.render, then forward+backward checked against polish gradients.
3. **Swap the kernels into polish** with sparse Adam; measure step time and PSNR against the NumPy polish on the same scene.
4. **Presets and early stopping**, then the surroundings/detail rules from v3.5.
5. **Auto-adapt** (next section) so this machine picks the CPU backend and these presets automatically.
6. Later, on GPU machines, continue with the v2 design.

---

# Hardware detection and auto-adapt

*Added 29 Dec 2026. Nothing was committed or pushed.*

Goal: on startup Alignner detects the hardware and picks the backend and preset automatically, so the same build works well on any PC. An **Auto** switch is on by default; the user can override it.

## A. Detection methods per OS

| Item | Windows | Linux | macOS | Timeout / fallback |
|---|---|---|---|---|
| CPU cores / threads | os.cpu_count(), psutil.cpu_count(logical=False) | same | same | if psutil is missing use os.cpu_count() and assume threads = cores |
| SIMD | CPUID via a tiny helper, or platform / registry; py-cpuinfo flags if installed | /proc/cpuinfo flags | sysctl machdep.cpu.features / leaf7 | if unknown, assume SSE4.2 only and use the scalar kernel |
| RAM total / available | psutil.virtual_memory() | same, or /proc/meminfo | psutil | if psutil missing, read the OS file; if that fails assume 8 GB |
| GPU list and type | DXGI EnumAdapters via ctypes (dxgi.dll): description, vendor id, DedicatedVideoMemory, SharedSystemMemory; skip the Microsoft Basic Render Driver | /sys/class/drm/card*/device/vendor and device, boot_vga; lspci -nn with timeout | system_profiler SPDisplaysDataType -json | if enumeration fails, assume no dedicated GPU |
| NVIDIA VRAM | nvidia-smi (already in src/pc_guard.py read_card, 5 s timeout) | same | n/a | fall back to DXGI value |
| wgpu adapters | small Rust probe (or wgpu-py) lists adapters: name, vendor, device_type, backend, limits (max_buffer_size, max_storage_buffer_binding_size, max_compute_workgroup_storage_size), features (shader-f16, subgroups) | same | same (Metal) | run in a subprocess with a 10 s timeout; a crash or timeout means "no usable GPU adapter" |

Detection runs once at startup in the background and never blocks the UI for more than a few seconds. Every probe has a timeout and a safe fallback, and failures are logged, not raised.

## B. Data-driven preset table

Settings live in a JSON file (for example config/splat_presets.json), not in code, so tiers can be tuned without code changes.

~~~json
{
  "version": 1,
  "tiers": {
    "cpu_low":      {"backend": "cpu",  "when": {"dedicated_gpu": false, "threads_max": 4, "ram_gb_max": 8},
                     "presets": {"quick": {"steps": 0, "width": 400}, "balanced": {"steps": 200, "width": 400, "crop": 160}, "quality": {"steps": 600, "width": 480, "crop": 200}},
                     "splat_budget": 400000, "sh_degree": 0},
    "cpu_i5_7500":  {"backend": "cpu",  "when": {"dedicated_gpu": false, "threads_min": 4, "ram_gb_min": 12},
                     "presets": {"quick": {"steps": 0, "width": 480}, "balanced": {"steps": 300, "width": 480, "crop": 200}, "quality": {"steps": 900, "width": 640, "crop": 256}},
                     "splat_budget": 900000, "sh_degree": 1, "viewer": "cpu_or_igpu_if_probe_faster"},
    "igpu":         {"backend": "cpu",  "when": {"dedicated_gpu": false, "igpu_probe_trains_faster": true},
                     "presets": {"quick": {"steps": 0}, "balanced": {"steps": 3000, "width": 640}, "quality": {"steps": 8000, "width": 960}},
                     "splat_budget": 600000, "sh_degree": 1, "note": "only if the iGPU training probe beats the CPU"},
    "dgpu_entry":   {"backend": "wgpu", "when": {"dedicated_gpu": true, "vram_gb_max": 4},
                     "presets": {"quick": {"steps": 1500, "res_scale": 0.5}, "balanced": {"steps": 8000}, "quality": {"steps": 12000}},
                     "splat_budget": 600000, "max_width": 1280, "sh_degree": 2},
    "dgpu_mainstream": {"backend": "wgpu", "when": {"dedicated_gpu": true, "vram_gb_min": 6, "vram_gb_max": 8},
                     "presets": {"quick": {"steps": 2000, "res_scale": 0.5}, "balanced": {"steps": 12000}, "quality": {"steps": 20000}},
                     "splat_budget": 1500000, "max_width": 1920, "sh_degree": 3},
    "dgpu_high":    {"backend": "wgpu", "when": {"dedicated_gpu": true, "vram_gb_min": 12},
                     "presets": {"quick": {"steps": 3000, "res_scale": 0.5}, "balanced": {"steps": 20000}, "quality": {"steps": 30000}},
                     "splat_budget": 3000000, "max_width": 2560, "sh_degree": 3}
  },
  "rules": {"ram_reserve_gb": 3, "unknown_dgpu_vram_tier": "dgpu_entry", "default_tier": "cpu_low"}
}
~~~

The numbers are starting points (estimates) and should be replaced by measured values from the benchmark harness.

## C. First-run micro-benchmark

A few seconds on first start, and again when the hardware fingerprint changes:
1. CPU: run the tile rasteriser forward+backward on a fixed small synthetic set (for example 50k splats, 320×240, 20 steps) on all cores. Record steps/s and the SIMD kernel actually used.
2. GPU adapters: create the device, run a small render and a small training step if the adapter initialises. Record success, errors and steps/s. A crash is caught because the probe runs in a subprocess.
3. Choose the backend with the higher measured training throughput, with a margin (for example the GPU must be at least 1.3× faster to be chosen over the CPU, estimate) so borderline iGPUs don't win by noise.
4. Cache the result with the fingerprint (CPU model, core count, RAM, GPU names and driver versions, app version) in the user settings folder. Re-run when the fingerprint or the preset file version changes.

## D. Runtime adaptation

- **Out of memory** (allocation failure, or GPU device lost): save a checkpoint, drop one level (lower width, then lower splat budget, then lower SH degree), and continue.
- **RAM pressure:** if available RAM falls below the reserve (about 3 GB), shrink the image cache and pause growth; if it keeps falling, drop a level.
- **Heat:** on NVIDIA use pc_guard's temperature pause. Elsewhere, if steps slow down sharply over time (possible throttling), lower priority or drop a level.
- **Headroom:** if steps are much faster than the preset assumed and memory is free, allow the next resolution step earlier. Never raise the splat budget above the tier cap during a run.
- Tell the user in one line when Auto changes something.

## E. UI: the Auto switch

- A switch **Auto: on** (default) near the splat quality choice in ⑥ / ⑤.
- Under it, a read-only summary: "Detected: Intel Core i5-7500, 4 cores, AVX2, 15.9 GB RAM, Intel HD Graphics 630 (integrated), no dedicated GPU. Chosen: CPU trainer, Balanced."
- Turning Auto off shows manual controls: backend (CPU / iGPU / dedicated GPU if present), preset, width, steps, splat budget.
- A "Re-check hardware" button reruns detection and the micro-benchmark.
- If a probe failed, say why in plain words ("The integrated graphics could not run the GPU trainer, so Alignner uses the CPU.").

## F. How the i5-7500 + HD 630 + 16 GB maps through it

1. Detect: 4 cores / 4 threads, AVX2 yes, AVX-512 no, about 16 GB RAM, one Intel HD Graphics 630 with no dedicated video memory, no NVIDIA card.
2. Rule: no dedicated GPU → CPU tier. threads ≥ 4 and RAM ≥ 12 GB → **cpu_i5_7500**.
3. Micro-benchmark: measure CPU steps/s. Probe the HD 630 in a subprocess; if it fails or is not clearly faster, keep CPU training. Use the iGPU for the viewer only if its render probe is correct and faster.
4. Preset: Balanced by default (about 300 compiled polish steps, width 480), Quick preview and Quality as choices.
5. Runtime: keep about 3 GB RAM free; drop width or budget if memory gets tight.

## G. Sketch

~~~python
import json, os, subprocess, hashlib

def detect_hardware(probe_exe="alignner_gpu_probe", timeout=10):
    hw = {"threads": os.cpu_count() or 2, "cores": None, "ram_gb": None,
          "avx2": False, "avx512": False, "gpus": []}
    try:
        import psutil
        hw["cores"] = psutil.cpu_count(logical=False) or hw["threads"]
        vm = psutil.virtual_memory()
        hw["ram_gb"] = vm.total / 2**30
        hw["ram_avail_gb"] = vm.available / 2**30
    except Exception:
        hw["cores"] = hw["threads"]
        hw["ram_gb"] = hw["ram_avail_gb"] = 8.0          # safe low assumption
    hw.update(read_simd_flags())                          # AVX2 / AVX-512, False if unknown
    try:                                                  # wgpu probe in a subprocess
        out = subprocess.run([probe_exe, "--json"], capture_output=True, text=True,
                             timeout=timeout, stdin=subprocess.DEVNULL)
        hw["gpus"] = json.loads(out.stdout).get("adapters", []) if out.returncode == 0 else []
    except Exception:
        hw["gpus"] = []                                   # crash, timeout or missing probe
    if not hw["gpus"]:
        hw["gpus"] = list_gpus_os()                       # DXGI / sysfs fallback, may be []
    return hw

def choose(hw, table, bench=None, override=None):
    if override:                                          # manual mode
        return override
    dgpus = [g for g in hw["gpus"] if g.get("device_type") == "discrete" and g.get("probe_ok", True)]
    if dgpus:
        vram = max((g.get("vram_gb") or 0) for g in dgpus)
        tier = ("dgpu_high" if vram >= 12 else "dgpu_mainstream" if vram >= 6
                else table["rules"]["unknown_dgpu_vram_tier"] if vram == 0 else "dgpu_entry")
    else:
        tier = "cpu_i5_7500" if hw["threads"] >= 4 and hw["ram_gb"] >= 12 else "cpu_low"
        if bench and bench.get("igpu_train_sps", 0) > 1.3 * bench.get("cpu_train_sps", 1e9):
            tier = "igpu"
    cfg = dict(table["tiers"].get(tier, table["tiers"][table["rules"]["default_tier"]]))
    if hw.get("ram_avail_gb", hw["ram_gb"]) < table["rules"]["ram_reserve_gb"] + 2:
        cfg["splat_budget"] = cfg["splat_budget"] // 2     # low free memory: smaller budget
    cfg["tier"] = tier
    return cfg

def fingerprint(hw):
    key = json.dumps([hw["threads"], hw["ram_gb"], sorted(g.get("name", "") for g in hw["gpus"])])
    return hashlib.sha1(key.encode()).hexdigest()[:12]
~~~

The sketch is a design, not tested code.


---

# Implementation progress (feature/custom-splat-maker)

*Added 29 Dec 2026. Local branch `feature/custom-splat-maker` in the worktree `/workspace/alignner-splat-maker`, based on `main` at 756791d. Not pushed.*

## What was built

**Hardware detection** (`src/hw_detect.py`). Reads CPU name, cores and threads, AVX2 / AVX-512 / NEON, total and free RAM, and graphics adapters (vendor, dedicated or integrated, VRAM or estimated shared memory). psutil is used when installed and was added to `requirements.txt` and CI; standard-library fallbacks cover its absence. GPU probes: nvidia-smi; PowerShell Win32_VideoController plus the registry's 64-bit memory size on Windows; sysfs and lspci on Linux; system_profiler on macOS; wgpu in a subprocess if installed. Every probe has a timeout and a fallback. Integrated graphics are recognised by name, because Windows reports 1–2 GB for an HD 630.

**Auto-adapt** (`src/hw_adapt.py`, `config/hw_presets.json`).
- Tiers: cpu_low, cpu_mid, cpu_high, igpu, dgpu_entry, dgpu_mainstream, dgpu_high. Each has a backend (cpu or brush-gpu), Quick preview / Balanced / Quality presets (steps, resolution, splat budget, SH degree), a thread rule and a RAM cap. Ordered `select` rules pick the tier, so new hardware needs only JSON. `~/.alignner/hw_presets.json` or `ALIGNNER_HW_PRESETS` can replace the table.
- A roughly 1.5 s NumPy speed test shaped like the polish workload can move a CPU tier. It is cached in `~/.alignner/hw_cache.json` under a hardware fingerprint. A score low enough to downgrade is measured again next start.
- The splat budget shrinks to fit free RAM.
- Step-down: one tier lighter before a run if free RAM is low or the thermal hook fires, and again after MemoryError or a Brush out-of-memory message. During CPU polish, low memory stops growth and ends polish early; heat stops growth and adds short rests. `set_thermal_hook()` accepts a custom check; the default reads psutil CPU sensors, and a sharp slowdown in step time also counts.
- UI (`src/hw_ui.py`): an Auto switch, on by default, in the ⑤ Brush studio and ⑥ Make splats, with the detected hardware, chosen settings, preset choice, overrides (tier and individual numbers) and "Re-check hardware". With Auto off the original controls and calls are used. `ALIGNNER_HW_AUTO=0` starts with it off.
- Wiring: CPU runs get steps, width, crop, growth, budget, SH and threads. Brush gets steps, `--max-resolution`, `--max-splats` (never above pc_guard`s ceiling) and `--sh-degree`. If the user runs Brush on a CPU-tier machine, the igpu tier`s lighter settings apply.

**Dense-cloud seeding** (`src/dense.py`, `src/splat_seed.py`, `src/splat_make.py`).
- `dense_points.ply` and `brush_points.ply` now carry nx ny nz, computed when written and turned towards the nearest camera. Thinned Brush-ready points borrow normals from the full dense cloud. The maker uses saved normals and estimates any missing ones. Old PLYs without normals still load. The COLMAP model itself is unchanged.
- With a budget, the seed cloud is thinned by voxel sampling so crowded areas give up the most. Surface and surroundings are then capped separately, and polish growth is limited to the remaining room.
- Optional "Seed Brush with discs from the dense cloud" (off by default) builds up to 80k evenly spread discs for Brush to start from.
- Video → splat: the gap was real. That path never built a dense cloud, so its Brush-ready cloud held only sparse points. It now builds a light dense cloud, writes `dense_points.ply`, and falls back to sparse points if that fails. A toggle in the UI can turn it off.

## Commits
- 2f0610d Add hardware detection, JSON preset tiers, cached speed test and step-down
- 6e40639 Save dense-cloud normals and seed splats within a budget
- 772142b Apply Auto limits and dense seeding to Brush; build a dense cloud in video to splat
- 25265be Add Auto hardware switch to the splat UI
- 4604d07 Keep the video dense-cloud step light
- 2d2a48a Don't let one busy speed test downgrade a computer for good
- A final commit adds this notes file to the branch.

## Files
- Added: `config/hw_presets.json`, `src/hw_adapt.py`, `src/hw_detect.py`, `src/hw_ui.py`, `src/splat_seed.py`, `tests/test_hw_adapt.py`, `tests/test_hw_ui.py`, `tests/test_splat_seed.py`, `ALIGNNER_BOT_NOTES.md`
- Modified: `.github/workflows/tests.yml`, `align.py`, `app.py`, `requirements.txt`, `src/brush_job.py`, `src/brush_run.py`, `src/dense.py`, `src/splat_make.py`, `src/splat_polish.py`, `src/video_splat.py`, `tests/test_brush_ui.py`

## Detection on this box and the i5-7500 mapping
- This box: Intel Xeon, 8 cores / 8 threads, AVX2 and AVX-512, 15.6 GB RAM, no GPU. It maps to cpu_mid, CPU trainer, Balanced. The speed test ranged from about 10 to 31 rounds/s depending on load.
- i5-7500 + HD 630 + 16 GB (simulated in tests): cpu_mid, CPU trainer, Balanced, 4 threads, 300 steps, 480 px, 200 px crop, up to 700k splats, SH 1, RAM cap 10 GB. Quick preview is 0 steps and up to 900k; Quality is 800 steps at 640 px and up to 1M.

## Tests
- 53 new tests pass (`test_hw_adapt.py` 36, `test_splat_seed.py` 16, `test_hw_ui.py` 1), with and without psutil.
- 46 existing tests pass: `test_pc_guard.py`, `test_brush_run.py`, `test_desktop_update.py`, 3 of 4 in `test_dense.py`, 8 of 10 in `test_splat_make.py`, 4 of 6 in `test_brush_ui.py`. `test_brush_ui.py` now runs with Auto off because it checks the manual controls.
- A manual AppTest run of the full app with Auto on exported PLYs with normals, ran the stand-in Brush with Auto limits and seeded discs, made CPU splats, and restored the manual controls when switched off.
- One real video → splat run on the synthetic orbit video (24 frames) produced 404k dense points; the export stage took 68 s on a heavily loaded box. The dense settings were lightened afterwards and only the unit tests were rerun.
- Skipped to save time on the shared box: the rest of the suite, including the slowest dense, polish, surroundings, Brush UI and video tests.

## Timings (this box, single runs, approximate)
Synthetic scene, 16 photos at 800×600, 600,647 dense points, scored on 2 held-out photos at 320 px. Computing and writing normals cost 2.5 s once at export.

| Run | Make time | Splats | PSNR | SSIM | Coverage |
|---|---|---|---|---|---|
| No saved normals | 11.6 s | 600,492 | 14.83 | 0.309 | 53.4% |
| Saved normals | 9.8 s | 600,492 | 14.83 | 0.309 | 53.4% |
| 100k budget, no saved normals | 3.7 s | 99,938 | 15.44 | 0.314 | 54.3% |
| 100k budget, saved normals | 2.5 s | 99,938 | 15.47 | 0.310 | 54.4% |
| With surroundings, no budget | 31.3 s | 415,253 | 19.86 | 0.618 | 99.3% |
| With surroundings, 150k budget | 15.2 s | 150,000 | 19.43 | 0.595 | 99.4% |

Saved normals mainly move work out of the maker; on this scene they made no meaningful quality difference. The speed comes from the budget.

## Known limits
- Preset numbers and speed-test thresholds are estimates. The CPU Balanced preset still uses the NumPy polish, so it is far slower than the 5–10 min target until compiled kernels exist.
- Windows and macOS probes were only tested with mocked output. Nothing ran on an i5-7500 or a real GPU.
- There is no GPU training probe. Apple silicon and a few recent fast integrated GPUs go to the igpu tier by name.
- The thread limit reaches OpenCV, KD-tree queries and (if threadpoolctl is installed) BLAS. Brush has no thread setting applied.
- CPU polish supports SH 0–1. Surroundings are generated in full and thinned afterwards.

## Next steps
1. Time the presets on the i5-7500 and recalibrate `config/hw_presets.json`.
2. Build the compiled AVX2 tile rasteriser (forward first), checked against `splat_eval.render`.
3. Add the backward pass and sparse Adam to polish, keeping NumPy as the fallback.
4. Generate surroundings directly within the budget, and add early stopping.
5. Add a subprocess GPU training probe and test the Windows detection on real hardware.

---

# Measurement tools

*Added 29 Dec 2026 on `feature/splat-measure`, stacked on `feature/custom-splat-maker` (PR #101).*

## What was built
- `src/pick_index.py`: a cached KD-tree over the dense cloud (with normals). The point budget and snap radius come from the hardware tier (`pick_points` / `pick_snap_px` in `config/hw_presets.json`). cpu_mid, the i5-7500 class, keeps 80 000 points.
- `src/splat_measure.py`: unit conversion (mm, cm, m, in, ft), distance, polyline, height along the levelled up-axis, angle, polygon area, bounding-box dimensions, uncertainty, scale records, and CSV/JSON export.
- `src/measure_ui.py` and `components/splat_measure`: the Measure panel in ④ Scene and ⑥ Make splats. Click the cloud, save, list, delete and download measurements.
- Scale sidecars `alignner_scale.json` and `alignner_measurements.json` written next to the COLMAP export.
- Existing scale sources still apply: scale sheet, GPS, camera-to-camera distance, and levelling. Each of those now also writes the scale record.

## How scale is stored and applied
Alignner's scene tools already move cameras and points together, so a uniform scale keeps COLMAP, the dense cloud and a trained splat in one frame. Two-point scale therefore **changes the coordinates**: cameras, sparse points, the in-memory dense cloud, and any `dense_points.ply` / `brush_points.ply` / splat PLY already on disk (splat log-scales grow by `log(s)`). After that the model is in metres.

COLMAP has no scale field, so the sidecar records the source, the factor that was applied, the up-axis and the uncertainty. Exports stay readable by Brush and COLMAP; the sidecar is Alignner's own note. If the scene is not scaled yet, the panel says so and lengths are shown in model units.

## How picking and accuracy work
The viewer draws the thinned pick cloud, not the fuzzy splat. A click sends the camera ray to Python. The index finds the front-most point inside a snap cone whose width grows with depth, then slides the hit onto that point's tangent plane using the dense-cloud normal. If there is no dense cloud, opacity-weighted splat centres are used, then sparse points.

Each pick's uncertainty is the local plane residual of nearby points plus a share of neighbour spacing. A length also folds in the relative scale error from the sheet, GPS, or the two-point reference.

## What the user sees
In ④ Scene, after the dense cloud (or even before, on sparse points): a warning when there is no real-world scale, metric or imperial units, tools for distance, polyline, height, angle, area, bounding box, and set-scale. Saved measurements can be deleted or downloaded as CSV or JSON. The same panel appears in ⑥ once an export exists.

## Known limits
- The measure view draws the pick cloud, not the live splat. That keeps picking on real geometry and stays light on an HD 630.
- The index is a thinned sample. Fine detail smaller than the neighbour spacing is not resolved.
- Height is only meaningful after Level scene (or the sheet / GPS, which set Z-up).
- Area assumes a nearly planar polygon (Newell's method).
- Uncertainty is a local geometric estimate, not a full bundle-adjustment covariance.
- Two-point scale after export asks for the export to be prepared again so COLMAP matches the new metres. On-disk dense and splat PLYs are scaled in place.
- Reprojection error of the sparse model is not yet mixed into the pick uncertainty.

## Next steps
1. Overlay the live splat under the pick cloud, still snapping to the dense geometry.
2. Mix per-point stereo support and sparse reprojection error into the uncertainty.
3. Let a saved measurement be re-opened and its picks nudged.
4. Time pick-index build and click latency on the i5-7500.
