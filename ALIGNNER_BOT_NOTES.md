# Custom splat trainer/renderer for Alignner

Research and design notes for a Gaussian-splat trainer and renderer that is faster than Brush and gives stronger, more visible results, while staying compatible with Alignner's COLMAP export and dense cloud.
Repo inspected: \`MalvinMakhuthe13/alignner\` at commit \`5135097\` (2026-12-29 09:58 SAST). Brush inspected: \`ArthurBrussee/brush\` main at \`f0c682c\` (2026-12-22 16:24 SAST).
Nothing was committed or pushed. This file did not exist before these notes were written.

Rules used below: every benchmark number has a source link. Numbers marked **estimate** are my own projections and have not been measured. "Unknown" means I found no published figure.

---

## 1. What Alignner produces and how it drives Brush

### 1.1 Stack and limits
- **Python + Streamlit**, CPU only, no AI and no GPU for alignment (README "What it does", "Current limitations"). Dependencies are in \`requirements.txt\`: opencv-python-headless, numpy, streamlit, plotly, pillow, scipy, scikit-image, cryptography. CI runs on Python 3.11 (\`.github/workflows/tests.yml\`).
- README limitations: "a few minutes for ~50 photos; large sets (500+) are slow". The only camera model is **SIMPLE_RADIAL**, and fisheye is not supported.
- The target machines are ordinary Windows PCs (the one-line installer in the README), plus macOS and Linux. That means **NVIDIA, AMD and Intel GPUs, and machines with no usable GPU**. This matters for the choice of backend.
- GPU work is handed to Brush, which runs on the computer's graphics through WebGPU/wgpu and so covers AMD, Intel and NVIDIA (Brush README).

### 1.2 COLMAP export: \`src/sfm.py::export_colmap\` (lines ~2541–2736)
Layout written:
\`\`\`
out/images/…                 original photos, or undistorted copies
out/masks/<stem>.png         optional; white = use, black = ignore (Brush reads this)
out/sparse/0/cameras.{bin,txt}
out/sparse/0/images.{bin,txt}
out/sparse/0/points3D.{bin,txt}
out/sparse_points.ply        ASCII xyz + rgb of the sparse points only
out/dense_points.ply         optional, binary
out/brush_points.ply         optional, binary
\`\`\`
- **Both binary and text** COLMAP models are written.
- **Camera model is always PINHOLE** (binary model id 1; text \`PINHOLE fx fy cx cy\`), with fx = fy.
- **Undistortion:** if \`|k1| + |k2| > 0.005\` (\`undistort_threshold\`), the images are undistorted with \`cv2.undistort\`. They are then **cropped to the largest fully valid rectangle** (\`_inner_rect\`), because trainers treat the black undistortion borders as real pixels and grow junk there. The principal point is shifted by the crop.
- \`images.txt/bin\` hold the full 2D↔3D tracks for the sparse points.
- **Dense or Brush-ready points are appended to points3D** through \`extra_points=(points, colors)\`. They get empty tracks (track length 0) and error 1.0. So the starting cloud a trainer sees is \`sparse/0/points3D\`.
- **Colour/exposure evening** (\`src/color.py::estimate_color_correction\`) applies a per-photo RGB gain and offset to the exported images. It is on by default in the app (\`app.py\` ~2940, toggle "Even out exposure & colour between photos") and is skipped when the gain spread p90 is under 0.02.
- Other export options: object cut-outs with a transparent background, and "Fill the side nobody filmed", which adds mirrored cameras (\`src/complete.py\`).

### 1.3 Dense cloud output: \`src/dense.py\`
- \`DenseCloud\` (lines 30–37) holds \`points (N,3) float32\`, \`colors (N,3) uint8\` and \`support (N,)\`, which counts how many stereo pairs saw the point.
- \`write_ply\` (lines 624–633) writes a **binary little-endian PLY with only \`x y z red green blue\`. There are no normals**, even though \`estimate_normals\` (PCA, line 754) exists internally. Normals would have to be recomputed or exported for a splat initialiser.
- Pipeline (\`densify\`, line 523): plane-sweep stereo depth per photo, then multi-view fusion (a point needs ≥ \`min_views\` other pairs to agree), voxel thinning, and photometric refinement along the normal (\`refine_points\`). **Per-view depth maps exist inside this pipeline but are not written to disk.** They could feed depth supervision.
- \`brush_cloud\` (line 705) builds the **"Brush-ready"** cloud. It takes the dense surface, adds reliable sparse points (seen 3+ times) only where the dense cloud has gaps, removes outliers, thins to an even spacing for a target count (100k–800k, default 300k) and fills small holes (\`fill_small_gaps\`).
- Export choices in \`app.py\` ~2985–3012: **Brush-ready (default)**, **Everything** (sparse + full dense), or **Sparse only**. \`dense_points.ply\` is written whenever a dense cloud exists. \`align.py --dense --brush N\` does the same from the command line.
- Note: \`src/video_splat.py\` ~195 calls \`brush_cloud(rec, None, …)\`, so the video → splat path builds its Brush-ready cloud **without the dense cloud**. Worth checking.

### 1.4 How Brush is invoked: \`src/brush_run.py\`, \`src/brush_job.py\`, \`src/pc_guard.py\`
- Brush is found through \`ALIGNNER_BRUSH\`, saved settings, PATH, or \`~/.alignner/brush\` ("Get Brush" downloads a release). Binary names tried: \`brush_app\`, \`brush\`, \`brush-app\`, \`brush-cli\`.
- Flags are **discovered from \`brush --help\`** (\`inspect\`, \`options\`), because Brush 0.3 uses \`--total-steps\` and newer builds use \`--total-train-iters\`.
- Base command (\`build_command\`, ~380):
  \`brush <run>/data --total-train-iters <steps> --export-path <run>/exports --export-name export_{iter}.ply --export-every <steps/10> [--max-resolution 1920] [--eval-split-every 8 --eval-every <steps>]\`
  Optional: \`--with-viewer\`, \`--max-splats <ceiling>\`, and any user overrides from "Set every Brush setting myself".
- **Staging** (\`stage\`, ~263): Brush gets a copy of \`images/\`, \`sparse/\` and \`masks/\` only. Loose PLYs are left out because Brush starts from a PLY in the folder if it finds one: \`init.ply\` first, otherwise the last PLY by name (Brush \`crates/brush-dataset/src/formats/mod.rs\` ~91–101). Without a PLY it starts from \`sparse/0/points3D\`, which already holds the chosen starting cloud. So **Brush-ready points reach Brush through points3D**.
- **"Start from Alignner's own splats"** (default on, \`app.py\` ~1988): \`start_from_splats\` thins \`alignner_splats.ply\` from ⑥ to 80k splats, sampled by opacity and grown to cover the same area, and writes it as \`start.ply\`. This is already a **dense-seeded / splat-seeded hybrid**.
- **Small photos first** (\`small_to_large\`, \`PARTS = ((0.25, .20), (0.5, .30), (1.0, .50))\`, minimum 160 px): training runs in 3 parts at ¼, ½ and full resolution. Each part resumes the previous one with \`--start-iter\`, and the position and scale learning rates are re-based to follow the planned schedule (\`resume_args\`). This is a coarse-to-fine schedule like DashGaussian's, done outside Brush by restarting the process. Each restart reloads the dataset and recompiles or re-tunes kernels, which costs some time (not measured).
- Defaults in the UI: steps 30,000 (quick picks 5k / 30k / 50k), max resolution 1920 (choices 960–3840), grow on, clean afterwards on, hold-out scoring off.
- **Guards** (\`src/pc_guard.py\`): Brush runs at below-normal priority. On NVIDIA it pauses above a chosen temperature (default 85 °C, \`HOT\`) and resumes 10 °C cooler. \`--max-splats\` is capped from GPU memory: \`free_GB_after_1.5 × 500k\`, clamped to 300k–10M. Pause and Stop are supported, and Stop keeps the last complete export (\`_whole\`).
- **After training** (\`brush_job.finish\`): optional ⑦ clean-up (\`src/splat_clean.py\`: needle trimming, halo shrinking, haze and floater removal), then side-by-side pictures. The live view converts PLY to the 32-byte \`.splat\` format, limited to 250k splats (\`src/splat_live.py\`).
- Resume ("carry on training") uses \`init.ply\` plus \`--start-iter\`.

### 1.5 Alignner already has its own CPU splat maker (⑥)
- \`src/splat_make.py\`: every dense point becomes a **flat disc on the surface**. The normal comes from PCA of the neighbours and the radius from neighbour spacing (overlap 0.65). Colour is solved from the training photos with depth-tested visibility. It writes a standard 3DGS PLY (x y z nx ny nz f_dc opacity scale rot, plus optional f_rest).
- \`src/splat_polish.py\`: a **NumPy CPU differentiable splat optimiser** (Adam on colour, opacity, size, position, rotation and SH1; L1+SSIM; densify/prune). Profiles in \`app.py\` 3112–3118: Quick preview 0 steps, Balanced 300, High quality 1000, Photo finish 800 at width 640, Maximum 1800. The comment says Photo finish takes "~1.5 h on a laptop".
- \`src/splat_eval.py\` / \`score_splats.py\`: a CPU EWA rasteriser with SH up to degree 3. It scores **every 8th photo held out** with PSNR, SSIM, covered PSNR and coverage, at width 640 by default. **No LPIPS.**
- \`tests/test_splat_make.py\` ~45 notes a baseline of "~13 dB" on the synthetic scene, where plain-colour areas still have no dense points.
- **Takeaway:** Alignner already owns a surface-disc initialiser, a CPU optimiser, a scorer, a cleaner and a Brush driver. A custom trainer can reuse all of them.

### 1.6 Brush today (main, Dec 2026), from its CHANGELOG and config
- Apache-2.0. Rust + Burn + CubeCL/WGSL kernels, running on WebGPU-class backends. The README says "Rendering and training are generally faster than gsplat" but gives no numbers, so the Brush vs gsplat speed is **unknown**.
- Recent changes: fused L1+SSIM kernel, sparse gradients, a ~50% faster radix sort, **Mip-Splatting 2D/3D filter** (\`render_mode\`, \`min_scale_factor\`), **longer-edge split** and force-split (EDC-style), MCMC-like \`mean_noise_weight\` (default 50) and \`opac_decay\` (0.004), LOD baking, a C FFI (\`brush-c\`) and \`brush-js\`.
- Defaults (\`crates/brush-train/src/config.rs\`): 30k iters, \`growth_stop_iter\` 15000, \`refine_every\` 200, \`max_splats\` 10M, SH degree 3, max resolution 1920.
- **Implication:** Brush is actively improving and already includes several of the published speed and quality ideas. "Beating Brush" has to come mainly from **Alignner-specific inputs** (dense cloud, normals, depth maps, exposure) and scheduling, not only from kernel speed.

---

## 2. Box hardware (prototyping limits)
| Item | Value |
|---|---|
| GPU | **None.** \`nvidia-smi\` not found, no \`/dev/dri\`, no \`vulkaninfo\` |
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
| **Taming 3DGS** | "4–5× reduction in both model size and training time" in the budgeted setting; per-splat backward; score-based budgeted densification ([arXiv 2406.15643](https://arxiv.org/abs/2406.15643)) | code at github.com/nullptr81/3dgs-accel (license not checked) | CUDA; under 10 GB VRAM | Budget control fits \`--max-splats\`-style memory caps |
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

**Recommendation: B + E.** Build Alignner's trainer as an extension of Brush's Rust/wgpu engine, or as a sibling crate that reuses \`brush-render\`. Seed it with Alignner's own surface-disc splats from the dense cloud (E). Keep Brush itself as a fallback backend behind the same interface. Use gsplat (C) only as an offline research baseline on an NVIDIA machine, not as the shipped engine, because Alignner's users include AMD and Intel GPUs.

---

## 5. Concrete design

### 5.1 Backend
- **Rust + wgpu/CubeCL**, matching Brush, shipped as one binary \`alignner_splat\` with a CLI that mirrors \`python -m src.brush_run\`: same progress lines where possible, \`export_{iter}.ply\` saves, Stop keeps the last whole save.
- Start by depending on Brush crates (Apache-2.0) or forking at a pinned commit. Record the Brush version in the output metadata.
- CPU fallback: keep ⑥ (maker + polish) for machines without a usable GPU.

### 5.2 Inputs (compatibility)
- Read the standard export: \`images/\`, \`sparse/0/{cameras,images,points3D}.bin\` (PINHOLE), optional \`masks/\`.
- Starting geometry, in priority order:
  1. \`alignner_splats.ply\` if ⑥ has run (oriented discs with solved colours).
  2. \`dense_points.ply\` (full dense cloud), converted to discs.
  3. points3D, which holds the Brush-ready cloud in the default export.
- Optional new sidecar files, written by Alignner and ignored by other trainers: \`dense_normals.ply\` or normals added to the dense PLY, and per-view depth maps \`depths/<name>.npy\` or 16-bit PNG from the stereo fusion. Adding these is an Alignner export change and is backward compatible.

### 5.3 Initialisation from the dense cloud
- Reuse \`splat_make.make_splats\`: PCA normals, neighbour-spacing radius, \`snap_to_surface\`, colours solved from photos. Port it to Rust later, or call it from Python and pass the PLY.
- Set initial opacity high (⑥ uses 0.97) for surface discs, so the preview looks solid early.
- Make the third axis thin (⑥ uses flat 0.35 ratio) so splats lie on the surface. This reduces floaters and spikes.
- Fill areas with no dense points (plain colours) with sparse points, as \`brush_cloud\` already does.

### 5.4 Densification and pruning
- Start from a dense, well-placed set, so **grow less and prune more**. Use a budget (Taming-style) sized by GPU memory, as \`pc_guard.splat_ceiling\` already does.
- Split by absolute gradient (AbsGS) or pixel error, using long-axis split (already in Brush).
- Use MCMC-style relocation of dead or low-opacity splats into high-error areas, under a fixed cap.
- Prune with multi-view consistency (FastGS idea) and contribution-based pruning (Speedy-Splat), plus Alignner's ⑦ rules (needles, halos, haze).
- Add a depth-consistency prune: remove splats far from the dense surface where the dense cloud is confident (using \`support\`).

### 5.5 Schedules
- **Preview mode (target: minutes, estimate):** start from ⑥ discs at ¼–½ resolution, about 2–5k steps (**estimate**), SH degree 0–1, no or little growth. Show it live through the existing \`splat_live\` path.
- **Quality mode:** continue from the preview (no restart) with a continuous resolution ramp from ½ to full (DashGaussian-style, in-process), SH degree rising to 3, budgeted growth until ~50–60% of steps, then prune and fine-tune. Total steps about 15–30k (**estimate**; to be tuned against Brush 30k).
- Keep Alignner's coarse-to-fine idea, but do it inside one process so the dataset and kernels are not reloaded.

### 5.6 Making splats crisper and more visible
- **Anti-aliasing:** Mip-Splatting 2D/3D filters (Brush has them). Keep minimum scale tied to sampling frequency.
- **Surface flattening and normal alignment:** regularise discs to stay thin and aligned with dense normals, which gives sharper silhouettes.
- **Depth supervision:** L1 on rendered expected depth vs MVS depth where confident. This reduces floaters and haze.
- **Opacity shaping:** push opacities towards 0 or 1 late in training (binarisation regulariser), so surfaces look solid rather than hazy.
- **Exposure:** keep Alignner's export-time evening. Optionally add a per-image 3×4 affine colour transform, trained and discarded at export, for leftovers.
- **Loss:** L1 + SSIM (0.2), optionally a small LPIPS term late (Brush has \`lpips_loss_weight\`).
- **Edge-aware densification:** split where image gradients are high, so text and seams get detail.
- Finish with ⑦ clean-up as today.

### 5.7 Output
- **Standard 3DGS PLY** (INRIA layout, SH up to degree 3), which ⑥, ⑦, \`splat_eval\` and Brush already read.
- **\`.splat\`** for the live studio (already produced by \`src/splat_live.py\`).
- Optional **SPZ** (compressed) or compressed PLY for sharing. Brush reads .compressed.ply. SPZ export is optional and not needed for compatibility.

### 5.8 Pipeline integration
- Add a trainer choice in ⑤: "Brush (current)" or "Alignner trainer (preview)". Both are driven through a small interface: \`train(export_dir, run_dir, steps, max_resolution, hold_out, live, stop, pause) -> Result{ply, steps, seconds, splats, psnr, ssim}\`, the same shape as \`BrushResult\`.
- Reuse \`brush_job\` threading, pause/stop, live view, \`finish()\` clean-up and comparison pictures.
- Keep the guards (priority, temperature, memory cap).
- CLI: \`python -m src.splat_train EXPORT --mode preview|quality\`.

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
- Build a small benchmark script that runs, on the same export, (a) Brush default, (b) Brush starting from Alignner's splats, and (c) ⑥ CPU maker/polish. It scores all outputs with \`score_splats.py\` on every 8th held-out photo.
- Record train wall time, step count, Gaussian count, PLY size, PSNR, SSIM, covered PSNR and coverage. Add LPIPS (e.g. the \`lpips\` package) as an optional extra.
- Use 3–5 real captures (object, car, room) plus the synthetic scene.
- On this box only CPU runs are possible, so record Brush numbers on a GPU machine.

**Phase 1: dense-disc initialiser + Brush.** Measure the gain from the seed alone and from \`dense_points.ply\` vs Brush-ready points3D. Also check the video path, which skips the dense cloud.

**Phase 2: Brush fork or library build** with an in-process resolution schedule and budget control. Compare against Brush at equal steps and at equal time.

**Phase 3: geometry priors.** Export normals and depth maps; add depth, normal and flattening losses; add opacity shaping. Measure PSNR/SSIM/LPIPS and floater counts (⑦ report).

**Phase 4: pruning and preview/quality modes.** Add consistency pruning and MCMC relocation; tune the preview and quality schedules; integrate into ⑤ behind the trainer interface; keep Brush as fallback.

**Phase 5: packaging.** Single binary per OS, GPU fallback to CPU ⑥, and output checks in SuperSplat/Fumoca/Brush viewers.

### Benchmark protocol
- Same export folder, same held-out split (every 8th by name, as \`split_views\` does), same scoring resolution (640 and full).
- Report time to reach Brush's final PSNR, as well as final metrics.
- Report hardware (GPU model, driver), Brush version and commit.
- Run each configuration 3 times and give the median.

---

## 8. Open questions
- Which Brush version do users actually have (0.3 vs main)? Alignner supports both through \`--help\` discovery.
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
