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

*Added by the Alignner speed research on 29 Dec 2026 and revised the same day for the user's PC and for automatic hardware adaptation. Everything above this line belongs to another bot and is left as it was.*

Code base: `origin/main` at **756791d** ("Optimize bundle adjustment parameters and iterations"). Line numbers below refer to that commit. Nothing was pushed.

**Revision summary.** The plan is now tuned for the user's PC: an Intel Core i5-7500, 4 cores / 4 threads, about 16 GB RAM, SSD, and only the Intel HD 630 integrated GPU. CPU-only paths are the primary plan. GPU ideas are demoted to optional experiments. The first phase now carries the biggest share of the hours-to-minutes gain. A new section, "Auto-adaptation", describes how Alignner can pick these settings by itself on any PC.

## 1. What the pipeline is

- **Pure Python + OpenCV + NumPy/SciPy, CPU only.** No COLMAP, pycolmap, torch or GPU code. `requirements.txt`: opencv-python-headless, numpy, streamlit, plotly, pillow, scipy, scikit-image, cryptography. `psutil` is not installed; `src/room.py:7` (`free_gb`) already reads available memory without it.
- **Stages** (`IncrementalSfM._run`, `src/sfm.py:2348`):
  1. **Features**: RootSIFT on a copy no larger than 2400 px (`feature_max_side`, sfm.py:274), with contrast evening (sfm.py:440). Optionally ASIFT-style "wide-angle" features: 9 extra slanted views per photo (sfm.py:373-408). Thread pool of up to 6 (sfm.py:543).
  2. **Pair selection** (`candidate_pairs`, sfm.py:646): every pair up to `exhaustive_limit` = 60 photos. Above that, sequential neighbours (window 12) plus bag-of-visual-words retrieval, top 20 per photo (`retrieval_k`, sfm.py:661-700).
  3. **Matching**: FLANN kd-trees, ratio test plus mutual check (sfm.py:702-743), MAGSAC fundamental matrix with up to 10,000 iterations (sfm.py:821), essential-matrix and homography checks, then epipolar-guided matching (sfm.py:745). Thread pool of up to 8 (sfm.py:951). **ORB matching is single-threaded** (sfm.py:887-895).
  4. **Loop check** against look-alike pairs (sfm.py:966-1098), which re-estimates rotations at up to 9 other focal guesses when many pairs disagree.
  5. **Tracks**: union-find in Python (sfm.py:1100).
  6. **Focal search** when there is no EXIF focal length and none was given: 6 partial reconstructions of up to 8 photos, in parallel (sfm.py:1340). If the lens moves more than 20 %, the loop check and tracks are redone (sfm.py:2369-2373).
  7. **Incremental growth** (`_grow`, sfm.py:2450): PnP for the next photo (`register_next`, sfm.py:1487) with a look-alike cross-check (sfm.py:1547, `src/cross_check.py`), triangulation, local BA over the new photo plus 8 neighbours, and a global BA every max(5, n/5) photos.
  8. **Rescue** of unplaced photos (`src/rescue.py`): multi-scale affine features at 800/1200 px (rescue.py:94), parts solved separately and joined.
  9. **Final steps**: track completion (50 photos or fewer only, sfm.py:2417), false-join split, one final global BA (max_nfev 40, sfm.py:2429), colouring, COLMAP export.
  10. **Wide-angle retry** (`_run_sets`, sfm.py:2248): a second line-up when too few photos were placed, for sets of up to 120 photos (160 for video shots).
  11. **Dense cloud** (`src/dense.py:523`): plane-sweep stereo, **one reference photo after another** (dense.py:548), then fusion and photometric refinement.
- **Bundle adjustment**: hand-written sparse Levenberg–Marquardt in NumPy with a Schur complement on the points (sfm.py:1837-2140). The Schur matrix is assembled in Python loops over photos and photo pairs (sfm.py:2062, 2080-2083). Capped at 600,000 observations (sfm.py:670).
- **Parallelism**: threads only. Nothing sets `cv2.setNumThreads`, so OpenCV also uses its own internal threads inside each pool worker. There is no multiprocessing and no disk cache of features or matches between runs.
- **Where this was measured**: a shared Linux box with 8 cores and 15 GB RAM, no GPU, OpenCV without OpenCL. It was heavily loaded by other jobs (load average 7–31), and two benchmark attempts were killed when the box ran out of memory. Absolute seconds are upper bounds; shares and ratios are more reliable. **Nothing was measured on an i5-7500 itself.**

## 2. Measured timings

Synthetic orbit scene from `tests/synthetic_scene.py`, Normal preset (16,000 features), no EXIF, so the focal search runs.

### 24 photos, 1280×960: 107.9 s total (exclusive wall-clock timeline) — measured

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

Quality: 24/24 placed, 43,112 points, 0.219 px mean reprojection error. Peak RSS about 2.2–2.5 GB.

### Micro-benchmarks — measured (contended box)

| Measurement | Result |
|---|---|
| SIFT detect+describe, one 1920×1440 photo, long side 1920 / 1600 / 1200 / 800 | 0.66 / 0.42 / 0.27 / 0.11 s |
| ORB detect+describe, same sizes | 0.09 / 0.17 / 0.10 / 0.06 s |
| `_features_one`, normal vs wide-angle (affine) | 0.77 s vs **7.46 s (about 10×)** |
| FLANN knnSearch (k=2, ~11.9k descriptors), checks 48 / 32 / 16 | 0.379 / 0.275 / 0.157 s |
| 40 photos, 1280×960: pair count exhaustive / seq12+retrieval20 / seq12+retrieval10 / seq6+retrieval10 | **780 / 688 / 573 / 466** |
| 40-photo sample of 40 pairs, whole pair (match + verify + guided), 1 thread, checks 48 vs 24 | 31.3 s vs 21.6 s (**1.45× faster**); verified pairs 22 vs 22; matches 33,808 vs 33,501 (**−0.9 %**) |
| Retrieval (bag of visual words) on 40 photos | 2.4 s |

The pair-count run was cut off by the box running out of memory before it could count how many of those pairs verify, so the quality effect of pruning is **not measured**. The 80-photo full run also did not finish. 
**Threads vs processes, 24 photos, 276 pairs, matching + verification + guided (measured, box with 8 cores, moderately loaded):**

| Setup | Time | Verified pairs | Matches |
|---|---|---|---|
| Serial, 1 thread | 158.5 s | 183 | 227,865 |
| 4 threads, OpenCV internal threads = 1 | **41.5 s** | 183 | 227,865 |
| 4 threads, OpenCV internal threads = 8 (nested, like the app today) | 59.7 s | 183 | 227,865 |
| 8 threads, OpenCV internal threads = 1 | 35.6 s | 183 | 227,865 |
| 8 threads, OpenCV internal threads = 8 | 36.9 s | 183 | 227,865 |
| 4 processes (fork; each worker rebuilt the FLANN indexes) | 63.6 s | 181 | 227,464 |
| 8 processes (same) | 48.3 s | 181 | 227,464 |

What this shows:
- **Nested OpenCV threading costs about 30 %** with 4 workers (59.7 s → 41.5 s). Setting `cv2.setNumThreads(1)` inside workers is a free win.
- **Processes were slower than threads** here (63.6 s vs 41.5 s with 4 workers). Part of that is index rebuilding in each worker, and the box has 8 cores, so this does not prove processes never help. But it does not support switching to processes as a quick win. Keep threads, turn off nested threading, and only revisit processes if profiling on the i5-7500 shows GIL waits.
- The process runs verified 181 pairs instead of 183, so results were not identical. That needs checking before any process version is used.

## 3. Tuned for i5-7500 / 16 GB / no GPU

### 3.1 The PC and what it means
- **Intel Core i5-7500**: 4 cores, 4 threads, 3.4–3.8 GHz, AVX2 but no AVX-512. About 16 GB RAM, SSD, Intel HD 630 integrated graphics only. **Treat the GPU as unavailable**: every recommendation below works on the CPU. OpenCL on the HD 630 is at most an optional experiment.
- **Parallelism today**: feature extraction uses `min(6, cpu_count)` threads (sfm.py:543) and matching `min(8, cpu_count)` (sfm.py:951). On this PC `cpu_count` is 4, so both pools use 4 threads. The oversubscription comes from **nested threading**: OpenCV's own pool (default = number of cores) runs inside each worker, and NumPy's OpenBLAS does the same for matrix work. That can put up to 4 × 4 threads on 4 cores, which costs time in scheduling and cache misses.
- **What to set on this PC**:
  - Pool size **4** for CPU-bound OpenCV work, **3** if the user wants the PC responsive (leave one core for Streamlit and the browser).
  - `cv2.setNumThreads(1)` inside pool workers, and `cv2.setNumThreads(4)` for single-threaded stages such as BA and dense stereo, so OpenCV can use all cores there.
  - `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4` (set before NumPy is imported, e.g. at the top of `app.py` and `align.py`), and 1 inside pool workers.
  - **Keep a thread pool of 4** for matching, with OpenCV's internal threads set to 1 inside the workers. A process pool of 4 was measured slower than 4 threads on the box (63.6 s vs 41.5 s, partly because workers rebuilt FLANN indexes) and verified 181 pairs instead of 183. Revisit processes only if profiling on the i5-7500 shows threads waiting on the GIL.
  - Use NumPy/OpenCV wheels built with AVX2 dispatch (the default PyPI wheels do). No AVX-512 is needed.

### 3.2 Time budget per stage (estimates, i5-7500, line-up only, dense cloud separate)

"Before" assumes today's defaults: Normal preset, sequential + retrieval pairs above 60 photos, no wide-angle retry. "After" assumes Phase 1 + Phase 2 of the roadmap below. These are **estimates** built from the measured 24-photo shares, the measured per-pair costs and the code's scaling. They are not measurements on this PC.

| Stage | 300 photos before | 300 photos after | 500 photos before | 500 photos after |
|---|---|---|---|---|
| Decode + features (extraction) | 2–4 min | 1–2 min | 3–6 min | 1.5–3 min |
| Pair selection / retrieval | 0.5–1 min | 0.5 min | 1–2 min | 0.5–1 min |
| **Matching + verification + guided** | **35–70 min** | **5–10 min** | **60–120 min** | **8–15 min** |
| Loop check + tracks | 3–8 min | 1–2 min | 6–15 min | 1–3 min |
| Focal search (only without EXIF) | 1–3 min | 0.5–1 min | 1–3 min | 0.5–1 min |
| **Growth + BA + cross-check** | **20–60 min** | **3–6 min** | **45–150 min** | **4–8 min** |
| Rescue (if photos are left out) | 5–20 min | 2–5 min | 5–30 min | 2–6 min |
| Final BA, export | 2–5 min | 1–2 min | 3–8 min | 1–2 min |
| **Total line-up** | **about 1–2.5 h** | **about 12–25 min** | **about 2–5 h** | **about 17–35 min** |
| Dense cloud (separate, optional) | 20–60 min | 5–15 min | 30–90 min | 8–20 min |

**When minutes are realistic.** The "after" numbers assume:
- **Ordered capture** (video frames or photos taken while walking around), so sequential neighbours carry most true pairs.
- **No wide-angle retry** of the whole set. A retry re-extracts affine features at about 10× the cost per photo and matches again.
- Reduced features (about 6–8k per photo at about 1600 px).
- EXIF focal length present helps a little (saves the focal search, 1–3 min).

Unordered photo dumps with many look-alike views need more retrieval pairs, and hard sets that trigger rescue or the wide-angle retry can take 1.5–2× the "after" time. For those, 500 photos may land at 30–50 min rather than under 20. Getting every case under 20 min needs the Phase 3 items.

### 3.3 Peak RAM budget (estimates)
Target: **peak under 8 GB**, hard ceiling 10 GB, leaving room for Windows, the browser and Streamlit.

| Item | Today, 500 photos, 16k features | After, 500 photos, 8k features, compact |
|---|---|---|
| Descriptors | up to 2 GB float, or about 1 GB as bytes (compact mode, sfm.py:2210-2224) | about 0.5 GB bytes; older photos memory-mapped from SSD |
| FLANN indexes | up to 2 GB held up front, or 1 GB of recent ones (sfm.py:664-667) | about 0.5–1 GB, built on demand, least-recently-used eviction |
| Verified pair matches | hundreds of MB | store as int32, spill to SSD |
| BA workspace | about 1.5 GB at the 600k-observation cap | about 1 GB with a 400k cap on this PC |
| Images | decoded one at a time per worker | same, at most 4 at once |
| **Peak** | about 5–8 GB | **about 3–5 GB** |

## 4. Scaling argument: why 500 photos can go from hours to minutes (estimates)

**Pair count.**
- Today, N ≤ 60: every pair, N(N−1)/2. N > 60: up to 12N sequential + 20N retrieval pairs, so up to about 32N before overlap.
- Measured at 40 photos: exhaustive 780; sequential 12 + retrieval 20 = 688; sequential 6 + retrieval 10 = 466.
- At 300 photos today: up to about 9,600 pairs. At 500: up to about 16,000.
- After, for ordered capture: sequential window 6 (about 6N) + retrieval 8 (about 8N), so up to about 14N. At 500 photos that is up to about 7,000 pairs, roughly **half**.
- Keyframe-first matching: match fully only among about N/3 keyframes plus each non-keyframe to its 2–4 nearest keyframes. Pairs ≈ (N/3)·14/3 + 3N ≈ 4.5N, about **7× fewer** than 32N. At 500 photos, about 2,300 pairs.

**Cost per pair.**
- Feature cap 16k → 8k roughly halves the FLANN search work (about 0.55–0.7×).
- FLANN checks 48 → 24: measured **1.45× faster** per pair with 0.9 % fewer matches.
- Guided matching only when a pair has few inliers: estimated 1.1–1.3× on the pair.
- Turning off nested OpenCV threading: **measured 1.44× on matching with 4 threads** (59.7 s → 41.5 s). Processes did not beat threads in the measurement.
- Combined: about **2.5–4× cheaper per pair**.

**Matching total.** Pairs ×0.5 (pruning) or ×0.15 (keyframe matching), times ×0.25–0.4 per pair, gives about **5–12× less matching time**. That turns an estimated 60–120 min at 500 photos into about 8–15 min.

**Growth and BA cost.**
- Today each newly placed photo rescans all tracks in Python to collect correspondences (sfm.py:1493-1496) and rebuilds the cross-check (sfm.py:1547), which compares against every placed photo (cross_check.py:117-129). Over N photos that is roughly O(N²) in tracks and photos.
- A global BA runs about every N/5 photos, so about 5–10 times, and each costs more as the model grows. BA cost per solve grows roughly with observations, and observations grow with N × track length.
- After: an index from photo to tracks makes correspondence lookup proportional to the photo's own tracks. The cross-check is built once per step and limited to nearby cameras. Keyframe-first growth places N/3 photos incrementally, and the rest are registered by PnP with local BA only. Global BA runs a fixed small number of times (for example 3–5, plus the final one) with a sparse Schur solve.
- Growth then scales close to linearly with N. That turns an estimated 45–150 min into about 4–8 min at 500 photos.

**Bottom line (estimate).** About 2–5 h today becomes about 17–35 min after Phases 1–2 for ordered 500-photo sets on the i5-7500. Phase 1 alone (pair pruning, feature cap, FLANN checks, nested threading off, cached cross-check) should deliver most of the matching gain, roughly 2–5 h → 30–60 min.

## 5. Findings on the requested topics, under the consumer-PC constraint

- **(a) Faster features.** Extraction is only about 3 % of the 24-photo run, so replacing SIFT matters little. **Capping features at about 6–8k and downscaling to about 1600 px** matters because it makes every pair cheaper. ORB is faster to extract but its matching is single-threaded and weaker under viewpoint change; keep it for Preview. AKAZE is missing from the installed OpenCV 5.1 build. **SuperPoint/ALIKED/DISK + LightGlue: too slow on this CPU** for hundreds of photos, unless run on tiny thumbnails for retrieval. Not recommended.
- **(b) Parallel matching and pair pruning.** Pair pruning is the biggest lever for large sets. Use sequential/temporal neighbours for video, EXIF time and GPS neighbours when present, and the existing bag-of-words retrieval with a smaller k, or a compact global descriptor from downsampled thumbnails. Keep 4 threads with nested OpenCV threading off. Batched GPU matching is not available on this PC.
- **(c) Approximate BA.** Local windowed BA already exists (sfm.py:2462-2463), and global BA is already thinned (sfm.py:2466). The remaining cost is Python/NumPy overhead in `evaluate` and Schur assembly. Use sparse Schur; for large models an iterative PCG Schur solver avoids forming the dense camera matrix. Run global BA less often as N grows. GPU BA is not applicable here.
- **(d) Hierarchical.** Keyframe-first reconstruction, then PnP for the rest, fits video well. Divide-and-conquer clusters reconstructed in parallel fit large unordered sets, and can reuse the part-joining code (`src/rescue_parts.py`, `src/join_parts.py`). With 4 cores, parallel clusters give at most about 3–4×, but the algorithmic reduction in BA work is larger.
- **(e) GPU-optional acceleration.** Only as a future option behind a backend interface (see Auto-adaptation). On this PC the CPU path is the product.
- **(f) Other wins.** Cheaper focal search without EXIF, vectorised loop check, cached cross-check, photo→track index, removing `np.vectorize` in triangulation (sfm.py:1809-1811), early-exit RANSAC, disk cache, memory-mapped features, parallel dense stereo with 4 workers.

## 6. Re-ranked recommendations for the i5-7500 / 16 GB / no GPU

Speedups are estimates for this PC unless marked measured. "End-to-end" means the whole line-up of a 300–500 photo set.

| # | Recommendation | Stage | Where | Expected speedup on i5-7500 | RAM impact | Quality risk | Effort |
|---|---|---|---|---|---|---|---|
| 1 | **Pair pruning for ordered capture**: sequential window 12 → 6 for video/ordered sets, retrieval k 20 → 8–10, plus EXIF-time/GPS neighbours when present; keep more pairs only around photos that end up weakly linked | Pair selection | sfm.py:646-661, 673-700; app.py:80-81 | Up to about 2× fewer pairs (measured 688 → 466 at 40 photos for seq6+retr10); matching about 1.5–2×; end-to-end about 1.3–1.6× | Lower (fewer stored matches) | Medium: missed loop closures. Mitigate by adding retrieval pairs for weakly linked photos | Small |
| 2 | **Cap features at about 6–8k per photo and downscale to about 1600 px** for sets over about 150 photos | Features, matching | sfm.py:274, 484, 2215-2224; app.py:66-76 | Per-pair cost about 0.55–0.7×; extraction about 1.5× faster (measured SIFT 0.66 → 0.42 s from 1920 to 1600 px) | About half the descriptor and index memory | Low–medium: fewer points on fine detail | Small |
| 3 | **FLANN checks 48/64 → 24**, and skip guided matching when a pair already has many inliers | Matching | sfm.py:710, 715, 722, 733, 745, 758 | **Measured 1.45× per pair** at checks 24, same 22 verified pairs, −0.9 % matches | None | Low (measured small) | Small |
| 4 | **Turn off nested threading**: `cv2.setNumThreads(1)` inside the 4 matching/feature workers, OpenCV and BLAS threads = 4 in single-threaded stages; keep threads rather than processes | Features, matching | sfm.py:543, 951; app.py / align.py startup | **Measured 1.44× on matching** with 4 workers (59.7 s → 41.5 s); processes were slower (63.6 s) | None | None for thread settings; process version changed verified pairs (181 vs 183) | Small |
| 5 | **Cache the cross-check and index photo→tracks during growth**; limit cross-check comparisons to nearby cameras | Growth | sfm.py:1493-1496, 1547; cross_check.py:117-129 | Growth moves from about O(N²) towards O(N log N); large at 300–500 photos (estimated 2–5× on growth) | Small extra index | None if identical | Medium |
| 6 | **Keyframe-first reconstruction**: align every 3rd frame (or a retrieval-chosen subset), then register the rest by PnP + local BA | Matching, growth, BA | sfm.py:646, 2450 | Matching pairs about 3–7× fewer; growth about 2–3×; end-to-end about 1.5–2.5× on video | Lower | Medium: drift if keyframes are too sparse; check overlap | Medium–large |
| 7 | Early-exit two-view RANSAC: lower MAGSAC max iterations (10,000) and confidence for pairs with many matches; stop when the inlier ratio is clearly high | Verification | sfm.py:821 | Estimated 1.1–1.3× on matching for easy pairs | None | Low | Small |
| 8 | Cheaper focal search without EXIF: 3 coarse guesses + refinement, early stop | Focal search | sfm.py:1340-1380 | Focal search 2–3×; 1–3 min saved on 300–500 photos without EXIF | None | Medium: wrong focal bends the model | Small–medium |
| 9 | Vectorise the loop check; skip its lens-scale retries when the focal is known | Loop check | sfm.py:985-993, 1038, 1058 | Loop check 3–5×; a few minutes at 500 photos | None | Very low | Small |
| 10 | BA: vectorise `evaluate`, batch Schur assembly, sparse/PCG Schur for large models, fewer global BA passes as N grows; index lookups instead of `np.vectorize` in triangulation | BA, triangulation | sfm.py:1938-1960, 2062, 2080-2083, 2466, 1809-1811 | BA 1.5–3× | Slightly lower | None if identical; fewer global passes: low–medium | Medium |
| 11 | Disk cache of features and verified pairs; memory-mapped/streamed feature storage for big sets | Features, matching | sfm.py:537, 885 | Re-runs and retries skip extraction and matching; RAM capped | **Caps RAM** | None | Small–medium |
| 12 | Parallel dense stereo with 4 workers, lower working resolution on this PC | Dense | dense.py:548 | Up to about 3–3.5× on dense | Bounded per worker | None if merged in order | Small–medium |
| 13 | Global SfM (rotation averaging + translation estimation, GLOMAP-style) as an alternative mapper — **big bet** | Mapping | new module beside sfm.py:2450 | GLOMAP reports mapping "orders of magnitude" faster than incremental COLMAP on large sets (https://arxiv.org/abs/2407.20219); applies to mapping only | Similar | Medium on small or weakly connected sets | Large |
| 14 | Divide-and-conquer clusters reconstructed in parallel (up to 4) and merged | Mapping | reuse src/rescue_parts.py, src/join_parts.py | Near-linear scaling for 500–1000 photos | Per-cluster RAM must be capped | Medium at cluster borders | Large |
| 15 | ORB as Preview option; make ORB matching parallel | Features, matching | sfm.py:334, 887-895 | Extraction faster, but extraction is small | Lower | Medium–high | Small |
| 16 | **Optional experiment only:** OpenCL on the Intel HD 630 for matching or dense stereo | Matching, dense | — | Unknown, likely small; iGPU shares system RAM | Uses shared RAM | Low | Medium |
| 17 | **Not recommended on this PC:** SuperPoint/ALIKED/DISK + LightGlue, GPU SIFT, GPU BA | Matching, BA | — | Too slow on a CPU without a dedicated GPU, or needs hardware this PC lacks | High (torch) | — | Large |

### Top 5 for this PC
1. Pair pruning for ordered capture (window 6, retrieval k 8–10, EXIF/GPS neighbours).
2. Feature cap about 6–8k at about 1600 px for large sets.
3. FLANN checks 24 and guided matching only when needed (measured 1.45× per pair).
4. Turn off nested OpenCV/BLAS threading inside the 4 worker threads (measured 1.44× on matching).
5. Cached cross-check and photo→tracks index during growth.

## 7. Auto-adaptation

Goal: Alignner detects the hardware once at startup and chooses speed/quality settings automatically, from this i5-7500 with integrated graphics to a future PC with a dedicated GPU, without later code changes.

### 7.1 What to detect and how
All probes run once, are cached to `~/.alignner/hardware.json` (keyed by a hash of CPU model, core count, RAM and GPU names), and fall back to safe defaults if they fail.

| Probe | How in Python | Fallback |
|---|---|---|
| Logical CPUs | `os.cpu_count()` | 2 |
| Physical cores | `psutil.cpu_count(logical=False)` if psutil is installed; else Linux `/sys/devices/system/cpu/*/topology/core_id`, Windows `GetLogicalProcessorInformation`; else logical/1 | logical count |
| Total and available RAM | `src/room.py:7` `free_gb` for available; total from `os.sysconf` (Linux) or `GlobalMemoryStatusEx` (Windows) | assume 8 GB total, 4 GB available |
| CPU flags (AVX2) | Linux `/proc/cpuinfo` flags; Windows `IsProcessorFeaturePresent` | assume SSE4 only |
| OpenCL | `cv2.ocl.haveOpenCL()`, `cv2.ocl.Device.getDefault()` name/type | treat as none |
| CUDA | `cv2.cuda.getCudaEnabledDeviceCount()` (0 in normal pip wheels), or `torch.cuda.is_available()` only if torch is already installed | none |
| VRAM | from the CUDA/OpenCL device info when present | 0 |
| Free disk and SSD | `shutil.disk_usage(workdir)`; SSD detection is optional | assume enough disk, do not cache if unknown |

On this PC the probes should report: 4 physical / 4 logical cores, about 16 GB RAM, AVX2, no CUDA, OpenCL possibly available on the HD 630 but ignored by default.

### 7.2 Capability → profile
Tier is chosen from cores, RAM and GPU. Settings are then scaled by dataset size (photo count, resolution, video vs stills).

| Setting | **Low** (≤2 cores or ≤8 GB) | **Standard: i5-7500, 4 cores, 16 GB, no GPU** | **High** (8+ cores, 32 GB) | **GPU** (dedicated GPU ≥4 GB, optional backend installed) |
|---|---|---|---|---|
| Workers | 2 threads | **4 threads, OpenCV threads 1 inside workers** (3 if "keep PC responsive") | 6–8 threads | GPU batches; CPU processes as fallback |
| `cv2` threads in workers / outside | 1 / 2 | **1 / 4** | 1 / 8 | as CPU fallback |
| BLAS/OMP threads | 2 | **4** | 8 | as CPU fallback |
| Features per photo | 4–6k | **8k above 150 photos, 16k below** | 16k | 16k |
| Feature image long side | 1200–1400 px | **1600 px above 150 photos, 2400 px below** | 2400 px | 2400 px |
| Matcher | RootSIFT + FLANN checks 24 | **RootSIFT + FLANN checks 24** | RootSIFT + FLANN checks 32 | optional GPU brute-force/ANN, CPU fallback |
| Pair selection | seq window 5 + retrieval 6 | **video/ordered: window 6 + retrieval 8; unordered: window 12 + retrieval 12; + EXIF/GPS neighbours** | window 12 + retrieval 15 | same, larger k allowed |
| Reconstruction | keyframe-first for video | **keyframe-first for video above 150 frames; incremental otherwise** | incremental or global | global mapper optional |
| BA | local window 6, global every ~N/3 | **local window 8, global every max(5, N/5), at most ~6 global passes** | window 10 | GPU BA optional |
| Dense resolution | 700 px | **1000 px, 4 workers** | 1600 px | GPU optional |
| RAM caps | 3 GB | **feature memory 1.5 GB, index memory 1.5 GB, BA 400k observations, peak target < 8 GB** | larger | larger |

Dataset scaling rules:
- Above 150 photos, apply the feature cap and downscale.
- Above 300 photos, enable keyframe-first for video.
- Stills in unknown order rely on retrieval; keep retrieval k higher (12) unless GPS/EXIF time is present.
- Very large photos (4K+) are downscaled to the profile's long side anyway.

### 7.3 Pluggable backends
One interface per stage, chosen at runtime:
- `FeatureBackend.extract(image) -> keypoints, descriptors`
- `MatchBackend.match(desc_i, desc_j) -> matches`
- `BABackend.solve(problem) -> result`

Implementations: `CpuSift`, `CpuFlann` (default); optional `OpenClMatch`, `CudaSift`, `CudaBA`. The selector tries the best backend the profile allows. On an exception, an out-of-memory error, or a missing library, it logs the reason and reruns that stage on the CPU backend. A future GPU is then used as soon as a backend is installed, without changing the pipeline code.

### 7.4 Calibration and mid-run adaptation
- **Self-benchmark (optional, a few seconds)**: extract features on 2 downscaled sample photos and match 3 pairs with 1, 2 and 4 workers. Store the measured throughput and pick the worker count that is fastest. Also time one small matrix product to see BLAS threading effects.
- **Mid-run**: before each stage and every few seconds inside matching, read available RAM (`free_gb`). If available RAM drops below about 2 GB, shrink the FLANN index cache, spill matches to SSD, lower the BA observation cap, or reduce dense resolution. Log every change.

### 7.5 User override and logging
- Precedence: CLI flag (`align.py --profile low|standard|high|gpu|auto`, `--workers N`) > environment variable `ALIGNNER_PROFILE` > sidebar preset > automatic choice.
- The existing sidebar presets (Preview / Normal / High detail, app.py:66-68) stay as quality choices on top of the hardware profile.
- Log one line at start, and put it in the reconstruction log: `profile=standard cpu=i5-7500 cores=4 ram=16GB gpu=none workers=4 features=8000 side=1600 checks=24 pairs=seq6+retr8`.

### 7.6 Where it hooks in
- New module `src/hardware_profile.py`.
- Startup: top of `app.py` and `align.py`, before NumPy is imported, to set BLAS/OMP thread environment variables.
- `IncrementalSfM.__init__` (sfm.py:270): take defaults from the profile (features, `feature_max_side`, window, retrieval k).
- Worker counts: sfm.py:543, 951, 1030, 1368; rescue.py:214.
- Memory caps: `feature_memory` sfm.py:2213, `index_memory` sfm.py:664-667, `ba_max_obs` sfm.py:670.
- Dense: `densify` dense.py:523 and the detail presets app.py:2828.

### 7.7 Module sketch
```python
# src/hardware_profile.py
import os, json, shutil, hashlib
from dataclasses import dataclass, asdict

@dataclass
class Hardware:
    physical_cores: int = 2
    logical_cores: int = 2
    ram_gb: float = 8.0
    avail_gb: float = 4.0
    avx2: bool = False
    cuda_devices: int = 0
    opencl: bool = False
    vram_gb: float = 0.0
    free_disk_gb: float = 0.0

@dataclass
class Profile:
    name: str
    workers: int
    cv2_threads_outside: int
    blas_threads: int
    max_features: int
    feature_max_side: int
    flann_checks: int
    seq_window: int
    retrieval_k: int
    keyframe_first: bool
    ba_max_obs: int
    dense_side: int
    backend: str = "cpu"

def detect() -> Hardware:
    hw = Hardware()
    try: hw.logical_cores = os.cpu_count() or 2
    except Exception: pass
    hw.physical_cores = _physical_cores() or hw.logical_cores   # psutil / sysfs / WinAPI, guarded
    hw.ram_gb, hw.avail_gb = _memory_gb()                        # guarded, defaults above
    hw.avx2 = _cpu_has("avx2")
    hw.cuda_devices = _cuda_count()                              # cv2.cuda or torch if present, else 0
    hw.opencl = _opencl()                                        # cv2.ocl.haveOpenCL(), guarded
    try: hw.free_disk_gb = shutil.disk_usage(os.path.expanduser("~")).free / 1e9
    except Exception: pass
    return hw

def choose(hw: Hardware, n_photos: int, video: bool, override: str | None = None) -> Profile:
    override = override or os.environ.get("ALIGNNER_PROFILE")
    if hw.cuda_devices and hw.vram_gb >= 4: tier = "gpu"
    elif hw.physical_cores >= 8 and hw.ram_gb >= 24: tier = "high"
    elif hw.physical_cores <= 2 or hw.ram_gb <= 8: tier = "low"
    else: tier = "standard"
    tier = override if override in {"low", "standard", "high", "gpu"} else tier
    p = PROFILES[tier](hw)
    if n_photos > 150:
        p.max_features = min(p.max_features, 8000); p.feature_max_side = min(p.feature_max_side, 1600)
    if video: p.seq_window = min(p.seq_window, 6); p.retrieval_k = min(p.retrieval_k, 8)
    if video and n_photos > 150: p.keyframe_first = True
    return p

def apply_runtime(p: Profile) -> None:
    import cv2
    cv2.setNumThreads(p.cv2_threads_outside)
```

### 7.8 Tests to add
- Probe fallbacks: monkeypatch each probe to raise, and check `detect()` returns defaults without crashing.
- Tier choice: fake hardware for 2 cores/8 GB → low; 4 cores/16 GB/no GPU → standard; 8 cores/32 GB → high; CUDA with 6 GB → gpu.
- i5-7500 profile: workers 4, features 8000 and side 1600 above 150 photos, checks 24, video window 6 and retrieval 8.
- Overrides: env var and CLI beat automatic choice; invalid values are ignored.
- Backend fallback: a fake GPU backend that raises or throws MemoryError falls back to CPU and logs it.
- Cache: second call reads `hardware.json`; a changed hardware key invalidates it.
- Determinism: results with 4 workers equal results with 1 worker on the synthetic scene.

## 8. Phased roadmap (revised so Phase 1 gives the biggest share of the gain)

**Phase 1 — biggest share, days to about 2 weeks, CPU only**
- Pair pruning for ordered capture (#1), feature cap and downscale (#2), FLANN checks 24 and conditional guided matching (#3), nested threading off in the 4 worker threads (#4), cached cross-check and photo→tracks index (#5).
- Minimal hardware profile: detect cores and RAM, set workers = min(4, cores) on this class of PC, set thread limits, log the profile.
- Expected (estimate): 500 ordered photos from about 2–5 h to about 30–60 min.

**Phase 2 — medium, 2–6 weeks**
- Keyframe-first reconstruction for video (#6), early-exit RANSAC (#7), cheaper focal search (#8), vectorised loop check (#9), BA improvements (#10), disk cache and memory-mapped features (#11), parallel dense (#12).
- Full auto-adaptation: tiers, dataset scaling, overrides, calibration, mid-run RAM monitor.
- Expected (estimate): about 17–35 min for 500 ordered photos; 30–50 min for hard or unordered sets.

**Phase 3 — big bets, months**
- Global SfM mapper (#13), divide-and-conquer clusters (#14), backend interface with optional OpenCL/CUDA implementations that fall back to CPU (#16). Learned matchers stay out unless a dedicated GPU is present (#17).
- Expected: large unordered sets and 1000-photo sets into the minutes range.

**Benchmark protocol.** Run on the i5-7500 itself, idle: synthetic 24, 80 and, if time allows, 300 photos; one real ordered set of 300–500 photos; one unordered set. Record per-stage time, peak RAM, placed photos, points, mean reprojection error, and compare with the current version.

## 9. Not done / caveats
- Nothing was measured on an i5-7500. The box has 8 cores and was heavily loaded; two runs were killed by out-of-memory events on the shared box.
- The 80-photo full run, the dense timing, and the count of verified pairs kept after pruning did not complete. The threads-vs-processes comparison ran on the 8-core box, not on an i5-7500.
- All 300/500-photo runtimes, RAM figures and speedups are estimates unless marked measured.
- No speed change was implemented.


## 10. Phase 1 implementation log

*29 Dec 2026, branch `perf/phase1-quick-wins` (from `bot/speed-notes`). This supersedes "No speed change was implemented" in section 9.*

**Summary.** Three changes are in. With default settings the reconstruction is bit-identical to before (same hash of all poses and 3D points). The gain is small: about 2–4 % less CPU time on 16–24 photos. **These safe changes alone do not turn hours into minutes.** The lighter FLANN search is available as a setting but left off by default because it cost quality on sparse photos.

### Changes

1. **No nested threads in worker pools** (`ea28a81`). New `src/cpu_threads.py`. `configure_env()` runs from `src/__init__.py` (and `app.py` imports `src` before NumPy) and sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` to the number of physical cores unless the user set them. `WorkerPool` replaces `ThreadPoolExecutor` in `src/sfm.py` (extract, match, `_rotations_at`, `_sweep_focal`), `src/rescue.py`, `src/rescue_parts.py` and `src/join_parts.py`. While a pool runs, OpenCV and OpenBLAS use one thread; afterwards they get theirs back. `cv2.setNumThreads` is process-wide, so it is set around the pool. Worker counts are unchanged and threads are kept. Overrides: `ALIGNNER_THREADS=N` caps threads; `ALIGNNER_NESTED_THREADS=1` restores the old behaviour. Tests: `tests/test_cpu_threads.py`.
2. **FLANN effort is a setting** (`aa5485f`). `FLANN_CHECKS` and `GUIDED_CHECKS` in `src/sfm.py`, also `IncrementalSfM(flann_checks=, guided_checks=)` or `ALIGNNER_FLANN_CHECKS` / `ALIGNNER_GUIDED_CHECKS`. Used by `_flann_matches`, `_matcher` and `_guided`. Defaults stay 48 and 64 (see below). Wide-angle and rescue matching keep 64 regardless. Tests: `tests/test_flann_checks.py`.
3. **Growth index, cached cross-check, batched loop check** (`9650509`).
   - New `src/track_index.py` (`TrackIndex`): observations per photo, built once per growth loop (`_grow`, `register_ready`, `_partial_fit`) and rebuilt when `filter_points` removes observations. Used for correspondences in `register_next`/`_register_plain`, neighbours (`_near`) and point selection in local `bundle_adjust`. Order is preserved. Calls outside these loops use the old code.
   - `src/cross_check.py`: a whole `CrossCheck` can't be reused between steps because BA moves the points. Instead tables come from the index, keypoint search trees are kept across steps, each photo's own geometry is computed once, point sets are built lazily, and cameras that provably can't share 10 points are skipped (`_bounds`, `_maybe`).
   - `IncrementalSfM._loop_bad`: rotation comparisons are batched in NumPy; values within 1e-6° of the limit are recomputed the old way.
   - Tests: `tests/test_growth_index.py` compares against the old code.

### Where it was measured

Shared Linux VM: 8 vCPU Intel Xeon (AVX-512), 16 GB RAM, no GPU, Python 3.11, OpenCV 5.1.0, NumPy 2.4.6, SciPy 1.17.1. **Not an i5-7500.** Runs were pinned to 4 vCPUs and told there were 4 cores. Other jobs kept the load average around 25–37 on 8 cores, so **wall times are too noisy to compare** (identical code varied by 20–40 %). CPU time was stable within about 3 % and is the better guide. Fixed seeds. Scenes come from `tests/synthetic_scene.py`; the repo ships no `bench.json` or real photo set for `bench.py`.

### Timings (measured)

| 16 photos, 960×720 (measured, medians) | Baseline (4 runs) | + threads (4 runs) | + index, cache, batched loop check (3 runs) |
|---|---|---|---|
| Total CPU time (s) | 80.2 | 80.1 | 78.4 |
| Total wall time (s), range | 52.8 (49–56) | 51.1 (49–64) | 66.1 (52–73) |
| Load average during runs | 27 | 31 | 35 |
| Features (s) | 2.3 | 2.1 | 2.6 |
| Matching incl. loop check (s) | 21.2 | 22.3 | 25.0 |
| Loop check, both calls (s) | 3.5 | 3.0 | 2.3 |
| … of which `_loop_bad` (s) | 1.81 | 1.59 | 0.04 |
| Focal search (s) | 20.5 | 20.3 | 23.6 |
| Growth (s) | 5.2 | 5.8 | 5.1 |
| … `register_next` (s) | 0.83 | 0.85 | 0.49 |
| … cross-check build (s) | 0.38 | 0.43 | 0.23 |
| Bundle adjustment, main thread (s) | 4.6 | 5.4 | 4.9 |

| 24 photos, 1280×960 (measured, 1 run each) | Baseline | All changes |
|---|---|---|
| Total CPU time (s) | 253.6 | 244.2 |
| Total wall time (s) | 122.8 | 116.1 |
| Load average at start | 1 | 37 |
| Features (s) | 3.4 | 4.9 |
| Matching incl. loop check (s) | 57.7 | 61.0 |
| Loop check (s) | 14.0 | 4.3 |
| … of which `_loop_bad` (s) | 9.69 | 0.16 |
| Focal search (s) | 32.0 | 25.5 |
| Growth (s) | 20.5 | 16.5 |
| … `register_next` (s) | 3.45 | 1.48 |
| … cross-check build (s) | 1.74 | 0.66 |
| Bundle adjustment, main thread (s) | 16.7 | 16.0 |

Matching only, 16 photos, 4 interleaved rounds (medians): nested threads 14.8 s wall / 40.7 s CPU; limited 13.8 s / 40.9 s; limited with FLANN 24: 10.4 s / 33.7 s. **The earlier 1.44× from limiting nested threads did not reproduce.** It was one comparison on a loaded box. The change is kept because results are identical and it costs nothing measurable.

Isolated growth helpers, 120-photo synthetic drum, 80 placed, 30,000 tracks (best of 3; outputs identical):

| Isolated measurement (CPU time) | Before | After | Speedup |
|---|---|---|---|
| Correspondences for the next photo | 158 ms | 22 ms | 7.2× |
| Neighbours for local BA | 30 ms | 11 ms | 2.6× |
| Cross-check build | 353 ms | 101 ms | 3.5× |
| Cross-check `share_seen` | 66 ms | 53 ms | 1.3× |
| Cross-check `table` | 10.1 s | 9.1 s | 1.1× |
| `_loop_bad`, 60 photos, 540 pairs | 968 ms | 26 ms | 37× |

### Quality (measured)

| Scene (measured) | Version | Registered | 3D points | Mean reproj. error (px) | Mean track length | Verified pairs | Pose error vs truth |
|---|---|---|---|---|---|---|---|
| 16 photos | baseline, + threads, all changes | 16/16 | 23,685 | 0.1765 | 3.045 | 60 | 0.00184 |
| 24 photos | baseline, all changes | 24/24 | 43,112 | 0.2194 | 4.168 | 183 | 0.00058 |

### Backed off: lighter FLANN search

| Scene | FLANN / guided checks | Registered | 3D points | Reproj. (px) | Track length | Verified pairs | CPU s |
|---|---|---|---|---|---|---|---|
| 16 photos | 48 / 64 (default) | 16/16 | 23,685 | 0.1765 | 3.045 | 60 | 80 |
| 16 photos | 24 / 64 | 16/16 | 23,747 (+0.3 %) | 0.1753 | 3.031 | 60 | 71 |
| 16 photos | 24 / 48 | 16/16 | 23,187 (−2.1 %) | 0.1693 | 2.958 | 60 | 64 |
| 16 photos | 24 / 32 | 16/16 | 22,067 (−6.8 %) | 0.1636 | 2.872 | 60 | 58 |
| 12 photos, lens distortion | 48 / 64 (default) | 12/12 | 18,602 | 0.1627 | 2.497 | 38 | 40 |
| 12 photos, lens distortion | 24 / 64 | 12/12 | 18,356 (−1.3 %) | 0.1570 | 2.484 | 37 | 35 |

| FLANN checks (14 photos, 640×480, 2,000 features) | Pairs, normal indexes | Pairs, compact big-set mode | Pairs in common | Existing test |
|---|---|---|---|---|
| 48 (default) | 30 | 29 | 29 | pass |
| 40 | 29 | 29 | 28 | pass (derived) |
| 32 | 28 | 27 | 25 | fail |
| 24 | 27 | 24 | 23 | fail |

- FLANN 24 saves about 17 % of matching CPU (1.2×, not the 1.45× seen earlier). It looked acceptable on well-textured scenes, but on the small sparse scene in `tests/test_big_sets.py` it lost 10–17 % of verified pairs and failed `test_matching_with_indexes_built_as_needed_finds_the_same_pairs`. 32 failed too. Default left at 48; `ALIGNNER_FLANN_CHECKS=24` opts in.
- Guided matching below 64 lost more than 2 % of points. Left at 64.

### Tests

The full suite (271 tests) took 46 minutes in an earlier run on this commit, so the 14 SfM-related files were run: ba_memory, big_sets, cross_check, degenerate_pairs, lens_choice, look_alike_pairs, loop_check, one_line_up, retry_left_out, same_but_faster, sfm, triangulate_fast, dark_photos, versions.
- After: **78 passed** (66 existing + 12 new).
- Before: **56 passed** in this session; the other 10 (`test_sfm.py` end-to-end) were skipped to save time and passed in the earlier full run (267 passed, 4 skipped).

### Estimate for the i5-7500 (not measured)

With defaults, expect roughly **0–5 % off** on small sets and perhaps **5–15 % off** on 300–500 photo sets, where the loop check and growth bookkeeping weigh more. A 2–5 hour run of 500 photos stays in the hours. Opting in to FLANN 24 might add about 5–10 %.

### Next steps

1. Re-time on the idle i5-7500 with one real 100–300 photo set.
2. Try a lighter FLANN search only for pairs that are clearly strong, falling back to 48 for weak pairs, and validate on real photos.
3. Move on to the larger levers, each behind a quality check on real data: pair pruning with a safety net for weakly linked photos, keyframe-first reconstruction, a cheaper focal search, and faster BA (BA is most of growth).
4. Reconcile with the separate hardware-profile work on `perf-notes` (`src/hw_profile.py`), which overlaps with `src/cpu_threads.py`.

## 11. Phase 2: scalable reconstruction

*Branch `perf/scalable-sfm`, built on top of Phase 1. 29 Dec 2026.*

### Starting point

Alignner had no hard cap on photo count in `IncrementalSfM`, and already avoided the worst cases: above 60 photos it matched 12 sequential neighbours plus 20 bag-of-words look-alikes per photo, stored features as bytes on big sets, built FLANN indexes on demand, used local BA and capped global BA at 600k observations. What remained expensive was the number of pairs (about 20 per photo), guided matching on every verified pair (about 70 % of a verified pair's cost in a probe), and growth that did work proportional to the whole model for every photo placed.

### What is implemented

Sets under 100 photos, ORB, live capture and runs with diagnostics take the old route unchanged.

1. **Adaptive plan** (`src/scale_plan.py`). From 100 photos, budgets come from photo count, physical cores (`cpu_threads.budget()`) and RAM: FLANN index memory, BA observation budget (100k–400k), disk spill, batch size and feature cap. Switches on `IncrementalSfM`, `align.py` and the environment: `scalable` (`--scalable`, `ALIGNNER_SCALABLE`), `scale_from` (`ALIGNNER_SCALE_FROM`), `feature_cap` (`--feature-cap`, `ALIGNNER_FEATURE_CAP`, 0 = off), `disk_features` (`--disk-features`, `ALIGNNER_DISK_FEATURES`), `clusters` (`--clusters`, `ALIGNNER_CLUSTERS`).
2. **Pair selection** (`src/pair_select.py`).
   - Retrieval uses one VLAD vector per photo (48 words, bounded training sample, at most 2000 descriptors per photo) and finds neighbours in blocks. On the 100-photo grid, 95 % of the top 8 were true neighbours against 72 % for the old 512-word bag of words.
   - If consecutive photos (file order, or EXIF time) look alike, each photo is matched at offsets 1, 2, 3, 4, 6, 8 plus its 2 best look-alikes and 4 look-alikes further away. Otherwise it gets its 10 best look-alikes. EXIF GPS adds the 6 nearest.
   - Safety net: photos with fewer than 4 verified links get up to 8 more candidates per round for up to 3 rounds, and separate groups get bridging candidates.
   - Guided matching runs on pairs with fewer than 150–400 inliers, on all pairs of photos with fewer than 6 links, and on each photo's strongest pair.
3. **Memory** (`src/disk_store.py`). When descriptors would pass about 0.5 GB they are written to a temporary file and read through memory maps; matches follow. A full disk falls back to RAM. `ALIGNNER_SCRATCH` picks the folder. Automatic feature cap on 4 cores: 10,000 from 300 photos, 8,000 and 2000 px from 1000. Requests above 16,000 ("High detail") are not capped.
4. **Batched growth** (`src/scalable_grow.py`). Several frontier photos are placed per round with the same acceptance tests as before. Only their tracks are triangulated, one local BA covers the batch, the cross-check looks at nearby cameras only, and global BA runs each time the model grows 1.6×. The final false-join check uses the same rules with per-group bookkeeping.
5. **Sparse BA** (`src/sparse_ba.py`). Same loss, priors and Schur complement as the existing solver, with a sparse reduced system and sparse LU (conjugate gradients as fallback). Points are chosen per photo across a 6×6 grid and each track contributes at most 10 observations. Used from 24 free cameras. On a 150-camera, 72k-observation problem: 0.9 s against 2.4 s, same result.
6. **Hierarchical parts** (`src/hier_sfm.py`, opt-in). The match graph is split by recursive normalised cut into parts of about 120 photos with overlap. Parts are built in threads, joined by a RANSAC similarity transform on shared points (using `similarity` and `move_camera` from `src/join_parts.py`), checked by reprojection and refined together. Leftovers go to ordinary growth; if less than half joins, the model is built in one go.

### Measured results

Shared 8-vCPU Xeon VM, each run pinned to 4 cores (the two ordered real-photo runs were not pinned). "Before" is the Phase 1 branch. One run per row. Stage columns are wall / CPU seconds. "Growth" excludes the final refinement, which is in the total. Pose error is camera-centre distance after similarity alignment, in scene units. Load is the 1-minute load average at start and end; compare CPU time when loads differ.

Synthetic grid: a lawn-mower flight over uniquely textured ground with raised blocks, 640×480, 1200 features, known focal length, 1.3 units between photos.

| Photos | Run | Total wall / CPU s | Features | Matching | Growth / mapping | Peak RSS MB | Pairs tried (verified) | Placed | Points | Reproj px | Track len | Pose err mean / max | Load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | before | 9 / 21 | 1 / 2 | 5 / 14 | 2 / 3 | 433 | 276 (189) | 24/24 | 4784 | 0.16 | 4.1 | 0.0017 / 0.0035 | 6–8 |
| 24 | after | 8 / 21 | 1 / 2 | 4 / 14 | 2 / 3 | 440 | 276 (189) | 24/24 | 4784 | 0.16 | 4.1 | 0.0017 / 0.0035 | 5–6 |
| 100 | before | 60 / 123 | 3 / 9 | 31 / 81 | 23 / 27 | 578 | 1866 (875) | 100/100 | 17333 | 0.17 | 4.8 | 0.0019 / 0.0042 | 8–9 |
| 100 | after | 22 / 49 | 3 / 10 | 9 / 28 | 7 / 8 | 670 | 843 (635) | 100/100 | 18123 | 0.16 | 4.9 | 0.0017 / 0.0035 | 6–6 |
| 300 | before | 237 / 422 | 7 / 29 | 89 / 242 | 127 / 135 | 1101 | 6666 (2276) | 300/300 | 48106 | 0.18 | 5.3 | 0.0066 / 0.0220 | 9–11 |
| 300 | after | 54 / 135 | 8 / 30 | 22 / 80 | 15 / 15 | 1287 | 2543 (1845) | 300/300 | 50100 | 0.17 | 5.3 | 0.0030 / 0.0085 | 8–9 |
| 1000 | after | 214 / 467 | 32 / 102 | 82 / 262 | 57 / 58 | 2777 | 8454 (5724) | 1000/1000 | 163526 | 0.17 | 5.4 | 0.0152 / 0.0507 | 9–7 |

- 24 photos: identical output, as intended.
- 100 photos: 2.7× less wall time, 2.5× less CPU. 300 photos: 4.4× less wall time, 3.1× less CPU; growth alone about 9× less.
- Scaling exponent (time ∝ N^k, k = 1 is linear), from CPU time: before, 100→300, total 1.12 and growth 1.46. After, 300→1000, total 1.03, matching 0.99, growth 1.14 (wall total 1.14).
- The 300 and 1000 "after" rows are a back-to-back repeat. An earlier 1000-photo run under load up to 21 took 334 s wall and 487 s CPU with the same result.
- "Before" was not run at 1000. Extrapolating its measured exponents gives roughly 15–25 minutes on this scene (**estimate**), so about 4–7×.

Other scenes. The orbit is two turns round the textured box from `tests/synthetic_scene.py`. The real set is COLMAP's South Building, resized to 1600×1200, 4000 features, compared with its reference reconstruction (extent about 9 units).

| Photos | Run | Total wall / CPU s | Features | Matching | Growth / mapping | Peak RSS MB | Pairs tried (verified) | Placed | Points | Reproj px | Track len | Pose err mean / max | Load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 grid | after, shuffled | 27 / 45 | 4 / 9 | 10 / 23 | 9 / 9 | 678 | 659 (568) | 100/100 | 18419 | 0.16 | 4.9 | 0.0019 / 0.0042 | 28–24 |
| 120 orbit | before | 198 / 275 | 7 / 18 | 57 / 116 | 119 / 123 | 672 | 2245 (1204) | 120/120 | 11219 | 0.29 | 9.3 | 0.0034 / 0.0085 | 22–24 |
| 120 orbit | after | 53 / 84 | 7 / 18 | 13 / 35 | 27 / 25 | 705 | 958 (810) | 120/120 | 14101 | 0.25 | 8.7 | 0.0029 / 0.0070 | 24–22 |
| 128 real | before | 311 / 566 | 35 / 93 | 141 / 342 | 116 / 111 | 2622 | 2373 (993) | 128/128 | 48600 | 0.24 | 5.1 | 0.0019 / 0.0053 | 22–18 |
| 128 real | after | 194 / 285 | 45 / 90 | 87 / 146 | 45 / 35 | 2773 | 1103 (772) | 128/128 | 50049 | 0.21 | 5.2 | 0.0018 / 0.0048 | 12–27 |
| 128 real | after, shuffled | 105 / 260 | 23 / 90 | 31 / 116 | 37 / 37 | 2742 | 894 (678) | 128/128 | 51146 | 0.20 | 5.2 | 0.0021 / 0.0055 | 8–5 |
| 120 orbit | after, no focal given | 48 / 89 | 5 / 16 | 9 / 33 | 24 / 24 | 741 | 958 (816) | 120/120 | 14058 | 0.25 | 8.7 | 0.0028 / 0.0053 | 7–8 |

Every photo was placed in every run, with pose and reprojection error close to or below "before". On the orbit, mean track length fell from 9.3 to 8.7 while the point count rose. On the real set CPU time halved.

Hierarchical parts (35 photos per part at 100, 80 at 300, 120 at 1000). All parts joined.

| Photos | Run | Total wall / CPU s | Features | Matching | Growth / mapping | Peak RSS MB | Pairs tried (verified) | Placed | Points | Reproj px | Track len | Pose err mean / max | Load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | after, parts | 24 / 53 | 3 / 9 | 11 / 29 | 7 / 11 | 697 | 843 (635) | 100/100 | 18216 | 0.16 | 4.9 | 0.0016 / 0.0033 | 10–9 |
| 300 | after, parts | 76 / 162 | 8 / 30 | 29 / 81 | 26 / 37 | 1550 | 2543 (1845) | 300/300 | 50579 | 0.17 | 5.3 | 0.0027 / 0.0090 | 8–8 |
| 1000 | after, parts | 299 / 516 | 49 / 111 | 126 / 273 | 83 / 90 | 3237 | 8454 (5737) | 1000/1000 | 164035 | 0.17 | 5.4 | 0.0084 / 0.0308 | 21–15 |

Parts saved no CPU and used more memory, so they stay opt-in. At 1000 they roughly halved the pose error in this one run.

### COLMAP and GLOMAP (measured)

pycolmap 4.2.1 on CPU, 4 threads, same images, 1200-feature limit, known focal length, one shared camera. Exhaustive matching at 24, otherwise default sequential matching (overlap 10, quadratic). Defaults otherwise; COLMAP's extractor upsamples by default, which costs it time here.

| Photos | Run | Total wall / CPU s | Features | Matching | Growth / mapping | Peak RSS MB | Pairs tried (verified) | Placed | Points | Reproj px | Track len | Pose err mean / max | Load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24 | COLMAP | 5 / 13 | 2 / 7 | 1 / 5 | 2 / 2 | 448 | 276 (227) | 24/24 | 4054 | 0.16 | 5.5 | 0.0010 / 0.0019 | 5–6 |
| 24 | GLOMAP | 7 / 16 | 2 / 7 | 1 / 5 | 4 / 4 | 447 | 276 (227) | 24/24 | 4047 | 0.16 | 5.6 | 0.0010 / 0.0018 | 8–9 |
| 100 | COLMAP | 22 / 53 | 8 / 29 | 5 / 10 | 9 / 13 | 449 | 573 (365) | 100/100 | 14099 | 0.15 | 6.1 | 0.0013 / 0.0036 | 6–6 |
| 100 | GLOMAP | 22 / 64 | 8 / 30 | 4 / 11 | 10 / 23 | 448 | 573 (365) | 100/100 | 14057 | 0.15 | 6.2 | 0.0013 / 0.0030 | 6–6 |
| 300 | COLMAP | 101 / 175 | 22 / 88 | 15 / 36 | 64 / 50 | 570 | 2189 (1188) | 300/300 | 41862 | 0.15 | 6.4 | 0.0025 / 0.0064 | 6–25 |
| 300 | GLOMAP | 131 / 190 | 48 / 89 | 25 / 36 | 58 / 65 | 901 | 2189 (1186) | 300/300 | 41832 | 0.16 | 6.4 | 0.0024 / 0.0062 | 25–28 |
| 1000 | COLMAP | 327 / 766 | 79 / 295 | 56 / 152 | 193 / 319 | 1212 | 8977 (3118) | 1000/1000 | 167577 | 0.14 | 5.0 | 0.0059 / 0.0240 | 8–7 |
| 1000 | GLOMAP | 308 / 764 | 89 / 295 | 64 / 150 | 155 / 319 | 2257 | 8977 (3112) | 1000/1000 | 167406 | 0.15 | 5.0 | 0.0076 / 0.0335 | 24–8 |

Alignner now costs about the same as these tools on this easy synthetic scene, and somewhat less at 1000. That is not evidence of being faster in general: COLMAP spent most of its extra time in feature extraction, matched faster than Alignner, used less memory and had lower pose error (0.006–0.008 against 0.015 at 1000). A 1000× lead over existing tools is not in sight. Against Alignner's own old route the gain is about 3–4× at 300 photos and grows with N.

### Estimates for the i5-7500 (not measured)

Line-up only, ordered capture, focal length known. Scaled from the real 128-photo run (per-photo cost, matching proportional to features) and the measured exponents, with a wide margin.

| Photos | Before (estimate) | After (estimate) | Peak RAM after (estimate) |
|---|---|---|---|
| 300 | 30–90 min | 10–20 min | 3–4 GB |
| 1000 | 2–6 h | 25–50 min | 4–6 GB |
| 3000 | 6–15 h | 1.5–3 h | 6–10 GB |

The "before" figures are lower than in section 3.2, which was extrapolated from a small, slow run. Hard sets that need rescue can take longer than these ranges. Under an hour for 1000 photos looks plausible for clean, ordered sets but is unproven.

### Tests

94 passed: the 66 existing SfM tests used in Phase 1 (including `test_big_sets.py` and `test_sfm.py`), the 12 Phase 1 tests and 16 new ones in `test_scalable_pairs.py`, `test_sparse_ba.py` and `test_hier_sfm.py`. The full suite was not run.

### Limitations

- Only one real set, with 128 clean photos. No real set of 300+ photos, no difficult or repetitive scene, and no run that needed rescue.
- The automatic feature cap and the selective guided matching have not been validated on hard real photos. A comment in `app.py` records 8k features placing 51 of 52 phone photos where 16k placed all.
- Peak memory was slightly higher than before in these runs. Disk spill was exercised only in small forced runs. Tracks and keypoints still live in RAM, so memory keeps growing with N and 3000 photos may pass 8 GB.
- Drift grows with scene size. The existing loop check dropped 109 pairs at 1000 photos, probably from accumulated rotation drift.
- Retrieval compares every photo with every other (in blocks), which is fine for thousands but not for hundreds of thousands.
- Not addressed: rescue cost on large sets, the dense cloud, export, and the app's 300-frame limit on video sliders. There is no switch in the app UI yet.
- On Windows the scratch files are removed at exit and can be left behind after a crash.
- `src/scale_plan.py` reads RAM itself and overlaps in purpose with `src/hw_profile.py` on the separate `perf-notes` branch.

### Next steps

1. Run one real 300–1000 photo set on the i5-7500, before and after, and tune the feature cap there.
2. Store tracks in compact arrays and find out why feature extraction alone reaches about 2 GB on 1600 px photos.
3. Reduce drift: try parts by default above about 1000 photos, or a global rotation averaging step.
4. Cheaper matching (reuse neighbour searches, or match a subset first) and a bounded rescue for large sets.
5. Add a UI switch, raise the video frame limit, and merge hardware detection with `src/hw_profile.py`.


## Performance bottleneck analysis (from PR #97, Alignner Performance Optimizer, 2026-12-29)


| i5-7500: 4 cores / 4 threads, 16 GB, Intel HD 630 | 3 / 3 | 1 / 1 | below normal | unchanged: features 2 GB, indexes 2 GB (1 GB kept), BA 600,000 obs | no | no (CPU) |
| 8 GB, 2-core laptop | 1 / 1 | 1 / 1 | below normal | halved: 1 GB, 1 GB (0.5 GB), 300,000 | yes, fewer extraction threads | no |
| 16 cores / 32 threads, 64 GB, 12 GB NVIDIA | 6 / 8 (same caps as before) | 1 / 1 | normal | unchanged | no | no: no GPU alignment path exists yet |
| 8 cores / 8 threads, 16 GB (the audit box) | 6 / 7 | 1 / 1 | below normal | unchanged | no | no |
| Detection failed | as 2 cores, 8 GB | 1 / 1 | below normal | halved | yes | no |

- Workers = logical cores − 1 (one core kept for the UI and OS), at least 1, capped at 6 for extraction and 8 for matching, as before. On machines with 9 or more threads the caps give the old values.
- Memory budgets stay at the old values when total RAM is 12 GB or more. Below that they scale by total RAM / 16, never below a quarter. Budgets follow **total** RAM, not free RAM, so the same photos on the same PC always get the same descriptor format and the same result.
- Low-RAM safe mode: total RAM 8.5 GB or less, or less than 3 GB available. On machines with 8.5 GB or less, extraction and rescue threads are halved.
- On battery: workers limited to half the logical cores.
- Below-normal priority when there are 8 or fewer logical cores, in low-RAM mode, or on battery.
- GPU: used only if a GPU alignment path exists (`GPU_PATH_AVAILABLE`, currently False), the GPU is usable with CUDA, and it has at least 4 GB VRAM. The CPU path is always the fallback.

**Overrides** (environment wins over the file):
- `ALIGNNER_THREADS=N` sets all worker counts. `ALIGNNER_EXTRACT_WORKERS`, `ALIGNNER_MATCH_WORKERS`, `ALIGNNER_CV2_THREADS`, `ALIGNNER_BLAS_THREADS` set one each.
- `ALIGNNER_FORCE_CPU=1` keeps everything on the CPU.
- Any `Settings` field can be set as `ALIGNNER_<FIELD>`, for example `ALIGNNER_FEATURE_MEMORY`.
- A JSON file: `ALIGNNER_SETTINGS=/path/settings.json`, else `~/.alignner/settings.json`, with keys such as `{"match_workers": 4}`.

**Where it is wired in:**
- Worker pools: `src/sfm.py` extraction, matching, rotation re-reads and focal search; `src/rescue.py`; `src/rescue_parts.py`; `src/join_parts.py`.
- Memory budgets: set per `IncrementalSfM` instance from the settings. Tests that set them on an instance still work.
- `cv2.setNumThreads` and BLAS limits are applied when settings are first read. `app.py` and `align.py` import `hw_profile` before NumPy, so the BLAS environment variables are set in time. If NumPy was already loaded, the loaded OpenBLAS libraries are limited directly (Linux and Windows).
- Below-normal priority is set once, at the start of an alignment.
- The Streamlit sidebar has an expander, "This computer and its settings". The CLI prints the same lines, and the Alignment log gets a one-line hardware summary.

**Upgrades:** detection runs at each start, so added RAM, a new GPU or a different PC changes the settings automatically. The result is cached per session, so restart Alignner after a hardware change.

### Primary target: user's PC (i5-7500)

The user's PC: **Intel Core i5-7500** (Kaby Lake, 4 cores / 4 threads, no hyper-threading, AVX2 but no AVX-512), about **16 GB RAM**, an **SSD**, and **no dedicated GPU**. Assume Intel HD 630 integrated graphics at best, so treat it as **CPU-only**. Every fix must make Alignner run well **and stay responsive** on this machine: the Streamlit UI and the OS must not freeze during a run.

This section comes before the general consumer-PC ranking below, which still applies where it doesn't conflict. All speed and RAM figures here are **estimated** unless marked measured. The audit ran on an 8-core box shared with other test runs, not on this PC.

#### What the code does today on 4 cores

- **Thread pools follow the core count, so they use all 4 cores:**
  - Extraction: `min(6, cpu_count)` = 4 (`src/sfm.py:543`, pool at `:554`).
  - Matching: `min(8, cpu_count)` = 4 (`src/sfm.py:951`, pool at `:954`).
  - Rotation re-reads: up to 4 (`src/sfm.py:1030`).
  - Focal search: `min(6 tries, cpu_count)` = 4 (`src/sfm.py:1368`).
  - Rescue sizes its pool from free RAM as well, capped at 8 and the core count (`src/rescue.py:214`).
- **Nothing sets OpenCV's thread count.** There is no `cv2.setNumThreads` anywhere in `src/`, `app.py`, `align.py` or `desktop/`. OpenCV defaults to one thread per logical CPU, 4 here. OpenCV releases the GIL, so its own pool can run inside each Python worker.
- **Nothing sets the BLAS thread count.** There are no `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` or `MKL_NUM_THREADS` settings in the repo or the desktop launchers. NumPy's bundled OpenBLAS is built with OpenMP and uses up to the core count. BA calls `np.linalg.solve` (`src/sfm.py:2090`) and `inv` on small matrices, and the focal-search tries run BA in parallel (`:1368`).
- **Oversubscription (inferred):** 4 workers × up to 4 OpenCV threads is up to 16 compute threads on 4 cores, and BLAS adds more during the parallel focal search. That costs throughput through cache and context-switch overhead, and it leaves no core for the UI or the OS.
- **The alignment runs inside the Streamlit script, in the same process.** `app.py:2618-2622` builds `IncrementalSfM`, and `app.py:2644` calls `rec = sfm.run(paths)` directly. `desktop/alignner_desktop.py:358` starts Streamlit as a server process, but the alignment still runs in that server's script thread. While it runs, that session can't react to other clicks.
- **Progress** is reported through the `progress` callback (`src/sfm.py:321-324`) into `st.progress` (`app.py:2614-2617`). It is sent from the calling thread on purpose (`src/sfm.py:952-953`), and matching reports every 8 pairs (`src/sfm.py:958`).
- **No cancellation for alignment.** There is no Stop button or cancel check in `sfm.run`. Brush and video-to-splat runs do have Stop (`app.py:1283`, `app.py:2058`), and Brush runs in its own process at lower priority (`src/pc_guard.py:6`, `:74`, `:78-81`). Alignment has neither.
- **No disk cache.** `src/sfm.py` and `src/rescue.py` have no `np.memmap`, `.npz` or feature cache. Features live in memory, and `_features_of` (`src/sfm.py:559`) keeps them only for a retry within the same run. Streamlit's `st.cache_data` in `app.py` (`:383`, `:714-726`) is for UI data, not features.

#### Recommended defaults on this PC

| Setting | Today on 4 cores | Recommended |
|---|---|---|
| Extraction workers (`src/sfm.py:543`) | 4 | **3**, leaving one core for the UI and OS |
| Matching workers (`src/sfm.py:951`) | 4 | **3** |
| Rotation re-read workers (`src/sfm.py:1030`) | 4 | **3** |
| Focal-search tries at once (`src/sfm.py:1368`) | 4 | **3** (the 6 tries run in two rounds) |
| Rescue workers (`src/rescue.py:214`) | up to 4 | **3** |
| `cv2.setNumThreads` | unset (4) | **1** while worker pools run. Allow up to 3 only in single-threaded stages such as export undistortion. |
| `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS` | unset | **1**, set before NumPy is imported (top of `app.py`, `align.py`, and the desktop launcher environment) |
| Process priority during alignment | normal | **below normal**: Windows `BELOW_NORMAL_PRIORITY_CLASS`, as Brush does (`src/pc_guard.py:74`); Linux/macOS `nice 10` (`src/pc_guard.py:78-81`) |
| Quality preset | Normal, 16,000 features (`app.py:67`) | **Keep Normal (16,000) and the 2400 px side.** Use Preview (6,000) for quick checks. |
| GPU | none used | stays CPU-only |

Why 3 workers and not 4: with one core free, and the process at below-normal priority, the browser UI and the OS stay responsive even when a stage runs hot. The throughput cost is estimated at about 10-20 % against a perfectly tuned 4-thread run, and less against today's oversubscribed run, which may even be slower than 3 threads. Why BLAS at 1: the BA matrices are small (about 140 unknowns for 24 photos), so extra BLAS threads add overhead rather than speed, especially next to parallel focal-search tries.

Set the environment variables before NumPy loads, because OpenBLAS reads them at import. `cv2.setNumThreads(1)` can be set at the start of `run` (`src/sfm.py:2227`).

#### Re-ranked for the i5-7500

1. **Stop oversubscribing: 3 workers, OpenCV and BLAS at 1 thread, below-normal priority.** Refs above.
   - Fix: one place that picks worker counts as `max(1, min(cap, cpu_count - 1))`, `cv2.setNumThreads(1)` during pooled stages, BLAS env vars set to 1 at startup, and lower priority while aligning.
   - Estimated effect: 0-25 % faster end to end if the machine is oversubscribed today, and a clearly more responsive UI and OS. RAM: slightly lower, because fewer workers means fewer decode and SIFT buffers at once (estimated 0.1-0.3 GB).
   - Quality risk: none. Seeds are fixed per pair and per try, so results don't depend on thread count.
   - Measure: run the same photo set before and after, and watch Task Manager. CPU should sit near 75 % rather than 100 %, and the UI should keep responding.

2. **Responsiveness and cancellation: move alignment out of the Streamlit script thread.** `app.py:2618-2644`, `src/sfm.py:321-324`.
   - Why: the run blocks the session, and there is no way to stop it.
   - Fix: run alignment in a separate process, as Brush already does, at below-normal priority. Send progress through a queue or a small status file, and have the UI poll it with a timed refresh. Add a **Stop** button that sets a cancel flag checked between photos, pairs and BA calls, or ends the process. Keep partial results only where that is safe.
   - Estimated effect: no speedup by itself. It makes the UI usable during runs and lets the user cancel long runs.
   - Quality risk: none, if the same code runs in the child process.
   - Measure: during a run, click another tab or move the window, and check that Stop ends the run within a few seconds.

3. **Matching: reuse the first nearest-neighbour search in guided matching.** `src/sfm.py:702-718`, `:745-794`, `:930-944`.
   - Estimated effect: 15-30 % less matching time, about 8-15 % of the run. On 4 cores the run is longer, so the absolute saving is larger. RAM: about 0.
   - Quality risk: low.

4. **Pair selection close to exhaustive on medium and large sets.** `src/sfm.py:646-663`, `:673-700`. 72 photos gave 1,695 of 2,556 pairs (measured on the box).
   - Estimated effect: if pairs drop by about a third, matching time drops by about the same share. This matters more on 4 cores, where matching is the longest stage.
   - Quality risk: medium, because loop closures depend on retrieval pairs.

5. **Cache features and matches on the SSD between runs.** New.
   - Why: a re-run of the same photos, after changing a preset, a mask or an export option, extracts and matches again. The wide-angle retry already reuses features within one run (`src/sfm.py:547-559`).
   - Fix: an on-disk cache keyed by file path, size, modified time, and the feature settings (detector, max features, 2400 px side, contrast evening, affine mode). Store keypoints, descriptors and colours as `.npz`. Optionally cache verified pair matches by the settings that affect matching. Write to a cache folder on the SSD, with a size limit and oldest-first cleanup.
   - Estimated effect: on a re-run, extraction drops to a disk read. Extraction was only about 3-7 s of 121-158 s for 24 photos on the box (measured there), so the saving is small unless matching is cached too. Caching verified matches could save much of the matching stage on re-runs (estimated up to about 40 % of a re-run). First runs gain nothing.
   - Quality risk: none if the key includes every setting that changes features or matches, and the library versions.
   - SSD fit: good. Reading about 1 GB of compact descriptors from an SSD takes a few seconds.

6. **Bundle adjustment overhead.** `src/sfm.py:1853-1900`, `:2020-2040`, `:2090`.
   - Estimated effect: 20-40 % less BA time. Setting BLAS to 1 thread (#1) may already remove some of the solve overhead seen on the box.
   - Quality risk: none if the maths stays the same.

7. **Focal-length search without EXIF.** `src/sfm.py:1340-1380`, `:1368`.
   - Why: measured at about 20 % of the run on the box. On 4 cores, 4 tries at once fill every core.
   - Fix: coarse-to-fine or early stop, with at most 3 tries at once.
   - Quality risk: medium.

8. **Memory fixes that still matter with 16 GB, for 300-500+ photos:**
   - **Trim memory between stages.** Measured on the box: RSS fell from about 1.87 GB to 428 MB after `malloc_trim`. Estimated saving: hundreds of MB. No quality risk.
   - **Reduced-size JPEG decoding** (`src/sfm.py:470`). Lowers the extraction peak and speeds up decoding of large photos. Estimated saving: a few hundred MB at peak with several workers, and faster extraction. Small quality risk.
   - **Matching index cache bound** (`src/sfm.py:663-667`, `:905-909`). Already limited. Keep it.
   - **Compact descriptors** (`src/sfm.py:2215-2222`). Already used above about 244 photos. With 16 GB there is no need to switch earlier. Keep as is.
   - **Lower priority:** dropping the retry feature reference (`src/sfm.py:559`), because it shares the views' arrays. Thread caps for RAM reasons also drop, since 16 GB is enough; they stay for responsiveness (#1).

9. **Spilling descriptors and matches to disk (`np.memmap`) during a run.** Not recommended as a default on this PC.
   - Why: with 16 GB, the estimated alignment peak for 200-500 photos is about 4-6 GB (see the memory scaling section). Spilling would add SSD reads in the inner matching loop, where FLANN needs descriptors in memory to build indexes, and would slow matching down.
   - Where it could help: sets well above 1,000 photos, or when other apps use much of the RAM. Even then, compact descriptors and fewer features per photo (`_feature_plan`) are the simpler lever.
   - Estimated effect: RAM lower by the spilled part, time higher. Not measured.

10. **Registration rebuilds** (`src/sfm.py:1494-1500`, `:1547`), **loop check retries** (`src/sfm.py:966-1003`), and **wide-angle features and rescue** (`src/sfm.py:373-408`, `src/rescue.py`). Same as before, lower priority.

#### Feature extraction cost on 4 cores

- Extraction was a small share on the box: about 3-7 s of 121-158 s for 24 photos (measured there). On 4 cores it takes longer in absolute terms, but matching and BA still dominate.
- **Don't lower the defaults for this PC.** Keep the 2400 px long side (`src/sfm.py:274`) and 16,000 features (Normal, `app.py:67`). The preset comment in `app.py:64-65` says that on a real 52-photo phone set, 8,000 features placed 51/52 photos while 16,000 placed 52/52, and more features gave more points.
- Quality trade-off if lowered anyway: a smaller side or fewer features speeds up extraction and matching, because matching cost grows with features per photo. But it loses fine detail and can leave weakly textured photos unplaced. Offer it through the existing Preview preset (6,000 features) rather than changing the default.
- Estimated effect of Preview: noticeably faster extraction and matching, with fewer points and possibly fewer photos placed on hard sets.

#### What the user could measure on their PC

- Total alignment time and per-stage times for a fixed photo set, before and after the thread changes. The Alignment log shows stage messages.
- CPU usage during a run in Task Manager: near 100 % today, about 75 % with one core kept free.
- Whether the browser UI and other apps respond during a run.
- Peak memory in Task Manager for 300-500 photos.
- Placed photos, points and mean reprojection error, to confirm quality is unchanged.

### Target hardware

Every performance improvement must run well on a typical current consumer PC: a 6-8 core CPU, 16 GB RAM (plan for **8 GB as the low end**), and a mainstream GPU or integrated graphics. The GPU must stay optional, with a CPU fallback. Prefer changes that cut **both memory and time** without high-end hardware. Nothing below needs a discrete GPU. Alignner is CPU-only today, and none of these fixes adds a GPU dependency.

The re-ranking below replaces the first ranking, which was ordered by time only. The first ranking is kept further down for reference.

Read-only audit of `main` at 756791d. Nothing was changed in the code.

**Stack and pipeline.** Python 3.13, OpenCV 5.1 (SIFT), NumPy, SciPy, Streamlit UI (`app.py`), CLI `align.py <photos> <out>`. CPU only, no GPU. The SfM lives in `src/sfm.py` (`IncrementalSfM`):
1. Features: `extract` / `_features_one`. Full decode, resize to a 2400 px long side, contrast evening, SIFT (3x budget), grid spread to 16,000, RootSIFT. Up to 6 threads.
2. Matching: `candidate_pairs`. All pairs up to 60 photos; above that, a sequential window of 12 plus bag-of-words retrieval (top 20). Then FLANN kNN with a mutual ratio test, MAGSAC/essential verification, epipolar guided matching, and the loop check. Up to 8 threads.
3. Tracks: `build_tracks`, a Python union-find.
4. Lens: `_sweep_focal` tries 6 focal lengths when there is no EXIF.
5. Incremental growth: `_grow` runs PnP, triangulation, local BA, and a global BA every so often, with cross-check and rescue.
6. Final BA, filtering, colouring, COLMAP export.

**How this was measured.** Synthetic orbit scene from `tests/synthetic_scene.py`, 24 photos at 1280x960, no EXIF, so the focal search runs. Also 72 photos, extraction and pair selection only. The box CPU was shared with other test runs (load average 17-30 on 8 cores), so **all timings are noisy**. Treat the shares as rough. Stage times that add up thread time across workers are marked "thread-seconds".

Measured on 24 photos (wall about 121-158 s across runs, peak RSS about 2.1 GB):
- `match`: 54-69 s, about 40-45 % of the wall time. Inside it, in thread-seconds: guided matching 184-248, first FLANN matching 151, `knnSearch` 389 over 918 calls, verification 8, loop check 16.
- `_sweep_focal`: 27-29 s, about 20 %.
- `_grow`: 25-26 s. `register_next` 28 s summed over 60 calls.
- Bundle adjustment on the main thread: 29 calls, 48 s of a 158 s run. Another 54 BA calls (110 thread-seconds) ran inside the parallel focal search.
- `extract`: 3-7 s.
- `build_tracks`: about 2 s. `complete_tracks`: about 1 s. `colorize`: 0.6 s.
- Result: 24/24 placed, 43,112 points, 0.219 px mean error, 183 of 276 pairs verified, about 11,000 features per photo, descriptors float32, 134 MB.
- Memory: RSS after `extract` was about 1.87 GB, but only about 140 MB was tracked by tracemalloc. After `malloc_trim` it fell to 428 MB, and to 286 MB once the views were dropped. So most of the RSS is freed memory that glibc kept, not live data.

Measured on 72 photos: `extract` 18.9 s, 785,672 features. `candidate_pairs` gave **1,695 pairs out of 2,556 possible (66 %)**, taking 10 s, mostly retrieval.

### Re-ranked for consumer PCs (2026-12-29)

Memory figures for 200-500 photos are **estimated** from descriptor sizes: 16,000 features × 128 numbers = 2.05 MB per photo as compact uint8, or 8.2 MB as float32. A FLANN index plus its float32 copy is about 1.5× the float32 descriptors, about 12 MB per photo. The code switches to compact descriptors when n × 16,000 × 512 bytes > 2 GB, which is above about 244 photos (`_feature_plan`, `src/sfm.py:2215-2222`). So **200 photos still keep float32 descriptors, and 500 photos use uint8**.

1. **Matching: FLANN kNN searches, made worse by guided matching** (was #1). `src/sfm.py:702-718`, `:745-794`, `:930-944`.
   - Fix: reuse the first forward kNN (k=8) for guided matching, as the affine path already does.
   - Impact: estimated 15-30 % less matching time. Matching was the largest measured stage, about 40-45 % of the run.
   - Quality risk: low. The same neighbour lists are reused.
   - Consumer PC fit: good. It only saves time and adds no memory. It helps most on 6-8 cores, where matching is slowest. Estimated peak RAM change: about 0. The cached k=8 neighbour arrays live only while a pair is being matched, a few MB per worker.

2. **Cap thread counts and per-thread buffers to the available RAM and cores** (new, raised). `src/sfm.py:543` (extraction, up to 6 threads), `:951` (matching, up to 8), `:1030`, `:1368` (focal search, up to 6 tries at once), `src/rescue.py:214`. OpenCV also uses its own threads inside each worker: 8 on the audit box.
   - Why: the thread counts follow the core count only, not free RAM. Each extraction thread holds a full-resolution decode plus float32 working copies. Each focal-search try holds its own copy of the cameras, views and tracks, and runs its own BA.
   - Fix: set workers to min(cores, free RAM / per-thread peak), using `free_gb()` from `src/room.py`, which rescue already uses. Set `cv2.setNumThreads` so workers × OpenCV threads is about the core count. On 8 GB, run fewer focal-search tries at once.
   - Impact: estimated. Less peak RAM, and less contention on 6 cores. Time can go up slightly if fewer threads run.
   - Quality risk: none, as long as the per-pair and per-try seeds stay fixed, which they are.
   - Consumer PC fit: very good, aimed at 8 GB machines. Estimated peak RAM effect for 200-500 12 MP photos: full decode is about 36 MB per photo, and with float copies and the SIFT pyramid roughly 100-200 MB per extraction thread. Going from 6 threads to 3 on 8 GB saves an estimated 0.3-0.6 GB at the extraction peak. Running the focal search with 2-3 tries instead of 6 saves copies of the model. Not measured.

3. **Reduced-size JPEG decoding** (was part of #7, raised). `src/sfm.py:470`, and rescue at `src/rescue.py:204`.
   - Why: `cv2.imread(..., IMREAD_UNCHANGED)` decodes the full photo, for example 12-48 MP, and only then is it resized to a 2400 px long side.
   - Fix: for JPEG, use `IMREAD_REDUCED_COLOR_2/4/8` when the reduced size is still at least 2400 px. Keep the full decode for PNG or alpha images, where the alpha mask matters.
   - Impact: estimated. Lower extraction peak RAM and faster decoding.
   - Quality risk: low, but not zero. Reduced decoding is not exactly the same as a full decode plus `INTER_AREA` resize, so features can change slightly. Compare feature counts and reprojection error.
   - Consumer PC fit: very good. Estimated peak RAM effect for 200-500 photos: it doesn't change stored memory, but it lowers the extraction peak. A 24 MP photo (6000×4000) decodes to about 72 MB, or about 18 MB at 1/2 and 4.5 MB at 1/4. With 6 threads that is roughly 0.4 GB less at 1/2 (estimated). The saving grows with photo resolution.

4. **Compact descriptors on low-RAM machines, and keep the index budget tied to RAM** (existing mechanism, raised). `src/sfm.py:528-535`, `:2213-2222`, `:663-667`, `:905-909`.
   - Why: below about 244 photos, descriptors stay float32, 4× the compact size. The index budgets (2 GB up front, 1 GB kept when lazy) are fixed numbers, not based on free RAM.
   - Fix: on machines with about 8 GB, switch to compact uint8 earlier, for example above a 0.5 GB float32 budget. Scale `index_memory` and `index_memory_kept` with available RAM. `tests/test_big_sets.py` says compact features are the same numbers to within 1/255.
   - Impact: estimated memory saving. A small time cost for converting to float32 when an index is built.
   - Quality risk: low. Quantisation to 1/255 is already accepted for big sets, but check match counts.
   - Consumer PC fit: very good for 8 GB. Estimated peak RAM effect: 200 photos × 16,000 × 128 × 3 bytes saved ≈ **0.8 GB**. At 500 photos the set is already compact (about 1.0 GB instead of 4.1 GB). Making the budgets adaptive matters most when a browser and other apps are open.

5. **Trim memory between stages** (was part of #7, raised). Between `extract`, `match`, the focal search, `_grow` and rescue.
   - Why: measured on 24 photos, RSS after extraction was about 1.87 GB, but fell to 428 MB after `malloc_trim`. Most of the RSS was freed memory that glibc kept.
   - Fix: `gc.collect()` plus `malloc_trim(0)` on Linux (glibc) at stage boundaries. On Windows, the allocator behaves differently, so measure there before relying on it.
   - Impact: estimated. Lower reported and real RSS, with no change to results. Time cost is small.
   - Quality risk: none.
   - Consumer PC fit: good on Linux. Estimated peak RAM effect for 200-500 photos: possibly hundreds of MB to over 1 GB of retained freed memory returned to the OS. The size depends on the allocator, so measure it. It matters most on 8 GB.

6. **Release the retry feature reference** (was part of #7, raised by the constraint, but **smaller than it looks**). `src/sfm.py:559`, `:2297`, `:2315`, `:2327-2341`.
   - Correction to the first ranking: `_features_of` stores the **same arrays** that the views hold (`descriptors=r["desc"]`), not a copy. Clearing it frees memory only when nothing else holds those arrays. That happens when the first reconstruction is dropped, or after the retry ends and the kept result no longer needs them. During a retry, the first result is kept so it can be compared, so its features stay alive anyway.
   - Fix: set `self._features_of = None` once the retry decision is made, and at the end of `run`.
   - Quality risk: none.
   - Consumer PC fit: good and cheap, but the saving is small. Estimated peak RAM effect for 200-500 photos: about 0 while the reconstruction is alive. It avoids holding features after a run if the SfM object outlives it, up to about 0.8-1.6 GB in that case (estimated).

7. **Pair selection on medium and large sets is close to exhaustive** (was #2). `src/sfm.py:646-663`, `:673-700`.
   - Why: 72 photos gave 1,695 of 2,556 possible pairs (measured).
   - Fix: adaptive or mutual retrieval neighbours, and array-based assignment.
   - Quality risk: medium, because loop closures depend on retrieval.
   - Consumer PC fit: good. Fewer pairs means less time on 6-8 cores, and fewer stored matches. Estimated peak RAM effect for 200-500 photos: matches are int arrays of a few hundred KB per pair, so cutting pairs by a third saves an estimated 0.1-0.5 GB of stored matches. Rough estimate.

8. **Bundle adjustment overhead** (was #3). `src/sfm.py:1853-1900`, `:2020-2040`, `:2090`.
   - Fix: numpy-built observation arrays, a Schur grouping reused across iterations, and a simpler `flat`.
   - Quality risk: none if the maths stays the same.
   - Consumer PC fit: good. It saves time on modest CPUs. Keep the existing `ba_max_obs = 600_000` cap (about 1.5 GB). Don't raise it. Estimated peak RAM effect: about 0, or slightly lower if temporary arrays shrink.

9. **Focal-length search without EXIF** (was #4). `src/sfm.py:1340-1380`.
   - Fix: coarse-to-fine guesses or early stopping. Link it to #2: limit parallel tries on low RAM.
   - Quality risk: medium.
   - Consumer PC fit: good if the number of parallel tries follows free RAM. Six parallel partial models are the memory concern on 8 GB. Estimated peak RAM effect: small to moderate, not measured.

10. **Registration rebuilds correspondences and the cross-check** (was #5). `src/sfm.py:1494-1500`, `:1547`. Consumer PC fit: fine, time only. A cache adds a little memory, estimated under 0.1 GB.

11. **Loop check retries** (was #6). `src/sfm.py:966-1003`. Consumer PC fit: fine, time only, about 0 RAM change.

12. **Wide-angle (affine) features and rescue re-extraction** (was #8). `src/sfm.py:373-408`, `src/rescue.py:94`.
   - Consumer PC fit: fair. Affine features make about 9 warped copies per photo, and rescue keeps wide features and indexes. Rescue already limits its indexes by free RAM (`_room`, `LEAVE_GB = 4.0`). On 8 GB, `LEAVE_GB = 4.0` leaves little room, which is safe but may rebuild indexes often. Estimated peak RAM effect: not estimated.

**Flagged:** no item needs a discrete GPU. Any future GPU matching or BA must keep the CPU path as the default fallback, and must fit integrated graphics with shared memory, which comes out of the same RAM. Don't raise the fixed budgets (`feature_memory`, `index_memory`, `ba_max_obs`) or thread caps for speed.

**Fix first on consumer PCs:** #1 for time, together with #2 and #3 for peak RAM. They are independent, low risk, and help 8 GB machines directly. Then #4 and #5.

### Memory scaling for large sets (estimated)

Rough peak RAM for the alignment stage, with n photos and F features per photo (up to 16,000):

```
peak ≈ base (Python, OpenCV, Streamlit: ~0.3-0.6 GB)
     + n × F × (128 × b + ~19)          descriptors (b = 4 bytes float32, 1 byte compact) + keypoints (16 B) + colours (3 B)
     + retry reference                  ~0 extra: same arrays as the views
     + matching indexes                 up to ~2 GB if built up front, otherwise ~1 GB kept (fixed budgets today)
     + BA working memory                ~2-3 KB per observation, capped at 600,000 obs ≈ 1.5 GB
     + extraction threads × decoded photo  full-res BGR ≈ W×H×3 (12 MP ≈ 36 MB, 24 MP ≈ 72 MB), × up to 6 threads
     + tracks, matches, rescue wide features
```

| Photos | Descriptors (estimated) | Indexes | BA cap | Decode peak, 6 threads × 12 MP | Rough peak |
|---|---|---|---|---|---|
| 200 | float32: 200 × 8.2 MB ≈ 1.6 GB | up to ~2 GB | up to 1.5 GB | ~0.2 GB | ~5-6 GB |
| 500 | compact: 500 × 2.05 MB ≈ 1.0 GB | ~1 GB kept | up to 1.5 GB | ~0.2 GB | ~4-5 GB |
| ~1,000 | compact, about 2 GB, then fewer features per photo | ~1 GB | up to 1.5 GB | ~0.2 GB | ~5-6 GB |

**Keeping it under 16 GB:** the current fixed budgets already aim at this: 2 GB features, 2 GB / 1 GB indexes, about 1.5 GB BA. Leave headroom for the OS, a browser and Streamlit.

**Keeping it under 8 GB:** the budgets add up to about 4.5-5 GB before base memory, decode peaks and allocator retention. That is tight once other apps are open. To fit:
- Use compact descriptors earlier (#4).
- Scale the index and BA budgets to available RAM (#2, #4).
- Use fewer extraction threads (#2) and reduced-size JPEG decoding (#3).
- Trim between stages (#5).
- Limit parallel focal-search tries (#9).

All numbers in this section are estimated from sizes in the code, not measured on 200-500 photos.

### Previous ranking (speed only, first pass)

### Ranked bottlenecks

1. **Matching: FLANN kNN searches, made worse by guided matching.** `src/sfm.py:702-718`, `:745-794`, `:930-944`, `:951-954`.
   - Why: every pair runs several 128-d kNN searches over about 11,000 descriptors (checks=48-64). For non-affine features, guided matching searches again in both directions (`:777-778`), while the affine path already reuses one search (`:936-940`).
   - Fix: reuse the first forward kNN (k=8) for guided matching, as the affine path does. Optionally use a FLANN KDTree with fewer checks for the reverse 1-NN, but only after checking the matches stay the same. Limit OpenCV's own threads inside the 8 worker threads if they oversubscribe (inferred).
   - Impact: estimated 15-30 % less matching time, so roughly 8-15 % of the whole run. Not measured.
   - Quality risk: low if the same neighbour lists are reused. Changing checks or the index type can change matches, so compare pair counts and reprojection error.

2. **Pair selection on medium and large sets is close to exhaustive.** `src/sfm.py:646-663`, `:673-700`.
   - Why: retrieval adds up to 20 neighbours per photo on top of the 12-photo window. At 72 photos that was 1,695 of 2,556 pairs (measured). Retrieval also builds a Python list of DMatch objects for every descriptor (`:693`).
   - Fix: make retrieval k smaller or adaptive, for example keep a neighbour only if the similarity is high enough or it is mutual. Use `index.knnMatch`/`match` on arrays, or cluster assignment with numpy.
   - Impact: estimated. If pairs dropped by about a third, matching time would drop by about the same share, since matching cost grows with the number of pairs.
   - Quality risk: medium. Loop closures and revisits depend on retrieval pairs. Check `test_shuffled_large_set_uses_retrieval` and `test_flyover_grid`.

3. **Bundle adjustment overhead in Python and numpy.** `src/sfm.py:1853-1900` (observation lists built with `append`), `:2020-2037` (Schur pair blocks grouped by Python loops), `:2040` (`flat` reshape), `:2090` (dense `solve` of the camera system).
   - Why: measured on the main thread, BA took 48 s. Of that, 18 s was inside `bundle_adjust` itself, 12.4 s in 82 calls of `np.linalg.solve` (about 0.15 s each for a system of roughly 140 unknowns, which points to thread contention or overhead), 9.4 million `list.append` calls, and 2.5 s in `flat`/reshape.
   - Fix: build the observation index arrays with numpy from the tracks. Precompute the Schur grouping once and reuse it across iterations. Replace `flat` with a transpose view. Consider a Cholesky solve.
   - Impact: estimated 20-40 % less BA time, about 6-12 % of the run. Noisy measurement.
   - Quality risk: none if the maths stays the same. Check `tests/test_ba_memory.py`.

4. **Focal-length search when there is no EXIF.** `src/sfm.py:1340-1380`, `:1309`.
   - Why: 6 partial reconstructions, each with its own BA and triangulation, run in parallel. Measured 27-29 s of wall time, about 20 %. It is skipped when EXIF focal length is present.
   - Fix: try the guesses coarse to fine. Start with 3 factors and refine around the best, or stop early once one fit is clearly good. Run the partial fits on fewer points.
   - Impact: estimated up to about half of the focal search, about 10 % of the run on sets without EXIF such as video frames.
   - Quality risk: medium. The search exists because a wrong starting focal gives a wrong shape. Keep the same winner on the test scenes (`test_lens_distortion_is_estimated_and_undistorted`).

5. **Registration rebuilds correspondences and the cross-check every time.** `src/sfm.py:1494-1500` and `:1460` (scan all tracks in Python on every `register_next`), `:1547` (`CrossCheck` built again on each call), `src/cross_check.py:41-60`.
   - Why: `register_next` was 28 s summed over 60 calls. `share_seen`/`contradicts` took about 5-6 s, and `CrossCheck.__init__` walks every track.
   - Fix: keep a per-photo list of 2D-3D correspondences and update it when points are triangulated. Cache the `CrossCheck` and rebuild it only when poses or points change.
   - Impact: estimated a few percent to about 10 % of the run. It grows with photo count.
   - Quality risk: low if the cache is invalidated correctly. The cross-check decides which photos are left out, so compare the placed-photo lists.

6. **Loop check retries with other lens guesses.** `src/sfm.py:966-1003`, `:1005-1032`, `:1034`.
   - Why: when fewer than 90 % of pairs agree, it re-reads every pair's rotation at 9 other focal scales. Measured about 16-18 s on 24 photos, where the first guess was off.
   - Fix: stop once a scale clearly passes. Reuse undistorted points across scales where possible.
   - Impact: estimated up to about 10 s on this scene. Only applies when the lens guess is off.
   - Quality risk: medium. This check removes look-alike pairs. See `tests/test_loop_check.py`.

7. **Memory: features kept twice, full-resolution decode, and allocator retention.** `src/sfm.py:559` (`_features_of` keeps a second reference to every photo's features for a possible retry), `:470` (`cv2.imread` `IMREAD_UNCHANGED` decodes at full resolution before resizing to 2400), `src/rescue.py:204` (rescue decodes photos again for its 3 levels).
   - Why: the duplicate reference costs about one more descriptor set (134 MB here, up to about 2 GB of compact features on big sets). The full decode peaks at the full image size times the worker count. The high RSS is mostly glibc holding freed pages (measured with `malloc_trim`).
   - Fix: release `_features_of` once the retry decision is made, or when no retry can happen (more than 120 photos). For JPEG, decode at a reduced size (`IMREAD_REDUCED_COLOR_2/4`) when the image is much larger than 2400 px. Call `malloc_trim` between stages on Linux.
   - Impact: estimated memory savings. Speed gain small.
   - Quality risk: none for releasing the retry copy. Reduced JPEG decoding changes pixels slightly, so only use it when the reduction still leaves at least 2400 px.

8. **Wide-angle (affine) features and rescue re-extraction.** `src/sfm.py:373-408` (9 extra warped views, each with its own SIFT), `:2255` (affine on from the start for 10 or fewer photos), `src/rescue.py:94`, `:190-215`.
   - Why: inferred from the code. Each affine photo runs about 10 SIFT detections, and rescue decodes and extracts again at up to 3 levels.
   - Fix: share the image pyramid and decoded image across scopes and levels where the results stay identical (`_describe_again` already does this for scopes).
   - Impact: not measured.
   - Quality risk: low if the reuse is exact. See `tests/test_same_but_faster.py`.

**Already handled in the code:** parallel extraction and matching with threads, FLANN indexes built once per photo, a bounded lazy index cache for big sets (`_IndexCache`, `:221`), compact uint8 descriptors and feature caps for big sets (`:2215`), a BA observation cap of 600,000 (`ba_max_obs`), vectorised triangulation (`_triangulate_fast`), and a retry that redoes only the photos left out.

**Fix first:** #1, reusing the kNN search in guided matching. Matching is the largest measured stage, the same trick is already proven on the affine path, and the result should be identical.

**Tests to check quality after a fix:** `tests/test_sfm.py` (orbit pose and error, lens distortion, shuffled retrieval, flyover), `tests/test_ba_memory.py`, `tests/test_big_sets.py`, `tests/test_same_but_faster.py`, `tests/test_triangulate_fast.py`, `tests/test_loop_check.py`, `tests/test_look_alike_pairs.py`, `tests/test_retry_left_out.py`. CI runs `python -m pytest -q tests` plus a CLI run on 16 synthetic photos. The synthetic scene reports registered count, points, mean reprojection error and mean track length, which can be compared before and after.

---

# Measurement tools

*Added 29 Dec 2026 from PR #105 (`feature/splat-measure`). Ported onto current main, which uses `hw_tier` rather than the closed `hw_adapt` stack from PR #101.*

## What was built
- `src/pick_index.py`: a cached KD-tree over the dense cloud (with normals). The point budget and snap radius come from `hw_tier`. Integrated graphics, the i5-7500 + HD 630 class, keep 80 000 points and a 14 px snap. CPU-only machines split by RAM and threads: under 12 GB or fewer than 4 threads keep 40 000 / 16 px; 12+ threads and 24+ GB keep 150 000 / 12 px. Discrete cards follow the hw_tier entry / mid / high buckets (120 000 / 200 000 / 300 000).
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
