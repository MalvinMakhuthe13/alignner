# Alignner reconstruction and Gaussian-splat quality programme

## Purpose

Make Alignner a dependable, competitive **capture-to-reconstruction-to-splat-generation engine**. This programme covers the creation pipeline only.

**Out of scope:** splat editing, object removal/fill brushes, retouching, material editing, scene composition, viewer UI, interaction authoring, publishing and embed controls. Those belong in FUMOCA. Alignner may emit diagnostics and quality metadata, but it must not grow a second editing application.

The goal is not to claim superiority by feature count. The goal is to demonstrate better results on repeatable datasets, with honest uncertainty and hardware-aware performance.

## Current repository capabilities found in the audit

The following systems already exist and should be strengthened before introducing replacements:

| Area | Existing implementation |
|---|---|
| Image/video intake | `src/video.py`, `src/ffmpeg_tools.py`, `src/image_selector.py` |
| Capture guidance and live session | `src/live.py`, `src/capture_server.py`, `docs/capture/` |
| Incremental SfM and camera registration | `src/sfm.py`, `src/aligner.py`, `src/align_job.py` |
| Pair selection, feature tracks and diagnostics | `src/pair_select.py`, `src/track_index.py`, `src/track_diagnostics.py` |
| Rescue and disconnected components | `src/rescue.py`, `src/rescue_parts.py`, `src/join_parts.py` |
| Hierarchical/scalable reconstruction | `src/hier_sfm.py`, `src/scalable_grow.py`, `src/scale_plan.py` |
| Object-first multi-setup alignment | `src/object_first.py`, `src/line_up_groups.py` |
| Dense reconstruction and normals | `src/dense.py` |
| Gaussian-splat seeding and direct CPU creation | `src/splat_seed.py`, `src/splat_make.py` |
| Splat training/polishing and hardware adaptation | `src/splat_polish.py`, `src/brush_run.py`, `src/hw_tier.py` |
| Held-out rendering evaluation | `src/splat_eval.py` |
| Regression/benchmark runner | `src/bench.py` |

This is an inventory, not a claim that every feature is production-ready. Existing tests and synthetic scenes are useful foundations, but they do not replace real captures or independent competitor comparisons.

## Engineering principles

1. **Evidence before claims.** Never claim a quality or speed improvement without a repeatable before/after benchmark.
2. **No silent image loss.** Every input image must end in a named state: registered, rejected with a reason, duplicate, or pending recovery. Never imply that all images contributed when they did not.
3. **No geometry invention disguised as reconstruction.** Mark unobserved regions and any optional symmetry-derived completion distinctly. Never use guessed geometry to improve a score.
4. **Protect the geometry.** Colour, opacity and appearance optimisation must not quietly distort camera poses or object shape. Position changes need bounded, measured justification.
5. **Train/test separation.** Held-out views must not enter training, parameter selection, image selection, or polishing. Keep a fixed test manifest.
6. **Reproducibility.** Record software revision, parameters, hardware, input hashes, random seeds, timings, memory peaks and output hashes.
7. **Hardware-aware, not hardware-exclusive.** Keep a reliable CPU route; enable GPU acceleration only where supported and validated. Never assume a GPU exists.
8. **Recoverable long jobs.** A stopped or crashed run should resume from validated checkpoints rather than silently restarting expensive stages.
9. **Small, reviewable changes.** Each implementation slice gets its own focused PR, regression tests and benchmark evidence. Do not merge automatically.

## Work programme and acceptance gates

### A. Capture and input quality

Strengthen the existing live capture and video/photo intake path:

- Score blur, exposure, clipping, resolution, duplicate/near-duplicate frames and useful texture.
- Detect insufficient overlap and missing angular/height coverage before a user finishes capture.
- Give actionable next-shot guidance based on actual coverage and registration connectivity, not a generic photo-count target.
- Support stationary objects first, while keeping video extraction and multi-session inputs deterministic.
- Preserve originals and record which frames were excluded and why.

**Acceptance:** deterministic tests for blur/exposure/duplicates/coverage; a real capture set shows the guidance identifies actual missing views; no image is silently discarded.

### B. Robust alignment and registration

Strengthen the existing SfM, retrieval, track, rescue and hierarchical paths:

- Make pair selection robust to unordered photos, revisits, different backgrounds and multiple capture sessions.
- Improve object-centric alignment so the same rigid object can be aligned across moved/rotated setups without the room/background dominating.
- Track components and weak links explicitly; join components only when geometric evidence supports the transform.
- Make rescue progress measurable and bounded. Avoid repeatedly retrying unproductive pairs without recording why.
- Improve low-texture, reflective, repetitive and dark-surface handling without lowering geometric verification standards.
- Keep camera calibration, distortion, bundle adjustment and outlier removal numerically stable.

**Acceptance:** known-pose synthetic tests; real object multi-session tests; per-camera reprojection and track diagnostics; no regression in registered cameras, component count or pose error on the fixed suite.

### C. Large-dataset reliability and performance

- Profile feature, descriptor, pair-index, track, bundle-adjustment and rescue memory separately.
- Use memory-aware concurrency and caches with explicit budgets, not arbitrary global limits.
- Bound working sets for large image sets and spill/reload reusable data where beneficial.
- Add atomic checkpoints after stable reconstruction milestones, with input/config/revision fingerprints and corruption detection.
- Resume only when fingerprints match; otherwise explain why a checkpoint was rejected.
- Record progress as useful work (new verified pairs, registered cameras, new tracks/landmarks), not merely a round counter.
- Benchmark 100, 500, 714, 1,000 and larger image sets where datasets are available.

**Acceptance:** synthetic and real stress tests demonstrate bounded memory, checkpoint recovery, deterministic resume and no hard image-count cap. Report peak RAM and elapsed time on named hardware.

### D. Dense geometry and surface support

- Measure dense-cloud completeness, local spacing, normal confidence, outlier rate and surface consistency.
- Detect weakly supported regions, holes, thin structures and depth-boundary errors.
- Avoid over-smoothing sharp edges or merging nearby surfaces.
- Ensure dense points, normals, colours and coordinate transforms remain consistent through export.
- Keep sparse landmarks available as independent evidence; do not treat a dense-looking cloud as proof of geometric correctness.

**Acceptance:** analytic plane/edge/curved-surface tests plus real captures; report coverage and error against known geometry where ground truth exists.

### E. Gaussian-splat creation quality

Focus on the generated splat itself, not editing it later:

- Improve seed placement and orientation using reliable local surface geometry and confidence.
- Prevent needle-like splats, floating outliers, broad blobs, holes and abrupt density changes through generation-time constraints.
- Improve colour estimation across views while rejecting occlusion, highlights and inconsistent observations.
- Validate opacity, scale, quaternion normalisation, finite values and coordinate conventions before writing PLY.
- Improve view-dependent appearance only when training views support it; avoid overfitting and colour flicker.
- Compare direct CPU creation and Brush training on exactly the same train/test split.
- Keep generation non-destructive and deterministic where practical; retain provenance linking splats to the reconstruction inputs and settings.

**Acceptance:** held-out PSNR/SSIM plus visual review of fixed turntable views; coverage, floaters/outlier, edge and density diagnostics; PLY validity tests; no test-view leakage. PSNR/SSIM alone are not sufficient.

### F. Quality assurance and diagnostics

Every run should produce a machine-readable report with:

- Input count and per-image final status/reason.
- Registered cameras, components, verified pairs, track statistics and reprojection distribution (median, p90, max).
- Sparse/dense point counts, coverage/support and geometry confidence summaries.
- Splat count, finite-value checks, scale/opacity distributions and invalid/outlier counts.
- Held-out PSNR/SSIM per view and aggregate, plus coverage and worst-view results.
- Stage timings, peak process/system RAM where available, CPU/GPU identification and software revision.
- Warnings for unobserved surfaces, low overlap, weak components and unsupported camera models.

**Acceptance:** schema-versioned report tests; reports remain readable if optional metrics are unavailable; no fabricated values or hidden failures.

### G. Benchmarking against alternatives

Use the existing `src/bench.py` and `src/splat_eval.py` where possible; extend rather than create a competing benchmark system.

Benchmark protocol:

1. Publish a dataset manifest with licences/permissions, image hashes, capture notes, calibration and ground truth where available.
2. Freeze train/validation/test views before running any system.
3. Run Alignner and each competitor on the same source images and equivalent output settings. Record exact product/version, date, hardware and settings.
4. Evaluate camera pose and geometry only where ground truth exists.
5. Evaluate held-out rendering with PSNR, SSIM and preferably LPIPS, alongside coverage and worst-view metrics.
6. Add blind visual review for floaters, holes, edges, texture, colour consistency and overall realism.
7. Report runtime, peak RAM/VRAM, crashes, manual intervention and completion rate.
8. Publish raw results and failure cases, not only the best screenshot.

Do not compare a high-resolution GPU-trained competitor output with a low-resolution CPU preview and call the comparison fair. Do not rank systems from one object or one metric.

## Fixed benchmark suite

Build and maintain a small, versioned suite with distinct failure modes:

- Textured rigid object with full 360° coverage.
- Glossy/reflective vehicle or product.
- Dark and low-texture object.
- Repetitive geometry (wheels, grills, tiles, repeated panels).
- Thin structures and sharp edges.
- Partial capture with genuinely unobserved regions.
- Multi-session object capture with changed background and object pose.
- Large unordered photo set (including the 714-image stress case).
- Video-derived frames with motion blur and near duplicates.
- Known-pose synthetic scene for numerical accuracy and regression isolation.

For each dataset, document expected limits. For example, a single-view or one-sided capture cannot establish unseen geometry.

## Delivery sequence

This is deliberately split into PRs so each slice can be reviewed and tested without turning one enormous PR into an unreviewable change:

1. **Benchmark contracts and diagnostics:** report schema, fixed manifests, metric definitions, run metadata and regression gates.
2. **Large-job reliability:** memory profiling, rescue progress accounting, atomic checkpoints and resume tests.
3. **Registration robustness:** object-centric multi-session and weak-component recovery improvements with real/synthetic pose tests.
4. **Dense geometry quality:** surface confidence, coverage and edge-preserving validation.
5. **Splat generation quality:** seed/normal/colour/opacity/scale improvements backed by held-out and visual tests.
6. **Capture guidance:** coverage/overlap feedback tied to the actual registration pipeline.
7. **Cross-system benchmark report:** reproducible competitor runs and honest scorecard.

The order may change only when repository evidence shows a dependency or a blocking defect. Each PR must state what is implemented, what remains unproven, tests run, datasets used and known limitations.

## Definition of done

Alignner is not “finished” because the pipeline completes or a PLY opens. A release candidate must:

- Pass the full automated suite.
- Preserve or improve fixed-suite registration and geometry metrics.
- Produce valid, clean splats on CPU and supported GPU routes.
- Show held-out rendering and coverage results without leakage.
- Complete and recover long jobs within documented resource budgets.
- Explain missing views and uncertain geometry.
- Include repeatable benchmark evidence and visual examples from the fixed suite.
- Keep all editing and presentation responsibilities in FUMOCA.
