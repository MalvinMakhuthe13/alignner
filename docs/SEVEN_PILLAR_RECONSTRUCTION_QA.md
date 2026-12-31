# Alignner reconstruction engine: seven-pillar acceptance

This document describes the **creation side** of Alignner. FUMOCA owns downstream editing,
interaction and presentation; this work must not move those responsibilities into Alignner.

## Seven pillars and the existing systems they build on

| Pillar | Existing Alignner systems | Evidence required for acceptance |
|---|---|---|
| 1. Reconstruction integrity | IncrementalSfM, retrieval, tracks, bundle adjustment, rescue, scalable growth | Input/registered counts, components, reprojection residuals, track support, per-photo rejection reasons |
| 2. Gaussian splat quality | Dense cloud, oriented splat seeding, view-dependent colour, optional splat polishing | Held-out PSNR/SSIM, render coverage, held-out view count, visual review of floaters/holes/edges |
| 3. Intelligent/object-centric reconstruction | Object-first setup grouping, cut-outs, cross-setup alignment, shot-angle and hidden-side workflows | Setup count, mask quality, registration rate, camera consistency; never mirror or invent unseen geometry without explicit evidence |
| 4. Live capture | LiveCapture, photo checks, quick links, coverage dome, next-shot guidance, LAN capture server | Capture acceptance, registered views, coverage score, solve time, overlap and next-shot guidance |
| 5. Creation/export interoperability | COLMAP export, dense PLY, Gaussian PLY, Brush hand-off, scale/measurement sidecars | Export presence, format round-trip, correct cameras/points/attributes, provenance |
| 6. Performance and scale | ScalePlan, disk-backed features, CPU budgets, hardware tiers, memory-aware rescue | Wall time, peak RAM/VRAM, disk use, image count, recovery progress and repeatability |
| 7. Advanced capture and validation | Video sections, multi-session workflows, underside/inside capture, known-scale workflows, held-out validation | Explicit capture intent, coverage by region, scale uncertainty, held-out views and honest unknowns |

The table is an inventory, not a claim that every workflow is already production-complete.
The codebase contains substantial implementations in these areas; the benchmark and test
suite must determine what is reliable, what is partial, and what still needs engineering.

## New benchmark kind: live_capture

A bench set can replay a folder of original photos through the same `LiveCapture.add()`
and final solve path used by phone capture:

```json
{
  "name": "polo_live",
  "kind": "live_capture",
  "images": "sets/polo/images",
  "capture": {
    "span": 360,
    "has_inside": false,
    "has_under": false,
    "max_features": 6000,
    "feature_max_side": 1600
  },
  "modes": {
    "underside_01.jpg": "under"
  }
}
```

The result records submitted and capture-quality-approved photos separately, flagged photos,
registered count/rate, whether the SfM solve actually succeeded, capture score, angular
coverage, solve time, reprojection error and the next capture instruction. Compare
the same set against a saved baseline using `bench.py`.

Every benchmark set also records sampled peak process RAM and normalized elapsed time when
available. Declare a per-set RAM budget with `performance.ram_budget_gb` to compare measured
peak use against the target in the seven-pillar QA report.

## New benchmark kind: object_first

A bench set can run the multi-session object-first path before SfM. The input photos can
belong to multiple setups (for example, separate days or locations); provide an explicit
setup mapping when automatic grouping is not appropriate:

```json
{
  "name": "vehicle_two_days",
  "kind": "object_first",
  "images": "sets/vehicle/images",
  "setups": "sets/vehicle/setups.json",
  "truth": "sets/vehicle/masks",
  "use_3d": true
}
```

The optional truth directory contains one alpha-mask PNG per original photo stem. When
present, the benchmark reports mean mask IoU. It also reports how many cut-outs were
produced, which photos were left out, the number of setups, registered cameras, reprojection
error and elapsed time. The actual SfM solve runs on the generated object cut-outs, not on
the original backgrounds.

## Experimental splat appearance benchmark

For ordinary multi-view photo captures, a benchmark set can opt into the existing degree-2
view-dependent colour fit without changing the default production behaviour:

```json
{
  "name": "vehicle_view_colour",
  "kind": "photos",
  "images": "sets/vehicle/images",
  "splats": {
    "polish": 0,
    "view_colour": true,
    "width": 640
  }
}
```

Compare this against the same set with `view_colour: false`. The report retains mean and
worst-view PSNR/SSIM, covered-region PSNR, render coverage, splat count and per-view results.
This is an opt-in experiment: view-dependent colour can help reflections and appearance
changes, but it must earn its place on held-out views and should not be assumed to improve
every object or material.

## Seven-pillar evidence gate

`python -m src.quality_gate evidence.json --out quality_report.json`

The JSON input contains optional sections named `reconstruction`, `splat`,
`object_centric`, `live_capture`, `performance`, `exports` and `advanced`.
The report returns one status per pillar:

- `pass`: all required evidence was supplied and passed the guardrails.
- `warn`: evidence exists but calls for review.
- `fail`: a guardrail was breached.
- `unknown`: evidence is missing or incomplete. Unknown is never counted as pass.

The splat gate checks both mean and worst-view PSNR/SSIM so one badly reconstructed angle
cannot disappear inside a good average. Pixel render coverage is treated as a warning below
50%, not a universal hard failure: an object may occupy only a small part of the image, so
occupancy alone cannot prove missing geometry. Inspect per-view renders and object framing.
The current guardrails are conservative smoke/acceptance checks, not universal quality
standards and not competitor rankings. Compare PSNR/SSIM and geometry only on identical
inputs, identical held-out views and documented hardware. Keep raw renders and per-photo
diagnostics beside the summary; a scalar score cannot certify a beautiful reconstruction.

The gate is deliberately read-only. It does not alter photos, camera poses, point clouds,
splats or masks. It does not include FUMOCA editing functionality.
