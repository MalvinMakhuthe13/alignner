# Alignner reconstruction engine: six-workstream acceptance

This document describes the **creation side** of Alignner. FUMOCA owns downstream editing,
repair, interaction and presentation; those responsibilities must not move into Alignner.

## Six workstreams and the existing systems they build on

| Workstream | Existing Alignner systems | Evidence required for acceptance |
|---|---|---|
| 1. Reconstruction quality | IncrementalSfM, retrieval, tracks, bundle adjustment, rescue, scalable growth | Input/registered counts, components, reprojection residuals, track support, per-photo rejection reasons and mixed-background validation |
| 2. Gaussian-splat creation and quality | Dense cloud, oriented splat seeding, view-dependent colour, optional splat polishing | Held-out PSNR/SSIM, render coverage, held-out view count, visual review of floaters/holes/edges and export compatibility |
| 3. Intelligent and object-centric reconstruction | Reconstruction advisor, source-photo checks, object-first setup grouping, cut-outs, cross-setup alignment and shot-angle workflows | Image-health evidence, setup count, mask quality, registration rate, camera consistency and honest confidence; never invent unseen geometry |
| 4. Live capture and licensing | LiveCapture, photo checks, durable phone queue, coverage dome, next-shot guidance, LAN capture server and offline feature licences | Actual phone acceptance, interrupted-session recovery, registered views, coverage score, licence entitlement and expiry tests |
| 5. Performance and scale | ScalePlan, disk-backed features, CPU budgets, hardware tiers, memory-aware rescue and optional GPU paths | Wall time, peak RAM/VRAM, disk use, image count, recovery progress, 714-photo run and repeatability |
| 6. Advanced capture and validation | Video-to-splat, multi-session workflows, underside/inside capture, known-scale workflows and held-out validation | End-to-end video-to-splat evidence, multi-session consistency, regional coverage, scale uncertainty, held-out views and honest unknowns |

**Cross-cutting release requirement — export interoperability:** COLMAP export, dense PLY,
Gaussian PLY, Brush hand-off, scale/measurement sidecars, round-trip validation and provenance
must work for every applicable workstream. This is not a seventh development workstream.

The table is an inventory, not a claim that every workflow is already production-complete.
A feature is accepted only when implementation, automated regression tests, representative
real-world captures, measured quality targets and no-regression checks support its status.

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
peak use against the target in the six-workstream QA report.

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
the original backgrounds. Add an optional `splats` block to build a Gaussian PLY and score it on
held-out views after export round-trip validation. The benchmark also reports the advisor's
source-photo health against the original photos, not the transparent cut-outs.

For advanced multi-session evidence, provide the generated `alignner_scale.json` as
`scale_record`; the setup count is measured from the setup mapping and held-out view count
comes from the optional splat evaluation. If underside coverage was measured in a separate
capture, pass that measured value as `advanced.underside_coverage`; do not estimate it from
the number of photos alone.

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
A GPU run can set `"polish_backend": "gpu"` and a `"polish"` step count; it requires a
compatible CUDA-enabled PyTorch environment and gsplat 1.5.3 or newer. The benchmark records
peak allocated VRAM and the free-VRAM budget observed at the start. CPU remains the default.
GPU results are experimental until validated on the target NVIDIA hardware. This is an
opt-in experiment: view-dependent colour can help reflections and appearance changes, but it
must earn its place on held-out views and should not be assumed to improve every object or
material.

## Six-workstream evidence gate and cross-cutting export check

`python -m src.quality_gate evidence.json --out quality_report.json`

The JSON input contains optional sections named `reconstruction`, `splat`,
`object_centric`, `live_capture`, `performance`, `exports` and `advanced`.
The report returns one status per workstream check plus export interoperability:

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


## Decision-neutral SfM traces

With a diagnostics directory enabled, each run writes:

- `registration_attempts.jsonl`: every candidate camera considered, correspondence count,
  threshold skips, PnP attempts, inlier/fit ratios, cross-check contradictions, acceptance,
  and termination reason.
- `bundle_adjustment.jsonl`: stage and invocation metadata, 4×4 observation grids, track
  length distribution, initial and final residual statistics, each LM step's acceptance,
  damping and parameter displacement, and sparse-BA summaries.

These traces are observational: registration decisions, solver steps and stopping conditions
remain unchanged. Diagnostic write failures are logged but do not interrupt reconstruction.


## Exposure-balanced splat colour

The default photo-splat path estimates robust per-channel exposure/white-balance gains from
shared visible points, ignoring clipped and very dark samples and requiring a minimum overlap
before applying a gain. The optional directional-colour fit uses the same streamed balanced
samples when explicitly enabled. Set `exposure_balance: false` in a photo benchmark to
compare the unbalanced path on exactly the same capture.


Live-capture benchmark results also preserve per-part coverage from the actual capture solve
(`outside`, `inside`, and `underside`) as `part_coverage`, with
`underside_coverage` exposed separately. A missing underside value remains unknown rather
than being presented as complete.
