# Alignment priors plan: heading, tilt, ArUco, shot order

Status: proposal (audit branch `alignment-guardian/audit-1`). Nothing here changes default
behaviour. Shot-order pair selection (section 1) is on this branch as opt-in (ALIGNNER_PRIOR_PAIRS=1).

Goal: every photo set aligns 100% (all photos placed, loops closed, parts joined) on a
4-core / 16 GB PC, faster than matching every pair, with no loss of accuracy. Alignner's own
SfM should use what the phone knows when the photo is taken (order, compass heading, gravity
tilt, markers in the scene) as measurements with known uncertainty, not as hard rules and not
only as hints for which pairs to try.

Labels: **Quick fix** = small and local. **Durable design** = changes how the solver reasons and
should hold as hardware and feature detectors improve. **Uniquely Alignner** = not something a
classic COLMAP-style incremental pipeline does out of the box.

## Principle: every prior is a measurement with an uncertainty

One store, `CapturePriors`, per photo:

| prior | value | uncertainty (σ) | where it comes from |
|---|---|---|---|
| shot order | index, time | n/a (graph prior) | names, EXIF time, live capture log |
| gravity (tilt) | unit up-vector in camera frame | 1–3° (phone IMU at rest), 10°+ if moving | capture app sidecar, XMP/MakerNote when present |
| heading (yaw) | compass azimuth | 10–30° indoors (magnetic noise), 5° outdoors | capture app sidecar |
| ArUco | marker id, 4 corners, side length | sub-pixel corners, known size | detector already in `src/measure.py` |
| GPS | lat/lon/alt | from EXIF accuracy, else 5–10 m | EXIF (already read in `pair_select.exif_meta`) |

A missing prior has σ = ∞ and changes nothing, so plain photo folders keep working exactly as
now. Every stage below reads priors through this one store, so a better sensor later (VIO poses,
UWB, LiDAR depth) is a new row, not a new code path.

## 1. Pair selection from priors — Durable design, uniquely Alignner (shipped here for 30–99 photos)

`IncrementalSfM.candidate_pairs` (src/sfm.py) now uses `PairChooser` for ordered sets from
30 photos, not only from 100: offsets 1–8 along the shot order, each photo's closest and
farthest-in-order look-alikes (loop closures), and further rounds for weakly linked photos.
Order is trusted only when `pair_select.looks_ordered` confirms that neighbours in order look
alike; a shuffled set falls back to every pair. Next steps:

- **Adaptive pair budget (needed before it is on by default).** On the 48-photo flyover grid
  398 of 402 candidates verified and camera centres came out less exact than with every pair
  (median 0.48% vs 0.39%, max 0.81% vs 0.61% of scene size), while orbits were as good or better
  at about 2x speed. When nearly every candidate verifies, overlap is denser than the budget:
  keep adding rounds (`PairChooser.more`) until the verify rate of the newest round falls
  below ~50%, then stop. (Durable)
- Add gravity + heading to the chooser: two photos whose viewing directions differ by more
  than the lens field of view plus 3σ cannot overlap (for outward-facing sets) and are skipped;
  photos with similar heading but far apart in order are loop-closure candidates. (Durable)
- Score candidates by expected overlap rather than fixed offsets, so the budget per photo
  (~12 pairs) goes where overlap is likely. (Durable)

## 2. Rotation initialisation and averaging with uncertainty — Durable design, uniquely Alignner

Today rotations come only from two-view geometry; `_loop_check` (src/sfm.py:1114) drops pairs
whose rotation disagrees with a spanning tree by more than a fixed 25°.

Proposal:
1. **Gravity fixes two of three rotation angles per photo.** With a measured up-vector, each
   camera rotation has 1 unknown (yaw) instead of 3. Relative rotations from pairs then only
   need to agree in yaw; a pair whose implied tilt contradicts both phones' gravity by more than
   3σ is rejected before it ever reaches the loop check. This removes most look-alike
   (symmetric object) confusions at their source: the mirror-image side of a car is upside-down
   or tilted relative to gravity in the wrong way.
2. **Robust rotation averaging on the pair graph** (IRLS / L1 in the tangent space), with each
   edge weighted by its inlier count and each node anchored to its gravity (and, weakly, its
   compass heading). Output: a global rotation per photo with a covariance. Incremental growth
   then starts from these rotations, solving only for positions (a 3-unknown problem with 2-point
   minimal solvers), which is faster and far less prone to drift round long loops.
3. **Uncertainty-aware loop check — shipped (`src/loop_drift.py`, on by default;
   `ALIGNNER_LOOP_DRIFT=0` restores the fixed 25°).** Each pair's noise σ is read from the set
   itself (median leftover turn round triangles of pairs, so a few look-alikes don't move it).
   A non-tree pair closing a cycle of L pairs may disagree by
   `min(45°, max(min(25°, 6°·√L), 5·σ·√L))`: tight between neighbours (8.5° for a triangle),
   growing like a random walk round long loops, never below the old 25° for long cycles (a
   wrong lens bends every turn the same way, which adds up linearly), and capped so mirror-image
   or large wrong turns stay out. Fewer than 8 triangles: the fixed 25°. Every checked pair gets
   a confidence (Maxwell tail of its disagreement), kept in `IncrementalSfM.loop_confidence`
   and summarised in the run log. Simulated rings (5 seeds, 1.5°/pair noise): true pairs dropped
   200 photos 6/3000 → 0, 400 photos 24/6000 → 6; look-alikes 12–22° off between near photos
   0% → ~80% rejected; every 180° flip and random large error still rejected. Known trade-off:
   at that high noise a far pair 30–40° off passes more often (the cap binds); folding the
   check into rotation averaging (item 2) is the durable fix for both.
4. Bundle adjustment gets gravity residuals (weighted by σ) so the reconstruction stays level
   — flat floors come out flat and the up direction of the splat scene is correct without a
   manual "level the scene" step.

## 3. ArUco: gauge, scale and component joining — Durable design, uniquely Alignner

`src/measure.py` already detects 4x4_50 markers with sub-pixel corners, but only after
alignment for measuring. Move it before matching:

- **Matches for free:** each marker corner seen in two photos is a perfect, id-labelled
  correspondence. Pairs that share a marker are always candidates and verify with very few
  other matches (low-texture scenes, white tables, turntables).
- **Gauge and metric scale:** the first marker defines origin and axes; its known side length
  fixes scale. The reconstruction is in millimetres from the start, so later stages (dense
  depth ranges, splat sizes, measuring) use real units.
- **Component joining:** two components that both saw marker k are joined by the similarity
  transform from its 4 corners (closed form, src/join_parts.similarity already exists), then
  refined in a joint BA. This joins parts that `join_parts.fit_parts` (src/join_parts.py:188)
  cannot, because the parts share no textured overlap — e.g. top and bottom of an object turned
  over on a marker mat. Object-first sets (`src/object_first.py`) turned between setups gain a
  common frame for the background-free object.
- **Symmetric objects:** a marker mat under a symmetric object breaks the symmetry; poses whose
  rotation contradicts the marker are rejected outright.

## 4. Plane-aware refinement for clean flat surfaces — Durable design, uniquely Alignner

Splat quality depends on flat surfaces being one thin layer. Doubled or wavy planes come from
small pose errors (each camera's depth of the same wall disagrees) and from lens distortion
left in the model.

1. **Detect planes in the sparse cloud** (RANSAC on tracks, constrained by gravity: floors are
   ⟂ up, walls ∥ up).
2. **Plane-aware BA:** add a residual pulling points assigned to a plane onto it (robust,
   small weight, with points free to leave if their reprojection disagrees). Cameras then get
   pulled into mutual agreement about the plane, which removes doubling at its source rather
   than smoothing it later.
3. **Dense stage:** pass planes to `dense.densify` as depth priors, so low-texture flat
   regions (floors, tables) get filled instead of left as holes, and the splat seed gets one
   layer with normals along the plane normal.
4. **Gate:** report, per set, plane thickness (p5–p95) relative to the scene, and refuse to
   call alignment "done" when a large plane comes out thicker than a threshold; that is a
   measurable stand-in for "photo-finish flat".

## 5. Order of work

1. ~~Uncertainty-scaled loop limit~~ — done (drift-scaled limit with per-pair confidence).
2. `CapturePriors` store + capture-app sidecar (gravity, heading per shot).
3. Gravity-constrained pair rejection + rotation averaging + position-only growth.
4. ArUco before matching (matches, gauge/scale, joining).
5. Plane-aware BA and dense plane priors, with the flatness gate.

Each step is measured with the audit harness (registered/total, components, reprojection,
camera-centre error vs ground truth, loop closure, per-stage time/CPU/RAM pinned to 4 cores),
on ordered, shuffled, gapped, flyover and distorted-lens sets, and ships only when no metric
gets worse.
