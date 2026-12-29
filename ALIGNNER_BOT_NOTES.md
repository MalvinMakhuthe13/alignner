# Alignner bot notes

## Performance bottlenecks (Alignner Performance Optimizer, 2026-12-29)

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
