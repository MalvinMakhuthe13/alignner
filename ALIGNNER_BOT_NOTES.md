# Alignner bot notes

## Performance bottlenecks (Alignner Performance Optimizer, 2026-12-29)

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
