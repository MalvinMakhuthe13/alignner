# Alignner bot notes

## Performance bottlenecks (Alignner Performance Optimizer, 2026-12-29)

### Progress log (perf/i5-safe-wins)

Branch `perf/i5-safe-wins`, started from `perf-notes` at f99e8ae.

**Step 1, guided matching reuse: not committed, stopped as risky.**

The affine path shares one search because its first matching and its guided matching use the same search: k=8, checks=64 (`src/sfm.py:936-940`, `:723`). The non-affine first matching uses k=2, checks=48 (`src/sfm.py:710`), while guided matching uses k=8, checks=64 (`src/sfm.py:762`). FLANN is approximate, and the checks value changes which neighbours it returns.

Measured on the 24-photo synthetic scene, all 276 pairs:
- First two neighbours from k=8, checks=48 were identical to k=2, checks=48 in every row (0 differences).
- First two neighbours from k=8, checks=64 differed from k=2, checks=48 in 837,454 of 3,006,273 rows (about 28 %).
- So the guided search cannot be reused for the first matching, and the first matching cannot be reused for guided matching, without changing one of them.

Trial change (not committed): do the k=8, checks=64 search once and use its first two neighbours for the non-affine first matching, then reuse it in guided matching.

| Run | Wall (s) | Matching (s) | Placed | Points | Mean error (px) | Verified pairs | Matches | Pairs hash |
|---|---|---|---|---|---|---|---|---|
| Before, run 1 | 74.32 | 30.91 | 24/24 | 43,112 | 0.21937 | 183 | 227,865 | 3a59c529 |
| Before, run 2 | 73.05 | 30.64 | 24/24 | 43,112 | 0.21937 | 183 | 227,865 | 3a59c529 |
| Trial reuse | 66.69 | 26.70 | 24/24 | 43,076 | 0.21936 | 180 | 227,269 | 035e8cb0 |

Timings are noisy because the CPU is shared. The trial lost 3 verified pairs (1-14, 11-22, 16-20), and all 180 common pairs had different match lists. The quality numbers stayed close and within the existing test tolerances (for example mean reprojection error < 1.0 px), but the matches are not identical, so the result is not the same. Not committed. `src/sfm.py` was restored to f99e8ae.

**Update after the quality decision (quality must stay the same):**

- **Guided matching reuse: opt-in only, commit 2e9116f.** `ALIGNNER_FAST_GUIDED=1`, or `"fast_guided": true` in the settings file. Off by default.
  - Default run: 24/24 placed, 43,112 points, 0.21937 px, pairs_sha1 `3a59c529f8745829f880347e3d3f3ee21c021638`, identical to the baseline.
  - With the flag on: 24/24, 43,076 points, 0.21936 px, 180 pairs, pairs_sha1 `035e8cb0...`, the same as the earlier trial.
  - Timings were under heavy shared load (load average about 30), so they are not comparable.
- **Step 2, alignment in a separate process with Stop: commit b4cd276.**
  - New `src/align_job.py`. The UI starts `python -m src.align_job <job folder>`, which works with Windows spawn because only a folder path is passed and the inputs are read from `job.pkl`.
  - The child applies the hw_profile settings and runs at below-normal priority when the settings say so, using the Brush helpers in `src/pc_guard.py`.
  - Progress goes to `progress.json`; the UI polls it every second in a fragment and shows a Stop button.
  - The result is written only when the alignment finished. Stop terminates, then kills after 5 s, and deletes any result. A failed or crashed run is reported, never shown as finished.
  - `align.py` is unchanged.
  - 24-photo run after this step: 24/24, 43,112 points, 0.21937 px, pairs_sha1 `3a59c529...`.
  - `tests/test_align_job.py`: 3 passed (subprocess result equals in-process result, Stop ends the run and leaves no result, failure is reported).
- **Step 3, memory trim between stages: commit f8727a5.** `src/mem_trim.py`: gc plus `malloc_trim` on Linux, `HeapCompact` on Windows, gc elsewhere. `ALIGNNER_TRIM=0` turns it off. Called after extraction, after track building, and at the end.
  - RSS on the 24-photo run, with trim: after extraction 1,697 MB, after matching 580 MB, end 388 MB.
  - Without trim (`ALIGNNER_TRIM=0`): 1,820 MB, 2,007 MB, 1,542 MB.
  - Result: 24/24, 43,112 points, 0.21937 px, pairs_sha1 `3a59c529...`.
- **Image-count caps: commit 9c0cee4.** Searched `src/`, `app.py`, `align.py`, `desktop/`, `components/` and `.streamlit/config.toml`. No hard refusal or truncation of photo lists was found. The limits found are listed below.

| Where | What it does | Kind | Change |
|---|---|---|---|
| `.streamlit/config.toml:10` `maxUploadSize = 4096` | upload size per file, 4 GB | size limit, not a count | kept |
| `app.py:2510-2512` photo/video uploaders | no count limit | none | none |
| `app.py:99` frames per video slider, 12-300, default 80 | user choice of frames from a video | user setting | kept |
| `src/video.py:79-83`, `src/subject.py:51` | thin video frames to the chosen count | user setting | kept |
| `src/sfm.py:669` exhaustive up to 60 photos | switches to sequential + retrieval | strategy switch | kept |
| `src/sfm.py:2284` wide-angle features from the start for 10 or fewer photos | strategy switch | strategy switch | kept |
| `src/sfm.py:2293-2318` wide-angle retry only up to 120 photos (160 for edited video) | skips a second full run on big sets | strategy switch, time guard | kept |
| `src/sfm.py:2449` track completion only up to 50 photos | skips a slow optional step | strategy switch, time guard | kept |
| `src/sfm.py:2439` thin-link settling for 5-60 photos | strategy switch | strategy switch | kept |
| `src/sfm.py` feature plan and index budgets | compact descriptors, fewer features only when memory needs it, indexes built as needed | memory scaling | kept |
| `src/thumb_grid.py:20` 48 thumbnails per page | display paging, all photos kept | UI paging | kept |
| `src/capture_server.py:26` 40 MB per phone photo | size limit per upload | size limit | kept |

  - `tests/test_large_sets_no_cap.py`: 3 passed. 1,000-2,000 photos keep compact features (at least 2,000 per photo), pair selection for 1,500 photos includes every photo and is not exhaustive, and the estimated memory stays under 10 GB available.
  - Estimated memory on 16 GB, from descriptor sizes: 1,000 photos at 15,500 compact features is about 2.0 GB of descriptors; 2,000 photos at 7,500 is about 1.9 GB. Plus indexes kept (about 1 GB), BA (up to about 1.5 GB) and base memory. Rough peak about 5-6 GB, under 16 GB. Fewer features per photo on very large sets can reduce detail; that is existing behaviour.
- **Next:** validate the opt-in guided reuse on real photos before considering it as a default. Still on hold: reduced-size JPEG decoding, pair-selection changes, focal-search changes.

**Steps 2-3:** done later, after the quality decision. See the update above (commits b4cd276 and f8727a5).

**Next steps (at the time of the step 1 review):**
- Decide whether a small, non-identical matching change is acceptable. If yes, the trial above is the candidate, after checking it on real photo sets.
- Step 2: run alignment in a separate process with a Stop button.
- Step 3: trim memory between stages.
- Still on hold for quality risk: reduced-size JPEG decoding, pair-selection changes, focal-search changes.

**Final check at branch HEAD (9c0cee4 plus this notes commit):**
- 24-photo synthetic scene, default settings: 24/24 placed, 43,112 points, 0.21937 px, 183 verified pairs, 227,865 matches, pairs_sha1 `3a59c529f8745829f880347e3d3f3ee21c021638`. The saved pairs file is byte-identical to the baseline run (`before1`).
- Tests at HEAD: `test_align_job` (3), `test_large_sets_no_cap` (3), `test_hw_profile` (9), `test_same_but_faster` (5), `test_sfm` (14), `test_big_sets` (8), `test_ba_memory` (2), `test_loop_check` (5): 49 passed, 0 failed, 0 skipped, 0 errors (534 s).
- Image-count caps: no code change was needed. No hard refusal or truncation of photo lists exists in the code, so there was nothing to replace with hw_profile scaling. Commit 9c0cee4 only adds `tests/test_large_sets_no_cap.py`. Display-only slices stay: `app.py:975` shows 24 preview frames spread through a video's frames, `app.py:1124` plays the first 12 clips (the zip has all), `app.py:2929` shows up to 18 mask overlays. None of them changes which photos are aligned.
- Scaling estimate for the user's PC (16 GB, i5-7500), **estimated, not measured**: 1,000 photos about 2.0 GB of compact descriptors (15,500 per photo); 2,000 photos about 1.9 GB (7,500 per photo). With kept indexes (about 1 GB), BA (up to about 1.5 GB) and base memory, the rough peak is about 5-6 GB, which fits in 16 GB with room for the UI and the OS. Time for 1,000-2,000 photos was not measured; matching grows faster than linearly with the number of pairs.
- Next steps:
  - Validate the opt-in guided reuse (`ALIGNNER_FAST_GUIDED`) on real photo sets before considering it as a default. It stays off by default.
  - Measure real 1,000 and 2,000 photo runs on the i5-7500 to replace the memory and time estimates.
  - Try the Stop button and progress display in the Streamlit UI by hand on Windows.
  - Still on hold for quality risk: reduced-size JPEG decoding, pair-selection changes, focal-search changes.

### Auto-adaptation (hardware detection and automatic settings)

Implemented on `perf-notes`. New module `src/hw_profile.py`. It detects the hardware once per session and picks settings by rules on cores and RAM, not by machine name. Upgrades (more RAM, a new GPU, another PC or laptop) are picked up on the next start without code changes.

**Detected** (`detect_hardware()`, cached, never raises, every probe has a timeout):
- OS, physical cores and logical cores. Uses psutil if installed (it isn't a dependency), else `/proc/cpuinfo`, `sysctl hw.physicalcpu`, or PowerShell/wmic `Win32_Processor`.
- RAM total and available: psutil, else Windows `GlobalMemoryStatusEx`, Linux `/proc/meminfo`, macOS `sysctl hw.memsize` and `vm_stat`.
- GPUs, in order: `torch.cuda` (if installed), `nvidia-smi`, `cv2.cuda`, then Windows `Win32_VideoController` (PowerShell, then wmic; VRAM corrected from the registry `qwMemorySize` because `AdapterRAM` caps at 4 GB), Linux `lspci` (AMD VRAM from sysfs), macOS `system_profiler`.
- Free disk space (`shutil.disk_usage`), and battery/AC: Windows `GetSystemPowerStatus`, Linux `/sys/class/power_supply`, macOS `pmset`.
- If detection fails, it plans as a 2-core, 8 GB machine with no GPU.

**Rules** (`pick_settings(profile)`):

| Profile | Workers (extraction / matching and others) | OpenCV / BLAS threads | Priority | Memory budgets | Low-RAM mode | GPU |
|---|---|---|---|---|---|---|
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
