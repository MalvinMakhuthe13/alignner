# Alignner

**Image & Video Alignment for Photogrammetry**

Prototype inspired by the alignment stage in [RealityScan](https://www.realityscan.com/) (formerly RealityCapture).

Upload photos **or videos**. Videos are automatically turned into frames and then aligned.


## Open Alignner like a normal app (Windows)

**One-time setup — one line, nothing else to install:**

1. Press **Win + R**, paste this, press **Enter**:

   ```
   powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/MalvinMakhuthe13/alignner/main/desktop/get.ps1 | iex"
   ```

2. Wait a few minutes. It installs Python if you don't have it (just for you, no admin),
   downloads Alignner into `%LOCALAPPDATA%\Alignner`, installs what it needs and puts an
   **Alignner** icon on your desktop and in the Start menu. Alignner opens when it's done.

**Every day after that:** double-click **Alignner**. It opens in its own window and closing the window stops it.
Each time it opens it gets the latest version from GitHub (no git needed) and installs new requirements if needed —
so whatever is merged to `main` is what you run.

Run the same line again any time to repair or reinstall. Logs: `%USERPROFILE%\.alignner\`.
To remove the icons: `desktop\uninstall_windows.bat`. Already cloned the repo? `desktop\install_windows.bat` still works.
macOS / Linux: run `desktop/install_mac_linux.sh`.

## What it does

Real incremental Structure-from-Motion on the CPU (no AI; no GPU required):

- SIFT (RootSIFT) features, mutual ratio-test matching, MAGSAC two-view verification
- Feature **tracks** across all views (not just pairs)
- Focal length from EXIF, then refined together with lens distortion
- Robust initial pair, PnP registration of every next photo, multi-view triangulation
- **Bundle adjustment** (Levenberg–Marquardt with Schur complement, Huber loss) — local after every photo, global periodically and at the end, with outlier removal
- Image retrieval (bag of visual words) so unordered photo sets and revisits still connect
- **Detail in the shadows**: features are found on an evened-contrast copy, so a dark room or plain white paint gives as many as good light
- **Rescue**: photos that don't fit at first get a closer look at landmark scale (seams, panel edges, scuffs). Leftover photos are solved as parts of their own (say, the underside) and joined on whole, with every weak link voting together
- **Cross-check**: photos placed side by side must see the same things. Look-alike parts (a car's left and right side, four wheels, paving, a ribbed sole) can't fold a scan onto itself, and a photo that can't be placed for certain is left out and named, not guessed
- **COLMAP export** (`images/` + `sparse/0/` binary and text, full 2D↔3D tracks), undistorting images when the lens needs it — open the folder straight in **Brush**, gsplat or Nerfstudio
- Video frame extraction and optional near-duplicate removal

CPU-first Gaussian splat creation is available in **⑥ Make splats**. It builds oriented surface splats from the dense cloud using bounded-memory streamed colour passes with optional robust per-channel exposure balancing, then optionally refines colour, opacity, scale, position and degree-1 view-dependent colour against training photos. The portable CPU quality profiles range from a fast preview to maximum refinement; an experimental optional CUDA/gsplat 2DGS refinement backend is also available when a compatible NVIDIA environment is installed. Held-out photos are scored separately and never used for training. See [GPU_REFINEMENT.md](GPU_REFINEMENT.md), the per-photo diagnostics and downloadable score report to compare changes fairly.

On synthetic scenes with known cameras it recovers poses to <0.02 % of the scene size at ~0.2 px mean reprojection error, recovers focal length from a 40 % wrong guess, and recovers lens distortion.

## The app

`python -m streamlit run app.py` — a dark, step-by-step workflow like RealityScan:

1. **Inputs** — photos or video; thumbnails turn green (placed, with point count) or red (not placed) after aligning
2. **Align** — Preview / Normal / High detail presets; cameras placed, points, error, components, lens
3. **Inspect** — 3D view with camera frustums coloured by fit quality; per-image quality analysis (error, points seen, frame coverage)
4. **Scene** — level (Y-up for Fumoca/Brush, Z-up for RealityScan/Blender) and centre; georeference from photo GPS (metres, east-north-up); define a known distance; clean stray points / crop to the main region
   - **Dense cloud** — stereo matching between neighbouring photos fused into a dense, clean, coloured cloud that already looks like the object (covers ~98 % of the surface in the test scene, median error 0.1 % of its size)
5. **Export** — COLMAP folder for Brush (.zip), point clouds (.ply), report (.json). Starting points for Brush:
   - **Brush-ready (default)** — dense surface plus reliable sparse points, cleaned, evenly spaced to a size you pick (80k–800k) and with small holes closed: Brush starts from an even, object-shaped cloud and trains faster and cleaner
   - **Everything** — sparse + the full dense cloud
   - **Sparse only**
   - **🖌️ Build the splat** — runs [Brush](https://github.com/ArthurBrussee/brush) for you, without its window: Alignner prepares the export (only if something changed), trains it in Brush on this computer's graphics, shows the time left, then brings the splat back with your photos and the splat side by side, a spin-round view, ⑦'s clean-up and downloads. Brush is found on its own (or use **Get Brush**, or paste where `brush_app` is; it's remembered). It learns on small photos first and larger ones after (*Small photos first, then larger*), so the same number of steps takes less time. Brush runs behind your other programs; on NVIDIA cards it pauses itself above a temperature you pick (85 °C to start with), carries on once the card has cooled, and is limited to as many splats as the card's memory holds. **⏸ Pause** rests the card on any computer. You can use the rest of the page while it trains; only **⏹ Stop** ends it, and keeps the last save.
   - **Performance: Auto** fits Brush's steps, photo size, SH degree and splat limit to this computer's graphics and memory, and retries with lighter settings if Brush runs out of memory. See [BRUSH_AUTO_ADAPT.md](BRUSH_AUTO_ADAPT.md).

## Command line

```bash
python align.py path/to/photos out_colmap
python align.py drone_photos out_colmap --gps --level z --clean
python align.py photos out_colmap --dense --brush 300000   # even, gap-filled start for Brush
python align.py photos out_colmap --dense --fill-hidden     # + fill the side nobody filmed → out_colmap_filled
python -m src.complete any_colmap_folder filled_folder --preview top.jpg   # same, on any COLMAP folder
python align.py car_photos out_colmap --object-first --fill-hidden   # several days / places / videos of one object
# then open out_colmap (or *_filled) in Brush, or let Alignner run it:
python -m src.brush_run out_colmap --steps 30000      # trains in Brush, writes out_colmap_brush/brush_splat.ply
```

### Fill the side nobody filmed

A review video or a walk round half a car leaves one side unseen, and Brush invents mush there.
For symmetric things (cars, bottles, most products) Alignner finds the object (no box needed),
finds its mirror line from its own 3D shape, and adds **mirrored cameras** — each real camera
reflected to the unseen side, with its photo flipped — only where no real camera looks. The
result is an object-only, Brush-ready folder. Objects already filmed all round, lopsided objects
and scenes (rooms) are left as they were. In the app: *Export → Fill the side nobody filmed*.

### One object from different places, days and distances

Film a car on Monday in a car park and on Friday at home, or take two clips of a review video, and
the room around it doesn't match the car any more: it was moved or turned. Lined up as whole
photos, the room wins and the car comes out doubled. **Object first** cuts the object out of every
photo before lining up, so the setups join on the object itself:

1. Setups are worked out from the edited-video shot, the subfolder (one per setup is clearest), the
   file names or the capture times.
2. Each setup is lined up on its own; the object is what its cameras look at (or your box, where
   they don't), grown in 3D and lifted off the floor it stands on.
3. Its outline is drawn in every photo, the cut-outs are written next to the output
   (`OUT_cutouts`, with a contact sheet), and only the cut-outs are lined up together.

On a test scene where a box was turned 90° and moved between two setups in the same room, whole
photos put the cameras out by 3.3 units (camera ring of radius 5 to 6.5); object first, 0.03. In
the app: *Align → Line up the object only*. Add *Fill the side nobody filmed* for the side neither
setup saw.

### Only the parts of a video that show the subject

A review video spends half its time on the presenter, the road, the dashboard and other cars;
a walk-round on your phone points at the ground while you step round a pole. In
*① Inputs*, open a video under **Subject sections**, play it, and mark as many stretches as you
like while it plays: **Start here** / **End here**, or **Mark while playing** (or the **M** key) at the
start and again at the end. ▶ on a section plays just that part; 0.5× helps with fast cuts. You can
also use the slider (**Start here**, **End here**, **Add section**) or type `0:12-0:30, 1:05-1:20`.
Frames are then only taken from inside them, still spread by how far the view moved and still
the sharpest. A strip of the whole video shows your sections in green. Edited videos stay edited
videos: each shot keeps its own lens and logos stay hidden.

**Make clips of these sections** gives you each section as its own video (.zip; with ffmpeg
installed they keep the sound), and after **Load inputs** you can download the frames as a .zip.
Add several videos of the same subject (two reviews, your own walk-round) and mark sections in
each: **Load inputs** puts the frames of all of them together, so ② Align lines up every angle at
once. Each shot of each video counts as its own setup for *Line up the object only*.

Optionally drag a box round the subject on the frame before adding a section: that frame is
always kept, and *Line up the object only* cuts the subject out starting from your boxes
instead of guessing where it is.

```bash
python -m src.sections review.mp4 frames --sections "0:12-0:30, 1:05-1:20, 3:40-4:02" --frames 120
python -m src.sections review.mp4 frames --sections "0:12-0:30, 1:05-1:20" --clips clips   # + one clip per section
```

### Video tools: frames, clips and video → splat

Under the subject sections in *① Inputs*, **🎛️ Video tools** breaks a video apart with buttons
instead of a terminal. It works without FFmpeg, but is faster and keeps the sound with it.

- **🔌 FFmpeg** — shows whether FFmpeg is connected and what it can do (H.264, VP9, GIF, cut
  finding). **🔍 Look again** finds it on this computer, **⬇️ Get FFmpeg** downloads a build
  (BtbN FFmpeg-Builds on GitHub), or paste where `ffmpeg` is. It's remembered.
- **Part of the video** — the whole video, your subject sections, or a start and end on a slider. A
  filmstrip shows the part, with the cuts marked in red. **✂️ Find the cuts** finds the shot changes
  (a sensitivity slider decides how small a change counts).
- **🖼️ Frames** — frames per second, every Nth frame, a set number spread out, one per shot, or every
  frame, keeping the sharpest near each pick if you like. Skip blurry frames and near-repeats, resize, turn, mirror and trim the edges, JPG or PNG.
  The tiles show how many frames, their size and the space before you press **▶️ Pull frames**. Then
  use them as Alignner's photos in one press, add them to the photos you have, download a .zip or
  save them to a folder.
- **✂️ Clips** — one clip, split at the cuts, split every N seconds, or one per section. MP4,
  WebM, GIF or sound only, at ¼× to 4× speed, with the same size and turn options. The clips play
  right in the page, each with its own download, plus a .zip of all of them.
- **🧊 Video → splat** — one press goes from the video to a cleaned splat: pick the frames (Alignner's
  own pick, or your Frames settings), line them up, write the Brush-ready folder, train in Brush and
  clean the result. The steps light up as it goes, Brush's live view shows while it trains, and
  **⏹ Stop** keeps Brush's last save. The result comes back into the Export tab with the
  comparison pictures and downloads, and the frames become your inputs. A video that walks past
  the subject (a review that never goes round it) lines up poorly; a walk-round works best.

File names stay short (`hilux_01_0m00.00s-0m02.00s.mp4`) so Windows can open every file in the .zip.
Each tab can show the FFmpeg command it ran.

## Capture tips

- 60–80 % overlap between neighbouring photos; walk around the object instead of rotating in place
- Keep EXIF (don't strip metadata) — especially for drone/flyover sets, where focal length cannot be recovered from a flat scene alone
- Avoid motion blur; lock exposure if you can

## Tests

```bash
python tests/test_sfm.py          # end-to-end on rendered scenes with known cameras
python tests/test_scene_tools.py  # level, GPS, define distance, cleanup
python tests/test_dense.py         # dense cloud lies on the true surfaces
python -m pytest -q tests/test_image_selector.py
python -m pytest -q tests/test_object_first.py   # two setups of a moved box join on the box
python -m pytest -q tests/test_sections.py       # frames only from the video sections you marked
python -m pytest -q tests/test_section_marker.py # the buttons under the playing video (needs Node + jsdom)
python -m pytest -q tests/test_ffmpeg_tools.py   # frames, cuts and clips, with and without FFmpeg
python -m pytest -q tests/test_video_splat.py    # video to a cleaned splat, Stop keeps Brush's last save
```

## Diagnostics and benchmark artifacts

When a diagnostics directory is supplied to the reconstruction engine, Alignner writes
`registration_attempts.jsonl` (candidate correspondences, PnP outcomes and placement reasons),
`bundle_adjustment.jsonl` (initial/final reprojection statistics and accepted/rejected LM
steps), plus track and stage snapshots. Diagnostic I/O is best-effort and must not change
camera placement or bundle-adjustment decisions. Use the traces to explain failures before
changing registration or optimization thresholds.

## Current limitations

- Runs on the CPU in Python: a few minutes for ~50 photos at 8000 features; large sets (500+) are slow
- One camera model (SIMPLE_RADIAL); fisheye lenses aren't supported
- No GPS / ground-control georeferencing yet

## License

MIT

## Author

Malvin Makhuthe


## Reconstruction engine quality and live capture benchmarks

Alignner's creation pipeline is evaluated separately from FUMOCA editing. The repeatable
benchmark runner supports `kind: "object_first"` for multi-setup object reconstruction,
`kind: "live_capture"` for replaying original photos through the phone capture path, and
`kind: "photos"` with optional CPU or experimental CUDA splat refinement. For the six-workstream evidence
model, CLI usage, guardrails and the explicit creation/editing boundary, see
[Six-workstream reconstruction QA](docs/SEVEN_PILLAR_RECONSTRUCTION_QA.md).
