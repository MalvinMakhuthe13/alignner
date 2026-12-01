# Alignner

**Image & Video Alignment for Photogrammetry**

Prototype inspired by the alignment stage in [RealityScan](https://www.realityscan.com/) (formerly RealityCapture).

Upload photos **or videos**. Videos are automatically turned into frames and then aligned.


## Open Alignner like a normal app (Windows)

No terminal, no `localhost`: set it up once, then just double-click the icon.

1. Install Python 3.10+ from https://www.python.org/downloads/ (tick **Add python.exe to PATH**).
2. In this folder, open `desktop` and double-click **`install_windows.bat`**.
   It installs what Alignner needs into a private `.venv` and puts an **Alignner** icon on your desktop and in the Start menu.
3. Double-click **Alignner**. It opens in its own window; closing the window stops it.

Each time it opens it also pulls the latest version from GitHub (when you're online and haven't changed files here) and installs new requirements if needed.
Logs are in `%USERPROFILE%\.alignner\`. To remove the icons run `desktop\uninstall_windows.bat`.
macOS / Linux: run `desktop/install_mac_linux.sh`.

## What it does

Real incremental Structure-from-Motion with a CPU-first classical pipeline and an optional learned feature backend:

- Default: SIFT (RootSIFT) features, mutual ratio-test matching, MAGSAC two-view verification
- Optional: learned DISK features + LightGlue pair matching for difficult appearance changes; CPU or CUDA depending on the PyTorch device
- Feature **tracks** across all views (not just pairs)
- Focal length from EXIF, then refined together with lens distortion
- Robust initial pair, PnP registration of every next photo, multi-view triangulation
- **Bundle adjustment** (Levenberg–Marquardt with Schur complement, Huber loss) — local after every photo, global periodically and at the end, with outlier removal
- Image retrieval (bag of visual words) so unordered photo sets and revisits still connect
- **COLMAP export** (`images/` + `sparse/0/` binary and text, full 2D↔3D tracks), undistorting images when the lens needs it — open the folder straight in **Brush**, gsplat or Nerfstudio
- Video frame extraction and optional near-duplicate removal

On synthetic scenes with known cameras it recovers poses to <0.02 % of the scene size at ~0.2 px mean reprojection error, recovers focal length from a 40 % wrong guess, and recovers lens distortion.

## The app

`python -m streamlit run app.py` — a dark, step-by-step workflow like RealityScan:

1. **Inputs** — photos or video; thumbnails turn green (placed, with point count) or red (not placed) after aligning
2. **Align** — Preview / Normal / High detail presets; cameras placed, points, error, components, lens
3. **Inspect** — 3D view with camera frustums coloured by fit quality; per-image quality analysis (error, points seen, frame coverage)
4. **Scene** — level (Y-up for three.js/Brush, Z-up for RealityScan/Blender) and centre; georeference from photo GPS (metres, east-north-up); define a known distance; clean stray points / crop to the main region
   - **Dense cloud** — stereo matching between neighbouring photos fused into a dense, clean, coloured cloud that already looks like the object (covers ~98 % of the surface in the test scene, median error 0.1 % of its size)
5. **Export** — COLMAP folder for Brush (.zip), point clouds (.ply), report (.json). Starting points for Brush:
   - **Brush-ready (default)** — dense surface plus reliable sparse points, cleaned, evenly spaced to a size you pick (100k–800k) and with small holes closed: Brush starts from an even, object-shaped cloud and trains faster and cleaner
   - **Everything** — sparse + the full dense cloud
   - **Sparse only**

## Command line

```bash
python align.py path/to/photos out_colmap
python align.py drone_photos out_colmap --gps --level z --clean
python align.py photos out_colmap --dense --brush 300000   # even, gap-filled start for Brush
# then open out_colmap in Brush
```

## Capture tips

- Two overlapping photos can initialise a sparse reconstruction, but its scale is arbitrary without GPS or a known distance and surface coverage is limited. Use 3–5+ viewpoints for a more stable model.
- Aim for 60–80 % overlap between neighbouring photos; move around the object instead of rotating in place.
- Keep EXIF (don't strip metadata) — especially for drone/flyover sets, where focal length cannot be recovered from a flat scene alone
- Avoid motion blur; lock exposure if you can

## Tests

```bash
python tests/test_sfm.py          # end-to-end on rendered scenes with known cameras
python tests/test_scene_tools.py  # level, GPS, define distance, cleanup
python tests/test_dense.py         # dense cloud lies on the true surfaces
python -m pytest -q tests/test_image_selector.py
```

## Current limitations

- Classical SIFT/ORB alignment runs on the CPU; the optional DISK + LightGlue backend uses CUDA when available and otherwise runs on CPU. Runtime depends heavily on image size, overlap and feature count; large sets (500+) are slow
- One radial lens-distortion parameter (SIMPLE_RADIAL) is estimated; exported images are undistorted and written with PINHOLE intrinsics. Fisheye lenses aren't supported
- GPS georeferencing from photo EXIF is supported; surveyed ground-control points (GCPs) and rigorous geodetic adjustment are not implemented

## License

MIT

## Author

Malvin Makhuthe

## Optional learned image matching (DISK + LightGlue)

The default SIFT pipeline remains lightweight and CPU-first. For captures with stronger appearance changes, try the optional **DISK + LightGlue** backend:

```bash
python -m pip install -r requirements-learned.txt
python align.py photos/ out/ --detector disk --features 4000 --max-side 2000
```

DISK is a learned local feature detector/descriptor and LightGlue is a learned pairwise matcher. DISK was chosen over SuperPoint for this optional path because the LightGlue project documents DISK under Apache-2.0 while SuperPoint has separate weight restrictions; review upstream third-party licenses before redistribution. Alignner still performs geometric verification (MAGSAC/essential matrix), triangulation, incremental camera registration and bundle adjustment; the neural matcher does not replace geometric checks. It cannot invent unseen surfaces or guarantee matches through severe blur, occlusion, reflections, or completely different object appearance; adequate viewpoint overlap and parallax are still required. It automatically uses CUDA when PyTorch detects a compatible GPU, otherwise it runs on CPU. The learned backend caps features at 2,048 on CUDA or 1,024 on CPU, and caps CPU input resolution at 1,600 px to keep inference practical. DISK feature extraction applies CLAHE luminance normalization by default to reduce sensitivity to local exposure and shadow differences; disable it with `--no-illumination-normalization` if it hurts a particular capture. Original image pixels are preserved for colour sampling. Install Git for Windows if it is not already present, because the optional LightGlue package is installed from its official GitHub repository. The first run also needs internet access to retrieve pretrained model weights. The GitHub workflow also runs a real CPU DISK + LightGlue smoke test on an exposure-shifted image pair; this validates the optional library API and learned matching path without requiring a GPU.

Use SIFT if you need the smallest installation or are working offline. DISK + LightGlue is optional and is not installed by the standard Windows installer.

To compare both matchers on the same real capture (without changing the source photos):

```bash
python scripts/compare_matchers.py photos/ --detectors sift disk --features 4000
```

The JSON report records runtime, verified image pairs, registered cameras, sparse point count, reprojection error and any unplaced images. Run this on the same machine and capture before deciding which backend is better for your lighting and viewpoint changes.
