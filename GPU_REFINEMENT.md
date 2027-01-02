# Optional GPU final refinement

Alignner's COLMAP alignment, dense reconstruction, initial splat generation and CPU polishing remain usable without a GPU.

The optional **GPU · 2DGS (experimental)** refinement uses the CUDA rasterizer from [gsplat](https://github.com/nerfstudio-project/gsplat) to refine an existing dense surface splat set. It does not replace COLMAP or the CPU path.

## Requirements

- NVIDIA GPU with a working CUDA-enabled PyTorch build.
- A PyTorch version supported by the installed gsplat release.
- gsplat 1.5.3 or newer, which provides the `rasterization_2dgs` API.
- On Windows, use the official gsplat Windows installation guide. Depending on the selected wheel/build path, Visual Studio C++ Build Tools and a compatible CUDA toolkit may be required.

Install PyTorch first using the official selector for the machine's driver and CUDA compatibility:
https://pytorch.org/get-started/locally/

Then install gsplat in the same Python environment:

```powershell
python -m pip install gsplat
```

Windows installation guidance and prebuilt-wheel indexes:
https://github.com/nerfstudio-project/gsplat/blob/main/docs/INSTALL_WIN.md
https://docs.gsplat.studio/whl

Restart Alignner after installing the optional packages. In **⑥ Make splats**, select **GPU · 2DGS (experimental)**. Alignner checks CUDA and package availability before enabling the action; the CUDA rasterizer itself is loaded when refinement starts.

## Memory behaviour

- One training camera is rendered per iteration.
- Packed rasterization is used.
- At most eight resized training photos are cached in host RAM; source images are not all retained at once.
- Transparent object cut-outs and export exclusion masks are excluded from the photometric loss.
- The backend reduces the working image width when reported free VRAM is low and records peak allocated VRAM against free VRAM at startup.
- If CUDA runs out of memory, reduce the GPU training image width and close other GPU applications.
- CPU mode remains the fallback; GPU packages are not added to the base requirements.

## What this backend optimizes

The optional pass refines Gaussian means, quaternions, scales, opacity and degree-1 spherical-harmonic appearance. It uses an L1 + D-SSIM image objective with 2DGS normal-consistency and distortion regularizers. When whole-scene completion is enabled, measured surface splats may refine geometrically; synthetic floor/backdrop appearance-fill splats can refine colour and opacity but their synthetic positions and tangent frames are held fixed.

This is an experimental refinement pass, not a guarantee of a photo-finish result. The seven held-out cap photographs and novel camera positions must still be evaluated. Do not compare runs with different held-out splits or image resolutions as if they were equivalent.
