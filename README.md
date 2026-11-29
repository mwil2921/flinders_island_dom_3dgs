# Flinders Island: DOM comparison, photogrammetry and 3D Gaussian splatting

Code and outputs for the comparison of Agisoft Metashape photogrammetric meshes with 3D Gaussian splats (gsplat) for two geosites on Flinders Island, Tasmania: Castle Rock (granite tor) and Stacky's Bight (arch).

**Status:** draft. The scripts are copied from the working project and still contain hard-coded paths (see *Known limitations*). The imagery and large model files are not included.

## What is included

| Folder | Contents |
|---|---|
| `pipeline/` | Training-subset construction, camera-frame fitting, gsplat image preparation, splat rendering, scoring against withheld photos, LPIPS checks, coverage check, image-quality checks |
| `patches/` | Patches to gsplat (Python 3.10 parser fix, training on all photos, `GSPLAT_SEED` seed control) and the figure patch |
| `diagnostics/` | Shift and alignment tests used to check the principal-point correction |
| `config/` | Baseline photo lists (84 and 158 images), subset orders (shuffle seed 1), native transforms |
| `results/` | Per-run scores (PSNR, SSIM, LPIPS), common-area and fixed-mask LPIPS, training statistics |
| `figures_scripts/` | Scripts that build the workflow, results and camera-position figures |

## What is not included

- Raw drone images (DJI Mavic, RTK). Archive: *to be added* (DOI).
- Metashape projects, depth maps, meshes and textures.
- Trained gsplat checkpoints and `.ply` files.
- Rendered images, masks and difference maps.

The data-availability statement should point to the archive for these.

## Environment

- Windows 11 for Metashape Professional 2.2.0 (the alignment, depth maps and mesh were built there) and for the figures.
- WSL2 Ubuntu, Python 3.10, PyTorch 2.4.1 (CUDA 12.4), gsplat v1.5.3, with the patches in `patches/`.
- Hardware: NVIDIA RTX A2000 8 GB Laptop GPU. All steps, including training, rendering and scoring, were run on this laptop.
- Python packages: to be listed from the scripts' imports before release (not yet checked).

## Run order

1. Build the subset orders (`pipeline/make_subset_order.py`, seed 1) and the subset data folders (`pipeline/prepare_subsets.py`).
2. Prepare the 4× image folders for gsplat (`pipeline/make_images_4.py`).
3. Train the splats with the scripts in `pipeline/run_*.sh` (30,000 steps, MCMC, 1,000,000 splat cap, data factor 4).
4. Render the splats at the withheld poses (`pipeline/render_splat_*.py`).
5. Score the mesh and splat renders (`pipeline/score_*.py`); run `pipeline/score_lpips_common.py` and `pipeline/score_lpips_fixed.py` for the post hoc checks.
6. Run `pipeline/check_coverage_lpips.py` for the coverage check.
7. Build the figures from the CSVs in `results/` (`figures_scripts/`).

## Known limitations

- Paths are set in config/paths.env.example (FLINDERS_ROOT, GSPLAT_ROOT, FLINDERS_WIN_DATA). Copy it to config/paths.env and fill in your own folders. No path is hard-coded.
- The sparse alignment used the withheld photos, so the sparse points carry a small leak. The dense model does not depend on them in the same way (see the methods, D15).
- Gaussian splat results rest on one training seed per setting, with a second seed at 100% only.
- The LPIPS full-frame values depend on mesh coverage; see the fixed-mask results (D20).
