# Flinders Island DOM comparison: photogrammetry and 3D Gaussian splatting

Code for comparing a photogrammetric mesh (Agisoft Metashape) with a 3D Gaussian splat (gsplat) for digital outcrop models at two geosites on Flinders Island, Tasmania: Castle Rock (granite tor) and Stacky's Bight (arch).

The paper's data availability statement says where the data are:
- Code: this repository, archived on Zenodo at https://doi.org/10.5281/zenodo.24641819.
- Per-image quality metrics (Table S1) and per-run results: Zenodo, https://doi.org/10.5281/zenodo.24640632.
- Drone images, Metashape projects, meshes and splat checkpoints: available from the corresponding author on reasonable request.

This repository does not include any drone images or large model files. To rerun the analysis you need the image set and the Metashape outputs described in Stage A. The steps below run in order. Each step names its script and the folder it reads and writes.

## 1. Requirements

| Item | Requirement |
|---|---|
| Hardware (minimum) | Windows PC with an NVIDIA GPU that supports CUDA, with at least 8 GB of video memory, and at least 16 GB of system RAM. Training peaked well below 8 GB in this study (1.3 to 1.7 GB at 30,000 steps). |
| Windows | 11 |
| Agisoft Metashape | Professional 2.2.0 (Windows), the version used to process the data |
| WSL2 | Ubuntu, with Python 3.10 |
| PyTorch | 2.4.1, CUDA 12.4 |
| gsplat | v1.5.3, with the patches in `patches/` |
| Python packages | numpy, pillow, scipy, torch, lpips, scikit-image, matplotlib, pandas (see `requirements.txt`) |

## 2. Configuration

Copy `config/paths.env.example` to `config/paths.env` and set:

- `FLINDERS_ROOT`: the project data folder. Every pipeline script reads and writes here.
- `GSPLAT_ROOT`: the gsplat source checkout (with its `.venv`).
- `FLINDERS_WIN_DATA`: the Windows folder holding the site folders (used only by the Metashape export script).

Load the file in each WSL shell before you run anything:

```bash
set -a; . config/paths.env; set +a
```

Run every Python command from the repository root, for example `python3 pipeline/make_subset_order.py`.

Copy the photo lists and subset orders from `config/` into `$FLINDERS_ROOT`:

```bash
cp config/baseline_84_images.txt config/baseline_158_images.txt config/native_transforms.csv "$FLINDERS_ROOT"/
```

## 3. Stage A: Metashape (Windows, manual)

Use Agisoft Metashape Professional 2.2.0 on Windows. Do these steps for each site with the same settings, so the two sites are processed the same way.

**A1. Create the project and add the photos.**
1. Open Metashape and choose **File → New**. Save the project to a folder of your choice, for example `Castle_Rock.psx`.
2. Choose **File → Add Folder** (or drag the folder in) and select the folder of drone images for one site.
3. Under **Workspace**, check the photos are listed. Keep only the flight you intend to use (see the paper's methods for the image set).

**A2. Set the coordinate system.** Choose **Workflow → Reference settings** (or the reference panel). Leave the camera positions as recorded from the drone. Do not apply a reference preselection (see below).

**A3. Align the photos.** Choose **Workflow → Align Photos** and set:
- Accuracy: High
- Generic preselection: on
- Reference preselection: off
- Key point limit: 40,000
- Tie point limit: 4,000
- Exclude stationary tie points: on
- Guided image matching: off
- Adaptive camera model fitting: off

Click OK and wait. Then check that every photo is aligned. Use **Tools → Optimize Cameras** only if the paper's methods say so.

**A4. Build the depth maps.** Choose **Workflow → Build Depth Maps**, quality High, filtering Mild, maximum neighbours 16.

**A5. Build the model.** Choose **Workflow → Build Model** with:
- Source data: Depth maps
- Face count: High
- Interpolation: Enabled (not Extrapolated)
- Surface type: Arbitrary

Then **Workflow → Build Texture** with mapping mode Generic, blending mode Mosaic, size 8,192 x 8,192, with hole filling and ghosting filter on.

**A6. Export the camera poses (for gsplat).** Choose **File → Export → Export Cameras**, select the COLMAP format, and tick **Transform to pinhole camera model**. This writes undistorted images at the sensor size and a `SIMPLE_PINHOLE` model. Put the output into `$FLINDERS_ROOT/castle_100/` or `$FLINDERS_ROOT/stackys_100/`, with `images/` and `sparse/0/`. The folder names must match what the scripts expect.

**A7. Export the mesh (for comparison).** Choose **File → Export → Export Model**, format Wavefront OBJ, local coordinates, vertex colours on, vertex normals off, JPEG texture at 8,192 x 8,192.

**A8. Withheld views.** Withhold every tenth image in filename order (8 at Castle Rock, 15 at Stacky's Bight). Make a copy of the project, disable the withheld cameras, and rebuild the depth maps and model with the same settings. Camera positions do not change.

Afterwards, render the mesh at each withheld view and write the renders and coverage masks to the folders in Stage F. The render script is not in the repository yet (see *Known gaps*).

## 4. Stage B: gsplat environment (WSL)

The versions below are the ones the results were produced with. Other versions may give slightly different numbers, so keep these unless you have a reason to change them.

1. **Create the environment.** In WSL, from the gsplat source folder:

```bash
cd "$GSPLAT_ROOT"
python3.10 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
```

2. **Install gsplat and the analysis packages.** Check out gsplat v1.5.3, then install the rest:

```bash
git clone https://github.com/nerfstudio-project/gsplat.git "$GSPLAT_ROOT"   # if not already present
git -C "$GSPLAT_ROOT" checkout v1.5.3
pip install -e "$GSPLAT_ROOT"
pip install -r requirements.txt   # from this repository
```

3. **Install the pinned pycolmap fork and the three CUDA extensions.** These are not on PyPI. Install each from the exact commit used for the results:

```bash
pip install git+https://github.com/rmbrualla/pycolmap.git@cc7ea4b7301720ac29287dbe450952511b32125e
pip install git+https://github.com/rahul-goel/fused-ssim.git@328dc9836f513d00c4b5bc38fe30478b4435cbb5
pip install git+https://github.com/harry7557558/fused-bilagrid.git@90f9788e57d3545e3a033c1038bb9986549632fe
pip install git+https://github.com/nerfstudio-project/nerfview.git@4538024fe0d15fd1a0e4d760f3695fc44ca72787
```

4. **Apply the gsplat patches** (run once each, from the repository root):

```bash
python3 patches/patch_gsplat_parser.py   # trains on all images (test_every = 0)
python3 patches/patch_seed.py            # reads the training seed from GSPLAT_SEED
```

Each patch keeps a `.orig` copy of the file it changes.

**Metashape version.** The data were processed with Metashape Professional 2.2.0. Later versions may differ in menu layout and renderer output, so record the version you use.

## 5. Stage C: subsets and image folders

Run these in order. They create the subset folders used in Stage D.

```bash
python3 pipeline/make_subset_order.py     # shuffled order, seed 1 (writes *_subset_order.txt)
python3 pipeline/make_images_4.py "$FLINDERS_ROOT/castle_100"
python3 pipeline/make_images_4.py "$FLINDERS_ROOT/stackys_100"
python3 pipeline/prepare_subsets.py       # creates subsets/castle_50, castle_25, stackys_50, stackys_25
python3 pipeline/fix_subset_points.py     # keeps only the subset photos in each points3D.txt
```

`make_images_4.py` writes a quarter-size copy of each image into `images_4/`, which gsplat reads at `data_factor 4`.

Also run the camera-frame scripts for the Stacky's Bight arch poses. They are used only in the diagnostics, not the results:

```bash
python3 pipeline/fit_frame.py
python3 pipeline/write_positions.py
```

## 6. Stage D: train the splats

Each training run takes about 30,000 steps with MCMC, 1,000,000 Gaussians and data factor 4. Each script logs training output and GPU memory to its result folder.

```bash
bash pipeline/run_stackys_mcmc_s1.sh   # Stacky's Bight, 100%
bash pipeline/run_castle_mcmc.sh       # Castle Rock, 100%
bash pipeline/run_subsets.sh           # 50% and 25% at both sites
bash pipeline/run_seed2.sh             # second seed (GSPLAT_SEED=2), 100% sets only
```

The results go to `$FLINDERS_ROOT/results/`: `castle_mcmc_s1`, `stackys_mcmc_s1`, `castle_50_mcmc`, `castle_25_mcmc`, `stackys_50_mcmc`, `stackys_25_mcmc`, `castle_mcmc_s2`, `stackys_mcmc_s2`. Each contains `ckpts/ckpt_29999_rank0.pt` and `stats/train_step29999_rank0.json` (peak GPU memory and splat count). The checkpoints are large and are not in this repository. You can either retrain them, as described below, or request them from the corresponding author.

Before you run `run_castle_mcmc.sh`, run `make_images_4.py` for Castle Rock (Stage C). The script calls it itself, but see *Known gaps*.

## 7. Stage E: splat renders at the withheld views

```bash
python3 pipeline/render_splat_withheld.py   # Stacky's Bight, 100%: 15 views
python3 pipeline/render_splat_castle.py     # Castle Rock, 100%: 8 views
python3 pipeline/render_splat_subsets.py    # 50% and 25% runs and the seed-2 runs
```

Each writes one PNG per withheld view into `results/<run>/withheld_renders/`, at 1405 x 1020 (Stacky's Bight) or 1404 x 1020 (Castle Rock).

## 8. Stage F: mesh renders for scoring (Metashape, Windows)

The mesh renders are made in Metashape, from the held-out project and the subset projects. Set two Windows environment variables first:

- `FLINDERS_WIN_DATA`: the Windows folder that holds the site folders "Castle Rock" and "StackysBight".
- `FLINDERS_MS_PROJECTS`: the local folder that holds the held-out and subset Metashape projects.

Each site folder needs `heldout/native_transforms.csv`, which lists Metashape's camera transforms from the original project. Make it by running `pipeline/dump_native_transforms.py` in Metashape on the original (not held-out) project for each site. Set `SITE` in the script to match the open project. The script stops if they don't match.

**F1. 100% mesh renders.** Open the held-out project for one site in Metashape, then Tools > Run Script and choose `pipeline/render_withheld.py`. Set `SITE` at the top of the script ("CastleRock" or "StackysBight") and run it once for each site. The renders and masks go to `heldout/renders/`.

**F2. Subset meshes and renders.** First build the four subset meshes. Make writable local copies of the held-out projects in `FLINDERS_MS_PROJECTS`, then run `pipeline/metashape_build_subsets.py` from the command line: `metashape.exe -r pipeline\metashape_build_subsets.py`. It rebuilds the depth maps, model and texture for each subset and exports the OBJ. Then run `pipeline/render_withheld_subsets.py` from Tools > Run Script. It writes to `heldout/subsets/<run>/renders/` and logs to `scripts/metashape_render_log.txt`.

**F3. Copy the renders into the scoring folders.** Copy the 100% renders to the scoring inputs the scripts read: `score_in/` for Stacky's Bight and `castle_score/` for Castle Rock. Each withheld view needs its real photo (`<photo>_real.jpg`), its mesh render (`<photo>_mesh.png`) and its mask (`<photo>_mask.png`).

Check that the renders are at the resolution the scoring scripts expect. The renders are written at full sensor resolution, and the scoring step should downscale them to the training resolution. Confirm this in the scoring script before you run it.

## 9. Stage G: scoring

```bash
python3 pipeline/score_withheld.py          # Stacky's Bight, 100%: writes scores.csv
python3 pipeline/score_castle.py            # Castle Rock, 100%
python3 pipeline/score_subsets.py           # 50% and 25% runs
python3 pipeline/score_seed2.py             # second seed
python3 pipeline/score_lpips_common.py      # post hoc: LPIPS over the mesh-covered area
python3 pipeline/score_lpips_fixed.py       # post hoc: LPIPS over a fixed mask per view
python3 pipeline/check_coverage_lpips.py    # post hoc: LPIPS change against coverage change
```

The pre-set scoring rule is in `score_withheld.py`: both methods are compared at the training resolution, PSNR and SSIM are computed on the pixels covered by the mesh, and LPIPS (AlexNet) is computed on the full frame with uncovered pixels set to black. The `_lpips_` scripts are checks added after the pre-set scores were seen, and the paper reports them as post hoc.

### Reproducing the archived scores.csv

The archived `scores.csv` for each run is in `results/<run>/scores.csv` in this repository and in the Zenodo data record. To reproduce one, follow these steps for the run you want. Castle Rock's 100% run is shown; Stacky's Bight uses the same steps with its own scripts.

1. **Train the splat** (Stage D): `bash pipeline/run_castle_mcmc.sh`. This writes `results/castle_mcmc_s1/ckpts/ckpt_29999_rank0.pt`. The trained checkpoints are not in this repository. Either run this step, or request the checkpoint from the corresponding author and place it at the path above. The training statistics record about 2,800 s of training for the Stacky's Bight run.
2. **Render the splat** at the withheld views (Stage E): `python3 pipeline/render_splat_castle.py`.
3. **Render the mesh** at the same views (Stage F): this is done in Metashape, as described there. The renders and masks must be in `castle_score/`.
4. **Score:** `python3 pipeline/score_castle.py`. This writes the new file to `$FLINDERS_ROOT/results/castle_mcmc_s1/scores.csv`.
5. **Check against the archived file:**

```bash
python3 pipeline/check_scores.py results/castle_mcmc_s1/scores.csv "$FLINDERS_ROOT/results/castle_mcmc_s1/scores.csv"
```

The check compares every photo and every column. Each value must agree with the archive to within the rounding of the archived file: 0.01 dB for PSNR, and 0.001 for SSIM, LPIPS and coverage. It prints the largest difference for each column and ends with PASS or FAIL.

For Stacky's Bight, use `pipeline/render_withheld.py` with `SITE` set to `StackysBight` for the mesh side, `pipeline/render_splat_withheld.py` for the splat, `pipeline/score_withheld.py` for scoring, and the same check on `results/stackys_mcmc_s1/scores.csv`.

## 10. Stage H: image quality

1. In Metashape, run **Estimate Image Quality** on the Castle Rock chunk, then run `figures_scripts/export_image_quality.py` from Metashape (Tools > Run Script). It writes one row per camera.
2. Copy the aligned photos to `$FLINDERS_ROOT/quality_src/castle/` and `quality_src/stackys/`, then run:

```bash
python3 pipeline/image_quality_checks.py
```

It writes `image_quality/castle_image_quality.csv` and `stackys_image_quality.csv`. This is the source for Table S1.

## 11. Stage I: figures

```bash
FLINDERS_ROOT=/path/to/data python3 figures_scripts/make_results_figure.py
python3 figures_scripts/workflow_fig.py <out_prefix> <panel_image_folder>
python3 figures_scripts/camfig_data.py
python3 figures_scripts/camfig_plot.py
```

`make_results_figure.py` writes the held-out results figure to `figures/`. Its values are typed into the script, so check them against the `scores.csv` files before you rely on them. `workflow_fig.py` needs a folder with the example panel images (reference, mesh and splat renders for one withheld view).

## 12. Diagnostics (optional)

`diagnostics/` contains the shift and alignment tests used to check the principal-point correction. They are not needed for the reported results.

```bash
bash pipeline/run_align.sh
python3 diagnostics/castle_shift_check.py
```

## Repository layout

| Folder | Contents |
|---|---|
| `pipeline/` | Subsets, image folders, rendering, scoring, quality checks, training run scripts |
| `patches/` | gsplat patches (`patch_gsplat_parser.py`, `patch_seed.py`) |
| `diagnostics/` | Shift and alignment tests |
| `figures_scripts/` | Figure and camera-position scripts; the Metashape quality export |
| `config/` | Photo lists, subset orders, camera frame transform, paths example |
| `results/` | Per-run scores, LPIPS checks and final training statistics |

## Known gaps

- The Metashape alignment, depth map and model steps in Stage A are recorded here, but the Metashape project files are not included.
- \pipeline/fit_frame.py\ and \pipeline/write_positions.py\ use the Stacky's Bight arch poses, which were not used in the final results.
- The scoring step's downscaling of the full-resolution renders needs to be confirmed in the scoring script (Stage F).

## Licence

Code: MIT License, see `LICENSE`. The patches in `patches/` modify gsplat, which is Apache 2.0 and is not included in this repository.
