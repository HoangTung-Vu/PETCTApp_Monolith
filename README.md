# PET/CT Segmentation Application

<div align="center">
  <h3>A desktop application for PET/CT image segmentation, refinement, and quantification.</h3>
</div>

## Project Overview

This project is a desktop application built with Python, PyQt6, and Napari, designed for medical professionals and researchers to process PET/CT imaging data. It provides an end-to-end workflow from loading DICOM series or NIfTI files (any orientation) to running AI-driven segmentation, manual refinement, and generating clinical quantifications (SUVmax, SUVmean, MTV, gTLG).

Key features:
*   **Direct DICOM Import:** CT/PET series are read straight into memory (no NIfTI conversion), PET is converted to SUV (body weight), and patient/physician names come from the DICOM tags.
*   **Multi-Modal Visualization:** Interactive orthogonal (grid) views, fusion (overlay) layouts, and 3D volume rendering powered by Napari.
*   **Automated AI Segmentation:** Dockerized nnU-Net backend for rapid tumor segmentation with real-time inference progress.
*   **Precision Refinement Tools:** Paint/Erase 3D brushes per lesion id, double-click island erase, SUV-based thresholding, and Iterative Thresholding.
*   **Clinical Quantification:** Automatic calculation of lesion metrics and global Total Lesion Glycolysis (gTLG) with precise voxel volume formulation.
*   **Persistent Storage:** Local SQLite database integrated with SQLAlchemy for robust session management.

---

## Demonstration Video

[Demo Video Link](https://www.youtube.com/watch?v=SIUKj6J8gxI&t=1s)

## Screenshots

<div align="center">
  <img src="figures/app_display_tab_lungct_mode.jpg" alt="Application Display - Lung CT Mode" width="800"/>
  <p><em>Multi-modal PET/CT viewer with orthogonal grid layout</em></p>

  <img src="figures/3d_view_pet.png" alt="3D Volume Rendering - PET" width="800"/>
  <p><em>3D volume rendering of PET scan</em></p>
</div>

---

## Architecture Summary

The application is structured as a monolith with two main components:

1.  **GUI Application (Host):** The frontend desktop app handles user interaction, rendering, and logic synchronization.
2.  **AI Engines (Docker):** Each engine runs in an isolated Docker container to avoid dependency conflicts (PyTorch, CUDA).
    *   `engine_nnunet_old_ver`: Tumor segmentation with patch-level inference progress streaming (port 8104).
    *   `engine_totalseg`: TotalSegmentator task `total` at default settings — 117 organ labels on the CT grid (port 8105). Image: `hoangtungmvu/totalseg-engine:2.18.0`, weights included.
3.  **Communication:** The GUI sends NIfTI volumes over HTTP and receives binary masks from the engine. A `/progress` endpoint streams per-patch inference progress to the GUI in real time.

---

## Model Weights

**Model weights are not distributed in this repository.** To obtain the weights, contact the project author.

Once you have the weights, place them under:

```
AI_engines/engine_nnunet_old_ver/weights/
├── nnUNet_results/
│   ├── nnUNetTrainer_150epochs__nnUNetPlans__3d_fullres/
│   │   └── fold_0/
│   └── nnUNetTrainerDicewBCELoss_1vs50_150ep__nnUNetPlans__3d_fullres/
│       └── fold_0/
├── nnUNet_preprocessed/
└── nnUNet_raw/
```

The `start.sh` / `start.bat` scripts will build the Docker image (with weights baked in) automatically on first run.

### nnU-Net Library Patch

This project applies a small patch to the nnU-Net library to expose per-patch inference progress via a callback. The stock `tqdm` loop inside `predict_from_raw_data.py` is replaced with an optional `_progress_callback` hook:

**File:** `.venv/lib/python3.13/site-packages/nnunetv2/inference/predict_from_raw_data.py`

Find the inner prediction loop (inside `predict_sliding_window_return_logits`) and replace the `tqdm`-wrapped loop with:

```python
# PETCTApp patch: replace tqdm (invisible on headless server) with an optional
# progress callback so the FastAPI layer can expose patch-inference progress
# via the /progress endpoint.
_pcb = getattr(self, '_progress_callback', None)
_total = len(slicers)
for _i, sl in enumerate(slicers):
    if _pcb is not None:
        try:
            _pcb(_i, _total)
        except Exception:
            pass
    workon = data[sl][None]
    workon = workon.to(self.device, non_blocking=False)

    prediction = self._internal_maybe_mirror_and_predict(workon)[0].to(results_device)

    predicted_logits[sl] += (prediction * gaussian if self.use_gaussian else prediction)
    n_predictions[sl[1:]] += (gaussian if self.use_gaussian else 1)
if _pcb is not None:
    try:
        _pcb(_total, _total)
    except Exception:
        pass
```

After applying the patch, rebuild the Docker image: `./start.sh` will detect the change on next run (or choose "Rebuild" when prompted).

---

## Install on Windows (no Python or git needed)

1. Download `MetLePET-Setup-<version>.exe` from the [Releases](https://github.com/HoangTung-Vu/PETCTApp_Monolith/releases) page and run it. It installs for the current user without admin rights; Windows SmartScreen may warn because the installer is unsigned. Click **More info → Run anyway**.
2. In **Workflow tab → AI Engine**, enter the IP and port of the machine running the engine (`localhost` if it runs on the same PC; see below for starting it) and pick the **Model** (see [AI models and result files](#ai-models-and-result-files)).

The session database (`petct.db`) lives in `%LOCALAPPDATA%\MetLePET` — created empty on the first launch, kept by upgrades, reinstalls and uninstalling, so a new version opens the same sessions. (An install that was set to another data folder before v1.2.1 keeps using it while it holds the database.) Logs are written to `%LOCALAPPDATA%\MetLePET\logs\app.log`. **Workflow tab → Data Folder** shows the folder in use.

## Install on Ubuntu (22.04 or newer, x86_64)

```bash
sudo apt install ./metlepet_<version>_amd64.deb   # from the Releases page; pulls in the Qt/OpenGL system libraries
metlepet                                           # or open MetLePET from the applications menu
```

The app is installed to `/opt/MetLePET` and uses the desktop's own GTK/Qt system libraries, so it follows the system light/dark theme. The session database is `~/.local/share/MetLePET/petct.db`: created empty on the first launch, kept by upgrades (`sudo apt install ./metlepet_<newer>_amd64.deb`) and by `sudo apt remove metlepet`. Logs go to `~/.local/share/MetLePET/logs/app.log`. A source checkout keeps its own database in `storage/`, never this one.

## AI models and result files

**Workflow tab → AI Engine → Model** chooses what **Run Segmentation** calls:

| Model | Sends | Result file (next to the CT) |
|---|---|---|
| nnU-Net tumor (custom), port 8104 | CT + PET | `<CT>_Segmentation_nnUNet.nii.gz` — becomes the session's lesion segmentation |
| TotalSegmentator (organs), port 8105 | CT | `<CT>_organ.nii.gz` — organ labels, display only |
| Other… | CT + PET | `<CT>_Segmentation_<typed name>.nii.gz` (an nnU-Net `<Trainer>__<Plans>__<config>` name keeps only `<Trainer>`) |

Picking a preset fills in that engine's default port. Running a model overwrites its own result file. When `<CT>_organ.nii.gz` exists, the app loads it as the **Organ Mask** layer, hidden by default: turn on **View tab → Zoom & Mask → Show Organ Mask** to see it (opacity next to it). It is never edited and does not change the lesion values. Any other segmentation is opened with **Load Segmentation** and becomes the session's lesion segmentation. A loaded segmentation on another voxel grid than the image in view is resampled onto it (nearest neighbour) and written back over its own file; only an AI run writes a separate file.

### Lesion ids

A lesion segmentation is either **binary** (0/1, what the AI models return) or **labelled** (int16, each voxel holds its lesion id).

- **Binary:** every 26-connected region is one lesion, numbered 1..N from head to feet. The report and the lesion table use these numbers.
- **Labelled:** a lesion is every voxel with one id, and its id is the mask value (gaps allowed).
- **Give lesion ids** (Segmentation tab) numbers the mask from scratch: binarise, connected regions, 1..N head → feet, the same numbers a binary mask is reported with. The file is saved at once as int16.
- **Lesion Label** (Segmentation tab) selects the id that every tool below it edits: the brush paints it, the erase brush removes only it, ROI thresholding merges into it.
  - **+ Another** creates a new id (one more than the largest) and selects it, to draw a lesion the current ids miss. On a binary mask it first offers to give the lesion ids. An id that is never drawn disappears at the next save.
  - With **Erase** selected, a **double-click** removes the whole island (connected region) of the selected lesion under the cursor. **Undo** takes back the last stroke or island. This replaces the old Eraser tab.
  - **Ctrl+Z / Ctrl+Shift+Z** undo / redo the last lesion or ROI edit while a brush tool is active, in whichever view you press them; every view updates.
  - Painting over another lesion asks whether it is the same lesion: **Yes** merges it into the selected id, **No** keeps it and paints only background.
- A new AI run writes a binary mask again; give the ids again if needed.

### Mask display

**View tab → Zoom & Mask** sets the look of the lesion mask and the ROI mask separately: **Filled** or **Contour**, **Smooth edges** on or off, and the contour width. The lesion mask starts as a smooth fill. The ROI starts as a smooth yellow outline at full opacity, so the PET uptake inside it stays visible while you draw and threshold. These settings change only how the mask looks in the 2D views. The mask itself, the brush and the lesion values are unchanged, and the 3D view always shows the plain mask.

### Building a release

GitHub Actions (`.github/workflows/build-installers.yml`) builds the Windows installer on a Windows runner and the `.deb` on Ubuntu 22.04, then publishes both in one Release:

```bash
git tag v1.0.0 && git push origin v1.0.0   # builds and publishes a Release with the .exe and the .deb
```

**Actions → Build installers → Run workflow** builds test packages (downloadable from the run's artifacts) without publishing. To build yourself: `pwsh packaging/build_windows.ps1 -Version 1.0.0` on Windows (needs `uv`; installs Inno Setup through Chocolatey if missing), or `bash packaging/build_linux.sh 1.0.0` on Ubuntu (needs `uv` and `dpkg-deb`).

---

## Installation & Setup (from source)

See [README_SETUP.md](README_SETUP.md) for full GPU driver and Docker setup instructions.

To run the AI engine efficiently, an **NVIDIA GPU is highly recommended**.

### Quick Start (Linux)

```bash
# On Linux
./start.sh

# On Windows
.\start.bat
```

The script will automatically:
1. Load environment variables from `.env`.
2. Build the Docker image for the nnU-Net engine (weights must be present — see above).
3. Start the container with GPU passthrough enabled.
4. Launch the PyQt6 GUI.

---

## Project Structure

```text
PETCTApp_Monolith/
├── src/                          # Main PyQt app (GUI, core logic, database)
├── AI_engines/
│   ├── engine_nnunet_old_ver/    # Dockerized nnU-Net backend (FastAPI, port 8104)
│   │   ├── weights/              # Model weights (not tracked in git — see above)
│   │   ├── src/                  # Engine source code
│   │   ├── main.py               # FastAPI app
│   │   └── Dockerfile
│   └── engine_totalseg/          # Dockerized TotalSegmentator backend (FastAPI, port 8105)
├── packaging/                    # Installers: PyInstaller spec, Inno Setup script, Windows + Linux build scripts
├── storage/                      # Default data folder when run from source (petct.db)
├── tests/                        # Test suite
├── start.sh / start.bat          # Launchers (build Docker + run GUI)
└── pyproject.toml                # Python dependencies (managed by uv)
```
