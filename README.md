# FlowNetCliffordPytorch

![schematic](schematic.png)

PyTorch implementation of **ClifFlowNet**: a modification of FlowNet [(arxiv.org/abs/1504.06852)](https://arxiv.org/abs/1504.06852) model for optical flow estimation with **Clifford neural layers** [(arxiv.org/abs/2209.04934)](https://arxiv.org/abs/2209.04934) ([microsoft/cliffordlayers](https://github.com/microsoft/cliffordlayers)). Training code is adapted from [FlowNetPytorch](https://github.com/ClementPinard/FlowNetPytorch) (Clement Pinard).

The **GitHub repository** contains training/evaluation code and Jupyter notebooks (ablations, MPI-Sintel Final **input-blade stress tests**, Wilcoxon analysis). It does **not** include trained weights, LaTeX sources, or figure assets—those are kept locally / distributed separately (see below).

**Endpoint error (EPE) results:**
| Dataset | FlowNetS | FlowNetC | Our best |
|----------|---------|---------|---------|
|FlyingChairs|2.53|2.39|**1.89**|
|KITTI|8.08|8.14|**6.55**|
|Sintel Clean|7.32|7.39|**6.02**|
|Sintel Final|5.91|6.19|**5.29**|

## Datasets

Training is supported on:

- [**Flying Chairs**](https://lmb.informatik.uni-freiburg.de/resources/datasets/FlyingChairs.en.html)
- [**KITTI**](https://cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=flow)
- [**MPI-Sintel Clean**](http://sintel.is.tue.mpg.de/)
- [**MPI-Sintel Final**](http://sintel.is.tue.mpg.de/)

Set paths in the dataset loaders / notebooks (default layout: `./Sintel/training/`, split files under `./Sintel/`).

## Clifford input (`dataset/utils.py`)

`compute_clifford_input` builds a 4-blade multivector from one RGB frame:

| Blade | Content |
|-------|---------|
| 0 | Per-channel intensity (scalar) |
| 1 | Sobel (partial_x) per channel (vector) |
| 2 | Sobel (partial_y) per channel (vector) |
| 3 | Pseudoscalar: magnitude, Laplacian, zeros, **helicity**, or **multiplicative helicity** |

Optical flow is read from blades 1 and 2 of the network output.

**Blade noise ablation:** `random_blades` (or deprecated `random_blade`) replaces selected blades \(\{1,2,3\}\) with independent normalized Gaussian noise during training and validation—used to test whether the model uses structured geometry in each blade.

## Models

| Architecture | Role |
|--------------|------|
| **FlowNetS** / **FlowNetC** | Vanilla baselines |
| **FlowNetSS1** / **FlowNetCS** | Smaller nets for fair param count vs. Clifford variants |
| **ClifFlowNet** variants | Same backbones with `clifford=True` and signature `g` |

Clifford transposed convolution is implemented as per-blade upsampling + Clifford `Conv2d`. The Clifford correlation layer applies standard correlation per blade, then concatenates.

Configure dataset, blade encoding, signature, and `random_blades` in **`config.py`**, then run **`main.py`**.

## Quick start (training)

1. Install PyTorch, `cliffordlayers`, and project dependencies (`thop` optional, for FLOPs in `evaluation_metrics.py`).
2. Edit **`config.py`**: `DATASET`, `ARCHITECTURE`, `USE_HELICITY` / `USE_LAPLACIAN` / `LAST_BLADE_ZEROS` / `MULT_HELICITY`, `g`, `RANDOM_BLADES`, etc.
3. Run:

```bash
python main.py
```

Checkpoints are written under timestamped run folders. For notebook evaluation, create a local **`models_checkpoints/`** directory and place `.pth.tar` files there (this folder is **not** in the repo—see [Checkpoints](#checkpoints)).

### MPI-Sintel Final experiments (CLI)

**`run_sintel_experiment.py`** trains ClifFlowNetSS1 + helicity on Sintel Final with CLI flags (sets `config` then runs `main.py`):

```bash
# Helicity baseline, Cl(2,0)-style g = (1, 1)
python run_sintel_experiment.py --name helicity_baseline --g 1 1

# Signature Cl(0,2)
python run_sintel_experiment.py --name helicity_cl02 --g -1 -1

# Blade noise stress tests (blades 1=∂x, 2=∂y, 3=pseudoscalar/helicity)
python run_sintel_experiment.py --name rand_blade1 --g 1 1 --random-blade 1
python run_sintel_experiment.py --name rand_blades_12 --g 1 1 --random-blades 1 2
python run_sintel_experiment.py --name rand_blades_123 --g 1 1 --random-blades 1 2 3
```

**`sintel_inline_train.py`** exposes `run_sintel_final_experiment(...)` for the same setup inside Jupyter (used by `sintel_signature_blade_experiments*.ipynb`).

After training, copy the best checkpoint into your local `models_checkpoints/` folder, e.g.:

`models_checkpoints/model_best_sintel_final_flownetss1_clifford_<experiment_tag>.pth.tar`

Pretrained weights from the paper experiments are attached to the repository’s **GitHub Releases** page (not committed to git).

## Notebooks

| Notebook | Purpose |
|----------|---------|
| **`ablation_experiments.ipynb`** | Compute parity (params / FLOPs / runtime) and ablation EPE tables; Wilcoxon vs. vanilla FlowNet |
| **`sintel_signature_blade_experiments.ipynb`** | First Sintel Final stress sweep: \(Cl(0,2)\), single-blade noise |
| **`sintel_signature_blade_experiments_new.ipynb`** | Second sweep: pairs and triple of noisy blades; extended Wilcoxon |
| **`sintel_final_clifford_pairwise_wilcoxon.ipynb`** | Paired Wilcoxon **between** Clifford variants on Sintel Final (Mag vs Lapl, Cl(1,1), Corr, Helicity, MultHelicity) |
| **`visualization_notebook.ipynb`** | Qualitative flow / blade figures |
| **`FlowNets_results.ipynb`**, **`FlowNet_Clifford_results.ipynb`** | Earlier result summaries |

**`sintel_experiment_utils.py`** — helpers for notebooks: `prepare_input_clifford`, `run_epe_list_per_batch`. When the dataloader already returns Clifford tensors (`add_blades=True`), evaluation uses `torch.cat` on batch inputs (same as `main.py` validate)—do not call `prepare_input_clifford` twice.

**`evaluation_metrics.py`** — parameter count, FLOPs (`pip install thop`), inference time, validation EPE.

## Paper and thesis (local only — not on GitHub)

The following are **not** pushed to the public repo (text/PDF build tree stays local or on Overleaf):

| File / folder | Description |
|---------------|-------------|
| **`clif_flow_net_overleaf.txt`** | AAAI-style article source |
| **`clif_flow_net_thesis.tex`** | Diploma thesis (single column, HSE title page, TOC) |
| **`references.bib`** | Bibliography |
| **`figures/`** | Plots for the PDF |
| **`helicity_idea.txt`** | Notes |

Compile with `pdflatex` + `bibtex` if you have these files locally.

## Best validation EPE (full val sets)

Summary from the main training runs (see tables in the paper/thesis for ablation subsamples and significance tests).

**Flying Chairs:** FlowNetS 2.53, FlowNetC 2.39, ClifFlowNetSS1 Mag 2.31, **ClifFlowNetCS 1.89**, ClifFlowNetSS1 Helicity 2.32  

**KITTI:** FlowNetS 8.08, FlowNetC 8.14, ClifFlowNetSS1 Mag 7.01, **ClifFlowNetCS 6.55**, Helicity 7.89, Mult. Helicity 8.09, Laplacian 7.54, Zeros 7.51, Cl(1,1) 8.06  

**Sintel Clean:** FlowNetS 7.32, FlowNetC 7.39, **ClifFlowNetCS 6.02**, ClifFlowNetSS1 Mag 6.55, Helicity 6.37, Mult. Helicity 6.39, Laplacian 6.58, Zeros 6.63, Cl(1,1) 6.66  

**Sintel Final:** FlowNetS 5.91, FlowNetC 6.19, **ClifFlowNetSS1 Helicity 5.29**, ClifFlowNetCS 5.43, Mag 5.55, Laplacian 5.71, Zeros 5.55, Cl(1,1) 5.51, Mult. Helicity 5.39  

On Sintel Final, paired Wilcoxon on 50 fixed validation batches shows Helicity and several other Clifford encodings significantly beat Magnitude; see `sintel_final_clifford_pairwise_wilcoxon.ipynb` and thesis Table on intra-Clifford comparisons.

**Blade stress test (Sintel Final, helicity baseline):** randomizing any one of blades 1–3 or switching to \(Cl(0,2)\) significantly hurts EPE vs. full helicity input; multi-blade noise protocols are in `sintel_signature_blade_experiments_new.ipynb`.

## Checkpoints

**There is no `models_checkpoints/` directory in the git repository.** Checkpoint files are too large for normal GitHub file upload; all trained `.pth.tar` weights are published as **GitHub Release** assets instead.

1. Open **Releases** on the project’s GitHub page and download the archives you need.
2. Create a local folder `models_checkpoints/` next to the notebooks.
3. Unpack or copy checkpoints into that folder using the filenames expected by the notebooks (e.g. `model_best_sintel_final_flownetss1_clifford_helicity.pth.tar`).

Models were saved on CUDA with `DataParallel`; load with CUDA and the same architecture flags as in `main.py` / `config.py`.

Example local layout after downloading from a release:

```
models_checkpoints/          # you create this; not tracked by git
  model_best_sintel_final_flownetss1_clifford_magnitude.pth.tar
  model_best_sintel_final_flownetss1_clifford_helicity.pth.tar
  model_best_sintel_final_flownetcs_clifford.pth.tar
  ...
```

## Project layout

**On GitHub (typical clone):**

```
config.py, main.py
run_sintel_experiment.py
sintel_inline_train.py
sintel_experiment_utils.py
evaluation_metrics.py
dataset/
models/
*_experiments*.ipynb
ablation_experiments.ipynb
visualization_notebook.ipynb
...
```

**Local / release assets (not in git):**

```
models_checkpoints/             # download from GitHub Releases
```

## Citation

If you use this code, please cite the FlowNet and Clifford Layers papers linked above and your thesis/report as appropriate.
