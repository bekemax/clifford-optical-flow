# FlowNetCliffordPytorch

This is an original PyTorch implementation of Clifford Optical Flow.

The main idea was to implement [FlowNet](https://arxiv.org/pdf/1504.06852v2) models for predicting optical flow, but using [Clifford Neural Layers](https://arxiv.org/pdf/2209.04934). Code of Clifford layers could be found [here](https://github.com/microsoft/cliffordlayers/tree/main).

The code was inspired from [FlowNetPytorch implementation](https://github.com/ClementPinard/FlowNetPytorch) by [ClementPinard](https://github.com/ClementPinard).

The code provides the ability to train on one of four datasets (with data augmentation):
 - [**Flying Chairs**](https://lmb.informatik.uni-freiburg.de/resources/datasets/FlyingChairs.en.html)
 - [**KITTI**](https://cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=flow)
 - [**Sintel Clean**](http://sintel.is.tue.mpg.de/)
 - [**Sintel Final**](http://sintel.is.tue.mpg.de/)

## Data Design:

One of the main tasks was the correct preparation of data; function *compute_clifford_input* from dataset/utils.py provides a solution how to construct an element of a 4-dimensional Clifford algebra from a single RGB image. The first component is a scalar - intensity of each colour channel. The second and third dimensions are components of gradients of each colour channel (thus they are vectors) and are computed using [Sobel operators](https://en.wikipedia.org/wiki/Sobel_operator). Fourth dimension is a bivector and was computed in different ways: magnitude approach, [laplacian](https://en.wikipedia.org/wiki/Discrete_Laplace_operator), zeros, [helicity](https://en.wikipedia.org/wiki/Hydrodynamical_helicity) and multiplication helicity (convolving with kernel \[\[+1,-1\],\[-1,+1\]\] is simple helicity and is given by $(f_{i-1,j-1} + f_{i,j}) - (f_{i,j-1} + f_{i-1,j})$, while multiplication version is given by $$(f_{i-1,j-1} f_{i,j}) - (f_{i,j-1} f_{i-1,j})$$).

The prediction of optical flow in this case contains in 2nd and 3rd blades.

## Model architectures:

- **FlowNetS**
  - Simple Flow Net from original paper by [Alexey Dosovitskiy](http://lmb.informatik.uni-freiburg.de/people/dosovits/) et al.
  - Added clifford flag and signature g.
  - Flag *small* was used to decrease number of parameters since Clifford layers increase the number of parameters by 4 times (but it doesnt actually decrease in sufficient quantity)
- **FlowNetSS1**
  - Actually small version of FlowNetS.
  - Clifford model consists of the same number of parameters as FlowNetS.
- **FlowNetC**
  - Correlation version of FlowNet from original paper.
  - Added clifford flag and signature g.
- **FlowNetCS**
  - Small version of FlowNetC.
  - Clifford model consists of the same number of parameters as FlowNetC.
 
Clifford layers code does not support the Clifford ConvTranspose2d analogue, so it was decided to use blade-wise Upsample and then Clifford Conv2d. The same idea was used to design Clifford correlation layer - apply correlation function to each blade separately and then concatenate the results.

## Trained pipelines:

All models are designed such way that they consists of the same number of parameters.

- **Chairs**
  - FlowNetS (EPE 2.53)
  - FlowNetC (EPE 2.39)
  - FlowNetSS1 Clifford Magnitude *(EPE 2.30)*
  - FlowNetCS Clifford Magnitude **(EPE 1.89)**
  - FlowNetSS1 Clifford Helicity (EPE 2.32)
- **KITTI**
  - FlowNetS (EPE 8.08)
  - FlowNetC (EPE 8.14)
  - FlowNetSS1 Clifford Magnitude *(EPE 7.01)*
  - FlowNetSS1 Clifford Laplacian (EPE 7.54)
  - FlowNetSS1 Clifford Zeros (EPE 7.51)
  - FlowNetSS1 Clifford Cl(1,1) (EPE 8.06)
  - FlowNetCS Clifford Magnitude **(EPE 6.55)**
  - FlowNetSS1 Clifford Helicity (EPE 7.89)
  - FlowNetSS1 Clifford Mult Helicity (EPE 8.09)
- **Sintel_clean**
  - FlowNetS (EPE 7.32)
  - FlowNetC (EPE 7.39)
  - FlowNetSS1 Clifford Magnitude (EPE 6.54)
  - FlowNetSS1 Clifford Laplacian (EPE 6.58)
  - FlowNetSS1 Clifford Zeros (EPE 6.63)
  - FlowNetSS1 Clifford Cl(1,1) (EPE 6.66)
  - FlowNetCS Clifford Magnitude **(EPE 6.02)**
  - FlowNetSS1 Clifford Helicity *(EPE 6.37)*
  - FlowNetSS1 Clifford Mult Helicity (EPE 6.39)
- **Sintel_final**
  - FlowNetS (EPE 5.91)
  - FlowNetC (EPE 6.19)
  - FlowNetSS1 Clifford Magnitude (EPE 5.55)
  - FlowNetSS1 Clifford Laplacian (EPE 5.71)
  - FlowNetSS1 Clifford Zeros (EPE 5.55)
  - FlowNetSS1 Clifford Cl(1,1) (EPE 5.51)
  - FlowNetCS Clifford Magnitude (EPE 5.43)
  - FlowNetSS1 Clifford Helicity **(EPE 5.29)**
  - FlowNetSS1 Clifford Mult Helicity (EPE 5.39)

## Trained models

Best checkpoints from all experiments could be found in Releases of this repository.

Note that all models were saved on cuda and parallelized. If you want to load them - use cuda and code from main.py.

## Additional evaluation (compute-parity and ablations)

- **`evaluation_metrics.py`** — helpers for parameter count, FLOPs (via [thop](https://github.com/ultralytics/thop)), inference runtime, and validation EPE.
- **`ablation_experiments.ipynb`** — builds a compute-parity table (params / FLOPs / runtime) for all architectures and runs ablation EPE over variants (blade encoding, signature). Saves tables to `tables/compute_parity.csv` and `tables/ablation_epe.csv`. Install `thop` for FLOPs: `pip install thop`.
