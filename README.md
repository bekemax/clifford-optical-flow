# FlowNetCliffordPytorch

This is an original PyTorch implementation of Clifford Optical Flow by Reshin, Gavrilenko and Beketov.

The main idea was to implement [FlowNet](https://arxiv.org/pdf/1504.06852v2) models for predicting optical flow, but using [Clifford Neural Layers](https://arxiv.org/pdf/2209.04934).

The code was inspired from [FlowNetPytorch implementation](https://github.com/ClementPinard/FlowNetPytorch) by [ClementPinard](https://github.com/ClementPinard).

The code provides the ability to train on one of four datasets (with data augmentation):
 - [**Flying Chairs**](https://lmb.informatik.uni-freiburg.de/resources/datasets/FlyingChairs.en.html)
 - [**KITTI**](https://cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=flow)
 - [**Sintel Clean**](http://sintel.is.tue.mpg.de/)
 - [**Sintel Final**](http://sintel.is.tue.mpg.de/)

## Data Design

One of the main tasks was the correct preparation of data; function *compute_clifford_input* provides a solution how to construct an element of a 4-dimensional Clifford algebra from a single RGB image. The first component is a scalar - intensity of each colur channel. The second and third dimensions are components of gradients of each colour channel (thus they are vectors) and are computed using [Sobel operators](https://en.wikipedia.org/wiki/Sobel_operator). Fourth dimension is a bivector and is computed in different ways: magnitude approach, [laplacian](https://en.wikipedia.org/wiki/Discrete_Laplace_operator), zeros or [helicity](https://en.wikipedia.org/wiki/Hydrodynamical_helicity).


Note that all models were saved on cuda and parallelized. If you want to load them - use cuda and code from main.py

Best checkpoints from all experiments could be found in Releases of this repository.
