import torch
from models import FlowNetS, FlowNetC, FlowNetSS1, FlowNetCS


# util variables
split_seed = 123456789
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# dataset config
DATASET = 'sintel_final' # 'KITTY' 'chairs' 'sintel_clean' 'sintel_final'
DIV_FLOW = 20 # value by which flow will be divided. Original value is 20 but 1 with batchNorm gives good results
do_transforms = True
crop_size = (320, 896) # (384, 1024) - full pic sintel/crop (320, 896), 
                        # (370, 1224) - full pic KITTY/crop (320, 912), 
                        # (384, 512) - full pic chairs/crop (320, 448)
ADD_BLADES = True
USE_LAPLACIAN = False
LAST_BLADE_ZEROS = False
USE_HELICITY = False
MULT_HELICITY = False
# Replace selected non-scalar blades (1=∂x, 2=∂y, 3=pseudoscalar) with normalized Gaussian noise; None = off
# RANDOM_BLADES: None, or a list like [1], [1, 2], [1, 2, 3]. RANDOM_BLADE (single int) is deprecated.
RANDOM_BLADES = None
RANDOM_BLADE = None
g = [1, 1]

# loaders config
BATCH_SIZE = 16
WORKERS = 32

# train params
EPOCH_SIZE = 0 # means we want full epoch
MULTISCALE_WEIGHTS = [0.005, 0.01, 0.02, 0.08, 0.32] # training weight for each scale, from highest resolution (flow2) to lowest (flow6)
PRINT_FREQ = 32 # 100 chairs 2 kitty 8 sintel for bs = 64
BEST_EPE = -1
START_EPOCH = 0
N_ITER = 0  # set in main.py after train_data is created
ARCHITECTURE = 'flownetss1_clifford'
solver = 'adam'
epochs = 300
lr = 0.0001
pretrained_path = None
bias_decay = 0
weight_decay = 4e-4
momentum = 0.9
beta = 0.999
milestones = [162, 192, 222] # on this epochs lr is devided by 2
evaluate = False
models_dict = {'flownets': FlowNetS, 'flownetc': FlowNetC, 'flownets_clifford': FlowNetS, 
               'flownetc_clifford': FlowNetC, 'flownetcs_clifford': FlowNetCS, 'flownetss1_clifford': FlowNetSS1}