from tqdm import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torchvision
import torchvision.transforms as transforms
import argparse
import os
import time
import torch.nn.functional as F
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import datetime
from torch.utils.tensorboard import SummaryWriter
from flow_transforms import (
    Compose,
    ArrayToTensor,
    RandomCrop,
    RandomVerticalFlip,
    RandomHorizontalFlip,
    RandomTranslate,
    RandomRotate,
)
import models
from models import FlowNetS, FlowNetC, FlowNetSS1, FlowNetCS
from dataset.flyingchairs import flying_chairs
from dataset.KITTI import KITTI_noc
from dataset.mpisintel import mpi_sintel_clean, mpi_sintel_final
from multiscaleloss import multiscaleEPE, realEPE
from utils import flow2rgb, AverageMeter, save_checkpoint, StepLRWithWarmup
import config


# Set params from config
split_seed = config.split_seed
device = config.device
DATASET = config.DATASET
DIV_FLOW = config.DIV_FLOW
do_transforms = config.do_transforms
crop_size = config.crop_size
ADD_BLADES = config.ADD_BLADES
USE_LAPLACIAN = config.USE_LAPLACIAN
LAST_BLADE_ZEROS = config.LAST_BLADE_ZEROS
USE_HELICITY = config.USE_HELICITY
MULT_HELICITY = config.MULT_HELICITY
RANDOM_BLADES = getattr(config, "RANDOM_BLADES", None)
if RANDOM_BLADES is None and getattr(config, "RANDOM_BLADE", None) is not None:
    RANDOM_BLADES = [config.RANDOM_BLADE]
BATCH_SIZE = config.BATCH_SIZE
WORKERS = config.WORKERS
EPOCH_SIZE = config.EPOCH_SIZE
MULTISCALE_WEIGHTS = config.MULTISCALE_WEIGHTS
PRINT_FREQ = config.PRINT_FREQ
BEST_EPE = config.BEST_EPE
START_EPOCH = config.START_EPOCH
N_ITER = config.N_ITER
ARCHITECTURE = config.ARCHITECTURE
solver = config.solver
epochs = config.epochs
lr = config.lr
pretrained_path = config.pretrained_path
bias_decay = config.bias_decay
weight_decay = config.weight_decay
momentum = config.momentum
beta = config.beta
milestones = config.milestones
evaluate = config.evaluate
models_dict = config.models_dict


if split_seed is not None:
    np.random.seed(split_seed)


# Prepare transforms
input_transform = None
target_transform = None
co_transform = None
if do_transforms:
    input_transform = transforms.Compose(
        [
            ArrayToTensor(),
            transforms.Normalize(mean=[0, 0, 0], std=[255, 255, 255]),
            transforms.Normalize(mean=[0.45, 0.432, 0.411], std=[1, 1, 1]),
        ]
    )
    target_transform = transforms.Compose(
        [
            ArrayToTensor(),
            transforms.Normalize(mean=[0, 0], std=[DIV_FLOW, DIV_FLOW]),
        ]
    )

    if DATASET == "KITTY":
        SPARSE = True
        co_transform = Compose(
            [
                RandomCrop(crop_size),
                RandomVerticalFlip(),
                RandomHorizontalFlip(),
            ]
        )
    else:
        SPARSE = False
        co_transform = Compose(
            [
                RandomTranslate(10),
                RandomRotate(10, 5),
                RandomCrop(crop_size),
                RandomVerticalFlip(),
                RandomHorizontalFlip(),
            ]
        )


# Prepare dataset
# If you already have the split_path, use this code
# Otherwise set split=0.9 and uncomment split_save_path
if DATASET == 'KITTY':
    SAVE_PATH = 'KITTY/'
    ROOT = './KITTY/training/'
    split_path = './KITTY/split.txt'

    train_data, val_data = KITTI_noc(
        root=ROOT,
        transform=input_transform,
        target_transform=target_transform,
        co_transform=co_transform,
        split=split_path, #0.9,
        #split_save_path=os.path.join(SAVE_PATH, "split.txt"),
        add_blades=ADD_BLADES,
        use_laplacian=USE_LAPLACIAN,
        last_blade_zeros=LAST_BLADE_ZEROS,
        use_helicity=USE_HELICITY,
        mult_helicity=MULT_HELICITY,
        random_blades=RANDOM_BLADES,
    )

if DATASET == 'chairs':
    SAVE_PATH = 'FlyingChairs_release/'
    ROOT = './FlyingChairs_release/data/'
    split_path = './FlyingChairs_release/split.txt'

    train_data, val_data = flying_chairs(
        root=ROOT,
        transform=input_transform,
        target_transform=target_transform,
        co_transform=co_transform,
        split=split_path, #0.9,
        #split_save_path=os.path.join(SAVE_PATH, "split.txt"),
        add_blades=ADD_BLADES,
        use_laplacian=USE_LAPLACIAN,
        last_blade_zeros=LAST_BLADE_ZEROS,
        use_helicity=USE_HELICITY,
        mult_helicity=MULT_HELICITY,
        random_blades=RANDOM_BLADES,
    )
    
if DATASET == 'sintel_clean':
    SAVE_PATH = 'Sintel/'
    ROOT = './Sintel/training/'
    split_path = './Sintel/split_clean.txt'

    train_data, val_data = mpi_sintel_clean(
        root=ROOT,
        transform=input_transform,
        target_transform=target_transform,
        co_transform=co_transform,
        split=split_path, #0.9,
        #split_save_path=os.path.join(SAVE_PATH, "split_clean.txt"),
        add_blades=ADD_BLADES,
        use_laplacian=USE_LAPLACIAN,
        last_blade_zeros=LAST_BLADE_ZEROS,
        use_helicity=USE_HELICITY,
        mult_helicity=MULT_HELICITY,
        random_blades=RANDOM_BLADES,
    )
    
if DATASET == 'sintel_final':
    SAVE_PATH = 'Sintel/'
    ROOT = './Sintel/training/'
    split_path = './Sintel/split_final.txt'

    train_data, val_data = mpi_sintel_final(
        root=ROOT,
        transform=input_transform,
        target_transform=target_transform,
        co_transform=co_transform,
        split=split_path, #0.9,
        #split_save_path=os.path.join(SAVE_PATH, "split_final.txt"),
        add_blades=ADD_BLADES,
        use_laplacian=USE_LAPLACIAN,
        last_blade_zeros=LAST_BLADE_ZEROS,
        use_helicity=USE_HELICITY,
        mult_helicity=MULT_HELICITY,
        random_blades=RANDOM_BLADES,
    )


N_ITER = START_EPOCH * len(train_data)

# Dataloaders
train_loader = torch.utils.data.DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    num_workers=WORKERS,
    pin_memory=True,
    shuffle=True,
)

val_loader = torch.utils.data.DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    num_workers=WORKERS,
    pin_memory=True,
    shuffle=False,
)


# Train one epoch
def train(train_loader, model, optimizer, epoch, train_writer):
    global N_ITER
    
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    flow2_EPEs = AverageMeter()

    epoch_size = (
        len(train_loader)
        if EPOCH_SIZE == 0
        else min(len(train_loader), EPOCH_SIZE)
    )

    # switch to train mode
    model.train()

    end = time.time()

    for i, (input, target) in enumerate(train_loader):
        # measure data loading time
        data_time.update(time.time() - end)
        target = target.to(device)
        input = torch.cat(input, 1).to(device)

        # compute output
        output = model(input)
        if ADD_BLADES:
            
            def convert_clifford_out(output):
                output = output[..., 1:3]
                output = output.squeeze(1)
                output = output.permute(0, 3, 1, 2)
                return output
                
            output = [convert_clifford_out(output[i]) for i in range(len(output))]
        
        if SPARSE:
            # Since Target pooling is not very precise when sparse,
            # take the highest resolution prediction and upsample it instead of downsampling target
            h, w = target.size()[-2:]
            output = [F.interpolate(output[0], (h, w)), *output[1:]]

        loss = multiscaleEPE(
            output, target, weights=MULTISCALE_WEIGHTS, sparse=SPARSE
        )
        flow2_EPE = DIV_FLOW * realEPE(output[0], target, sparse=SPARSE)
        # record loss and EPE
        losses.update(loss.item(), target.size(0))
        train_writer.add_scalar("train_loss", loss.item(), N_ITER)
        flow2_EPEs.update(flow2_EPE.item(), target.size(0))

        # compute gradient and do optimization step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % PRINT_FREQ == 0:
            print(
                "Epoch: [{0}][{1}/{2}]\t Time {3}\t Data {4}\t Loss {5}\t EPE {6}\t LR {7}".format(
                    epoch, i, epoch_size, batch_time, data_time, losses, flow2_EPEs, scheduler.get_last_lr()[0]
                )
            )
        N_ITER += 1
        if i >= epoch_size:
            break

    return losses.avg, flow2_EPEs.avg


# Val one epoch
def validate(val_loader, model, epoch, output_writers):
    batch_time = AverageMeter()
    flow2_EPEs = AverageMeter()

    # switch to evaluate mode
    model.eval()

    end = time.time()
    for i, (input, target) in enumerate(val_loader):
        target = target.to(device)
        input = torch.cat(input, 1).to(device)

        # compute output
        output = model(input)
        if ADD_BLADES:
            output = output[..., 1:3]
            output = output.squeeze(1)
            output = output.permute(0, 3, 1, 2)
        flow2_EPE = DIV_FLOW * realEPE(output, target, sparse=SPARSE)
        # record EPE
        flow2_EPEs.update(flow2_EPE.item(), target.size(0))

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i < len(output_writers):  # log first output of first batches
            if epoch == START_EPOCH:
                mean_values = torch.tensor(
                    [0.45, 0.432, 0.411], dtype=input.dtype
                ).view(3, 1, 1)
                output_writers[i].add_image(
                    "GroundTruth", flow2rgb(DIV_FLOW * target[0], max_value=10), 0
                )
                if not ADD_BLADES:
                    output_writers[i].add_image(
                        "Inputs", (input[0, :3].cpu() + mean_values).clamp(0, 1), 0
                    )
                    output_writers[i].add_image(
                        "Inputs", (input[0, 3:].cpu() + mean_values).clamp(0, 1), 1
                    )
                else:
                    output_writers[i].add_image(
                        "Inputs", (input[0, :3, :, :, 0].cpu() + mean_values).clamp(0, 1), 0
                    )
                    output_writers[i].add_image(
                        "Inputs", (input[0, 3:, :, :, 0].cpu() + mean_values).clamp(0, 1), 1
                    )
            output_writers[i].add_image(
                "FlowNet Outputs",
                flow2rgb(DIV_FLOW * output[0], max_value=10),
                epoch,
            )

        if i % PRINT_FREQ == 0:
            print(
                "Test: [{0}/{1}]\t Time {2}\t EPE {3}".format(
                    i, len(val_loader), batch_time, flow2_EPEs
                )
            )

    print(" * EPE {:.3f}".format(flow2_EPEs.avg))

    return flow2_EPEs.avg


# Train loop
def train_loop(start_epoch, epochs):
    global BEST_EPE
    
    for epoch in tqdm(range(start_epoch, epochs)):
        # train for one epoch
        train_loss, train_EPE = train(
            train_loader, model, optimizer, epoch, train_writer
        )
        scheduler.step()
        train_writer.add_scalar("mean EPE", train_EPE, epoch)

        # evaluate on validation set

        with torch.no_grad():
            EPE = validate(val_loader, model, epoch, output_writers)
        test_writer.add_scalar("mean EPE", EPE, epoch)

        if BEST_EPE < 0:
            BEST_EPE = EPE

        is_best = EPE < BEST_EPE
        BEST_EPE = min(EPE, BEST_EPE)
        save_checkpoint(
            {
                "epoch": epoch + 1,
                "arch": ARCHITECTURE,
                "state_dict": model.module.state_dict(),
                "best_EPE": BEST_EPE,
                "div_flow": DIV_FLOW,
            },
            is_best,
            save_path,
        )


# Save artifacts
save_path = "{},{},{}epochs{},b{},lr{}".format(
    ARCHITECTURE,
    solver,
    epochs,
    ",epochSize" + str(EPOCH_SIZE) if EPOCH_SIZE > 0 else "",
    BATCH_SIZE,
    lr,
)
timestamp = datetime.datetime.now().strftime("%m-%d-%H:%M")
save_path = os.path.join(timestamp, save_path)
save_path = os.path.join(DATASET, save_path)
print("=> will save everything to {}".format(save_path))


if not os.path.exists(save_path):
    os.makedirs(save_path)

train_writer = SummaryWriter(os.path.join(save_path, "train"))
test_writer = SummaryWriter(os.path.join(save_path, "test"))
output_writers = []
for i in range(3):
    output_writers.append(SummaryWriter(os.path.join(save_path, "test", str(i))))


# Configure model
model = models_dict[ARCHITECTURE](clifford=ADD_BLADES, g=config.g).to(device)

if device.type == "cuda":
    model = torch.nn.DataParallel(model).to(device)
    cudnn.benchmark = True

# This code works only for parallelized models, saved on cuda
if pretrained_path:
    network_data = torch.load(pretrained_path)
    ARCHITECTURE = network_data["arch"]
    START_EPOCH = network_data["epoch"]
    N_ITER = START_EPOCH * len(train_data)
    BEST_EPE = network_data["best_EPE"]
    DIV_FLOW = network_data["div_flow"]
    
    model.load_state_dict(network_data['state_dict'])
    print("=> using pre-trained model '{}'".format(ARCHITECTURE))
else:
    network_data = None
    print("=> creating model '{}'".format(ARCHITECTURE))

assert solver in ["adam", "sgd"]
print("=> setting {} solver".format(solver))
if device.type == "cuda":
    param_groups = [
        {"params": model.module.bias_parameters(), "weight_decay": bias_decay},
        {"params": model.module.weight_parameters(), "weight_decay": weight_decay},
    ]
else:
    param_groups = [
        {"params": model.bias_parameters(), "weight_decay": bias_decay},
        {"params": model.weight_parameters(), "weight_decay": weight_decay},
    ]

if device.type == "cuda":
    model = torch.nn.DataParallel(model).to(device)
    cudnn.benchmark = True
    
if ARCHITECTURE == 'flownetc':
    lr /= (2 ** (sum(list(map(lambda x: START_EPOCH >= x, milestones)))))
else:
    lr /= (2 ** (sum(list(map(lambda x: START_EPOCH >= x, milestones)))))

if solver == "adam":
    optimizer = torch.optim.Adam(
        param_groups, lr, betas=(momentum, beta)
    )
elif solver == "sgd":
    optimizer = torch.optim.SGD(param_groups, lr, momentum=momentum)

if evaluate:
    best_EPE = validate(val_loader, model, 0, output_writers)

if ARCHITECTURE == 'flownetc':
    warmup_epochs = 5
    warmup_lr_init = 1e-6
    if START_EPOCH >= warmup_epochs:
        warmup_epochs = 0
        warmup_lr_init = lr
    scheduler = StepLRWithWarmup(optimizer, milestones=milestones, gamma=0.5, 
                                 warmup_epochs=warmup_epochs, warmup_lr_init=warmup_lr_init, min_lr=1e-6, start_epoch=START_EPOCH)
else:
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=milestones, gamma=0.5
    )
    scheduler.last_epoch = START_EPOCH


# Train your model
if __name__ == "__main__":
    train_loop(START_EPOCH, epochs)
