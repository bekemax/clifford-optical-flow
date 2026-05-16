"""
In-notebook / in-process training for Sintel Final + ClifFlowNetSS1 + helicity.
Mirrors main.py logic for this dataset only (no import of main.py side effects).
"""
import datetime
import os
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torch.utils.data
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import torchvision.transforms as transforms

from flow_transforms import (
    Compose,
    ArrayToTensor,
    RandomCrop,
    RandomVerticalFlip,
    RandomHorizontalFlip,
    RandomTranslate,
    RandomRotate,
)
import config
from dataset.mpisintel import mpi_sintel_final
from models import FlowNetSS1
from multiscaleloss import multiscaleEPE, realEPE
from utils import flow2rgb, AverageMeter, save_checkpoint


def run_sintel_final_experiment(
    g,
    random_blade=None,
    random_blades=None,
    experiment_name="exp",
    sintel_root="./Sintel/training/",
    split_path="./Sintel/split_final.txt",
    epochs=None,
    start_epoch=0,
    pretrained_path=None,
    copy_best_to=None,
    num_workers=None,
):
    """
    Train ClifFlowNetSS1 on MPI Sintel Final with helicity blade-3 input.

    Parameters
    ----------
    g : list of 2 floats
        Clifford signature, e.g. [1, 1] or [-1, -1].
    random_blade : int or None
        Deprecated single-blade form; use ``random_blades`` for one or more indices.
    random_blades : list of int or None
        Subset of {1, 2, 3} to replace with normalized noise; None = all meaningful blades.
    experiment_name : str
        Used in TensorBoard / checkpoint folder name.
    copy_best_to : str or None
        If set, copies ``model_best.pth.tar`` to this path after each improvement.

    Returns
    -------
    dict with keys: save_path, best_epe, last_epoch
    """
    if epochs is None:
        epochs = config.epochs
    if num_workers is None:
        num_workers = config.WORKERS

    device = config.device
    div_flow = config.DIV_FLOW
    batch_size = config.BATCH_SIZE
    add_blades = True
    sparse = False
    use_helicity = True
    architecture = "flownetss1_clifford"
    solver = config.solver
    lr_init = config.lr
    bias_decay = config.bias_decay
    weight_decay = config.weight_decay
    momentum = config.momentum
    beta = config.beta
    milestones = config.milestones
    multiscale_weights = config.MULTISCALE_WEIGHTS
    print_freq = config.PRINT_FREQ
    epoch_size = config.EPOCH_SIZE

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
            transforms.Normalize(mean=[0, 0], std=[div_flow, div_flow]),
        ]
    )
    co_transform = Compose(
        [
            RandomTranslate(10),
            RandomRotate(10, 5),
            RandomCrop(config.crop_size),
            RandomVerticalFlip(),
            RandomHorizontalFlip(),
        ]
    )

    train_data, val_data = mpi_sintel_final(
        root=sintel_root,
        transform=input_transform,
        target_transform=target_transform,
        co_transform=co_transform,
        split=split_path,
        add_blades=add_blades,
        use_laplacian=False,
        last_blade_zeros=False,
        use_helicity=use_helicity,
        mult_helicity=False,
        random_blade=random_blade,
        random_blades=random_blades,
    )

    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        shuffle=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_data,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        shuffle=False,
    )

    n_iter = [start_epoch * len(train_data)]

    save_path = "{},{},{}epochs{},b{},lr{}".format(
        architecture,
        solver,
        epochs,
        ",epochSize" + str(epoch_size) if epoch_size > 0 else "",
        batch_size,
        lr_init,
    )
    timestamp = datetime.datetime.now().strftime("%m-%d-%H:%M")
    save_path = os.path.join(timestamp, experiment_name, save_path)
    save_path = os.path.join("sintel_final", save_path)
    os.makedirs(save_path, exist_ok=True)
    print("=> will save everything to {}".format(save_path))

    train_writer = SummaryWriter(os.path.join(save_path, "train"))
    test_writer = SummaryWriter(os.path.join(save_path, "test"))
    output_writers = [
        SummaryWriter(os.path.join(save_path, "test", str(i))) for i in range(3)
    ]

    model = FlowNetSS1(batchNorm=True, clifford=add_blades, g=g).to(device)
    if device.type == "cuda":
        model = torch.nn.DataParallel(model).to(device)
        cudnn.benchmark = True

    best_epe = -1.0
    start_e = start_epoch
    lr = lr_init
    lr /= 2 ** (sum(1 for m in milestones if start_e >= m))

    if config.split_seed is not None:
        np.random.seed(config.split_seed)

    def _state_dict_for_save():
        return model.module.state_dict() if hasattr(model, "module") else model.state_dict()

    if pretrained_path and os.path.isfile(pretrained_path):
        ck = torch.load(pretrained_path, map_location=device)
        state = ck.get("state_dict", ck)
        if next(iter(state.keys())).startswith("module."):
            state = {k.replace("module.", ""): v for k, v in state.items()}
        # Load into the inner module: checkpoints from main.py save state_dict without
        # DataParallel wrapper, while `model` may be DataParallel (expects "module." keys).
        inner = model.module if hasattr(model, "module") else model
        inner.load_state_dict(state, strict=True)
        best_epe = ck.get("best_EPE", -1.0)
        start_e = ck.get("epoch", 0)
        n_iter[0] = start_e * len(train_data)
        print("=> loaded checkpoint from", pretrained_path)

    if solver == "adam":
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
        optimizer = torch.optim.Adam(param_groups, lr, betas=(momentum, beta))
    else:
        raise ValueError("Only adam supported in inline trainer")

    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=milestones, gamma=0.5
    )
    scheduler.last_epoch = start_e

    def convert_clifford_out(output):
        out = output[..., 1:3]
        out = out.squeeze(1)
        out = out.permute(0, 3, 1, 2)
        return out

    def train_epoch(epoch):
        model.train()
        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter()
        flow2_epe = AverageMeter()
        es = len(train_loader) if epoch_size == 0 else min(len(train_loader), epoch_size)
        end = time.time()
        for i, (inp, target) in enumerate(train_loader):
            data_time.update(time.time() - end)
            target = target.to(device)
            inp = torch.cat(inp, 1).to(device)
            output = model(inp)
            output = [convert_clifford_out(output[j]) for j in range(len(output))]
            loss = multiscaleEPE(output, target, weights=multiscale_weights, sparse=sparse)
            epe = div_flow * realEPE(output[0], target, sparse=sparse)
            losses.update(loss.item(), target.size(0))
            train_writer.add_scalar("train_loss", loss.item(), n_iter[0])
            flow2_epe.update(epe.item(), target.size(0))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_time.update(time.time() - end)
            end = time.time()
            if i % print_freq == 0:
                print(
                    "Epoch: [{0}][{1}/{2}]\t Time {3}\t Data {4}\t Loss {5}\t EPE {6}\t LR {7}".format(
                        epoch,
                        i,
                        es,
                        batch_time,
                        data_time,
                        losses,
                        flow2_epe,
                        scheduler.get_last_lr()[0],
                    )
                )
            n_iter[0] += 1
            if i >= es:
                break
        return losses.avg, flow2_epe.avg

    def validate_epoch(epoch):
        model.eval()
        batch_time = AverageMeter()
        flow2_epe = AverageMeter()
        end = time.time()
        with torch.no_grad():
            for i, (inp, target) in enumerate(val_loader):
                target = target.to(device)
                inp = torch.cat(inp, 1).to(device)
                output = model(inp)
                output = output[..., 1:3].squeeze(1).permute(0, 3, 1, 2)
                epe = div_flow * realEPE(output, target, sparse=sparse)
                flow2_epe.update(epe.item(), target.size(0))
                batch_time.update(time.time() - end)
                end = time.time()
                if i < len(output_writers):
                    if epoch == start_e:
                        mean_values = torch.tensor(
                            [0.45, 0.432, 0.411], dtype=inp.dtype, device=inp.device
                        ).view(3, 1, 1)
                        output_writers[i].add_image(
                            "GroundTruth", flow2rgb(div_flow * target[0], max_value=10), 0
                        )
                        output_writers[i].add_image(
                            "Inputs",
                            (inp[0, :3, :, :, 0].cpu() + mean_values.cpu()).clamp(0, 1),
                            0,
                        )
                        output_writers[i].add_image(
                            "Inputs",
                            (inp[0, 3:, :, :, 0].cpu() + mean_values.cpu()).clamp(0, 1),
                            1,
                        )
                    output_writers[i].add_image(
                        "FlowNet Outputs",
                        flow2rgb(div_flow * output[0], max_value=10),
                        epoch,
                    )
                if i % print_freq == 0:
                    print(
                        "Test: [{0}/{1}]\t Time {2}\t EPE {3}".format(
                            i, len(val_loader), batch_time, flow2_epe
                        )
                    )
        print(" * EPE {:.3f}".format(flow2_epe.avg))
        return flow2_epe.avg

    best = best_epe

    for epoch in tqdm(range(start_e, epochs)):
        train_loss, train_epe_m = train_epoch(epoch)
        scheduler.step()
        train_writer.add_scalar("mean EPE", train_epe_m, epoch)
        with torch.no_grad():
            val_epe = validate_epoch(epoch)
        test_writer.add_scalar("mean EPE", val_epe, epoch)
        if best < 0:
            best = val_epe
        is_best = val_epe < best
        best = min(val_epe, best)
        save_checkpoint(
            {
                "epoch": epoch + 1,
                "arch": architecture,
                "state_dict": _state_dict_for_save(),
                "best_EPE": best,
                "div_flow": div_flow,
            },
            is_best,
            save_path,
        )
        if is_best and copy_best_to:
            os.makedirs(os.path.dirname(copy_best_to) or ".", exist_ok=True)
            shutil.copyfile(
                os.path.join(save_path, "model_best.pth.tar"),
                copy_best_to,
            )
            print("=> copied best to", copy_best_to)

    for w in [train_writer, test_writer] + output_writers:
        w.close()

    return {"save_path": save_path, "best_epe": best, "last_epoch": epochs}


def experiment_checkpoint_path(experiment_name):
    """Flat name under models_checkpoints/ for the eval notebook."""
    os.makedirs("models_checkpoints", exist_ok=True)
    return os.path.join(
        "models_checkpoints",
        f"experiment_sintel_final_{experiment_name}.pth.tar",
    )
