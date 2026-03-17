"""
Evaluation metrics for ClifFlowNet: parameter count, FLOPs, runtime, and validation EPE.
Used by ablation_experiments.ipynb to build compute-parity and ablation tables.
"""
from __future__ import division

import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from thop import profile
    THOP_AVAILABLE = True
except ImportError:
    THOP_AVAILABLE = False
    # pip install thop  # or: pip install ultralytics-thop


def count_parameters(model: nn.Module) -> int:
    """Total number of parameters (trainable + non-trainable)."""
    return sum(p.numel() for p in model.parameters())


def count_parameters_readable(model: nn.Module) -> str:
    """Human-readable string, e.g. '38.6M'."""
    n = count_parameters(model)
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(n)


def estimate_flops(
    model: nn.Module,
    sample_input: torch.Tensor,
    device: torch.device,
) -> Optional[float]:
    """
    Estimate FLOPs (floating-point operations) for one forward pass.
    Uses thop if available; returns None for unsupported models (e.g. with Clifford layers).
    """
    if not THOP_AVAILABLE:
        return None
    model = model.to(device)
    model.eval()
    sample_input = sample_input.to(device)
    try:
        with torch.no_grad():
            macs, _ = profile(model, inputs=(sample_input,), verbose=False)
        # 1 MAC ≈ 2 FLOPs for multiply-add
        return float(2 * macs)
    except Exception:
        return None


def measure_inference_time(
    model: nn.Module,
    sample_input: torch.Tensor,
    device: torch.device,
    warmup: int = 20,
    repeat: int = 100,
) -> Tuple[float, float]:
    """
    Measure mean and std of inference time in milliseconds.
    Uses CUDA sync if available for accurate GPU timing.
    """
    model = model.to(device).eval()
    sample_input = sample_input.to(device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(sample_input)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(repeat):
            start = time.perf_counter()
            _ = model(sample_input)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
    import numpy as np
    return float(np.mean(times)), float(np.std(times))


def build_sample_input(
    batch_size: int,
    clifford: bool,
    height: int = 384,
    width: int = 512,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Build a dummy input as used by the model:
    - Vanilla: (B, 6, H, W) — concat of two RGB frames.
    - Clifford: (B, 6, H, W, 4) — two frames, each (3, H, W, 4) blades, concat on channel dim -> (B, 6, H, W, 4).
    Actually for FlowNet the concat is [frame1, frame2] so vanilla is (B, 6, H, W). For Clifford each frame
    is (3, H, W, 4), concat gives (6, H, W, 4). So input shape (B, 6, H, W, 4).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if clifford:
        x = torch.randn(batch_size, 6, height, width, 4, device=device)
    else:
        x = torch.randn(batch_size, 6, height, width, device=device)
    return x


def run_validation_epe(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    div_flow: float,
    clifford: bool,
    prepare_input_fn,
    max_batches: Optional[int] = None,
    sparse: bool = False,
) -> float:
    """
    Compute mean EPE on validation batches.
    model: eval mode, returns flow (B, 2, H, W) or Clifford output (converted by caller).
    prepare_input_fn: (img1, img2, add_blades, use_helicity, mult_helicity) -> input tensor.
    """
    from multiscaleloss import EPE as EPE_fn

    model = model.to(device).eval()
    total_epe = 0.0
    total_n = 0
    with torch.no_grad():
        for bi, (inputs, target) in enumerate(val_loader):
            if max_batches is not None and bi >= max_batches:
                break
            target = target.to(device)
            img1 = inputs[0].unsqueeze(0).to(device)
            img2 = inputs[1].unsqueeze(0).to(device)
            x = prepare_input_fn(img1, img2, clifford, False, False)
            out = model(x)
            if clifford:
                out = out[..., 1:3].squeeze(1).permute(0, 3, 1, 2)
            if out.size(2) != target.size(2) or out.size(3) != target.size(3):
                out = F.interpolate(out, size=(target.size(2), target.size(3)), mode="bilinear", align_corners=False)
            target_batch = target.unsqueeze(0)
            epe = div_flow * EPE_fn(out, target_batch, sparse=sparse, mean=True)
            n = target.size(0)
            total_epe += epe.item() * n
            total_n += n
    return total_epe / total_n if total_n > 0 else float("nan")


def compute_parity_table(
    model_configs: List[Dict[str, Any]],
    input_height: int = 384,
    input_width: int = 512,
    batch_size: int = 1,
    device: torch.device = None,
) -> List[Dict[str, Any]]:
    """
    For each config in model_configs (each must have 'name', 'model', 'clifford'),
    compute params, FLOPs (if available), and inference time.
    Returns list of dicts with keys: name, params, params_M, flops_G, runtime_ms, runtime_std_ms.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for cfg in model_configs:
        name = cfg["name"]
        model = cfg["model"]
        clifford = cfg.get("clifford", False)
        sample = build_sample_input(batch_size, clifford, input_height, input_width, device)
        params = count_parameters(model)
        flops = estimate_flops(model, sample, device)
        mean_ms, std_ms = measure_inference_time(model, sample, device)
        rows.append({
            "name": name,
            "params": params,
            "params_M": round(params / 1e6, 2),
            "flops_G": round(flops / 1e9, 2) if flops is not None else None,
            "runtime_ms": round(mean_ms, 2),
            "runtime_std_ms": round(std_ms, 2),
        })
    return rows
