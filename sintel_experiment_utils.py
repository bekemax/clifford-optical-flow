"""Helpers for sintel_signature_blade_experiments notebook: inputs + evaluation."""
import os
import torch
import torch.nn.functional as F

from dataset.utils import compute_clifford_input
from models import FlowNetSS1


def prepare_input_clifford(
    img1,
    img2,
    img1_is_batched,
    use_helicity=True,
    random_blade=None,
    random_blades=None,
):
    """Build Clifford 6-channel input (two frames × 4 blades) as in training."""
    if img1_is_batched:
        c1 = compute_clifford_input(
            img1[0],
            use_laplacian=False,
            last_blade_zeros=False,
            use_helicity=use_helicity,
            mult_helicity=False,
            random_blade=random_blade,
            random_blades=random_blades,
        )
        c2 = compute_clifford_input(
            img2[0],
            use_laplacian=False,
            last_blade_zeros=False,
            use_helicity=use_helicity,
            mult_helicity=False,
            random_blade=random_blade,
            random_blades=random_blades,
        )
        return torch.cat([c1.unsqueeze(0), c2.unsqueeze(0)], dim=1)
    c1 = compute_clifford_input(
        img1,
        use_laplacian=False,
        last_blade_zeros=False,
        use_helicity=use_helicity,
        mult_helicity=False,
        random_blade=random_blade,
        random_blades=random_blades,
    )
    c2 = compute_clifford_input(
        img2,
        use_laplacian=False,
        last_blade_zeros=False,
        use_helicity=use_helicity,
        mult_helicity=False,
        random_blade=random_blade,
        random_blades=random_blades,
    )
    return torch.cat([c1.unsqueeze(0), c2.unsqueeze(0)], dim=1)


def load_flownetss1_clifford(path, g, device):
    """Load checkpoint from main.py (state_dict may be DataParallel)."""
    if not os.path.isfile(path):
        return None
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("state_dict", ckpt)
    if next(iter(state.keys())).startswith("module."):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    model = FlowNetSS1(batchNorm=True, clifford=True, g=g)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def run_epe_list_per_batch(
    model,
    val_loader,
    device,
    div_flow,
    max_batches=50,
):
    """One EPE value per batch (same convention as main.py validate).

    The loader must match training: ``add_blades=True`` and the same ``random_blades``
    as the checkpoint (set on ``make_val_loader`` / ``mpi_sintel_final``). Inputs are
    already Clifford; this does not call ``compute_clifford_input`` again.
    """
    from multiscaleloss import EPE as EPE_fn

    out = []
    with torch.no_grad():
        for bi, (inputs, target) in enumerate(val_loader):
            if max_batches is not None and bi >= max_batches:
                break
            target = target.to(device)
            # Match main.py validate: val loader with add_blades=True already returns Clifford
            # (B, 3, H, W, 4) per frame; do not call compute_clifford_input again.
            x = torch.cat(inputs, 1).to(device)
            pred = model(x)
            pred = pred[..., 1:3].squeeze(1).permute(0, 3, 1, 2)
            t = target
            while t.dim() > 4:
                t = t.squeeze(0)
            if t.dim() == 3:
                t = t.unsqueeze(0)
            if pred.size(2) != t.size(2) or pred.size(3) != t.size(3):
                pred = F.interpolate(pred, size=(t.size(2), t.size(3)), mode="bilinear", align_corners=False)
            epe = div_flow * EPE_fn(pred, t, sparse=False, mean=True)
            out.append(epe.item())
    return out
