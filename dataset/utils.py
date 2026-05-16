import numpy as np
import torch
import torch.nn.functional as F

def split2list(images, split, split_save_path, default_split=0.9):
    if isinstance(split, str):
        with open(split) as f:
            split_values = [x.strip() == "1" for x in f.readlines()]
        assert len(images) == len(split_values)
    elif split is None:
        split_values = np.random.uniform(0, 1, len(images)) < default_split
    else:
        try:
            split = float(split)
        except TypeError:
            print("Invalid Split value, it must be either a filepath or a float")
            raise
        split_values = np.random.uniform(0, 1, len(images)) < split
    if split_save_path is not None:
        with open(split_save_path, "w") as f:
            f.write("\n".join(map(lambda x: str(int(x)), split_values)))
    train_samples = [sample for sample, split in zip(images, split_values) if split]
    test_samples = [sample for sample, split in zip(images, split_values) if not split]
    return train_samples, test_samples


def coerce_random_blade_indices(random_blade=None, random_blades=None):
    """
    Normalize random-blade spec for non-scalar blades 1 (∂x), 2 (∂y), 3 (pseudoscalar).
    Returns None, or a sorted list of unique indices in {1, 2, 3}.
    ``random_blade`` (single int) is kept for backward compatibility.
    """
    if random_blades is not None:
        if isinstance(random_blades, int):
            indices = [random_blades]
        else:
            indices = list(random_blades)
    elif random_blade is not None:
        indices = [random_blade] if isinstance(random_blade, int) else list(random_blade)
    else:
        return None
    if not indices:
        return None
    for b in indices:
        if b not in (1, 2, 3):
            raise ValueError(f"Blade index must be 1, 2, or 3, got {b}")
    if len(set(indices)) != len(indices):
        raise ValueError(f"Duplicate blade indices: {indices}")
    return sorted(indices)


def _spatial_align_to_image(blade, image):
    """Crop or zero-pad blade (C, h, w) to match image spatial size (H, W)."""
    H, W = int(image.shape[1]), int(image.shape[2])
    h, w = int(blade.shape[1]), int(blade.shape[2])
    if h == H and w == W:
        return blade
    if h > H or w > W:
        blade = blade[:, :H, :W]
    h2, w2 = blade.shape[1], blade.shape[2]
    if h2 < H or w2 < W:
        pad_h = H - h2
        pad_w = W - w2
        blade = F.pad(blade, (0, pad_w, 0, pad_h))
    return blade


def compute_clifford_input(
    image,
    use_laplacian=False,
    last_blade_zeros=False,
    use_helicity=False,
    mult_helicity=False,
    random_blade=None,
    random_blades=None,
):
    image_batched = image.unsqueeze(0)  # Shape: (1, 3, H, W)
    dev = image_batched.device

    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=dev)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=dev)
    sobel_x = sobel_x.repeat(3, 1, 1, 1)  # Shape: (3, 1, 3, 3)
    sobel_y = sobel_y.repeat(3, 1, 1, 1)  # Shape: (3, 1, 3, 3)

    grads_x = F.conv2d(image_batched, sobel_x, padding=1, groups=3).squeeze(0)  # Shape: (3, H, W)
    grads_y = F.conv2d(image_batched, sobel_y, padding=1, groups=3).squeeze(0)  # Shape: (3, H, W)
    grads_x = grads_x / torch.abs(grads_x).max()
    grads_y = grads_y / torch.abs(grads_y).max()
    
    if not use_laplacian and not use_helicity and not mult_helicity:
        grad_mag = torch.sqrt(grads_x**2 + grads_y**2)
        blade3 = grad_mag
    elif use_laplacian:
        laplacian_kernel = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=dev)
        laplacian_kernel = laplacian_kernel.repeat(3, 1, 1, 1)  # Shape: (3, 1, 3, 3)
        laplacian = F.conv2d(image_batched, laplacian_kernel, padding=1, groups=3).squeeze(0) # Shape: (3, H, W)
        blade3 = laplacian
    elif use_helicity:
        helicity_kernel = torch.tensor([[1, -1], [-1, 1]], dtype=torch.float32, device=dev)
        helicity_kernel = helicity_kernel.repeat(3, 1, 1, 1)  # Shape: (3, 1, 2, 2)
        helicity = F.conv2d(image_batched, helicity_kernel, padding=1, groups=3).squeeze(0)  # (3, H, W)
        blade3 = helicity
    elif mult_helicity:
        f_SW = image
        
        f_NE = torch.zeros_like(image)
        f_NE[:,:-1,:-1] = image[:,1:,1:]
        
        f_NW = torch.zeros_like(image)
        f_NW[:,:,:-1] = image[:,:,1:]
        
        f_SE = torch.zeros_like(image)
        f_SE[:,:-1,:] = image[:,1:,:]
        
        blade3 = (f_NW * f_SE) - (f_NE * f_SW)

    # Helicity uses 2x2 conv; output can be (H+1,W+1) vs Sobel/image (H,W). Align before stack.
    blade3 = _spatial_align_to_image(blade3, image)

    blade3 = blade3 / torch.abs(blade3).max()
    if last_blade_zeros:
        blade3 *= 0

    # Stack blades: [Intensity, d/dx, d/dy, pseudoscalar / magnitude]
    blades = [
        image,
        grads_x,
        grads_y,
        blade3,
    ]
    to_randomize = coerce_random_blade_indices(random_blade, random_blades)
    if to_randomize:
        for idx in to_randomize:
            noise = torch.randn_like(blades[idx])
            m = torch.abs(noise).max()
            blades[idx] = noise / m if m > 0 else noise

    clifford_input = torch.stack(blades, dim=-1)  # (3, H, W, 4)

    return clifford_input