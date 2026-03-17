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


def compute_clifford_input(image, use_laplacian=False, last_blade_zeros=False, use_helicity=False, mult_helicity=False):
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
        helicity = F.conv2d(image_batched, helicity_kernel, padding=1, groups=3).squeeze(0) # Shape: (3, H, W)
        blade3 = helicity[:,:-1,:-1]
    elif mult_helicity:
        f_SW = image
        
        f_NE = torch.zeros_like(image)
        f_NE[:,:-1,:-1] = image[:,1:,1:]
        
        f_NW = torch.zeros_like(image)
        f_NW[:,:,:-1] = image[:,:,1:]
        
        f_SE = torch.zeros_like(image)
        f_SE[:,:-1,:] = image[:,1:,:]
        
        blade3 = (f_NW * f_SE) - (f_NE * f_SW)
    
    blade3 = blade3 / torch.abs(blade3).max()
    if last_blade_zeros:
        blade3 *= 0

    # Stack blades: [Intensity, d/dx, d/dy, Magnitude]
    clifford_input = torch.stack([
        image,      # Blade 0: Original intensity (3, H, W)
        grads_x,    # Blade 1: Horizontal gradient
        grads_y,    # Blade 2: Vertical gradient
        blade3      # Blade 3: Gradient magnitude
    ], dim=-1)      # Result: (3, H, W, 4)

    return clifford_input