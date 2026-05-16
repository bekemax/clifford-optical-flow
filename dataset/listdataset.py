import torch.utils.data as data
import os
import os.path
from imageio import imread
import imageio
import numpy as np
from .utils import compute_clifford_input, coerce_random_blade_indices


def load_flo(path):
    with open(path, "rb") as f:
        magic = np.fromfile(f, np.float32, count=1)
        assert 202021.25 == magic, "Magic number incorrect. Invalid .flo file"
        h = np.fromfile(f, np.int32, count=1)[0]
        w = np.fromfile(f, np.int32, count=1)[0]
        data = np.fromfile(f, np.float32, count=2 * w * h)
    # Reshape data into 3D array (columns, rows, bands)
    data2D = np.resize(data, (w, h, 2))
    return data2D


def default_loader(root, path_imgs, path_flo):
    imgs = [os.path.join(root, path) for path in path_imgs]
    flo = os.path.join(root, path_flo)
    return [imageio.v2.imread(img).astype(np.float32) for img in imgs], load_flo(flo)


class ListDataset(data.Dataset):
    def __init__(
        self,
        root,
        path_list,
        transform=None,
        target_transform=None,
        co_transform=None,
        loader=default_loader,
        add_blades=False,
        use_laplacian=False,
        last_blade_zeros=False,
        use_helicity=False,
        mult_helicity=False,
        random_blade=None,
        random_blades=None,
    ):

        self.root = root
        self.path_list = path_list
        self.transform = transform
        self.target_transform = target_transform
        self.co_transform = co_transform
        self.loader = loader
        self.add_blades = add_blades
        self.use_laplacian = use_laplacian
        self.last_blade_zeros = last_blade_zeros
        self.use_helicity = use_helicity
        self.mult_helicity = mult_helicity
        self._random_blades = coerce_random_blade_indices(random_blade, random_blades)

    def __getitem__(self, index):
        inputs, target = self.path_list[index]

        inputs, target = self.loader(self.root, inputs, target)
        if self.co_transform is not None:
            inputs, target = self.co_transform(inputs, target)
        if self.transform is not None:
            inputs[0] = self.transform(inputs[0])
            inputs[1] = self.transform(inputs[1])
        if self.target_transform is not None:
            target = self.target_transform(target)
        if self.add_blades:
            inputs[0] = compute_clifford_input(
                inputs[0],
                use_laplacian=self.use_laplacian,
                last_blade_zeros=self.last_blade_zeros,
                use_helicity=self.use_helicity,
                mult_helicity=self.mult_helicity,
                random_blades=self._random_blades,
            )
            inputs[1] = compute_clifford_input(
                inputs[1],
                use_laplacian=self.use_laplacian,
                last_blade_zeros=self.last_blade_zeros,
                use_helicity=self.use_helicity,
                mult_helicity=self.mult_helicity,
                random_blades=self._random_blades,
            )
        return inputs, target

    def __len__(self):
        return len(self.path_list)