import os.path
import glob
from .listdataset import ListDataset
from .utils import split2list


def make_dataset_chairs(dir, split=None, split_save_path=None):
    """Will search for triplets that go by the pattern '[name]_img1.ppm  [name]_img2.ppm    [name]_flow.flo'"""
    images = []
    for flow_map in sorted(glob.glob(os.path.join(dir, "*_flow.flo"))):
        flow_map = os.path.basename(flow_map)
        root_filename = flow_map[:-9]
        img1 = root_filename + "_img1.ppm"
        img2 = root_filename + "_img2.ppm"
        if not (
            os.path.isfile(os.path.join(dir, img1))
            and os.path.isfile(os.path.join(dir, img2))
        ):
            continue

        images.append([[img1, img2], flow_map])
    return split2list(images, split, split_save_path, default_split=0.97)


def flying_chairs(
    root,
    transform=None,
    target_transform=None,
    co_transform=None,
    split=None,
    split_save_path=None,
    add_blades=False,
    use_laplacian=False,
    last_blade_zeros=False,
    use_helicity=False,
    mult_helicity=False,
    random_blade=None,
    random_blades=None,
):
    train_list, test_list = make_dataset_chairs(root, split, split_save_path)
    train_dataset = ListDataset(
        root, train_list, transform, target_transform, co_transform, 
        add_blades=add_blades, use_laplacian=use_laplacian, last_blade_zeros=last_blade_zeros, use_helicity=use_helicity, mult_helicity=mult_helicity, random_blade=random_blade, random_blades=random_blades,
    )
    test_dataset = ListDataset(root, test_list, transform, target_transform, 
                               add_blades=add_blades, use_laplacian=use_laplacian, last_blade_zeros=last_blade_zeros, use_helicity=use_helicity, mult_helicity=mult_helicity, random_blade=random_blade, random_blades=random_blades)

    return train_dataset, test_dataset
