import random
from torchvision import transforms
from torchvision.datasets import ImageFolder

from PIL import Image
import os
import torch
import glob
from torchvision.datasets import MNIST, CIFAR10, FashionMNIST, ImageFolder
import numpy as np
import torch.multiprocessing
import json
import math

# import imgaug.augmenters as iaa
# from perlin import rand_perlin_2d_np

torch.multiprocessing.set_sharing_strategy('file_system')


def get_data_transforms(size, isize, mean_train=None, std_train=None):
    mean_train = [0.485, 0.456, 0.406] if mean_train is None else mean_train
    std_train = [0.229, 0.224, 0.225] if std_train is None else std_train
    data_transforms = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.CenterCrop(isize),
        transforms.Normalize(mean=mean_train,
                             std=std_train)])
    gt_transforms = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.CenterCrop(isize),
        transforms.ToTensor()])
    return data_transforms, gt_transforms


def get_strong_transforms(size, isize, mean_train=None, std_train=None):
    mean_train = [0.485, 0.456, 0.406] if mean_train is None else mean_train
    std_train = [0.229, 0.224, 0.225] if std_train is None else std_train
    data_transforms = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomResizedCrop((isize, isize), scale=(0.6, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.1, 0.1, 0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_train,
                             std=std_train)])
    return data_transforms

def patch_replace_8neighbor(img_tensor, patch_size=14, mask_ratio=0.1):
    """
    Performs patch replacement on a single image Tensor (using 8-neighborhood averaging).
    
    Args:
        img_tensor (torch.Tensor): Shape (C, H, W), values in an arbitrary range (typically [0, 1] or after normalization).
        patch_size (int): Side length of each patch in pixels, default 14.
        mask_ratio (float): Proportion of patches to be replaced, default 0.1.
    
    Returns:
        torch.Tensor: The processed image, shape (C, H, W).
    """
    C, H, W = img_tensor.shape
    assert H % patch_size == 0 and W % patch_size == 0, \
        f"Size {H}x{W} must be divisible by patch_size={patch_size}"
    num_h = H // patch_size
    num_w = W // patch_size
    N = num_h * num_w

    # Rearrange the image into (num_h, num_w, C, patch_size, patch_size)
    patches = img_tensor.view(C, num_h, patch_size, num_w, patch_size) \
                        .permute(1, 3, 0, 2, 4)  # (num_h, num_w, C, patch_size, patch_size)

    # Randomly select the patches to replace
    k = int(N * mask_ratio)
    if k == 0:
        return img_tensor

    # Generate random indices (independent for each image)
    selected = torch.randperm(N, device=img_tensor.device)[:k]  # (k,)
    selected_h = selected // num_w
    selected_w = selected % num_w

    # 8-neighbor offsets
    offsets = [(-1, -1), (-1, 0), (-1, 1),
               (0, -1),           (0, 1),
               (1, -1),  (1, 0),  (1, 1)]

    # Process each selected patch
    for h_idx, w_idx in zip(selected_h.tolist(), selected_w.tolist()):
        neighbor_patches = []
        for dh, dw in offsets:
            nh = h_idx + dh
            nw = w_idx + dw
            if 0 <= nh < num_h and 0 <= nw < num_w:
                neighbor_patches.append(patches[nh, nw])  # (C, patch_size, patch_size)
        if not neighbor_patches:
            continue
        #  Compute the average of neighboring patches (pixel-level average)
        avg_patch = torch.stack(neighbor_patches, dim=0).mean(dim=0)  # (C, patch_size, patch_size)
        patches[h_idx, w_idx] = avg_patch

    # Reshape back to the original shape
    out = patches.permute(2, 0, 3, 1, 4).contiguous().view(C, H, W)
    return out, selected


class CustomImageFolder(ImageFolder):
    """
    Extends ImageFolder:
        - Extract the last transform (Normalize) from `transform` as its own normalization step.
        - Pass the preceding transforms to the parent class so that the parent returns unnormalized Tensors.
        - __getitem__ returns (normalized original image tensor, normalized processed image tensor, label).
    """
    def __init__(self, root, transform=None, patch_size=14, mask_ratio=0.1, **kwargs):
        self.normalize = None
        self.parent_transform = transform

        super().__init__(root, transform=self.parent_transform, **kwargs)
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio

    def __getitem__(self, index):
        img_tensor, label = super().__getitem__(index)  # img_tensor: (C, H, W)

        proc_tensor = img_tensor.clone() 

        proc_tensor, masked_idx = patch_replace_8neighbor(proc_tensor, patch_size=self.patch_size, mask_ratio=self.mask_ratio)

        if self.normalize is not None:
            img_tensor = self.normalize(img_tensor)
            proc_tensor = self.normalize(proc_tensor)

        return img_tensor, proc_tensor, label, masked_idx

class MVTecDataset(torch.utils.data.Dataset):
    def __init__(self, root, transform, gt_transform, phase):
        if phase == 'train':
            self.img_path = os.path.join(root, 'train')
        else:
            self.img_path = os.path.join(root, 'test')
            self.gt_path = os.path.join(root, 'ground_truth')
        self.transform = transform
        self.gt_transform = gt_transform
        # load dataset
        self.img_paths, self.gt_paths, self.labels, self.types = self.load_dataset()  # self.labels => good : 0, anomaly : 1
        self.cls_idx = 0

    def load_dataset(self):

        img_tot_paths = []
        gt_tot_paths = []
        tot_labels = []
        tot_types = []

        defect_types = os.listdir(self.img_path)

        for defect_type in defect_types:
            if defect_type == 'good':
                img_paths = glob.glob(os.path.join(self.img_path, defect_type) + "/*.png") + \
                            glob.glob(os.path.join(self.img_path, defect_type) + "/*.JPG") + \
                            glob.glob(os.path.join(self.img_path, defect_type) + "/*.bmp")
                img_tot_paths.extend(img_paths)
                gt_tot_paths.extend([0] * len(img_paths))
                tot_labels.extend([0] * len(img_paths))
                tot_types.extend(['good'] * len(img_paths))
            else:
                img_paths = glob.glob(os.path.join(self.img_path, defect_type) + "/*.png") + \
                            glob.glob(os.path.join(self.img_path, defect_type) + "/*.JPG") + \
                            glob.glob(os.path.join(self.img_path, defect_type) + "/*.bmp")
                gt_paths = glob.glob(os.path.join(self.gt_path, defect_type) + "/*.png") + \
                            glob.glob(os.path.join(self.gt_path, defect_type) + "/*.bmp")
                img_paths.sort()
                gt_paths.sort()
                img_tot_paths.extend(img_paths)
                gt_tot_paths.extend(gt_paths)
                tot_labels.extend([1] * len(img_paths))
                tot_types.extend([defect_type] * len(img_paths))

        assert len(img_tot_paths) == len(gt_tot_paths), "Something wrong with test and ground truth pair!"

        return np.array(img_tot_paths), np.array(gt_tot_paths), np.array(tot_labels), np.array(tot_types)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path, gt, label, img_type = self.img_paths[idx], self.gt_paths[idx], self.labels[idx], self.types[idx]
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)
        if label == 0:
            gt = torch.zeros([1, img.size()[-2], img.size()[-2]])
        else:
            gt = Image.open(gt)
            gt = self.gt_transform(gt)

        assert img.size()[1:] == gt.size()[1:], "image.size != gt.size !!!"

        return img, gt, label, img_path


class RealIADDataset(torch.utils.data.Dataset):
    def __init__(self, root, category, transform, gt_transform, phase, patch_size = 14, mask_ratio = 0.1):
        self.img_path = os.path.join(root, category)
        self.transform = transform
        self.gt_transform = gt_transform
        self.phase = phase
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio

        json_path = os.path.join(root, 'realiad_jsons', 'realiad_jsons', category + '.json')
        with open(json_path) as file:
            class_json = file.read()
        class_json = json.loads(class_json)

        self.img_paths, self.gt_paths, self.labels, self.types = [], [], [], []

        data_set = class_json[phase]
        for sample in data_set:
            self.img_paths.append(os.path.join(root,  category, sample['image_path']))
            label = sample['anomaly_class'] != 'OK'
            if label:
                self.gt_paths.append(os.path.join(root, category, sample['mask_path']))
            else:
                self.gt_paths.append(None)
            self.labels.append(label)
            self.types.append(sample['anomaly_class'])

        self.img_paths = np.array(self.img_paths)
        self.gt_paths = np.array(self.gt_paths)
        self.labels = np.array(self.labels)
        self.types = np.array(self.types)
        self.cls_idx = 0

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path, gt, label, img_type = self.img_paths[idx], self.gt_paths[idx], self.labels[idx], self.types[idx]
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)

        if self.phase == 'train':
            proc_img = img.clone()  
            proc_img, masked_idx = patch_replace_8neighbor(proc_img, patch_size=self.patch_size, mask_ratio=self.mask_ratio)
            return img, proc_img, label, masked_idx

        if label == 0:
            gt = torch.zeros([1, img.size()[-2], img.size()[-2]])
        else:
            gt = Image.open(gt)
            gt = self.gt_transform(gt)

        assert img.size()[1:] == gt.size()[1:], "image.size != gt.size !!!"

        return img, gt, label, img_path
