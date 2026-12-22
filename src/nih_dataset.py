"""
nih_dataset.py - PyTorch Dataset / DataLoaders for the CSVs from make_splits.py.

Adapted from CheXpertDataset in chexploration/prediction/chexpert.disease.py with three changes:
  1. the 14 NIH labels instead of the 14 CheXpert labels;
  2. the image is scaled to [0,1] and normalised with ImageNet mean/std (the DenseNet weights are
     ImageNet-pretrained; GenderBias_CheXNet does this, chexploration feeds raw 0-255 values);
  3. the batch also carries 'sex' (0 = male, 1 = female) for per-group metrics, loss re-weighting,
     Group DRO and the sex head (multitask / adversarial), plus 'index' to join predictions to the CSV.

The returned dict keeps chexploration's keys ('image', 'label'), so its DenseNet LightningModule
and its test()/embeddings() functions work unchanged with num_classes = 14.
"""
import os

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from skimage.io import imread
from torch.utils.data import DataLoader, Dataset

CLASSES = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
           "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
           "Pleural_Thickening", "Hernia"]
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class NIHDataset(Dataset):
    def __init__(self, csv_file, img_dir, augmentation=False, pseudo_rgb=True, normalize=True,
                 mean=None, std=None, cache=None):
        """mean/std: per-channel normalisation of the backbone's pretrained weights.
        Default = ImageNet (torchvision DenseNet-121, timm DeiT-S). timm ViT-S 'augreg' weights use
        0.5/0.5 - take them from timm.data.resolve_data_config(model=m).
        cache: optional image_cache.ImageCache; images are then read from it instead of the PNG
        files (same pixel values, faster)."""
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.do_augment = augmentation
        self.pseudo_rgb = pseudo_rgb
        self.normalize = normalize
        self.mean = IMAGENET_MEAN if mean is None else torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = IMAGENET_STD if std is None else torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        # same augmentation as chexploration (GenderBias_CheXNet uses only the horizontal flip)
        self.augment = T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply(transforms=[T.RandomAffine(degrees=15, scale=(0.9, 1.1))], p=0.5),
        ])
        self.paths = [os.path.join(img_dir, p) for p in self.data["path_preproc"]]
        self.labels = self.data[CLASSES].to_numpy(dtype="float32")
        self.sex = self.data["sex_label"].to_numpy(dtype="int64")
        self.cache = cache
        self.cache_rows = None if cache is None else cache.rows_for(self.data["path_preproc"].tolist())

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        if self.cache is not None:
            image = np.asarray(self.cache.get(self.cache_rows[i]), dtype=np.float32) / 255.0
        else:
            image = imread(self.paths[i]).astype(np.float32) / 255.0  # 224x224 uint8 -> [0,1]
            if image.ndim == 3:                                       # safety for RGB(A) files
                image = image[..., 0]
        image = torch.from_numpy(image).unsqueeze(0)                  # 1 x H x W
        if self.do_augment:
            image = self.augment(image)
        if self.pseudo_rgb:
            image = image.repeat(3, 1, 1)
            if self.normalize:
                image = (image - self.mean) / self.std
        return {"image": image,
                "label": torch.from_numpy(self.labels[i]),
                "sex": torch.tensor(self.sex[i]),
                "index": torch.tensor(i)}


def make_loaders(splits_root, ratio, img_dir, seed=0, batch_size=64, num_workers=4, mean=None, std=None):
    """ratio: 'full', 'f43', 'f30', 'f20', 'f10' or 'f05'. mean/std: see NIHDataset."""
    d = os.path.join(splits_root, f"seed{seed}", ratio)
    train = NIHDataset(os.path.join(d, "train.csv"), img_dir, augmentation=True, mean=mean, std=std)
    val = NIHDataset(os.path.join(d, "val.csv"), img_dir, mean=mean, std=std)
    test = NIHDataset(os.path.join(splits_root, "test.csv"), img_dir, mean=mean, std=std)
    g = torch.Generator().manual_seed(seed)
    return (DataLoader(train, batch_size, shuffle=True, num_workers=num_workers, generator=g, drop_last=True),
            DataLoader(val, batch_size, shuffle=False, num_workers=num_workers),
            DataLoader(test, batch_size, shuffle=False, num_workers=num_workers))
