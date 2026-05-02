"""
dataset.py — Data loading, augmentation pipelines, and DataLoader factories.

Class names are read dynamically from sub-folder names inside each split
directory (data/train/, data/val/, data/test/).
"""

import os
from typing import Dict, List, Optional, Tuple

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import config


# ──────────────────────────────────────────────
# Augmentation / Transform Pipelines
# ──────────────────────────────────────────────

def get_train_transforms() -> transforms.Compose:
    """Heavy augmentation pipeline for the training split."""
    return transforms.Compose([
        transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
        ),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


def get_eval_transforms() -> transforms.Compose:
    """Deterministic pipeline for validation / test / inference."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


# ──────────────────────────────────────────────
# Dataset helpers
# ──────────────────────────────────────────────

def _has_subfolders(path: str) -> bool:
    """Return True if *path* contains at least one non-hidden sub-directory."""
    if not os.path.isdir(path):
        return False
    return any(
        os.path.isdir(os.path.join(path, d)) and not d.startswith(".")
        for d in os.listdir(path)
    )


def load_image_folder(
    root: str,
    transform: transforms.Compose,
) -> Optional[datasets.ImageFolder]:
    """
    Wrap ``torchvision.datasets.ImageFolder`` with a safety check.

    Returns ``None`` when *root* has no class sub-directories, which lets
    downstream code skip empty splits gracefully.
    """
    if not _has_subfolders(root):
        return None
    return datasets.ImageFolder(root=root, transform=transform)


# ──────────────────────────────────────────────
# Public API — DataLoader factories
# ──────────────────────────────────────────────

def get_dataloaders() -> Tuple[
    Dict[str, DataLoader],
    List[str],
]:
    """
    Build DataLoaders for every available split (train / val / test).

    Returns
    -------
    dataloaders : dict[str, DataLoader]
        Keys are ``"train"``, ``"val"``, and/or ``"test"`` — only those
        splits that actually contain class sub-folders are included.
    class_names : list[str]
        Alphabetically sorted class names discovered from the *training*
        split (falls back to whichever split is found first).
    """
    split_info = {
        "train": (config.TRAIN_DIR, get_train_transforms()),
        "val":   (config.VAL_DIR,   get_eval_transforms()),
        "test":  (config.TEST_DIR,  get_eval_transforms()),
    }

    dataloaders: Dict[str, DataLoader] = {}
    class_names: List[str] = []

    for split, (root, tf) in split_info.items():
        ds = load_image_folder(root, tf)
        if ds is None:
            print(f"[INFO] Skipping '{split}' split — no class folders in {root}")
            continue

        shuffle = split == "train"
        dataloaders[split] = DataLoader(
            ds,
            batch_size=config.BATCH_SIZE,
            shuffle=shuffle,
            num_workers=config.NUM_WORKERS,
            pin_memory=(config.DEVICE.type == "cuda"),
            drop_last=(split == "train"),
        )

        # Prefer class names from the training split
        if not class_names or split == "train":
            class_names = ds.classes

        print(
            f"[INFO] '{split}' — {len(ds)} images, "
            f"{len(ds.classes)} classes: {ds.classes}"
        )

    if not dataloaders:
        raise FileNotFoundError(
            "No valid image splits found. Place class sub-folders (e.g. "
            "'Healthy/', 'Nitrogen_Deficiency/') inside data/train/, "
            "data/val/, and/or data/test/."
        )

    return dataloaders, class_names