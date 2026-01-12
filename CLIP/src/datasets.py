from typing import Any

import torch
from PIL import Image
from torchvision import datasets as dset
from torchvision import transforms
from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    Resize,
    ToTensor,
)

MS_COCO_MEAN = torch.tensor([0.4225, 0.4012, 0.3659])
MS_COCO_STD = torch.tensor([0.2681, 0.2635, 0.2763])
STL10_MEAN = torch.tensor([0.485, 0.456, 0.406])
STL10_STD = torch.tensor([0.229, 0.224, 0.225])


def ms_coco_dataset(split: str, **kwargs: Any):
    # Credit: https://github.com/revantteotia/clip-training/blob/main/dataloader/dataset.py
    transforms = Compose(
        [
            Resize(224, interpolation=Image.BICUBIC),
            CenterCrop(224),
            lambda image: image.convert("RGB"),
            ToTensor(),
            Normalize(
                mean=MS_COCO_MEAN,
                std=MS_COCO_STD,
            ),
        ]
    )
    return dset.CocoCaptions(
        root=f"data/coco/{split}2017",
        annFile=f"data/coco/annotations/captions_{split}2017.json",
        transform=transforms,
        **kwargs,
    )


def stl10_dataset(split: str, **kwargs: Any):
    return dset.STL10(
        root="data/stl10",
        split=split,
        transform=transforms.Compose(
            [
                Resize(224, interpolation=Image.BICUBIC),
                CenterCrop(224),
                lambda image: image.convert("RGB"),
                ToTensor(),
                Normalize(
                    mean=STL10_MEAN,
                    std=STL10_STD,
                ),
            ]
        ),
        **kwargs,
    )


def inverse_normalize(img: torch.Tensor, dataset: str):
    if dataset == "ms_coco":
        return _inverse_normalize(img, MS_COCO_MEAN, MS_COCO_STD)
    elif dataset == "stl10":
        return _inverse_normalize(img, STL10_MEAN, STL10_STD)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def _inverse_normalize(img: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
    return img * std[:, None, None] + mean[:, None, None]
