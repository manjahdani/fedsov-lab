"""Detection data: one camera's WALT images (folder WALT_FL/camN), read and split as in Maidam's walt_loader.

load_data(folder) returns (train, val): images to fine-tune on, images to score on.
load_test(folder) returns the rest: the images kept for the final test.
"""
import glob
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import tv_tensors
from torchvision.io import read_image
from torchvision.transforms import v2 as T
from torchvision.transforms.v2 import functional as F

SIZE = 800          # every image is resized to 800 x 800
N_TRAIN = 40        # images to fine-tune on
N_VAL = 30          # images to score on; the rest is the final test


class WaltImages(Dataset):
    """Camera images with their YOLO labels (class cx cy w h, relative), as (image in [0, 1], {"boxes", "labels"}).
    Every vehicle class is label 1, boxes are xyxy in the 800 x 800 frame."""

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = Path(self.paths[i])
        image = F.resize(read_image(str(path)), [SIZE, SIZE], antialias=True).float() / 255.0
        boxes = []
        label_file = path.parents[1] / "labels" / (path.stem + ".txt")    # .../images/x.jpg -> .../labels/x.txt
        if label_file.exists():
            for line in label_file.read_text().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                _, cx, cy, w, h = map(float, parts[:5])
                box = [(cx - w / 2) * SIZE, (cy - h / 2) * SIZE, (cx + w / 2) * SIZE, (cy + h / 2) * SIZE]
                if box[2] > box[0] and box[3] > box[1]:
                    boxes.append(box)
        boxes = tv_tensors.BoundingBoxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                                         format="XYXY", canvas_size=(SIZE, SIZE))
        return image, {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64)}


def collate(transforms):
    """Batches as lists, with the transforms applied per image (augmentation for training only)."""
    def batch(samples):
        images, targets = [], []
        for image, target in samples:
            image, target = transforms(image, target)
            images.append(image)
            targets.append({"boxes": torch.as_tensor(target["boxes"], dtype=torch.float32),
                            "labels": torch.as_tensor(target["labels"], dtype=torch.int64)})
        return images, targets
    return batch


def split(folder, seed=0):
    """A camera's images in three parts: to fine-tune on, to score on, and the rest for the final test."""
    images = [p for p in sorted(glob.glob(f"{folder}/test/images/*.jpg")) if os.path.getsize(p) > 0]
    dataset = WaltImages(images)
    return random_split(dataset, [N_TRAIN, N_VAL, len(dataset) - N_TRAIN - N_VAL],
                        generator=torch.Generator().manual_seed(seed))


def load_data(folder, seed=0):
    train, val, _ = split(folder, seed)
    augment = T.Compose([T.RandomHorizontalFlip(p=0.5),
                         T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
                         T.SanitizeBoundingBoxes()])
    return (DataLoader(train, batch_size=1, shuffle=True, collate_fn=collate(augment)),
            DataLoader(val, batch_size=1, shuffle=False, collate_fn=collate(T.SanitizeBoundingBoxes())))


def load_test(folder, seed=0):
    """The images of a camera kept for the final test: never used to fine-tune or to choose a setting."""
    _, _, test = split(folder, seed)
    return DataLoader(test, batch_size=1, shuffle=False, collate_fn=collate(T.SanitizeBoundingBoxes()))
