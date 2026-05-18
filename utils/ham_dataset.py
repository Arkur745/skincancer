import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class HAM10000Dataset(Dataset):
    """
    Custom Dataset for HAM10000.
    Reads images + labels from tidy CSV, applies transforms.
    """

    def __init__(self, csv_path, transform=None, label_map=None):
        self.data = pd.read_csv(csv_path)
        self.transform = transform
        # Map class names to integer indices (sorted alphabetically)
        labels = sorted(self.data["label"].unique())
        self.label_map = label_map or {
            label: idx for idx, label in enumerate(labels)}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = row["image_path"]
        label_name = row["label"]
        label = self.label_map[label_name]

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        # ✅ Return label as a tensor
        return image, torch.tensor(label, dtype=torch.long)
