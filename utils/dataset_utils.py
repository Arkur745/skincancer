import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class SkinCancerDataset(Dataset):
    """
    General-purpose dataset class for skin cancer image datasets.
    Works for both HAM10000 and ISIC2019 (and similar ones) automatically.

    Expects a CSV with columns:
    - 'image' or 'image_id' (unique identifier)
    - 'label' (class name string)
    - 'image_path' (full or relative path to image file)
    - 'split' (train/val/test) — optional, only used for organization

    Example:
    image,label,image_path,split
    ISIC_0000000,NV,data/ISIC2019/ISIC_2019_Training_Input/ISIC_0000000.jpg,train
    HAM_12345,MEL,data/HAM10000/HAM10000_images/HAM_12345.jpg,val
    """

    def __init__(self, csv_path, img_dir=None, transform=None, label_map=None):
        """
        Args:
            csv_path (str): Path to tidy CSV file.
            img_dir (str): Directory where images are stored (optional).
            transform (torchvision.transforms): Augmentations / preprocessing.
            label_map (dict): Optional mapping of label names → numeric ids.
        """
        self.data = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.transform = transform

        # Handle both 'image' and 'image_id' column naming conventions
        if 'image_id' in self.data.columns:
            self.data.rename(columns={'image_id': 'image'}, inplace=True)

        # If CSV has relative paths but we passed an image directory, fix them
        if 'image_path' not in self.data.columns and img_dir:
            self.data['image_path'] = self.data['image'].apply(
                lambda x: os.path.join(img_dir, f"{x}.jpg")
            )

        # Create label map dynamically if not provided
        unique_labels = sorted(self.data['label'].unique())
        self.label_map = label_map or {
            lbl: idx for idx, lbl in enumerate(unique_labels)}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """
        Returns:
            image (Tensor): Transformed image tensor
            label (Tensor): Corresponding label index
        """
        row = self.data.iloc[idx]
        img_path = row['image_path']

        # Load image
        try:
            image = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
            raise FileNotFoundError(f"Image not found: {img_path}")

        # Load label
        label_name = row['label']
        label = self.label_map[label_name]

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        return image, label
