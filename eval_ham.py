import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
import numpy as np

from utils.ham_dataset import HAM10000Dataset
from utils.ham_transforms import val_tfms
from models.resnet50_tl import ResNet50_TL

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using:", device)

    # --- Paths ---
    CSV_PATH = "data/HAM10000/ham_tidy.csv"
    IMG_DIR = "data/HAM10000/HAM10000_images"
    CHECKPOINT_PATH = "outputs/checkpoints/resnet50_ham_best.pth"

    # --- Load dataset ---
    df = pd.read_csv(CSV_PATH)
    test_df = df[df.split == "val"]  # or "test" if you have a separate split

    test_ds = HAM10000Dataset(CSV_PATH, transform=val_tfms)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2)

    # --- Load model ---
    model = ResNet50_TL(num_classes=7)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint, strict=False)
    model = model.to(device)
    model.eval()

    # --- Evaluation ---
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            preds = torch.argmax(out, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # --- Metrics ---
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, digits=3))
    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

if __name__ == "__main__":
    main()
