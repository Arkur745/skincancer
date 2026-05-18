import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
import numpy as np
from utils.dataset_utils import SkinCancerDataset
from utils.ham_transforms import val_tfms
from models.resnet50_tl import ResNet50_TL

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

def main():
    CHECKPOINT_PATH = "outputs/checkpoints/resnet50_isic_imagenet_best.pth"
    CSV_PATH = "data/ISIC2019/isic19_tidy.csv"
    IMG_DIR = "data/ISIC2019/ISIC_2019_Training_Input"

    # ---------------------------------------------------------------------------
    # Dataset (using test or val split)
    # ---------------------------------------------------------------------------
    df = pd.read_csv(CSV_PATH)

    # if your tidy CSV already has a test split, use it; otherwise, fall back to val
    if "test" in df["split"].unique():
        eval_df = df[df["split"] == "test"]
        print(f"Evaluating on test set ({len(eval_df)} samples)")
    else:
        eval_df = df[df["split"] == "val"]
        print(f"Evaluating on validation set ({len(eval_df)} samples)")

    # Save temporary subset for DataLoader
    eval_df.to_csv("data/ISIC2019/tmp_eval.csv", index=False)

    # Load dataset
    eval_ds = SkinCancerDataset(
        csv_path="data/ISIC2019/tmp_eval.csv",
        img_dir=IMG_DIR,
        transform=val_tfms
    )
    eval_loader = torch.utils.data.DataLoader(
        eval_ds, batch_size=32, shuffle=False, num_workers=2)

    # ---------------------------------------------------------------------------
    # Model loading
    # ---------------------------------------------------------------------------
    num_classes = len(sorted(eval_df["label"].unique()))
    print(f"Detected {num_classes} unique classes.")

    model = ResNet50_TL(num_classes=num_classes, pretrained=False)

    # Handle both architectures (with or without dropout)
    try:
        in_feats = model.model.fc[1].in_features   # Sequential(Dropout, Linear)
    except AttributeError:
        in_feats = model.model.fc.in_features      # Plain Linear

    # same classifier setup as training
    model.model.fc = torch.nn.Sequential(
        torch.nn.Dropout(0.3),
        torch.nn.Linear(in_feats, num_classes)
    )

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    # ---------------------------------------------------------------------------
    # Evaluation loop
    # ---------------------------------------------------------------------------
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for imgs, labels in eval_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            preds = torch.argmax(F.softmax(out, dim=1), dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    # ---------------------------------------------------------------------------
    # Metrics
    # ---------------------------------------------------------------------------
    target_names = sorted(eval_df["label"].unique())
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds,
          target_names=target_names, digits=3))

    cm = confusion_matrix(all_labels, all_preds)
    print("\nConfusion Matrix:")
    print(cm)

    # Optional: save for plotting or later analysis
    np.save("outputs/isic_confusion_matrix.npy", cm)
    pd.DataFrame(cm, index=target_names, columns=target_names).to_csv(
        "outputs/isic_confusion_matrix.csv")


if __name__ == "__main__":
    main()
