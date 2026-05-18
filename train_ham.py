import os
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
import pandas as pd

from utils.ham_dataset import HAM10000Dataset
from utils.ham_transforms import train_tfms, val_tfms
from models.resnet50_tl import ResNet50_TL


def accuracy(preds, labels):
    _, pred = torch.max(preds, 1)
    return (pred == labels).float().mean().item()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using:", device)

    # --- datasets / loaders ---
    csv_root = r"c:\dev\research\skin_cancer_tl\data\HAM10000"
    df = pd.read_csv(os.path.join(csv_root, "ham_tidy.csv"))
    train_df = df[df.split == "train"]
    val_df = df[df.split == "val"]

    # ensure out dirs exist
    os.makedirs("data/HAM10000", exist_ok=True)
    os.makedirs(
        r"c:\dev\research\skin_cancer_tl\outputs\checkpoints", exist_ok=True)
    os.makedirs(r"c:\dev\research\skin_cancer_tl\outputs\logs", exist_ok=True)

    train_tmp = os.path.join(csv_root, "tmp_train.csv")
    val_tmp = os.path.join(csv_root, "tmp_val.csv")
    train_df.to_csv(train_tmp, index=False)
    val_df.to_csv(val_tmp, index=False)

    train_ds = HAM10000Dataset(train_tmp, transform=train_tfms)
    val_ds = HAM10000Dataset(val_tmp,   transform=val_tfms)

    # Windows-safe: keep dataloader creation inside main()
    # If you still see issues, temporarily set num_workers=0
    train_loader = DataLoader(
        train_ds, batch_size=32, shuffle=True, num_workers=2,
        pin_memory=torch.cuda.is_available(), persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=32, shuffle=False, num_workers=2,
        pin_memory=torch.cuda.is_available(), persistent_workers=True
    )

    # --- model ---
    model = ResNet50_TL(num_classes=7).to(device)

    # --- class-weighted loss (order by dataset label_map!) ---
    with open(os.path.join(csv_root, "ham_class_weights.json")) as f:
        cw = json.load(f)
    # Build weights vector in the same order as class indices
    # (i.e., index 0 weight corresponds to class whose index is 0 in label_map)
    idx_by_label = {lbl: idx for lbl, idx in train_ds.label_map.items()}
    weights_list = [0.0] * len(idx_by_label)
    for lbl, idx in idx_by_label.items():
        weights_list[idx] = float(cw[lbl])
    weights = torch.tensor(weights_list, dtype=torch.float, device=device)

    criterion = nn.CrossEntropyLoss(weight=weights)

    # --- optimizer / scheduler ---
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    # --- tensorboard writer ---
    writer = SummaryWriter(
        log_dir=r"c:\dev\research\skin_cancer_tl\outputs\logs\ham_pretrain"
    )

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    # --- training loop ---
    best_val = 0.0
    epochs = 15
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_acc = 0.0
        n = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(
                device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            bs = imgs.size(0)
            train_loss += loss.item() * bs
            train_acc += accuracy(outputs, labels) * bs
            n += bs

        scheduler.step()

        # --- validation ---
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        m = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device, non_blocking=True), labels.to(
                    device, non_blocking=True)
                out = model(imgs)
                loss = criterion(out, labels)

                bs = imgs.size(0)
                val_loss += loss.item() * bs
                val_acc += accuracy(out, labels) * bs
                m += bs

        train_loss /= max(1, n)
        train_acc /= max(1, n)
        val_loss /= max(1, m)
        val_acc /= max(1, m)

        writer.add_scalars(
            "Loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars(
            "Accuracy", {"train": train_acc, "val": val_acc}, epoch)

        print(
            f"Epoch {epoch+1:02d} | TrainAcc {train_acc:.3f} | ValAcc {val_acc:.3f}")

        # save best
        if val_acc > best_val:
            best_val = val_acc
            torch.save(
                model.state_dict(),
                r"c:\dev\research\skin_cancer_tl\outputs\checkpoints\resnet50_ham_best.pth",
            )

    writer.close()
    print("best validation accuracy:", best_val)


if __name__ == "__main__":
    # Windows requires the safe entry point for multiprocessing DataLoader
    main()
