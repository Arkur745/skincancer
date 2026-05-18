import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from utils.dataset_utils import SkinCancerDataset
from utils.ham_transforms import train_tfms, val_tfms
from models.resnet50_tl import ResNet50_TL

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)


class EarlyStopper:
    def __init__(self, patience=3, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.count = 0

    def step(self, metric):
        if self.best is None or metric > self.best + self.min_delta:
            self.best = metric
            self.count = 0
            return False
        else:
            self.count += 1
            return self.count >= self.patience


def main():
    # --- Load ISIC dataset ---
    df = pd.read_csv("data/ISIC2019/isic19_tidy.csv")
    train_df = df[df.split == "train"]
    val_df = df[df.split == "val"]

    train_df.to_csv("data/ISIC2019/tmp_train.csv", index=False)
    val_df.to_csv("data/ISIC2019/tmp_val.csv", index=False)

    # --- Weighted sampler for class imbalance ---
    label_counts = train_df["label"].value_counts()
    label_weights = 1.0 / label_counts
    sample_weights = [label_weights[l] for l in train_df["label"]]
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(sample_weights), replacement=True)

    train_ds = SkinCancerDataset("data/ISIC2019/tmp_train.csv",
                                 img_dir="data/ISIC2019/ISIC_2019_Training_Input",
                                 transform=train_tfms)
    val_ds = SkinCancerDataset("data/ISIC2019/tmp_val.csv",
                               img_dir="data/ISIC2019/ISIC_2019_Training_Input",
                               transform=val_tfms)

    train_loader = DataLoader(train_ds, batch_size=32,
                              sampler=sampler, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=32,
                            shuffle=False, num_workers=2)

    # --- Model ---
    model = ResNet50_TL(num_classes=8, pretrained=True, p_drop=0.3).to(device)

    # --- Load class weights ---
    import json
    with open("data/ISIC2019/isic19_class_weights.json") as f:
        cw = json.load(f)
    weights = torch.tensor(list(cw.values()), dtype=torch.float).to(device)

    # --- Loss and optimizer ---
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    writer = SummaryWriter(log_dir="outputs/logs/isic_imagenet")

    stopper = EarlyStopper(patience=3)
    best_val = 0.0

    # --- Stage 1: freeze backbone ---
    for name, param in model.named_parameters():
        if not name.startswith("model.fc"):
            param.requires_grad = False

    for epoch in range(5):
        model.train()
        train_acc, n = 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            _, preds = torch.max(out, 1)
            train_acc += (preds == labels).sum().item()
            n += imgs.size(0)
        scheduler.step()
        train_acc /= n

        # --- Validation ---
        model.eval()
        val_acc, m = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                _, preds = torch.max(out, 1)
                val_acc += (preds == labels).sum().item()
                m += imgs.size(0)
        val_acc /= m

        print(
            f"[Stage1] Epoch {epoch+1} | TrainAcc {train_acc:.3f} | ValAcc {val_acc:.3f}")
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(),
                       "outputs/checkpoints/resnet50_isic_imagenet_stage1.pth")

    # --- Stage 2: unfreeze everything ---
    for param in model.parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    for epoch in range(10):
        model.train()
        train_acc, n = 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            _, preds = torch.max(out, 1)
            train_acc += (preds == labels).sum().item()
            n += imgs.size(0)
        scheduler.step()
        train_acc /= n

        model.eval()
        val_acc, m = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                _, preds = torch.max(out, 1)
                val_acc += (preds == labels).sum().item()
                m += imgs.size(0)
        val_acc /= m

        print(
            f"[Stage2] Epoch {epoch+1} | TrainAcc {train_acc:.3f} | ValAcc {val_acc:.3f}")
        if stopper.step(val_acc):
            print("Early stopping (Stage2).")
            break
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(),
                       "outputs/checkpoints/resnet50_isic_imagenet_best.pth")

    print(f"Training complete. Best validation accuracy: {best_val:.3f}")


if __name__ == "__main__":
    main()
