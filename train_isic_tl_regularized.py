import torch
import json
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader, WeightedRandomSampler
from utils.dataset_utils import SkinCancerDataset
from utils.ham_transforms import train_tfms, val_tfms
from models.resnet50_tl import ResNet50_TL
from torch.utils.tensorboard import SummaryWriter

# ---------------------------------------------------------------------------
# device setup
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

# ---------------------------------------------------------------------------
# early stopping helper
# ---------------------------------------------------------------------------


class EarlyStopper:
    def __init__(self, patience=3, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.count = 0

    def step(self, metric):
        if (self.best is None) or (metric > self.best + self.min_delta):
            self.best = metric
            self.count = 0
            return False
        else:
            self.count += 1
            return self.count >= self.patience

# ---------------------------------------------------------------------------
# main training pipeline
# ---------------------------------------------------------------------------


def main():
    # -----------------------------------------------------------
    # dataset preparation
    # -----------------------------------------------------------
    df = pd.read_csv("data/ISIC2019/isic19_tidy.csv")
    train_df = df[df.split == "train"]
    val_df = df[df.split == "val"]

    train_df.to_csv("data/ISIC2019/tmp_train.csv", index=False)
    val_df.to_csv("data/ISIC2019/tmp_val.csv", index=False)

    label_counts = train_df["label"].value_counts()
    label_weights = 1.0 / label_counts
    sample_weights = [label_weights[l] for l in train_df["label"]]
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(sample_weights), replacement=True)

    train_ds = SkinCancerDataset(
        "data/ISIC2019/tmp_train.csv",
        img_dir="data/ISIC2019/ISIC_2019_Training_Input",
        transform=train_tfms,
    )
    val_ds = SkinCancerDataset(
        "data/ISIC2019/tmp_val.csv",
        img_dir="data/ISIC2019/ISIC_2019_Training_Input",
        transform=val_tfms,
    )

    train_loader = DataLoader(train_ds, batch_size=32,
                              sampler=sampler, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=32,
                            shuffle=False, num_workers=2)

    # -----------------------------------------------------------
    # model setup
    # -----------------------------------------------------------
    model = ResNet50_TL(num_classes=7, pretrained=True, p_drop=0.3)
    checkpoint = torch.load(
        "outputs/checkpoints/resnet50_ham_best.pth", map_location=device)


    missing, unexpected = model.load_state_dict(checkpoint, strict=False)
    print("Loaded HAM checkpoint (non-strict).")
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)


    # expand final fc for ISIC (8 classes) with dropout
    # because it's Sequential(Dropout, Linear)
    in_feats = model.model.fc[1].in_features


    model.model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 8)
    )
    model = model.to(device)

    # freeze everything first
    for param in model.parameters():
        param.requires_grad = False
    # unfreeze only the classifier head
    for param in model.model.fc.parameters():
        param.requires_grad = True

    # -----------------------------------------------------------
    # loss + optimizer + scheduler
    # -----------------------------------------------------------
    with open("data/ISIC2019/isic19_class_weights.json") as f:
        cw = json.load(f)
    weights = torch.tensor(list(cw.values()), dtype=torch.float).to(device)

    # label smoothing helps prevent overconfidence
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)

    writer = SummaryWriter(log_dir="outputs/logs/isic_finetune")

    # ----------------------------------------------------------------
    # STAGE 1: train only classifier head (frozen backbone)
    # ----------------------------------------------------------------
    stopper = EarlyStopper(patience=2, min_delta=0.001)
    best_val = 0.0

    for epoch in range(5):
        model.train()
        running_loss, running_acc, n = 0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            running_acc += (torch.argmax(out, 1) == labels).sum().item()
            n += imgs.size(0)
        scheduler.step()

        # validation
        model.eval()
        val_loss, val_acc, m = 0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                loss = criterion(out, labels)
                val_loss += loss.item() * imgs.size(0)
                val_acc += (torch.argmax(out, 1) == labels).sum().item()
                m += imgs.size(0)
        train_acc = running_acc / n
        val_acc = val_acc / m
        print(
            f"[Stage1] Epoch {epoch+1} | TrainAcc {train_acc:.3f} | ValAcc {val_acc:.3f}")

        writer.add_scalars(
            "Accuracy", {"train": train_acc, "val": val_acc}, epoch)

        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(),
                       "outputs/checkpoints/resnet50_isic_stage1.pth")

        if stopper.step(val_acc):
            print("Early stopping (Stage1).")
            break

    # ----------------------------------------------------------------
    # STAGE 2: unfreeze deeper layers for full fine-tuning
    # ----------------------------------------------------------------
    # unfreeze layer4 + fc (gradual unfreeze)
    for name, param in model.named_parameters():
        if "layer4" in name or "fc" in name:
            param.requires_grad = True

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=1e-4, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    stopper = EarlyStopper(patience=3, min_delta=0.001)

    for epoch in range(15):
        model.train()
        running_loss, running_acc, n = 0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            running_acc += (torch.argmax(out, 1) == labels).sum().item()
            n += imgs.size(0)
        scheduler.step()

        # validation
        model.eval()
        val_loss, val_acc, m = 0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                loss = criterion(out, labels)
                val_loss += loss.item() * imgs.size(0)
                val_acc += (torch.argmax(out, 1) == labels).sum().item()
                m += imgs.size(0)
        train_acc = running_acc / n
        val_acc = val_acc / m
        print(
            f"[Stage2] Epoch {epoch+1} | TrainAcc {train_acc:.3f} | ValAcc {val_acc:.3f}")

        writer.add_scalars(
            "Accuracy", {"train": train_acc, "val": val_acc}, epoch + 5)

        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(),
                       "outputs/checkpoints/resnet50_isic_finetuned.pth")

        if stopper.step(val_acc):
            print("Early stopping (Stage2).")
            break

    writer.close()
    print(f"Training complete. Best validation accuracy: {best_val:.3f}")


# safe entry for Windows
if __name__ == "__main__":
    main()
