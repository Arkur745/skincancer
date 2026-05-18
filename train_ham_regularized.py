import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from utils.ham_dataset import HAM10000Dataset
from utils.ham_transforms import train_tfms, val_tfms
from models.resnet50_tl import ResNet50_TL

# --------------------------------------------------------------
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


# --------------------------------------------------------------
def main():
    # ----------------------------------------------------------
    # Dataset + Weighted Sampler
    # ----------------------------------------------------------
    df = pd.read_csv("data/HAM10000/ham_tidy.csv")
    train_df = df[df.split == "train"]
    val_df = df[df.split == "val"]

    # Create weighted sampler for imbalance
    label_counts = train_df["label"].value_counts()
    label_weights = 1.0 / label_counts
    sample_weights = [label_weights[l] for l in train_df["label"]]
    sampler = WeightedRandomSampler(
        sample_weights, len(sample_weights), replacement=True)

    train_ds = HAM10000Dataset(
        "data/HAM10000/ham_tidy.csv", transform=train_tfms)
    val_ds = HAM10000Dataset("data/HAM10000/ham_tidy.csv",
                              transform=val_tfms)

    train_loader = DataLoader(train_ds, batch_size=32,
                              sampler=sampler, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=32,
                            shuffle=False, num_workers=2)

    # ----------------------------------------------------------
    # Model setup
    # ----------------------------------------------------------
    # Reduced dropout initially for faster convergence
    model = ResNet50_TL(num_classes=7, pretrained=True, p_drop=0.2).to(device)

    # Compute class weights tensor
    weights = torch.tensor(
        label_weights.sort_index().values, dtype=torch.float).to(device)

    # Slightly weaker label smoothing (helps convergence)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.02)

    # Warm-up optimizer: slightly higher LR for early epochs
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    writer = SummaryWriter(log_dir="outputs/logs/ham_regularized_new")

    best_val = 0.0
    stopper = EarlyStopper(patience=4, min_delta=0.001)

    # ----------------------------------------------------------
    # Training Loop
    # ----------------------------------------------------------
    for epoch in range(20):
        model.train()
        train_correct, train_total, train_loss = 0, 0, 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            preds = torch.argmax(outputs, dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += imgs.size(0)

        train_acc = train_correct / train_total
        scheduler.step()

        # -------------------- Validation ------------------------
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                preds = torch.argmax(outputs, dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += imgs.size(0)

        val_acc = val_correct / val_total
        print(
            f"[HAM-Reg] Epoch {epoch+1:02d} | TrainAcc {train_acc:.3f} | ValAcc {val_acc:.3f}")

        writer.add_scalars(
            "Accuracy", {"train": train_acc, "val": val_acc}, epoch)

        # Save best model
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(),
                       "outputs/checkpoints/resnet50_ham_regularized.pth")

        if stopper.step(val_acc):
            print("Early stopping triggered.")
            break

    print(f"Best validation accuracy: {best_val:.3f}")
    writer.close()


if __name__ == "__main__":
    main()
