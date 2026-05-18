import os
import json
import math
import random
import warnings
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit, GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
HAM_DIR = DATA / "HAM10000"
ISIC_DIR = DATA / "ISIC2019"

random.seed(42)
np.random.seed(42)

# ------- 1) HAM10000 -------


def build_ham():
    meta = pd.read_csv(HAM_DIR / "HAM10000_metadata.csv")
    # expected columns: image_id, dx, dx_type, age, sex, localization, lesion_id
    # dx classes: akiec,bcc,bkl,df,mel,nv,vasc
    label_map = {
        "akiec": "AKIEC", "bcc": "BCC", "bkl": "BKL", "df": "DF", "mel": "MEL", "nv": "NV", "vasc": "VASC"
    }
    meta["label"] = meta["dx"].map(label_map)
    meta["image_path"] = meta["image_id"].apply(
        lambda x: str(HAM_DIR / "HAM10000_images" / f"{x}.jpg"))

    # basic checks
    missing = meta[~meta["image_path"].apply(os.path.exists)]
    if len(missing):
        warnings.warn(
            f"{len(missing)} HAM images missing on disk, first few:\n{missing.head()}")

    # group-aware split by lesion_id (patient-level proxy)
    meta = meta.dropna(subset=["lesion_id"]).reset_index(drop=True)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    trainval_idx, test_idx = next(gss.split(meta, groups=meta["lesion_id"]))
    trainval = meta.iloc[trainval_idx].reset_index(drop=True)
    test = meta.iloc[test_idx].reset_index(drop=True)

    # now split train/val (still group-aware)
    # 0.1765 of trainval ≈ 15% of total
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=42)
    tr_idx, val_idx = next(gss2.split(trainval, groups=trainval["lesion_id"]))
    train = trainval.iloc[tr_idx].reset_index(drop=True)
    val = trainval.iloc[val_idx].reset_index(drop=True)

    for df, split in [(train, "train"), (val, "val"), (test, "test")]:
        df["split"] = split

    all_df = pd.concat([train, val, test], ignore_index=True)
    all_df = all_df[["image_id", "lesion_id", "label", "image_path", "split"]]
    all_df.to_csv(HAM_DIR / "ham_tidy.csv", index=False)

    # class counts + weights (inverse sqrt freq)
    counts = all_df[all_df["split"] ==
                    "train"]["label"].value_counts().sort_index()
    # inverse sqrt for stability
    weights = (counts.sum() / counts).apply(lambda x: math.sqrt(x))
    (HAM_DIR / "ham_class_weights.json").write_text(json.dumps(weights.to_dict(), indent=2))
    print("HAM10000: saved ham_tidy.csv and ham_class_weights.json")
    print("HAM train counts:\n", counts)


# ------- 2) ISIC 2019 -------
ISIC_CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


def build_isic():
    gt = pd.read_csv(ISIC_DIR / "ISIC_2019_Training_GroundTruth.csv")
    # columns include one-hot per class; ensure standard names
    rename_map = {
        "AKIEC": "AK",  # ISIC19 uses AK not AKIEC
        "AK": "AK",
        "MEL": "MEL",
        "NV": "NV",
        "BCC": "BCC",
        "BKL": "BKL",
        "DF": "DF",
        "VASC": "VASC",
        "SCC": "SCC"
    }
    # normalize columns to ISIC_CLASSES order
    cols_present = [
        c for c in gt.columns if c in ISIC_CLASSES or c.upper() in rename_map]
    # some csvs come with extra columns like 'UNK' or 'target'; we ignore
    gt = gt.rename(columns=rename_map)
    # keep only needed cols
    needed = ["image"] + ISIC_CLASSES
    gt = gt[[c for c in needed if c in gt.columns]].copy()

    # sanity: ensure single positive label per row
    one_hot = gt[ISIC_CLASSES].values
    sums = one_hot.sum(axis=1)
    # keep rows with exactly one hot class
    keep = sums == 1
    if (~keep).sum():
        warnings.warn(
            f"Dropping {(~keep).sum()} ISIC rows with non-1-hot labels.")
    gt = gt[keep].reset_index(drop=True)

    gt["label"] = [ISIC_CLASSES[i] for i in one_hot[keep].argmax(axis=1)]
    gt["image_path"] = gt["image"].apply(lambda x: str(
        ISIC_DIR / "ISIC_2019_Training_Input" / f"{x}.jpg"))

    # stratified splits
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=0.15, random_state=42)
    idx = np.arange(len(gt))
    trainval_idx, test_idx = next(splitter.split(idx, gt["label"].values))
    trainval = gt.iloc[trainval_idx].reset_index(drop=True)
    test = gt.iloc[test_idx].reset_index(drop=True)

    splitter2 = StratifiedShuffleSplit(
        n_splits=1, test_size=0.1765, random_state=42)  # ≈ 15% of total
    tr_idx, val_idx = next(splitter2.split(
        np.arange(len(trainval)), trainval["label"].values))
    train = trainval.iloc[tr_idx].reset_index(drop=True)
    val = trainval.iloc[val_idx].reset_index(drop=True)

    for df, split in [(train, "train"), (val, "val"), (test, "test")]:
        df["split"] = split

    all_df = pd.concat([train, val, test], ignore_index=True)
    all_df = all_df[["image", "label", "image_path", "split"]]
    all_df.to_csv(ISIC_DIR / "isic19_tidy.csv", index=False)

    # class counts + weights
    counts = all_df[all_df["split"] ==
                    "train"]["label"].value_counts().sort_index()
    weights = (counts.sum() / counts).apply(lambda x: math.sqrt(x))
    (ISIC_DIR / "isic19_class_weights.json").write_text(json.dumps(weights.to_dict(), indent=2))
    print("ISIC2019: saved isic19_tidy.csv and isic19_class_weights.json")
    print("ISIC train counts:\n", counts)


if __name__ == "__main__":
    build_ham()
    build_isic()
