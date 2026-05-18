import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HAM = ROOT/"data/HAM10000/ham_tidy.csv"
ISIC = ROOT/"data/ISIC2019/isic19_tidy.csv"


def plot_counts(csv_path, title):
    df = pd.read_csv(csv_path)
    train = df[df["split"] == "train"]
    ax = sns.countplot(x="label", data=train,
                       order=sorted(train["label"].unique()))
    ax.set_title(title)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


plot_counts(HAM, "HAM10000 Train Class Distribution")
plot_counts(ISIC, "ISIC 2019 Train Class Distribution")
