"""
One-time 80/20 stratified split. Run once, then never touch.
"""
import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

train_full = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
train_split, val_split = train_test_split(
    train_full, test_size=0.20, random_state=42,
    stratify=train_full["Irrigation_Need"],
)
train_split.to_csv(os.path.join(DATA_DIR, "train_split.csv"), index=False)
val_split.to_csv(os.path.join(DATA_DIR, "val_split.csv"), index=False)

print(f"Train: {len(train_split)}  Val: {len(val_split)}")
print(train_split["Irrigation_Need"].value_counts().to_string())
