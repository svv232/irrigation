"""
predict.py — Load best checkpoint, run inference on test.csv, produce submission.csv
"""
import os
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler

from model import IrrigationNet

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")
DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available()
          else "cpu")

LABEL_ORDER = ["Low", "Medium", "High"]
CATEGORICAL_COLS = [
    "Soil_Type", "Crop_Type", "Crop_Growth_Stage",
    "Season", "Irrigation_Type", "Water_Source",
    "Mulching_Used", "Region",
]
NUMERICAL_COLS = [
    "Soil_pH", "Soil_Moisture", "Organic_Carbon",
    "Electrical_Conductivity", "Temperature_C", "Humidity",
    "Rainfall_mm", "Sunlight_Hours", "Wind_Speed_kmh",
    "Field_Area_hectare", "Previous_Irrigation_mm",
]


def main():
    import sys
    use_full = "--full" in sys.argv
    # Fit encoders on the same data used for training
    if use_full:
        print("Using full model (trained on 100% train.csv)")
        train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    else:
        train_df = pd.read_csv(os.path.join(DATA_DIR, "train_split.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

    # Fit encoders on training data, transform test
    cat_dims = []
    cat_test = []
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        le.fit(train_df[col].astype(str))
        n = len(le.classes_)
        cat_dims.append((n + 1, min(50, n // 2 + 1)))
        mapped = [le.transform([v])[0] if v in le.classes_ else n for v in test_df[col].astype(str)]
        cat_test.append(mapped)

    scaler = StandardScaler()
    scaler.fit(train_df[NUMERICAL_COLS].values)
    num_test = scaler.transform(test_df[NUMERICAL_COLS].values)

    cat_tensor = torch.tensor(np.column_stack(cat_test), dtype=torch.long).to(DEVICE)
    num_tensor = torch.tensor(num_test, dtype=torch.float32).to(DEVICE)

    # Load checkpoint
    ckpt_path = os.path.join(MODEL_DIR, "full_model.pt" if use_full else "best_model.pt")
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    val_f1 = ckpt.get('val_f1')
    print(f"Loaded checkpoint: val_f1={f'{val_f1:.4f}' if val_f1 else 'N/A (full train)'} epoch={ckpt['epoch']}")

    model = IrrigationNet(ckpt["cat_dims"], ckpt["n_num"], ckpt["n_classes"]).to(DEVICE)
    # Strip _orig_mod. prefix from torch.compile state dicts
    state = ckpt["state_dict"]
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()

    # Inference in batches
    BATCH = 8192
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(test_df), BATCH):
            logits = model(cat_tensor[i:i+BATCH], num_tensor[i:i+BATCH])
            preds = logits.argmax(1).cpu().numpy()
            all_preds.append(preds)

    all_preds = np.concatenate(all_preds)
    # LabelEncoder sorts alphabetically: 0=High, 1=Low, 2=Medium
    target_enc = LabelEncoder()
    target_enc.fit(LABEL_ORDER)
    labels = target_enc.inverse_transform(all_preds)

    submission = pd.DataFrame({"id": test_df["id"], "Irrigation_Need": labels})
    out_path = os.path.join(os.path.dirname(__file__), "submission.csv")
    submission.to_csv(out_path, index=False)

    print(f"Submission saved: {out_path}")
    print(f"Shape: {submission.shape}")
    print(f"Distribution:\n{submission['Irrigation_Need'].value_counts().to_string()}")


if __name__ == "__main__":
    main()
