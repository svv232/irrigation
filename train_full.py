"""
train_full.py — Train best model on 100% of train.csv, save as full_model.pt
"""
import os, time, numpy as np, torch, torch.nn as nn
from sklearn.preprocessing import LabelEncoder, StandardScaler
from model import IrrigationNet, BATCH_SIZE, EPOCHS, LEARNING_RATE, WEIGHT_DECAY

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")
DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available()
          else "cpu")
SEED = 42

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

import pandas as pd

def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    os.makedirs(MODEL_DIR, exist_ok=True)

    print(f"device: {DEVICE}")
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    print(f"Training on FULL train.csv: {len(train_df)} rows")

    target_enc = LabelEncoder()
    target_enc.fit(LABEL_ORDER)
    y_train = target_enc.transform(train_df["Irrigation_Need"])

    cat_dims = []
    cat_arrays = []
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        le.fit(train_df[col].astype(str))
        n = len(le.classes_)
        cat_dims.append((n + 1, min(50, n // 2 + 1)))
        mapped = [le.transform([v])[0] if v in le.classes_ else n for v in train_df[col].astype(str)]
        cat_arrays.append(mapped)

    scaler = StandardScaler()
    num_train = scaler.fit_transform(train_df[NUMERICAL_COLS].values)

    cat_tr = torch.tensor(np.column_stack(cat_arrays), dtype=torch.long).to(DEVICE)
    num_tr = torch.tensor(num_train, dtype=torch.float32).to(DEVICE)
    y_tr = torch.tensor(y_train, dtype=torch.long).to(DEVICE)

    counts = np.bincount(y_train, minlength=len(LABEL_ORDER))
    weights = torch.tensor(len(y_tr) / (len(LABEL_ORDER) * counts), dtype=torch.float32).to(DEVICE)

    model = IrrigationNet(cat_dims, len(NUMERICAL_COLS), len(LABEL_ORDER)).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(weight=weights)

    use_bf16 = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
    use_amp = DEVICE == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler_amp = torch.amp.GradScaler(enabled=use_amp and not use_bf16)

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(y_tr), device=DEVICE)
        total_loss, nb = 0.0, 0

        for i in range(0, len(y_tr), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            opt.zero_grad()
            with torch.amp.autocast(device_type=DEVICE, enabled=use_amp, dtype=amp_dtype):
                loss = criterion(model(cat_tr[idx], num_tr[idx]), y_tr[idx])
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler_amp.step(opt)
            scaler_amp.update()
            total_loss += loss.item()
            nb += 1

        sched.step()
        avg_loss = total_loss / nb
        lr_now = sched.get_last_lr()[0]
        elapsed = time.time() - t0
        print(f"  [{epoch:3d}/{EPOCHS}]  loss={avg_loss:.4f}  lr={lr_now:.2e}  {elapsed:.0f}s")

    total_time = time.time() - t0
    # Save final state (no best-tracking since no validation)
    final_state = {k.replace("_orig_mod.", ""): v.cpu().clone() for k, v in model.state_dict().items()}

    ckpt_path = os.path.join(MODEL_DIR, "full_model.pt")
    torch.save({
        "state_dict": final_state,
        "cat_dims": cat_dims,
        "n_num": len(NUMERICAL_COLS),
        "n_classes": len(LABEL_ORDER),
        "val_f1": None,
        "epoch": EPOCHS,
    }, ckpt_path)
    print(f"\nFull model saved: {ckpt_path}")
    print(f"Training time: {total_time:.1f}s")

if __name__ == "__main__":
    main()
