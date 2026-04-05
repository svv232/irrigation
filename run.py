"""
run.py — Training harness with rich diagnostics. READ-ONLY.
Imports model + hyperparams from model.py, trains, and prints a full trace
so the autoresearch agent can assess model quality and health.
"""
import os, sys, time, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    f1_score, accuracy_score, classification_report,
    confusion_matrix, log_loss,
)

from model import IrrigationNet, BATCH_SIZE, EPOCHS, LEARNING_RATE, WEIGHT_DECAY

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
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


# ── Data ────────────────────────────────────────────────────────────────
def load_data():
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train_split.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "val_split.csv"))

    target_enc = LabelEncoder()
    target_enc.fit(LABEL_ORDER)
    y_train = target_enc.transform(train_df["Irrigation_Need"])
    y_val = target_enc.transform(val_df["Irrigation_Need"])

    cat_dims = []
    cat_arrays = {"train": [], "val": []}

    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        le.fit(train_df[col].astype(str))
        n = len(le.classes_)
        cat_dims.append((n + 1, min(50, n // 2 + 1)))
        for split, df in [("train", train_df), ("val", val_df)]:
            mapped = [le.transform([v])[0] if v in le.classes_ else n for v in df[col].astype(str)]
            cat_arrays[split].append(mapped)

    scaler = StandardScaler()
    num_train = scaler.fit_transform(train_df[NUMERICAL_COLS].values)
    num_val = scaler.transform(val_df[NUMERICAL_COLS].values)

    def T(cat, num, y):
        return (torch.tensor(np.column_stack(cat), dtype=torch.long),
                torch.tensor(num, dtype=torch.float32),
                torch.tensor(y, dtype=torch.long))

    return T(cat_arrays["train"], num_train, y_train), T(cat_arrays["val"], num_val, y_val), cat_dims


# ── Diagnostics ─────────────────────────────────────────────────────────
def compute_diagnostics(model, cat, num, y_true, criterion):
    """Full eval pass returning dict of metrics."""
    model.eval()
    all_logits = []
    with torch.no_grad():
        for i in range(0, len(y_true), BATCH_SIZE):
            all_logits.append(model(cat[i:i+BATCH_SIZE], num[i:i+BATCH_SIZE]))
    logits = torch.cat(all_logits, dim=0)
    probs = torch.softmax(logits, dim=1)
    loss = criterion(logits, y_true).item()
    preds = logits.argmax(1).cpu().numpy()
    y_np = y_true.cpu().numpy()
    probs_np = probs.cpu().numpy()

    # Per-class confidence
    pred_conf = probs.max(dim=1).values.cpu().numpy()
    correct_mask = preds == y_np

    # Entropy of predictions (model uncertainty)
    entropy = -(probs_np * np.log(probs_np + 1e-12)).sum(axis=1)

    return {
        "loss": loss,
        "accuracy": accuracy_score(y_np, preds),
        "macro_f1": f1_score(y_np, preds, average="macro"),
        "weighted_f1": f1_score(y_np, preds, average="weighted"),
        "per_class_f1": dict(zip(LABEL_ORDER, f1_score(y_np, preds, average=None).tolist())),
        "confusion_matrix": confusion_matrix(y_np, preds).tolist(),
        "log_loss": log_loss(y_np, probs_np, labels=[0, 1, 2]),
        "mean_confidence": float(pred_conf.mean()),
        "mean_confidence_correct": float(pred_conf[correct_mask].mean()) if correct_mask.any() else 0.0,
        "mean_confidence_wrong": float(pred_conf[~correct_mask].mean()) if (~correct_mask).any() else 0.0,
        "mean_entropy": float(entropy.mean()),
        "high_entropy_pct": float((entropy > 0.8).mean()),  # fraction of uncertain predictions
        "class_report": classification_report(y_np, preds, target_names=LABEL_ORDER, digits=4),
        "pred_distribution": {LABEL_ORDER[i]: int((preds == i).sum()) for i in range(len(LABEL_ORDER))},
    }


def print_epoch_trace(epoch, epochs, train_d, val_d, grad_norm, lr, elapsed):
    """Compact per-epoch trace line."""
    gap = train_d["loss"] - val_d["loss"]
    overfit = "OVERFIT" if gap < -0.05 else "ok"
    print(f"  [{epoch:3d}/{epochs}]  "
          f"tr_loss={train_d['loss']:.4f}  val_loss={val_d['loss']:.4f}  gap={gap:+.4f}({overfit})  "
          f"val_f1={val_d['macro_f1']:.4f}  val_acc={val_d['accuracy']:.4f}  "
          f"entropy={val_d['mean_entropy']:.3f}  conf={val_d['mean_confidence']:.3f}  "
          f"grad_norm={grad_norm:.4f}  lr={lr:.2e}  {elapsed:.0f}s")


def print_full_report(tag, d):
    """Detailed report block."""
    print(f"\n{'─'*60}")
    print(f"  {tag} DIAGNOSTICS")
    print(f"{'─'*60}")
    print(f"  loss:          {d['loss']:.6f}")
    print(f"  log_loss:      {d['log_loss']:.6f}")
    print(f"  accuracy:      {d['accuracy']:.6f}")
    print(f"  macro_f1:      {d['macro_f1']:.6f}")
    print(f"  weighted_f1:   {d['weighted_f1']:.6f}")
    print(f"\n  Per-class F1:  {json.dumps(d['per_class_f1'], indent=None)}")
    print(f"  Pred dist:     {json.dumps(d['pred_distribution'], indent=None)}")
    print(f"\n  Confidence — mean: {d['mean_confidence']:.4f}  "
          f"correct: {d['mean_confidence_correct']:.4f}  "
          f"wrong: {d['mean_confidence_wrong']:.4f}")
    print(f"  Entropy — mean: {d['mean_entropy']:.4f}  high_entropy_pct: {d['high_entropy_pct']:.4f}")
    print(f"\n  Confusion matrix (rows=true, cols=pred):")
    cm = d["confusion_matrix"]
    print(f"  {'':>10} {'Low':>8} {'Medium':>8} {'High':>8}")
    for i, row in enumerate(cm):
        print(f"  {LABEL_ORDER[i]:>10} {row[0]:>8} {row[1]:>8} {row[2]:>8}")
    print(f"\n{d['class_report']}")


# ── Training ────────────────────────────────────────────────────────────
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)

    print(f"device: {DEVICE}")
    print(f"loading data...")

    train_t, val_t, cat_dims = load_data()
    cat_tr, num_tr, y_tr = [x.to(DEVICE) for x in train_t]
    cat_va, num_va, y_va = [x.to(DEVICE) for x in val_t]

    # Class weights for imbalance
    counts = np.bincount(train_t[2].numpy(), minlength=len(LABEL_ORDER))
    weights = torch.tensor(len(y_tr) / (len(LABEL_ORDER) * counts), dtype=torch.float32).to(DEVICE)

    model = IrrigationNet(cat_dims, len(NUMERICAL_COLS), len(LABEL_ORDER)).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(weight=weights)

    # ── Header ──
    print(f"\n{'='*60}")
    print(f"  MODEL SUMMARY")
    print(f"{'='*60}")
    print(f"  arch:         {model.__class__.__name__}")
    print(f"  params:       {n_params:,}")
    print(f"  train_rows:   {len(y_tr):,}")
    print(f"  val_rows:     {len(y_va):,}")
    print(f"  batch_size:   {BATCH_SIZE}")
    print(f"  epochs:       {EPOCHS}")
    print(f"  lr:           {LEARNING_RATE}")
    print(f"  weight_decay: {WEIGHT_DECAY}")
    print(f"  class_weights:{[f'{w:.3f}' for w in weights.cpu().tolist()]}")
    print(f"{'='*60}\n")

    best_f1, best_epoch, best_state = 0.0, 0, None
    history = []
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(y_tr), device=DEVICE)
        total_loss, nb, total_grad_norm = 0.0, 0, 0.0

        for i in range(0, len(y_tr), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            loss = criterion(model(cat_tr[idx], num_tr[idx]), y_tr[idx])
            opt.zero_grad()
            loss.backward()

            # Track gradient norm
            gn = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    gn += p.grad.data.norm(2).item() ** 2
            total_grad_norm += gn ** 0.5

            opt.step()
            total_loss += loss.item()
            nb += 1

        avg_grad_norm = total_grad_norm / nb
        sched.step()
        lr_now = sched.get_last_lr()[0]

        # Diagnostics on both splits
        train_d = compute_diagnostics(model, cat_tr, num_tr, y_tr, criterion)
        val_d = compute_diagnostics(model, cat_va, num_va, y_va, criterion)

        elapsed = time.time() - t0
        print_epoch_trace(epoch, EPOCHS, train_d, val_d, avg_grad_norm, lr_now, elapsed)

        history.append({
            "epoch": epoch,
            "train_loss": train_d["loss"], "val_loss": val_d["loss"],
            "train_f1": train_d["macro_f1"], "val_f1": val_d["macro_f1"],
            "grad_norm": avg_grad_norm, "lr": lr_now,
        })

        if val_d["macro_f1"] > best_f1:
            best_f1 = val_d["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    total_time = time.time() - t0

    # ── Restore best & full report ──
    model.load_state_dict(best_state)
    model.to(DEVICE)
    train_final = compute_diagnostics(model, cat_tr, num_tr, y_tr, criterion)
    val_final = compute_diagnostics(model, cat_va, num_va, y_va, criterion)

    print_full_report("TRAIN (best checkpoint)", train_final)
    print_full_report("VALIDATION (best checkpoint)", val_final)

    # ── Overfitting analysis ──
    print(f"\n{'─'*60}")
    print(f"  OVERFITTING ANALYSIS")
    print(f"{'─'*60}")
    loss_gap = train_final["loss"] - val_final["loss"]
    f1_gap = train_final["macro_f1"] - val_final["macro_f1"]
    print(f"  train_loss - val_loss:  {loss_gap:+.6f}")
    print(f"  train_f1 - val_f1:     {f1_gap:+.6f}")
    if f1_gap > 0.05:
        print(f"  WARNING: significant overfitting detected (f1 gap > 0.05)")
    elif f1_gap > 0.02:
        print(f"  MILD: some overfitting (f1 gap 0.02-0.05)")
    else:
        print(f"  OK: minimal overfitting")

    # Loss trend check
    if len(history) >= 5:
        last5_val = [h["val_loss"] for h in history[-5:]]
        if all(last5_val[i] <= last5_val[i+1] for i in range(4)):
            print(f"  WARNING: val_loss rising for last 5 epochs — likely overfitting or LR issue")
        last5_f1 = [h["val_f1"] for h in history[-5:]]
        if all(last5_f1[i] >= last5_f1[i+1] for i in range(4)):
            print(f"  WARNING: val_f1 declining for last 5 epochs")

    # ── Summary ──
    print(f"\n{'='*60}")
    print(f"  RESULT SUMMARY")
    print(f"{'='*60}")
    print(f"  best_val_f1:       {best_f1:.6f}")
    print(f"  best_val_accuracy: {val_final['accuracy']:.6f}")
    print(f"  best_val_log_loss: {val_final['log_loss']:.6f}")
    print(f"  best_epoch:        {best_epoch}/{EPOCHS}")
    print(f"  training_seconds:  {total_time:.1f}")
    print(f"  params:            {n_params:,}")
    print(f"{'='*60}")

    # ── Save checkpoint ──
    ckpt_path = os.path.join(MODEL_DIR, "best_model.pt")
    torch.save({
        "state_dict": best_state,
        "cat_dims": cat_dims,
        "n_num": len(NUMERICAL_COLS),
        "n_classes": len(LABEL_ORDER),
        "val_f1": best_f1,
        "epoch": best_epoch,
    }, ckpt_path)
    print(f"\n  checkpoint saved: {ckpt_path}")

    return best_f1


if __name__ == "__main__":
    main()
