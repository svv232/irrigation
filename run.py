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
# Optional imports from model.py for advanced features
# Agents can define any of these in model.py to control the training loop.
def _opt_import(name, default):
    try:
        return getattr(__import__("model", fromlist=[name]), name)
    except AttributeError:
        return default

FOCAL_GAMMA       = _opt_import("FOCAL_GAMMA", 0.0)          # 0 = standard CE, >0 = focal loss
OPTIMIZER         = _opt_import("OPTIMIZER", "adamw")         # "adamw", "adam", "sgd", "radam", "nadam"
MOMENTUM          = _opt_import("MOMENTUM", 0.9)              # for SGD
SCHEDULER         = _opt_import("SCHEDULER", "cosine")        # "cosine", "plateau", "onecycle", "step", "none"
WARMUP_EPOCHS     = _opt_import("WARMUP_EPOCHS", 0)           # linear warmup epochs before main scheduler
GRAD_CLIP_NORM    = _opt_import("GRAD_CLIP_NORM", 1.0)        # max gradient norm (0 = no clipping)
LABEL_SMOOTHING   = _opt_import("LABEL_SMOOTHING", 0.0)       # label smoothing for CE loss
USE_SWA           = _opt_import("USE_SWA", False)             # stochastic weight averaging
SWA_START_EPOCH   = _opt_import("SWA_START_EPOCH", 20)        # epoch to start SWA
SWA_LR            = _opt_import("SWA_LR", 1e-4)               # SWA learning rate
USE_COMPILE       = _opt_import("USE_COMPILE", True)          # torch.compile on CUDA
STEP_LR_STEP      = _opt_import("STEP_LR_STEP", 10)          # step size for StepLR
STEP_LR_GAMMA     = _opt_import("STEP_LR_GAMMA", 0.5)        # gamma for StepLR
PLATEAU_PATIENCE   = _opt_import("PLATEAU_PATIENCE", 5)       # patience for ReduceLROnPlateau
PLATEAU_FACTOR     = _opt_import("PLATEAU_FACTOR", 0.5)       # factor for ReduceLROnPlateau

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
def compute_diagnostics(model, cat, num, y_true, criterion, use_amp=False, amp_dtype=torch.float16):
    """Full eval pass returning dict of metrics."""
    model.eval()
    all_logits = []
    with torch.no_grad(), torch.amp.autocast(device_type=str(cat.device).split(":")[0], enabled=use_amp, dtype=amp_dtype):
        for i in range(0, len(y_true), BATCH_SIZE):
            all_logits.append(model(cat[i:i+BATCH_SIZE], num[i:i+BATCH_SIZE]))
    logits = torch.cat(all_logits, dim=0).float()  # ensure float32 for stable softmax
    # Replace any NaN logits with 0 (can happen with compile + BF16)
    logits = torch.nan_to_num(logits, nan=0.0)
    probs = torch.softmax(logits, dim=1).clamp(min=1e-7, max=1.0)
    # Use standard CE for diagnostics loss (focal loss may differ)
    loss = nn.functional.cross_entropy(logits, y_true).item()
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
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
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
    if DEVICE == "cuda" and USE_COMPILE:
        model = torch.compile(model)
    n_params = sum(p.numel() for p in model.parameters())

    # ── Optimizer (configurable from model.py via OPTIMIZER) ──
    opt_name = OPTIMIZER.lower()
    if opt_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    elif opt_name == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    elif opt_name == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
                              momentum=MOMENTUM, nesterov=True)
    elif opt_name == "radam":
        opt = torch.optim.RAdam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    elif opt_name == "nadam":
        opt = torch.optim.NAdam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    else:
        raise ValueError(f"Unknown OPTIMIZER: {OPTIMIZER!r}")

    # ── Scheduler (configurable from model.py via SCHEDULER) ──
    sched_epochs = EPOCHS - WARMUP_EPOCHS
    sched_name = SCHEDULER.lower()
    if sched_name == "cosine":
        main_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sched_epochs)
    elif sched_name == "plateau":
        main_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE)
    elif sched_name == "onecycle":
        steps_per_epoch = (len(y_tr) + BATCH_SIZE - 1) // BATCH_SIZE
        main_sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=LEARNING_RATE, epochs=sched_epochs, steps_per_epoch=steps_per_epoch)
    elif sched_name == "step":
        main_sched = torch.optim.lr_scheduler.StepLR(opt, step_size=STEP_LR_STEP, gamma=STEP_LR_GAMMA)
    elif sched_name == "none":
        main_sched = None
    else:
        raise ValueError(f"Unknown SCHEDULER: {SCHEDULER!r}")

    # Warmup: linear ramp from lr/20 to lr
    if WARMUP_EPOCHS > 0:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1/20, total_iters=WARMUP_EPOCHS)
        if main_sched is not None:
            sched = torch.optim.lr_scheduler.SequentialLR(
                opt, schedulers=[warmup_sched, main_sched], milestones=[WARMUP_EPOCHS])
        else:
            sched = warmup_sched
    else:
        sched = main_sched

    # ── Loss function ──
    if FOCAL_GAMMA > 0:
        class FocalCELoss(nn.Module):
            def __init__(self, weight, gamma, label_smoothing):
                super().__init__()
                self.weight = weight
                self.gamma = gamma
                self.label_smoothing = label_smoothing
            def forward(self, logits, targets):
                ce = nn.functional.cross_entropy(logits, targets, weight=self.weight,
                                                  label_smoothing=self.label_smoothing, reduction='none')
                pt = torch.exp(-ce)
                return ((1 - pt) ** self.gamma * ce).mean()
        criterion = FocalCELoss(weights, FOCAL_GAMMA, LABEL_SMOOTHING)
    else:
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=LABEL_SMOOTHING)

    # ── SWA (Stochastic Weight Averaging) ──
    swa_model = None
    if USE_SWA:
        swa_model = torch.optim.swa_utils.AveragedModel(model)
        swa_sched = torch.optim.swa_utils.SWALR(opt, swa_lr=SWA_LR)

    # ── AMP: BF16 on CUDA (H200 native), FP16 fallback ──
    use_bf16 = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
    use_amp = DEVICE == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler(enabled=use_amp and not use_bf16)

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
    print(f"  optimizer:    {OPTIMIZER}")
    print(f"  scheduler:    {SCHEDULER}" + (f" (warmup={WARMUP_EPOCHS})" if WARMUP_EPOCHS else ""))
    print(f"  grad_clip:    {GRAD_CLIP_NORM}" + (" (off)" if GRAD_CLIP_NORM == 0 else ""))
    if FOCAL_GAMMA > 0: print(f"  focal_gamma:  {FOCAL_GAMMA}")
    if LABEL_SMOOTHING > 0: print(f"  label_smooth: {LABEL_SMOOTHING}")
    if USE_SWA: print(f"  SWA:          start={SWA_START_EPOCH} lr={SWA_LR}")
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
            opt.zero_grad()
            with torch.amp.autocast(device_type=DEVICE, enabled=use_amp, dtype=amp_dtype):
                loss = criterion(model(cat_tr[idx], num_tr[idx]), y_tr[idx])
            scaler.scale(loss).backward()

            # Track gradient norm (unscale first for accurate norms)
            scaler.unscale_(opt)
            if GRAD_CLIP_NORM > 0:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
            else:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float('inf'))
            total_grad_norm += gn.item()

            scaler.step(opt)
            scaler.update()
            total_loss += loss.item()
            nb += 1

            # OneCycleLR steps per batch, not per epoch
            if sched_name == "onecycle" and epoch > WARMUP_EPOCHS:
                main_sched.step()

        avg_grad_norm = total_grad_norm / nb

        # Step scheduler (skip for onecycle which steps per batch)
        if USE_SWA and epoch >= SWA_START_EPOCH:
            swa_model.update_parameters(model)
            swa_sched.step()
        elif sched is not None and sched_name != "onecycle":
            if sched_name == "plateau":
                pass  # stepped after val_d computed below
            else:
                sched.step()
        lr_now = opt.param_groups[0]["lr"]

        # Diagnostics — train only every 5 epochs (expensive on 504k rows)
        val_d = compute_diagnostics(model, cat_va, num_va, y_va, criterion, use_amp, amp_dtype)
        if epoch % 5 == 0 or epoch == EPOCHS:
            train_d = compute_diagnostics(model, cat_tr, num_tr, y_tr, criterion, use_amp, amp_dtype)
        else:
            train_d = {"loss": total_loss / nb, "macro_f1": 0.0}

        elapsed = time.time() - t0
        print_epoch_trace(epoch, EPOCHS, train_d, val_d, avg_grad_norm, lr_now, elapsed)

        history.append({
            "epoch": epoch,
            "train_loss": train_d["loss"], "val_loss": val_d["loss"],
            "train_f1": train_d.get("macro_f1", 0.0), "val_f1": val_d["macro_f1"],
            "grad_norm": avg_grad_norm, "lr": lr_now,
        })

        # Step plateau scheduler using val metric
        if sched_name == "plateau" and sched is not None and not (USE_SWA and epoch >= SWA_START_EPOCH):
            main_sched.step(val_d["macro_f1"])

        if val_d["macro_f1"] > best_f1:
            best_f1 = val_d["macro_f1"]
            best_epoch = epoch
            best_state = {k.replace("_orig_mod.", ""): v.cpu().clone() for k, v in model.state_dict().items()}

    total_time = time.time() - t0

    # ── Restore best (or SWA) & full report ──
    if USE_SWA and swa_model is not None:
        # Manually update BN stats for SWA model (update_bn doesn't support multi-input)
        swa_model.train()
        for mod in swa_model.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
                mod.running_mean.zero_()
                mod.running_var.fill_(1)
                mod.num_batches_tracked.zero_()
        with torch.no_grad():
            for i in range(0, len(y_tr), BATCH_SIZE):
                swa_model(cat_tr[i:i+BATCH_SIZE], num_tr[i:i+BATCH_SIZE])
        model = swa_model.module
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"\n  SWA: using averaged weights from epoch {SWA_START_EPOCH}+")
    else:
        model.load_state_dict(best_state)
    model.to(DEVICE)
    train_final = compute_diagnostics(model, cat_tr, num_tr, y_tr, criterion, use_amp, amp_dtype)
    val_final = compute_diagnostics(model, cat_va, num_va, y_va, criterion, use_amp, amp_dtype)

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
