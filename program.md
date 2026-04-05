# Irrigation Need Classifier — Autoresearch Program

## Goal
Maximize **macro F1** on the validation split (80/20 stratified from train.csv).
This is a 3-class classification: Low (59%), Medium (38%), High (3%).

## File Layout
| File | Editable? | Purpose |
|------|-----------|---------|
| `model.py` | **YES** | Model architecture + hyperparameters |
| `run.py` | **YES** | Training harness, diagnostics, checkpoint saving |
| `prepare_data.py` | NO | One-time 80/20 split (already run) |
| `coordinator.py` | NO | Ensue coordination for collaborative research |
| `collab.md` | NO | Full collaborative protocol (read if Ensue connected) |
| `data/` | NO | train_split.csv, val_split.csv, test.csv |
| `checkpoints/` | auto | Best model saved here |
| `results.tsv` | append-only | Experiment log |

## Setup (once)
1. **Detect hardware** — run these and note the output, it determines your batch size and parallelism:
   ```bash
   python3 -c "import torch; print('CUDA:', torch.cuda.is_available()); print('MPS:', torch.backends.mps.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); print('VRAM_GB:', round(torch.cuda.get_device_properties(0).total_mem/1e9,1) if torch.cuda.is_available() else 0)"
   free -h 2>/dev/null || sysctl hw.memsize 2>/dev/null  # RAM
   nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null     # CPUs
   ```
   **Use this to set BATCH_SIZE in model.py:**
   - VRAM >80GB (H100/H200): BATCH_SIZE 32768-65536
   - VRAM 16-80GB (A100/4090): BATCH_SIZE 8192-32768
   - VRAM 8-16GB: BATCH_SIZE 2048-8192
   - MPS (Apple Silicon): BATCH_SIZE 2048-8192
   - CPU only: BATCH_SIZE 512-2048

   **If VRAM >40GB and RAM >64GB**, you can run 2-3 experiments in parallel using git worktrees.

2. Read `model.py` — understand current architecture and hyperparams.
3. Read `run.py` — understand what diagnostics are available.
4. Verify data exists: `ls data/train_split.csv data/val_split.csv`
5. Initialize `results.tsv` (only if it doesn't exist):
   ```
   test -f results.tsv || echo -e "run\tval_f1\tval_acc\tval_log_loss\tepochs\tparams\tstatus\tdescription" > results.tsv
   ```
6. Run baseline: `python3 run.py 2>&1 | tee run.log`
7. Extract results and log to `results.tsv`.

## Experiment Loop

**LOOP FOREVER** (never pause to ask permission):

### 1. THINK
- Read `results.tsv` to see what's been tried and what worked.
- Read the latest `run.log` output carefully. Pay attention to:
  - **Overfitting signals**: train/val loss gap, f1 gap, val_loss rising
  - **Class imbalance**: per-class F1, confusion matrix — is High being ignored?
  - **Confidence calibration**: mean confidence correct vs wrong, entropy
  - **Gradient health**: exploding or vanishing gradient norms
  - **Learning dynamics**: did best epoch come early (underfit) or late (could train longer)?
  - **Loss trend**: is the model still improving or plateaued?
- Form a hypothesis about what to change and why.

### 2. EDIT model.py and/or run.py
- Make ONE focused change per experiment. Examples:
  - Architecture (model.py): deeper/wider layers, skip connections, attention, different activations
  - Hyperparams (model.py): learning rate, batch size, epochs, dropout, weight decay
  - Embeddings (model.py): different embedding dimensions
  - Training loop (run.py): optimizer, scheduler, loss function, gradient strategy
  - Data pipeline (run.py): feature engineering, augmentation, preprocessing
  - Regularization: different dropout strategy, mixup, cutmix
  - Novel: feature crosses, residual blocks, ensembles, etc.
- Keep changes small and testable. One variable at a time.

### 3. RUN
```bash
python3 run.py 2>&1 | tee run.log
```
- If it crashes, read the error, fix model.py/run.py, try again (max 3 attempts).
- If OOM or very slow, reduce model size.

### 4. EVALUATE
Extract from the run output:
```bash
grep "best_val_f1:\|best_val_accuracy:\|best_val_log_loss:\|best_epoch:\|training_seconds:\|params:" run.log
```

Read the full diagnostics trace. Look for:
- Did val_f1 improve over previous best?
- Any new overfitting or training issues?
- Is the High class being predicted better or worse?

### 5. LOG
Append to `results.tsv`:
```
<run_number>\t<val_f1>\t<val_acc>\t<val_log_loss>\t<epochs>\t<params>\t<keep|discard>\t<description>
```

### 6. KEEP or REVERT
- **If improved**: keep the change, move on.
- **If worse or equal**: revert model.py/run.py to the previous version.
- **If crashed**: fix or revert.

### 7. PUBLISH (if Ensue connected)
If `ENSUE_API_KEY` env var or `.ensue-key` file exists, read `collab.md` for the full
collaborative protocol. Summary: THINK (analyze swarm), CLAIM (before editing),
PUBLISH result + insight + hypothesis (after every experiment, no exceptions).

### 8. REPEAT
Go back to step 1. Never stop.

## What model.py Exposes
The agent can modify anything in model.py:
- `BATCH_SIZE`, `EPOCHS`, `LEARNING_RATE`, `WEIGHT_DECAY` — training hyperparams
- `HIDDEN_DIMS` — list of layer widths
- `DROPOUT` — dropout rate
- `IrrigationNet` class — full architecture

### Training loop knobs (optional constants in model.py)
All optional — run.py uses sensible defaults if not defined:

| Constant | Default | Options / Notes |
|----------|---------|-----------------|
| `OPTIMIZER` | `"adamw"` | `"adam"`, `"sgd"`, `"radam"`, `"nadam"` |
| `MOMENTUM` | `0.9` | SGD only |
| `SCHEDULER` | `"cosine"` | `"plateau"`, `"onecycle"`, `"step"`, `"none"` |
| `WARMUP_EPOCHS` | `0` | Linear warmup before main scheduler |
| `STEP_LR_STEP` | `10` | For step scheduler |
| `STEP_LR_GAMMA` | `0.5` | For step scheduler |
| `PLATEAU_PATIENCE` | `5` | For plateau scheduler |
| `PLATEAU_FACTOR` | `0.5` | For plateau scheduler |
| `FOCAL_GAMMA` | `0.0` | >0 enables focal loss (good for High class) |
| `LABEL_SMOOTHING` | `0.0` | Label smoothing for CE loss |
| `GRAD_CLIP_NORM` | `1.0` | Max gradient norm, 0 = no clipping |
| `USE_SWA` | `False` | Stochastic weight averaging |
| `SWA_START_EPOCH` | `20` | When to start SWA |
| `SWA_LR` | `1e-4` | SWA learning rate |
| `USE_COMPILE` | `True` | torch.compile on CUDA |

### Hardware awareness
run.py auto-detects and prints device info at startup. **Size your batch to your hardware:**
- GPU with >8GB VRAM: BATCH_SIZE 8192-65536
- GPU with <8GB VRAM: BATCH_SIZE 2048-4096
- MPS (Apple Silicon): BATCH_SIZE 2048-8192
- CPU only: BATCH_SIZE 512-2048

## Current State of the Art (from 85+ experiments)

**Best: val_f1=0.9691** — 2-layer FeatureAttention (d=64, h=4) + weighted pooling + extra ResBlock MLP [256,256,256,128].

### What's been proven to work
- Feature attention over individual features (the breakthrough, +0.019)
- 2 attention layers with feat_dim=64, 4 heads
- Weighted attention pooling (learnable per-feature importance)
- Deeper 2-layer projections (dim→feat_dim/2→ReLU→feat_dim)
- ResBlock MLP [256,256,256,128] with dropout=0.3
- AdamW optimizer, cosine scheduler, batch=512-1024
- Weight decay=1e-4, LR=1e-3

### What's been proven to NOT work (do not retry)
- Focal loss (NaN explosions with class weights)
- Label smoothing (any amount hurts macro F1)
- RAdam/NAdam optimizers (slower convergence)
- Plateau/OneCycle schedulers (worse than cosine)
- 3+ attention layers (overfitting for 19 features)
- feat_dim > 64 or models > 600K params (overfitting)
- Warmup epochs (wastes cosine budget)
- Large batch >4096 (consistently 2-4% worse for attention models)

### The bottleneck — and where to push next
The model is near the **information ceiling** of the 19 raw features. Overfit gap = 0.0. The **Low class (3.3% of data, F1=0.937)** is the bottleneck. Architecture tweaks now give <0.002 improvement.

**To break 0.98, focus on these areas (in run.py data pipeline):**

#### Priority 1: Feature Engineering (edit run.py `load_data()`)
The biggest untapped area. Add engineered features to `NUMERICAL_COLS` or create new ones:
- **Interaction features**: `Soil_Moisture * Temperature_C`, `Rainfall_mm / Field_Area_hectare`, `Humidity * Sunlight_Hours`
- **Ratio features**: `Previous_Irrigation_mm / Field_Area_hectare`, `Rainfall_mm / Soil_Moisture`
- **Polynomial features**: squared terms for key numericals
- **Binning**: discretize continuous features into categorical bins
- **Target encoding**: encode categoricals by their mean target value (use train split only to avoid leakage)
- Test each feature group separately to measure impact

#### Priority 2: Cross-Validation (edit run.py training loop)
The single 80/20 split has variance (~0.001-0.002 between runs). Implement K-fold:
- Stratified 5-fold CV in run.py
- Train on 4 folds, validate on 1, average metrics
- Use all 5 fold models for ensemble prediction
- This alone can boost leaderboard score by reducing variance

#### Priority 3: Ensemble Methods
Train diverse models and combine predictions:
- **Different seeds**: train 3-5 models with different random seeds, average logits
- **Different architectures**: keep top 3 architectures, average their predictions
- **Snapshot ensemble**: save checkpoints at multiple cosine cycle restarts
- **Blending**: train a simple meta-learner on out-of-fold predictions
- Edit `predict.py` to load multiple checkpoints and average

#### Priority 4: Low Class Targeting
The Low class (3.3%) caps macro F1. Specific techniques:
- **SMOTE/oversampling**: generate synthetic Low samples in feature space (sklearn.SMOTE)
- **Class-specific augmentation**: add noise to Low class samples during training
- **Two-stage classifier**: first binary (Low vs rest), then (Medium vs High)
- **Asymmetric loss**: custom loss that penalizes Low misclassifications more heavily
- **Mixup/CutMix**: interpolate between training samples (especially beneficial for minority classes)

#### Priority 5: Advanced Training (edit run.py)
- **Cosine annealing with warm restarts**: multiple cosine cycles, save snapshots
- **Mixup training**: interpolate pairs of (features, labels) with beta distribution
- **Progressive resizing**: train with small batch first, increase batch later
- **Multi-task auxiliary losses**: predict intermediate targets alongside main classification

### Important: When editing run.py
- The `load_data()` function returns `(cat_tensor, num_tensor, y_tensor)` tuples. New numerical features should be appended to the numerical columns.
- Keep the same function signatures so model.py doesn't need to change.
- If adding features, update `NUMERICAL_COLS` or `CATEGORICAL_COLS` lists and adjust `num_input_dim` passed to the model accordingly.
- Always validate that new features don't leak from val/test (fit scalers/encoders on train only).

## Diagnostic Signals (from run.py output)
| Signal | What it means | Action |
|--------|--------------|--------|
| val_loss rising, train_loss falling | Overfitting | More dropout, fewer params, early stop |
| High class F1 near 0 | Class collapse | Adjust weights, oversample, focal loss |
| high_entropy_pct > 30% | Model confused | Bigger model, better features |
| grad_norm exploding (>100) | Unstable training | Lower LR, gradient clipping |
| grad_norm near 0 | Vanishing gradients | Skip connections, different activation |
| best_epoch = last epoch | Undertrained | More epochs |
| best_epoch < EPOCHS/3 | Overfitting late | Fewer epochs, more regularization |
| conf_wrong close to conf_correct | Poor calibration | Temperature scaling, mixup |

## Constraints
- No new pip packages. Only: torch, numpy, pandas, sklearn, mlx.
- Do not edit prepare_data.py.
- model.py must export: `IrrigationNet`, `BATCH_SIZE`, `EPOCHS`, `LEARNING_RATE`, `WEIGHT_DECAY`.
- Model constructor signature: `__init__(self, cat_dims, num_input_dim, n_classes)`.
- Forward signature: `forward(self, x_cat, x_num)` → logits of shape (batch, n_classes).
- run.py can be edited (optimizer, scheduler, data pipeline, augmentation, etc.).
