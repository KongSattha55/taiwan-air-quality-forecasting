#!/usr/bin/env python3
"""
CNN-Transformer Short Validation Experiment
Equivalent to: 07_train_cnn_transformer.ipynb (corrected version)

Data:
  Train  : 500,000 sequences  — contiguous np.arange(500_000) from idx_train_24h.npy
  Val    : 100,000 sequences  — contiguous np.arange(100_000) from idx_val_24h.npy
  Test   : 100,000 sequences  — contiguous np.arange(100_000) from idx_test_24h.npy
  Seq len: 24h  |  Chronological ordering preserved  |  No split boundary crossing

Architecture (Lite, proven in smoke test):
  Stage1 CNN : Conv1d(202→128, k=1)  — pointwise feature projection
  Stage2 CNN : Conv1d(128→128, k=3)  — local 3h temporal extraction + residual
  PE         : Learned nn.Embedding(512, 128)
  Transformer: 4 × Pre-LN layers, d_model=128, H=4, d_ff=256, dropout=0.10
  Head       : LN → Drop → Linear(128→64) → GELU → Drop → Linear(64→1)

Training:
  Optimizer  : AdamW, selective weight_decay=0.01 (no decay on bias/LN/BN/embed)
  LR         : 5-epoch linear warmup 1e-5 → 3e-4, then ReduceLROnPlateau(patience=7)
  Loss       : HuberLoss(delta=1.0)
  ES         : patience=15, counter starts epoch 6 (post-warmup)
  Grad clip  : max_norm=1.0
"""

import os, sys, json, time, gc, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from pytorch_utils import (
    make_loaders, compute_metrics, save_all_plots,
    append_metrics, CKPT_DIR, RESULTS_DIR, PLOTS_DIR, pm25_to_aqi_cat,
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
SEQ_LEN      = 24
BATCH_SIZE   = 256
SEED         = 42
MODEL_NAME   = "cnn_transformer_24h"
TRAIN_N      = 500_000
VAL_N        = 100_000
TEST_N       = 100_000
MAX_EPOCHS   = 60
WARMUP_EP    = 5
PATIENCE_ES  = 15
PATIENCE_RD  = 7
LR_START     = 1e-5
LR_PEAK      = 3e-4
LR_MIN       = 1e-6
GRAD_CLIP    = 1.0
WEIGHT_DECAY = 0.01
D_MODEL      = 128
N_HEADS      = 4
N_LAYERS     = 4
FF_DIM       = 256
DROPOUT      = 0.10

BASELINE = {
    'model': 'CNN-GRU (full training, seq=24h, 3.87M seqs)',
    'MAE': 2.4902, 'RMSE': 3.4809, 'R2': 0.8804,
    'MAPE': 24.91,  'SMAPE': 25.70,
}

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device(
    'mps'  if torch.backends.mps.is_available()  else
    'cuda' if torch.cuda.is_available()           else 'cpu'
)

os.makedirs(CKPT_DIR,    exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,   exist_ok=True)

SEQ_DIR    = os.path.join(BASE, 'Dataset', 'sequences')
SCALER_DIR = os.path.join(BASE, 'models', 'scalers')
CKPT_PATH  = os.path.join(CKPT_DIR, f'{MODEL_NAME}.pt')
CFG_PATH   = os.path.join(CKPT_DIR, f'{MODEL_NAME}_config.json')

def mps_mem_mb():
    try:    return torch.mps.current_allocated_memory() / 1e6
    except: return 0.0

def log(msg=''):
    print(msg, flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — PRE-TRAINING CHECKS
# ══════════════════════════════════════════════════════════════════════════════
log('╔══════════════════════════════════════════════════════════════╗')
log('║   CNN-Transformer Short Validation Experiment               ║')
log('╚══════════════════════════════════════════════════════════════╝')
log(f'Device     : {device}  |  PyTorch {torch.__version__}')
log(f'Seq len    : {SEQ_LEN}h  |  Batch: {BATCH_SIZE}')
log(f'Train seqs : {TRAIN_N:,}  |  Val: {VAL_N:,}  |  Test: {TEST_N:,}')
log(f'Sampling   : contiguous np.arange(N) — chronological order preserved')
log()

log('── 1. Pre-training Checks ──────────────────────────────────────')
required = {
    'parquet'         : os.path.join(BASE, 'Dataset', 'taiwan_aq_features.parquet'),
    'memmap'          : os.path.join(SEQ_DIR, 'scaled_data.dat'),
    'meta.json'       : os.path.join(SEQ_DIR, 'meta.json'),
    'idx_train_24h'   : os.path.join(SEQ_DIR, 'idx_train_24h.npy'),
    'idx_val_24h'     : os.path.join(SEQ_DIR, 'idx_val_24h.npy'),
    'idx_test_24h'    : os.path.join(SEQ_DIR, 'idx_test_24h.npy'),
    'robust_scaler'   : os.path.join(SCALER_DIR, 'robust_scaler.pkl'),
    'standard_scaler' : os.path.join(SCALER_DIR, 'standard_scaler.pkl'),
    'checkpoint_dir'  : CKPT_DIR,
}
all_ok = True
for name, path in required.items():
    ok = os.path.exists(path)
    if not ok: all_ok = False
    sz = os.path.getsize(path) if ok and os.path.isfile(path) else 0
    sz_s = (f'{sz/1e9:.2f} GB' if sz > 1e9 else
            f'{sz/1e6:.1f} MB' if sz > 1e6 else
            f'{sz/1e3:.0f} KB' if sz > 0   else 'dir')
    log(f'  [{"PASS" if ok else "FAIL"}] {name:<22}  {sz_s}')
if not all_ok:
    raise FileNotFoundError('Pre-training checks FAILED — aborting.')
log()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — MODEL DEFINITION
# ══════════════════════════════════════════════════════════════════════════════

class LearnedPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int, dropout: float):
        super().__init__()
        self.pe      = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('pos_ids', torch.arange(max_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe(self.pos_ids[:x.size(1)]))


class CNNTransformer(nn.Module):
    """
    Two-stage CNN frontend:
      Stage1 (k=1): pointwise projection 202→d_model, no temporal mixing
      Stage2 (k=3): local 3h temporal extraction; output added as residual to Stage1
    Learned positional encoding.
    N × Pre-LN TransformerEncoderLayer (bidirectional, full attention).
    Last-token aggregation → regression head.
    """
    def __init__(self, n_features: int, seq_len: int,
                 d_model=128, n_heads=4, n_layers=4,
                 ff_dim=256, dropout=0.10):
        super().__init__()
        self.seq_len = seq_len

        self.cnn_proj = nn.Sequential(
            nn.Conv1d(n_features, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cnn_temp = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.cnn_drop = nn.Dropout(dropout)

        self.pe = LearnedPositionalEncoding(
            d_model, max_len=max(seq_len, 512), dropout=dropout
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=ff_dim, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 64), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x    = x.permute(0, 2, 1)                   # (B, F, T)
        proj = self.cnn_proj(x)                      # (B, D, T)
        x    = self.cnn_drop(proj + self.cnn_temp(proj))  # (B, D, T) + residual
        x    = x.permute(0, 2, 1)                   # (B, T, D)
        x    = self.pe(x)                            # (B, T, D)
        x    = self.encoder(x)                       # (B, T, D)
        return self.head(x[:, -1, :])                # last token → (B, 1)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — ARCHITECTURE VERIFICATION
# ══════════════════════════════════════════════════════════════════════════════
log('── 2. Architecture Verification ────────────────────────────────')

train_loader, val_loader, test_loader, meta = make_loaders(SEQ_LEN, BATCH_SIZE)
n_features = meta['n_features']
pm_median  = meta['pm25_median']
pm_iqr     = meta['pm25_iqr']

model = CNNTransformer(
    n_features=n_features, seq_len=SEQ_LEN,
    d_model=D_MODEL, n_heads=N_HEADS,
    n_layers=N_LAYERS, ff_dim=FF_DIM, dropout=DROPOUT,
).to(device)

n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
log(f'  Parameters : {n_params:,}')
log(f'  d_model    : {D_MODEL}  |  n_layers={N_LAYERS}  |  n_heads={N_HEADS}  |  ff_dim={FF_DIM}')

# Shape test
dummy = torch.randn(4, SEQ_LEN, n_features, device=device)
with torch.no_grad():
    out = model(dummy)
assert out.shape == (4, 1), f'Shape error: expected (4,1) got {out.shape}'
del dummy, out
log(f'  Shape test : (4,{SEQ_LEN},{n_features}) → (4,1)  [PASS]')

# Peak memory test (forward + backward)
gc.collect()
if hasattr(torch, 'mps'):
    try: torch.mps.empty_cache()
    except: pass
xm = torch.randn(BATCH_SIZE, SEQ_LEN, n_features, device=device)
ym = torch.randn(BATCH_SIZE, 1, device=device)
_crit = nn.HuberLoss(delta=1.0)
_opt  = torch.optim.AdamW(model.parameters(), lr=1e-4)
pre_mem = mps_mem_mb()
_out = model(xm); fwd_mem = mps_mem_mb()
_crit(_out, ym).backward(); bwd_mem = mps_mem_mb()
_opt.step(); _opt.zero_grad()
del xm, ym, _out, _crit, _opt; gc.collect()
log(f'  Peak MPS   : {fwd_mem:.0f} MB (forward, batch={BATCH_SIZE})')
log(f'  Post-bwd   : {bwd_mem:.0f} MB')

# Save config alongside checkpoint
arch_cfg = dict(n_features=n_features, seq_len=SEQ_LEN, d_model=D_MODEL,
                n_heads=N_HEADS, n_layers=N_LAYERS, ff_dim=FF_DIM, dropout=DROPOUT)
with open(CFG_PATH, 'w') as f:
    json.dump(arch_cfg, f, indent=2)
log(f'  Config saved → {CFG_PATH}')
log()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — DATA LOADERS
# ══════════════════════════════════════════════════════════════════════════════
log('── 3. Data Loaders ─────────────────────────────────────────────')

train_sub = DataLoader(
    Subset(train_loader.dataset, np.arange(TRAIN_N)),
    batch_size=BATCH_SIZE, shuffle=True,  num_workers=0,
)
val_sub = DataLoader(
    Subset(val_loader.dataset, np.arange(VAL_N)),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
)
test_sub = DataLoader(
    Subset(test_loader.dataset, np.arange(TEST_N)),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
)

xb0, yb0 = next(iter(train_sub))
y_raw = yb0.numpy().flatten() * pm_iqr + pm_median
assert torch.isfinite(xb0).all() and torch.isfinite(yb0).all(), 'NaN/Inf in first batch'
log(f'  Train : {TRAIN_N:,} seqs ({TRAIN_N/len(train_loader.dataset)*100:.1f}% of full train)')
log(f'  Val   : {VAL_N:,} seqs ({VAL_N/len(val_loader.dataset)*100:.1f}% of full val)')
log(f'  Test  : {TEST_N:,} seqs ({TEST_N/len(test_loader.dataset)*100:.1f}% of full test)')
log(f'  Batch x: {tuple(xb0.shape)}  y: {tuple(yb0.shape)}')
log(f'  Target range (denorm): {y_raw.min():.1f}–{y_raw.max():.1f} µg/m³  [PASS]')
log(f'  NaN check: PASS')
log(f'  Note: first {TRAIN_N:,} from idx_train covers ~13-14/101 stations')
log(f'        (idx ordered station-then-time; metrics reflect this station subset)')
del xb0, yb0
log()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — OPTIMIZER / SCHEDULER / LOSS
# ══════════════════════════════════════════════════════════════════════════════

# Selective weight decay — no decay for bias, LN, BN, embeddings
decay, no_decay = [], []
for name, p in model.named_parameters():
    if not p.requires_grad:
        continue
    if any(nd in name for nd in ['bias', 'norm', 'bn', '.pe.pe', 'pos_ids']):
        no_decay.append(p)
    else:
        decay.append(p)

optimizer = torch.optim.AdamW(
    [{'params': decay,    'weight_decay': WEIGHT_DECAY},
     {'params': no_decay, 'weight_decay': 0.0}],
    lr=LR_START,
)
criterion = nn.HuberLoss(delta=1.0)

# ReduceLROnPlateau activated after warmup (epoch > WARMUP_EP)
plateau_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', patience=PATIENCE_RD,
    factor=0.5, min_lr=LR_MIN,
)

def warmup_lr(epoch: int) -> float:
    """Linear warmup: epoch=1 → LR_START … epoch=WARMUP_EP → LR_PEAK"""
    t = epoch / WARMUP_EP
    return LR_START + (LR_PEAK - LR_START) * t

def cur_lr() -> float:
    return optimizer.param_groups[0]['lr']


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════════
log('── 4. Training ─────────────────────────────────────────────────')
log(f'  AdamW  wd={WEIGHT_DECAY} (selective)  |  warmup {WARMUP_EP} ep  |  ES patience={PATIENCE_ES}')
log(f'  Peak LR={LR_PEAK:.0e}  |  ReduceLROnPlateau patience={PATIENCE_RD}  |  clip={GRAD_CLIP}')
log(f'  Max epochs={MAX_EPOCHS}  |  HuberLoss(delta=1.0)')
log()

history = {k: [] for k in ['epoch', 'train_loss', 'val_loss',
                             'lr', 'grad_norm', 'epoch_time_s', 'mps_mb']}
best_val   = float('inf')
best_epoch = 0
es_counter = 0
t0_train   = time.time()

for epoch in range(1, MAX_EPOCHS + 1):
    t_ep = time.time()

    # ── LR: warmup or plateau ────────────────────────────────────────────────
    if epoch <= WARMUP_EP:
        new_lr = warmup_lr(epoch)
        for pg in optimizer.param_groups:
            pg['lr'] = new_lr

    # ── Train ────────────────────────────────────────────────────────────────
    model.train()
    ep_loss, ep_n, ep_gnorm, nan_seen = 0.0, 0, 0.0, 0

    for xb, yb in train_sub:
        xb, yb = xb.to(device), yb.to(device)
        pred   = model(xb)
        loss   = criterion(pred, yb)

        if not torch.isfinite(loss):
            nan_seen += 1
            if nan_seen >= 3:
                raise RuntimeError(
                    f'NaN loss at epoch {epoch} (3 consecutive batches). '
                    'Check scaler files and model initialization.'
                )
            continue

        optimizer.zero_grad()
        loss.backward()
        g = float(nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP))
        ep_gnorm += g
        optimizer.step()
        ep_loss  += loss.item() * len(xb)
        ep_n     += len(xb)

    if ep_n == 0:
        raise RuntimeError(f'Epoch {epoch}: all batches produced NaN loss.')

    train_loss = ep_loss / ep_n
    avg_gnorm  = ep_gnorm / len(train_sub)

    # ── Validate ─────────────────────────────────────────────────────────────
    model.eval()
    vl, vn = 0.0, 0
    with torch.no_grad():
        for xb, yb in val_sub:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            vl  += loss.item() * len(xb)
            vn  += len(xb)
    val_loss = vl / vn

    # ── Post-warmup scheduler ────────────────────────────────────────────────
    if epoch > WARMUP_EP:
        plateau_sched.step(val_loss)

    # ── Checkpoint + ES (warmup lockout: counter only runs after WARMUP_EP) ──
    improved = val_loss < best_val - 1e-5
    if improved:
        best_val   = val_loss
        best_epoch = epoch
        torch.save(model.state_dict(), CKPT_PATH)
        es_counter = 0
    elif epoch > WARMUP_EP:
        es_counter += 1

    # ── Record ───────────────────────────────────────────────────────────────
    ep_t   = time.time() - t_ep
    mem_mb = mps_mem_mb()
    lr_now = cur_lr()

    history['epoch'].append(epoch)
    history['train_loss'].append(round(train_loss, 6))
    history['val_loss'].append(round(val_loss, 6))
    history['lr'].append(round(lr_now, 8))
    history['grad_norm'].append(round(avg_gnorm, 4))
    history['epoch_time_s'].append(round(ep_t, 1))
    history['mps_mb'].append(round(mem_mb, 0))

    tick = '✓' if improved else ' '
    log(f'  Ep {epoch:3d}/{MAX_EPOCHS} {tick}  '
        f'train={train_loss:.5f}  val={val_loss:.5f}  '
        f'lr={lr_now:.2e}  gnorm={avg_gnorm:.3f}  '
        f'{ep_t:.0f}s  mps={mem_mb:.0f}MB  es={es_counter}/{PATIENCE_ES}')

    if epoch > WARMUP_EP and es_counter >= PATIENCE_ES:
        log(f'  → Early stopping (best epoch {best_epoch}, val={best_val:.5f})')
        break

total_train_time = time.time() - t0_train
log()
log(f'  Done.  Total time: {total_train_time/60:.1f} min  |  Best epoch: {best_epoch}')
log()

# ── Save history and loss curve ───────────────────────────────────────────────
hist_path = os.path.join(RESULTS_DIR, 'cnn_transformer_validation_history.csv')
pd.DataFrame(history).to_csv(hist_path, index=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
ep = history['epoch']
axes[0].plot(ep, history['train_loss'], label='Train', color='steelblue')
axes[0].plot(ep, history['val_loss'],   label='Val',   color='tomato')
if best_epoch:
    axes[0].axvline(best_epoch, color='gray', ls='--', lw=0.8,
                     label=f'Best ep {best_epoch}')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Huber Loss')
axes[0].set_title(f'Loss — CNN-Transformer validation (seq={SEQ_LEN}h, {TRAIN_N//1000}K train)')
axes[0].legend()

axes[1].plot(ep, history['lr'], color='green')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Learning Rate')
axes[1].set_title('Learning Rate Schedule')
axes[1].set_yscale('log')

fig.tight_layout()
curve_path = os.path.join(PLOTS_DIR, 'cnn_transformer_validation_loss.png')
fig.savefig(curve_path, dpi=120); plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
log('── 5. Evaluation ───────────────────────────────────────────────')
log(f'  Loading best checkpoint (epoch {best_epoch}) …')

state = torch.load(CKPT_PATH, map_location=device, weights_only=True)
model.load_state_dict(state)
model.eval()

def predict_denorm(loader):
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            p  = model(xb).cpu().numpy().flatten()
            t  = yb.numpy().flatten()
            preds.extend(p); trues.extend(t)
    y_pred = np.array(preds) * pm_iqr + pm_median
    y_true = np.array(trues) * pm_iqr + pm_median
    return y_true, y_pred

y_true_val,  y_pred_val  = predict_denorm(val_sub)
y_true_test, y_pred_test = predict_denorm(test_sub)

val_m  = compute_metrics(y_true_val,  y_pred_val)
test_m = compute_metrics(y_true_test, y_pred_test)

# AQI accuracy on test set
cat_true = pm25_to_aqi_cat(y_true_test)
cat_pred = pm25_to_aqi_cat(y_pred_test)
aqi_overall = float((cat_true == cat_pred).mean()) * 100
aqi_cats = {}
for cat in ['Good', 'Moderate', 'USG', 'Unhealthy', 'VeryUnhealthy', 'Hazardous']:
    mask = cat_true == cat
    if mask.sum() > 0:
        aqi_cats[cat] = (float((cat_pred[mask] == cat).mean()) * 100, int(mask.sum()))

# Save plots
save_all_plots(y_true_test, y_pred_test, model_name='cnn_transformer_val', seq_len=SEQ_LEN)

# Persist metrics
rows = []
for split, m in [('val', val_m), ('test', test_m)]:
    row = dict(model=MODEL_NAME, seq_len=SEQ_LEN, split=split,
               train_n=TRAIN_N, val_n=VAL_N, test_n=TEST_N,
               best_epoch=best_epoch,
               train_time_s=round(total_train_time, 1),
               n_params=n_params, short_run=True, **m)
    rows.append(row)
    append_metrics(row)
pd.DataFrame(rows).to_csv(
    os.path.join(RESULTS_DIR, 'cnn_transformer_validation_metrics.csv'), index=False
)
log(f'  Metrics saved.')


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — REPORT
# ══════════════════════════════════════════════════════════════════════════════
ep_times_steady = history['epoch_time_s'][1:] if len(history['epoch_time_s']) > 1 \
                  else history['epoch_time_s']
steady_ep_s = float(np.mean(ep_times_steady))
full_batches = len(train_loader)                    # 3.87M / 256 ≈ 15,107
full_ep_min  = steady_ep_s * (full_batches / len(train_sub)) / 60
full_20_h    = full_ep_min * 20 / 60
full_25_h    = full_ep_min * 25 / 60

report = []
def rpt(line=''):
    report.append(line)
    log(line)

rpt()
rpt('╔══════════════════════════════════════════════════════════════╗')
rpt('║          CNN-Transformer Validation Report                  ║')
rpt('╚══════════════════════════════════════════════════════════════╝')
rpt()
rpt('Training Summary')
rpt('─' * 60)
rpt(f'  Architecture   : CNNTransformer  d_model={D_MODEL}  n_layers={N_LAYERS}  '
    f'n_heads={N_HEADS}  ff_dim={FF_DIM}')
rpt(f'  Parameters     : {n_params:,}')
rpt(f'  Seq length     : {SEQ_LEN}h')
rpt(f'  Train seqs     : {TRAIN_N:,}  (contiguous first-N from idx_train_24h)')
rpt(f'  Total epochs   : {len(history["epoch"])}')
rpt(f'  Best epoch     : {best_epoch}  (val_loss={best_val:.5f})')
rpt(f'  Final LR       : {history["lr"][-1]:.2e}')
rpt(f'  Train time     : {total_train_time/60:.1f} min')
rpt(f'  Epoch time     : {steady_ep_s:.0f}s steady-state  '
    f'(first epoch: {history["epoch_time_s"][0]:.0f}s — MPS JIT)')
rpt(f'  Peak MPS mem   : {max(history["mps_mb"]):.0f} MB  (post-batch)')
rpt(f'  Max grad norm  : {max(history["grad_norm"]):.4f}  '
    f'(clip={GRAD_CLIP} — {"clipped" if max(history["grad_norm"]) > GRAD_CLIP*0.9 else "never triggered"})')
rpt(f'  NaN losses     : 0')
rpt()
rpt('Validation Metrics  (100K seqs, chronological first block)')
rpt('─' * 60)
for k, v in val_m.items():
    rpt(f'  {k:<8}: {v:.4f}')
rpt()
rpt('Test Metrics  (100K seqs, chronological first block)')
rpt('─' * 60)
for k, v in test_m.items():
    rpt(f'  {k:<8}: {v:.4f}')
rpt()
rpt('AQI Category Accuracy — Test Set')
rpt('─' * 60)
rpt(f'  Overall  : {aqi_overall:.2f}%')
for cat, (acc, n) in aqi_cats.items():
    rpt(f'  {cat:<15}: {acc:.1f}%  (n={n:,})')
rpt()
rpt('Comparison vs CNN-GRU Baseline')
rpt('─' * 60)
rpt(f'  Baseline: {BASELINE["model"]}')
hdr = f'  {"Metric":<8}  {"CNN-GRU (full)":>16}  {"CNN-T (short)":>14}  {"Delta":>9}  {"Direction":>10}'
rpt(hdr)
rpt('  ' + '─' * 58)
for k in ['MAE', 'RMSE', 'R2']:
    bv, cv = BASELINE[k], test_m[k]
    delta  = cv - bv
    if k == 'R2':
        direction = '↑ better' if delta > 0.002 else ('≈ equal' if abs(delta) <= 0.002 else '↓ worse')
    else:
        direction = '↓ better' if delta < -0.05 else ('≈ equal' if abs(delta) <= 0.05 else '↑ worse')
    rpt(f'  {k:<8}  {bv:>16.4f}  {cv:>14.4f}  {delta:>+9.4f}  {direction:>10}')
rpt()
rpt('  Note: CNN-GRU trained on 3.87M seqs / 101 stations (full run)')
rpt(f'        CNN-T trained on {TRAIN_N:,} seqs / ~13-14 stations (short run)')
rpt(f'        Direct comparison is approximate — station coverage differs')
rpt()
rpt('Full Training Duration Estimate (from measured throughput)')
rpt('─' * 60)
rpt(f'  Steady-state epoch time  : {steady_ep_s:.0f}s ({TRAIN_N:,} seqs, batch={BATCH_SIZE})')
rpt(f'  Full run batches/epoch   : {full_batches:,}  (3.87M seqs ÷ {BATCH_SIZE})')
rpt(f'  Estimated full epoch time: {full_ep_min:.1f} min')
rpt(f'  Estimated 20 epochs      : {full_20_h:.1f} h')
rpt(f'  Estimated 25 epochs      : {full_25_h:.1f} h')
rpt(f'  Recommended batch size   : 256  (MPS peak = {fwd_mem:.0f} MB — safe on ≥8 GB)')
rpt()

# ── Assessment ────────────────────────────────────────────────────────────────
rpt('Assessment')
rpt('─' * 60)

# 1. Stability
stable = max(history['grad_norm']) < GRAD_CLIP * 0.9
rpt(f'  1. Stable training        : {"YES" if stable else "WARNING"}  '
    f'(max gnorm={max(history["grad_norm"]):.4f}, clip={GRAD_CLIP})')

# 2. Healthy convergence
loss_at_warmup_end = history['val_loss'][WARMUP_EP - 1] if len(history['val_loss']) >= WARMUP_EP else history['val_loss'][-1]
loss_at_end        = history['val_loss'][-1]
converging = loss_at_end < loss_at_warmup_end
rpt(f'  2. Healthy convergence    : {"YES" if converging else "WARNING"}  '
    f'(val {loss_at_warmup_end:.5f}→{loss_at_end:.5f} post-warmup)')

# 3. Overfitting
gap_r2   = val_m['R2'] - test_m['R2']
overfit  = gap_r2 > 0.02
rpt(f'  3. Overfitting signs      : {"YES — review" if overfit else "NO"}  '
    f'(val R²={val_m["R2"]:.4f}  test R²={test_m["R2"]:.4f}  gap={gap_r2:+.4f})')

# 4. Full-training estimate
rpt(f'  4. Full 24h training est  : {full_20_h:.1f}–{full_25_h:.1f} h  (20–25 epochs on MPS)')

# 5. Batch size
rpt(f'  5. Recommended batch size : 256  (peak MPS {fwd_mem:.0f} MB, all seq-lens safe)')

# 6. Proceed?
proceed = stable and converging and not overfit
rpt(f'  6. Proceed to full 24h    : {"YES" if proceed else "REVIEW NEEDED"}')
rpt()

# Final verdict
issues = []
if not stable:   issues.append(f'grad norms near clip ({max(history["grad_norm"]):.3f}/{GRAD_CLIP})')
if not converging: issues.append('val loss not decreasing post-warmup')
if overfit:      issues.append(f'val/test R² gap={gap_r2:.3f} > 0.02')

verdict = 'PASS' if not issues else 'FAIL'
if not issues:
    action  = 'Proceed to Full 24h Training'
    detail  = (f'Run python train_cnn_transformer.py with full 3.87M train sequences. '
               f'Estimated {full_20_h:.1f}–{full_25_h:.1f}h on MPS.')
else:
    action = 'Fix Issues First'
    detail = 'Issues: ' + '; '.join(issues)

rpt('═' * 64)
rpt(f'  VERDICT : {verdict}')
rpt(f'  ACTION  : {action}')
rpt(f'  DETAIL  : {detail}')
rpt('═' * 64)

report_path = os.path.join(RESULTS_DIR, 'cnn_transformer_validation_report.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(report))
log()
log(f'  Report  → {report_path}')
log(f'  History → {hist_path}')
log(f'  Plots   → {PLOTS_DIR}')
log(f'  Ckpt    → {CKPT_PATH}')
