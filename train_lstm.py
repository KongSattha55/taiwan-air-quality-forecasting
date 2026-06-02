"""Standalone LSTM baseline training + eval. Skips full-loader finite scan."""
import os, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from pytorch_utils import (
    make_loaders, train_model, get_predictions, compute_metrics,
    save_all_plots, save_loss_curve, append_metrics, set_seed,
    PLOTS_DIR, CKPT_DIR, RESULTS_DIR, pm25_to_aqi_cat
)

SEQ_LEN    = 24
BATCH_SIZE = 256
MODEL_NAME = "lstm_24h"
SEED       = 42
set_seed(SEED)

device = torch.device('mps' if torch.backends.mps.is_available()
                       else 'cuda' if torch.cuda.is_available()
                       else 'cpu')
print('Device:', device)

train_loader, val_loader, test_loader, meta = make_loaders(SEQ_LEN, BATCH_SIZE)
n_features = meta['n_features']
print(f'Features: {n_features}  |  Train batches: {len(train_loader):,}')


# ── model ─────────────────────────────────────────────────────────────────────
class LSTMBaseline(nn.Module):
    def __init__(self, n_features, hidden=128, n_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, n_layers, batch_first=True,
                            dropout=dropout if n_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64), nn.GELU(),
            nn.Linear(64,     32), nn.GELU(),
            nn.Linear(32,      1),
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1, :]))


model    = LSTMBaseline(n_features=n_features)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'Parameters: {n_params:,}')

# ── train (validate_finite=False — data verified clean in seq prep) ────────────
cfg = dict(
    lr=1e-3, weight_decay=1e-5, max_epochs=100, patience=15,
    device=device, validate_finite=False,
)
model, history, train_time = train_model(model, train_loader, val_loader, cfg,
                                          model_name=MODEL_NAME)
print(f'Training done in {train_time:.1f}s')

# ── eval ──────────────────────────────────────────────────────────────────────
y_true_val,  y_pred_val  = get_predictions(model, val_loader,  device, meta)
y_true_test, y_pred_test = get_predictions(model, test_loader, device, meta)

val_metrics  = compute_metrics(y_true_val,  y_pred_val)
test_metrics = compute_metrics(y_true_test, y_pred_test)

print("--- Validation ---")
for k, v in val_metrics.items():  print(f"  {k}: {v:.4f}")
print("--- Test ---")
for k, v in test_metrics.items(): print(f"  {k}: {v:.4f}")

# ── persist metrics + plots ───────────────────────────────────────────────────
os.makedirs(PLOTS_DIR, exist_ok=True)
save_loss_curve(history, model_name=MODEL_NAME, seq_len=SEQ_LEN)
save_all_plots(y_true_val,  y_pred_val,  model_name=MODEL_NAME+"_val",  seq_len=SEQ_LEN)
save_all_plots(y_true_test, y_pred_test, model_name=MODEL_NAME+"_test", seq_len=SEQ_LEN)

for split, mt in [('val', val_metrics), ('test', test_metrics)]:
    row = dict(model=MODEL_NAME, seq_len=SEQ_LEN, split=split,
               train_time_s=round(train_time, 1), n_params=n_params, **mt)
    append_metrics(row)
print("Metrics saved.")

# ── station error ─────────────────────────────────────────────────────────────
SEQ_DIR   = os.path.join(BASE, "Dataset", "sequences")
test_idx  = np.load(os.path.join(SEQ_DIR, f"idx_test_{SEQ_LEN}h.npy"))
df_meta   = pd.read_parquet(os.path.join(BASE, "Dataset", "taiwan_aq_features.parquet"),
                             columns=['DateTime', 'sitename'])
df_meta   = df_meta.sort_values(['sitename', 'DateTime']).reset_index(drop=True)

target_rows   = test_idx + 1
station_names = df_meta.iloc[target_rows]['sitename'].values
abs_err       = np.abs(y_true_test - y_pred_test)

df_err      = pd.DataFrame({'sitename': station_names, 'abs_err': abs_err})
station_err = (df_err.groupby('sitename', observed=True)['abs_err']
               .mean().sort_values(ascending=False))

fig, ax = plt.subplots(figsize=(14, 5))
station_err.plot(kind='bar', ax=ax)
ax.set_title(f'{MODEL_NAME} — MAE by Station (Test)')
ax.set_ylabel('MAE (µg/m³)')
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, f'{MODEL_NAME}_station_mae.png'), dpi=100)
plt.close(fig)
station_err.to_csv(os.path.join(RESULTS_DIR, f'{MODEL_NAME}_station_err.csv'))
print("Top 5 worst stations:")
print(station_err.head())

# ── temporal + AQI accuracy ───────────────────────────────────────────────────
dt_target = df_meta.iloc[target_rows]['DateTime'].values
df_time   = pd.DataFrame({'dt': pd.to_datetime(dt_target), 'abs_err': abs_err})

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df_time.groupby(df_time['dt'].dt.year)['abs_err'].mean().plot(ax=axes[0], marker='o')
axes[0].set_title('MAE by Year'); axes[0].set_ylabel('MAE (µg/m³)')
df_time.groupby(df_time['dt'].dt.month)['abs_err'].mean().plot(ax=axes[1], marker='o')
axes[1].set_title('MAE by Month')
axes[1].set_xticks(range(1, 13))
axes[1].set_xticklabels(['J','F','M','A','M','J','J','A','S','O','N','D'])
fig.suptitle(f'{MODEL_NAME} — Temporal Error Analysis')
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, f'{MODEL_NAME}_temporal_err.png'), dpi=100)
plt.close(fig)

cat_true = pm25_to_aqi_cat(y_true_test)
cat_pred = pm25_to_aqi_cat(y_pred_test)
aqi_acc  = float((cat_true == cat_pred).mean()) * 100
print(f"\nAQI category accuracy: {aqi_acc:.2f}%")
for c in ['Good', 'Moderate', 'USG', 'Unhealthy', 'VeryUnhealthy', 'Hazardous']:
    mask = cat_true == c
    if mask.sum() == 0:
        continue
    acc_c = float((cat_pred[mask] == c).mean()) * 100
    print(f"  {c:15s}: {acc_c:5.1f}%  (n={mask.sum():,})")

print("\nDone.")
