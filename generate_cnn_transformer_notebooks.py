"""Generate CNN-Transformer training, evaluation, and hybrid comparison notebooks."""
import os
import nbformat as nbf


BASE = os.path.dirname(os.path.abspath(__file__))


def nb(cells):
    notebook = nbf.v4.new_notebook()
    notebook.cells = cells
    notebook.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "pygments_lexer": "ipython3",
        },
    }
    return notebook


def md(src):
    return nbf.v4.new_markdown_cell(src)


def code(src):
    return nbf.v4.new_code_cell(src)


ARCH_REVIEW = """\
# 07 - Train CNN-Transformer Hybrid

## Architecture review

The approved architecture is implemented as:

1. Input sequence: `(batch, 24 hours, n_features)`.
2. Conv1D frontend: two temporal convolution blocks convert the feature channels into a compact `d_model` representation.
3. Positional encoding: sinusoidal encoding is added after the CNN frontend so the Transformer can distinguish time positions.
4. Transformer encoder: stacked self-attention blocks model longer temporal interactions over the CNN features.
5. Regression head: last-token and mean-pooled sequence states are concatenated and mapped to the next-hour PM2.5 target.

## Bottlenecks

- Data loading is still mostly CPU-bound because each sample slices and copies from the memmap.
- Transformer attention cost grows as `O(seq_len^2)`. At 24 hours this is small, but 72-hour experiments will be noticeably heavier.
- MPS can be fast for this model, but some PyTorch ops may fall back depending on the local version. The notebook enables MPS fallback before importing torch.
- Full validation/test prediction arrays are kept in memory for metrics and plots. This is acceptable here, but should be chunked if the target horizon or number of stations grows.

## Memory risks

- Large batch sizes multiply Transformer activations. If MPS or CUDA memory is tight, lower `BATCH_SIZE` first.
- `df_meta` loads DateTime and station names for station/temporal error plots. It is loaded only after evaluation to avoid competing with training memory.
- MPS has a caching allocator, so process memory may not drop immediately after tensors are freed.

## Improvements included

- `norm_first=True` Transformer blocks for stabler training.
- LayerNorm around Transformer inputs and pooled features.
- Huber loss, early stopping, ReduceLROnPlateau, gradient clipping, and checkpoint saving through the shared PyTorch utilities.
- Memory snapshots before and after major stages.
- Chronological split files from `01_prepare_sequences.ipynb` are reused. Optional short runs take the earliest rows within each split, not a random split.
"""


TRAIN_IMPORTS = """\
import os, sys, time, gc, math
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".cache", "matplotlib"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import psutil
except ImportError:
    psutil = None

BASE = os.getcwd()
sys.path.insert(0, BASE)
from pytorch_utils import (
    make_loaders, train_model, get_predictions,
    compute_metrics, save_all_plots, save_loss_curve,
    append_metrics, set_seed,
    PLOTS_DIR, CKPT_DIR, RESULTS_DIR, pm25_to_aqi_cat
)

SEQ_LEN = 24
BATCH_SIZE = 192 if torch.backends.mps.is_available() else 256
MODEL_NAME = "cnn_transformer_24h"
PLOT_NAME = "cnn_transformer"
SEED = 42
SHORT_RUN = False

set_seed(SEED)

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
print(f"Device: {device} | batch_size={BATCH_SIZE} | SHORT_RUN={SHORT_RUN}")
"""


MEMORY_CELL = """\
def _fmt_bytes(value):
    if value is None:
        return "n/a"
    value = float(value)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(value) < 1024:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} PB"


def memory_snapshot(label):
    parts = [f"[memory] {label}"]
    if psutil is not None:
        rss = psutil.Process(os.getpid()).memory_info().rss
        parts.append(f"rss={_fmt_bytes(rss)}")
    if torch.cuda.is_available():
        parts.append(f"cuda_alloc={_fmt_bytes(torch.cuda.memory_allocated())}")
        parts.append(f"cuda_reserved={_fmt_bytes(torch.cuda.memory_reserved())}")
    if torch.backends.mps.is_available() and hasattr(torch, "mps"):
        try:
            parts.append(f"mps_alloc={_fmt_bytes(torch.mps.current_allocated_memory())}")
        except Exception:
            pass
        try:
            parts.append(f"mps_driver={_fmt_bytes(torch.mps.driver_allocated_memory())}")
        except Exception:
            pass
    print(" | ".join(parts))


def clear_device_cache():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available() and hasattr(torch, "mps"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


memory_snapshot("startup")
"""


TRAIN_DATA = """\
train_loader, val_loader, test_loader, meta = make_loaders(SEQ_LEN, BATCH_SIZE)
n_features = meta["n_features"]

print(
    "Full dataset - "
    f"train: {len(train_loader.dataset):,} | "
    f"val: {len(val_loader.dataset):,} | "
    f"test: {len(test_loader.dataset):,}"
)
print(f"Features: {n_features} | train batches: {len(train_loader):,}")

if SHORT_RUN:
    train_limit = min(500_000, len(train_loader.dataset))
    val_limit = min(100_000, len(val_loader.dataset))
    test_limit = min(100_000, len(test_loader.dataset))

    train_subset = Subset(train_loader.dataset, np.arange(train_limit))
    val_subset = Subset(val_loader.dataset, np.arange(val_limit))
    test_subset = Subset(test_loader.dataset, np.arange(test_limit))

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(
        "SHORT_RUN chronological subset - "
        f"train: {train_limit:,} | val: {val_limit:,} | test: {test_limit:,}"
    )

memory_snapshot("after data loaders")
"""


MODEL_CODE = """\
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class CNNTransformerRegressor(nn.Module):
    def __init__(
        self,
        n_features,
        seq_len,
        d_model=128,
        n_heads=4,
        n_layers=3,
        ff_dim=384,
        dropout=0.15,
        conv_kernel=3,
    ):
        super().__init__()
        padding = conv_kernel // 2
        self.seq_len = seq_len
        self.cnn = nn.Sequential(
            nn.Conv1d(n_features, d_model, kernel_size=conv_kernel, padding=padding),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, padding=padding),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.input_norm = nn.LayerNorm(d_model)
        self.positional_encoding = SinusoidalPositionalEncoding(
            d_model=d_model,
            max_len=max(seq_len, 512),
            dropout=dropout,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # x: (batch, time, features)
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        x = self.input_norm(x)
        x = self.positional_encoding(x)
        x = self.encoder(x)

        last_state = x[:, -1, :]
        mean_state = x.mean(dim=1)
        pooled = torch.cat([last_state, mean_state], dim=1)
        return self.head(pooled)
"""


TRAIN_INSTANTIATE = """\
model = CNNTransformerRegressor(
    n_features=n_features,
    seq_len=SEQ_LEN,
    d_model=128,
    n_heads=4,
    n_layers=3,
    ff_dim=384,
    dropout=0.15,
)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Parameters: {n_params:,}")
print(model)
memory_snapshot("after model init")
"""


SMOKE_TEST = """\
# Smoke test: one small forward pass before training/evaluation.
model = model.to(device)
model.eval()
smoke_x, smoke_y = next(iter(train_loader if "train_loader" in globals() else val_loader))
smoke_x = smoke_x[:8].to(device)
with torch.no_grad():
    smoke_out = model(smoke_x)

assert smoke_out.shape == (len(smoke_x), 1), smoke_out.shape
assert torch.isfinite(smoke_out).all().item(), "Smoke-test output contains non-finite values."
print(
    "Smoke test passed: "
    f"input={tuple(smoke_x.shape)} -> output={tuple(smoke_out.shape)}"
)
model.train()
clear_device_cache()
memory_snapshot("after smoke test")
"""


TRAIN_LOOP = """\
cfg = dict(
    lr=2e-4,
    weight_decay=1e-5,
    max_epochs=60 if not SHORT_RUN else 10,
    patience=10 if not SHORT_RUN else 3,
    grad_clip=0.8,
    validate_finite_batches=20,
    device=device,
)

print(f"Training config: {cfg}")
memory_snapshot("before training")
model, history, train_time = train_model(
    model, train_loader, val_loader, cfg, model_name=MODEL_NAME
)
memory_snapshot("after training")
print(f"Training done in {train_time:.1f}s")
"""


EVAL_METRICS = """\
y_true_val, y_pred_val = get_predictions(model, val_loader, device, meta)
y_true_test, y_pred_test = get_predictions(model, test_loader, device, meta)

val_metrics = compute_metrics(y_true_val, y_pred_val)
test_metrics = compute_metrics(y_true_test, y_pred_test)

print("--- Validation ---")
for k, v in val_metrics.items():
    print(f"  {k}: {v:.4f}")
print("--- Test ---")
for k, v in test_metrics.items():
    print(f"  {k}: {v:.4f}")

memory_snapshot("after evaluation")
"""


SAVE_TRAIN_RESULTS = """\
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

save_loss_curve(history, model_name=PLOT_NAME, seq_len=SEQ_LEN)
save_all_plots(y_true_val, y_pred_val, model_name=f"{PLOT_NAME}_val", seq_len=SEQ_LEN)
save_all_plots(y_true_test, y_pred_test, model_name=PLOT_NAME, seq_len=SEQ_LEN)

rows = []
for split, metrics in [("val", val_metrics), ("test", test_metrics)]:
    row = dict(
        model=MODEL_NAME,
        seq_len=SEQ_LEN,
        split=split,
        train_time_s=round(train_time, 1),
        n_params=n_params,
        short_run=SHORT_RUN,
        **metrics,
    )
    append_metrics(row)
    rows.append(row)

pd.DataFrame(rows).to_csv(
    os.path.join(RESULTS_DIR, "cnn_transformer_metrics.csv"),
    index=False,
)
pd.DataFrame(history).to_csv(
    os.path.join(RESULTS_DIR, "cnn_transformer_history.csv"),
    index=False,
)

print("Checkpoint saved ->", os.path.join(CKPT_DIR, f"{MODEL_NAME}.pt"))
print("Metrics saved ->", os.path.join(RESULTS_DIR, "cnn_transformer_metrics.csv"))
print("Plots saved ->", PLOTS_DIR)
"""


STATION_TEMPORAL = """\
SEQ_DIR_PATH = os.path.join(BASE, "Dataset", "sequences")
full_test_idx = np.load(os.path.join(SEQ_DIR_PATH, f"idx_test_{SEQ_LEN}h.npy"))

if SHORT_RUN:
    subset_indices = np.array(test_loader.dataset.indices)
    target_rows = full_test_idx[subset_indices] + 1
else:
    target_rows = full_test_idx + 1

df_meta = pd.read_parquet(
    os.path.join(BASE, "Dataset", "taiwan_aq_features.parquet"),
    columns=["DateTime", "sitename"],
)
df_meta = df_meta.sort_values(["sitename", "DateTime"]).reset_index(drop=True)

station_names = df_meta.iloc[target_rows]["sitename"].values
dt_target = pd.to_datetime(df_meta.iloc[target_rows]["DateTime"].values)
abs_err = np.abs(y_true_test - y_pred_test)

df_err = pd.DataFrame({
    "DateTime": dt_target,
    "sitename": station_names,
    "actual_pm25": y_true_test,
    "pred_pm25": y_pred_test,
    "abs_err": abs_err,
})
df_err.to_csv(os.path.join(RESULTS_DIR, "cnn_transformer_test_predictions.csv"), index=False)

station_err = (
    df_err.groupby("sitename", observed=True)["abs_err"]
    .mean()
    .sort_values(ascending=False)
)
station_err.to_csv(os.path.join(RESULTS_DIR, "cnn_transformer_station_mae.csv"))

fig, ax = plt.subplots(figsize=(16, 5))
station_err.plot(kind="bar", ax=ax)
ax.set_title(f"{MODEL_NAME} - MAE by Station (Test)")
ax.set_ylabel("MAE (ug/m3)")
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "cnn_transformer_station_mae.png"), dpi=120)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df_err.groupby(df_err["DateTime"].dt.year)["abs_err"].mean().plot(ax=axes[0], marker="o")
axes[0].set_title("MAE by Year")
axes[0].set_ylabel("MAE (ug/m3)")
df_err.groupby(df_err["DateTime"].dt.month)["abs_err"].mean().plot(ax=axes[1], marker="o")
axes[1].set_title("MAE by Month")
axes[1].set_xticks(range(1, 13))
axes[1].set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
fig.suptitle(f"{MODEL_NAME} - Temporal Error Analysis")
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "cnn_transformer_temporal_err.png"), dpi=120)
plt.close(fig)

print("Top 10 worst stations:")
print(station_err.head(10).round(3).to_string())
print("\\nTop 10 best stations:")
print(station_err.tail(10).round(3).to_string())
memory_snapshot("after station and temporal plots")
"""


AQI_SUMMARY = """\
cat_true = pm25_to_aqi_cat(y_true_test)
cat_pred = pm25_to_aqi_cat(y_pred_test)
aqi_acc = float((cat_true == cat_pred).mean()) * 100

aqi_rows = []
print(f"AQI overall accuracy: {aqi_acc:.2f}%")
for category in ["Good", "Moderate", "USG", "Unhealthy", "VeryUnhealthy", "Hazardous"]:
    mask = cat_true == category
    if mask.sum() == 0:
        continue
    acc = float((cat_pred[mask] == category).mean()) * 100
    aqi_rows.append({"category": category, "n": int(mask.sum()), "accuracy_pct": round(acc, 2)})
    print(f"  {category:15s}: {acc:5.1f}% (n={mask.sum():,})")

pd.DataFrame(aqi_rows).to_csv(
    os.path.join(RESULTS_DIR, "cnn_transformer_aqi_accuracy.csv"),
    index=False,
)
"""


TRAIN_SUMMARY = """\
best_val_loss = min(history["val_loss"])
best_epoch = history["val_loss"].index(best_val_loss) + 1

print("=" * 64)
print(f"Model         : {MODEL_NAME} (SHORT_RUN={SHORT_RUN})")
print(f"Parameters    : {n_params:,}")
print(f"Training time : {train_time:.1f}s")
print(f"Best val loss : {best_val_loss:.5f} at epoch {best_epoch}")
print("-" * 64)
print("Test metrics")
for k, v in test_metrics.items():
    print(f"  {k:<8}: {v:.4f}")
print(f"AQI accuracy : {aqi_acc:.2f}%")
print("=" * 64)

clear_device_cache()
memory_snapshot("final")
"""


EVAL_MD = """\
# 08 - Evaluate CNN-Transformer Hybrid

Loads `models/checkpoints/cnn_transformer_24h.pt`, evaluates validation and test splits, saves metrics, plots, station errors, temporal errors, and AQI category accuracy.
"""


EVAL_IMPORTS = TRAIN_IMPORTS.replace("SHORT_RUN = False", "SHORT_RUN = False  # keep False for final evaluation")


EVAL_LOADERS = """\
_, val_loader, test_loader, meta = make_loaders(SEQ_LEN, BATCH_SIZE)
n_features = meta["n_features"]
print(
    "Evaluation dataset - "
    f"val: {len(val_loader.dataset):,} | test: {len(test_loader.dataset):,}"
)
print(f"Features: {n_features}")
memory_snapshot("after data loaders")
"""


EVAL_LOAD_MODEL = """\
model = CNNTransformerRegressor(
    n_features=n_features,
    seq_len=SEQ_LEN,
    d_model=128,
    n_heads=4,
    n_layers=3,
    ff_dim=384,
    dropout=0.15,
)

ckpt_path = os.path.join(CKPT_DIR, f"{MODEL_NAME}.pt")
if not os.path.exists(ckpt_path):
    raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run 07_train_cnn_transformer.ipynb first.")

state = torch.load(ckpt_path, map_location=device, weights_only=True)
model.load_state_dict(state)
model = model.to(device)
model.eval()
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Loaded checkpoint: {ckpt_path}")
print(f"Parameters: {n_params:,}")
memory_snapshot("after checkpoint load")
"""


EVAL_SAVE_RESULTS = """\
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

save_all_plots(y_true_val, y_pred_val, model_name=f"{PLOT_NAME}_val", seq_len=SEQ_LEN)
save_all_plots(y_true_test, y_pred_test, model_name=PLOT_NAME, seq_len=SEQ_LEN)

rows = []
for split, metrics in [("val", val_metrics), ("test", test_metrics)]:
    row = dict(
        model=MODEL_NAME,
        seq_len=SEQ_LEN,
        split=split,
        train_time_s=None,
        n_params=n_params,
        short_run=False,
        **metrics,
    )
    append_metrics(row)
    rows.append(row)

pd.DataFrame(rows).to_csv(
    os.path.join(RESULTS_DIR, "cnn_transformer_metrics.csv"),
    index=False,
)

print("Metrics saved ->", os.path.join(RESULTS_DIR, "cnn_transformer_metrics.csv"))
print("Plots saved ->", PLOTS_DIR)
"""


EVAL_SUMMARY = """\
print("=" * 64)
print(f"Model      : {MODEL_NAME}")
print(f"Checkpoint : {ckpt_path}")
print(f"Parameters : {n_params:,}")
print("-" * 64)
print("Validation metrics")
for k, v in val_metrics.items():
    print(f"  {k:<8}: {v:.4f}")
print("Test metrics")
for k, v in test_metrics.items():
    print(f"  {k:<8}: {v:.4f}")
print(f"AQI accuracy: {aqi_acc:.2f}%")
print("=" * 64)

clear_device_cache()
memory_snapshot("final")
"""


COMPARE_MD = """\
# 09 - Compare Hybrid Models

Compares CNN-GRU and CNN-Transformer on the existing chronological validation/test metrics. The notebook also reads dedicated hybrid metric files when available so it remains useful even if the shared metrics CSV is incomplete.
"""


COMPARE_IMPORTS = """\
import os, sys
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".cache", "matplotlib"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.getcwd()
sys.path.insert(0, BASE)
from pytorch_utils import METRICS_CSV, PLOTS_DIR, RESULTS_DIR, save_comparison

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

HYBRID_MODELS = ["cnn_gru_24h", "cnn_transformer_24h"]
"""


COMPARE_LOAD = """\
def load_shared_metrics():
    if not os.path.exists(METRICS_CSV):
        return pd.DataFrame()
    df = pd.read_csv(METRICS_CSV)
    return df[df["model"].isin(HYBRID_MODELS)].copy()


def load_dedicated_metrics(path, model_name):
    if not os.path.exists(path):
        print(f"Missing optional metrics file: {path}")
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "model" not in df.columns:
        df["model"] = model_name
    if "seq_len" not in df.columns:
        df["seq_len"] = 24
    return df


frames = [
    load_shared_metrics(),
    load_dedicated_metrics(os.path.join(RESULTS_DIR, "cnn_gru_metrics.csv"), "cnn_gru_24h"),
    load_dedicated_metrics(os.path.join(RESULTS_DIR, "cnn_transformer_metrics.csv"), "cnn_transformer_24h"),
]

df = pd.concat([f for f in frames if len(f)], ignore_index=True, sort=False)
if df.empty:
    raise FileNotFoundError("No hybrid metrics found. Run the CNN-GRU and CNN-Transformer evaluation notebooks first.")

df["_source_order"] = np.arange(len(df))
df = (
    df.sort_values("_source_order")
    .drop_duplicates(["model", "seq_len", "split"], keep="last")
    .drop(columns=["_source_order"])
)

metric_cols = ["model", "seq_len", "split", "MAE", "RMSE", "R2", "MAPE", "SMAPE", "train_time_s", "n_params", "short_run"]
metric_cols = [c for c in metric_cols if c in df.columns]

print("Hybrid metrics:")
print(df[metric_cols].sort_values(["split", "MAE"]).to_string(index=False))

df[metric_cols].sort_values(["split", "MAE"]).to_csv(
    os.path.join(RESULTS_DIR, "hybrid_model_comparison.csv"),
    index=False,
)
"""


COMPARE_TABLES = """\
test_df = df[df["split"] == "test"].copy().sort_values("MAE")
val_df = df[df["split"] == "val"].copy().sort_values("MAE")

cols = ["model", "MAE", "RMSE", "R2", "MAPE", "SMAPE", "train_time_s", "n_params"]
cols = [c for c in cols if c in df.columns]

print("\\n=== TEST SET ===")
print(test_df[cols].to_string(index=False) if len(test_df) else "No test metrics found.")

print("\\n=== VALIDATION SET ===")
print(val_df[cols].to_string(index=False) if len(val_df) else "No validation metrics found.")

if len(test_df) >= 2 and {"MAE", "RMSE", "R2"}.issubset(test_df.columns):
    best = test_df.iloc[0]
    challenger = test_df.iloc[1]
    mae_delta = challenger["MAE"] - best["MAE"]
    r2_delta = best["R2"] - challenger["R2"]
    print("\\nBest test model:")
    print(f"  {best['model']} | MAE={best['MAE']:.4f} | RMSE={best['RMSE']:.4f} | R2={best['R2']:.4f}")
    print(f"  Margin vs next best: MAE {mae_delta:+.4f}, R2 {r2_delta:+.4f}")

save_comparison()
"""


COMPARE_PLOTS = """\
plot_df = test_df.copy()
if len(plot_df):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric in zip(axes, ["MAE", "RMSE", "R2"]):
        ascending = metric != "R2"
        sub = plot_df.sort_values(metric, ascending=ascending)
        labels = sub["model"].str.replace("_24h", "", regex=False)
        bars = ax.bar(labels, sub[metric])
        ax.set_title(metric)
        ax.set_ylabel(metric if metric == "R2" else f"{metric} (ug/m3)")
        ax.tick_params(axis="x", rotation=20)
        for bar, value in zip(bars, sub[metric]):
            y = bar.get_height()
            offset = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.015
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y + offset,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    fig.suptitle("Hybrid Model Comparison - Test Set", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "hybrid_model_comparison.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("Saved ->", out)
else:
    print("Skipping test plot because no test rows are available.")
"""


COMPARE_GENERALIZATION = """\
if len(test_df) and len(val_df):
    val_lookup = val_df.set_index("model")
    rows = []
    for _, row in test_df.iterrows():
        model = row["model"]
        if model not in val_lookup.index:
            continue
        vrow = val_lookup.loc[model]
        rows.append({
            "model": model,
            "val_MAE": vrow["MAE"],
            "test_MAE": row["MAE"],
            "MAE_gap_test_minus_val": row["MAE"] - vrow["MAE"],
            "val_R2": vrow["R2"],
            "test_R2": row["R2"],
            "R2_gap_test_minus_val": row["R2"] - vrow["R2"],
        })
    gap_df = pd.DataFrame(rows)
    if len(gap_df):
        print("\\n=== GENERALIZATION GAP ===")
        print(gap_df.round(4).to_string(index=False))
        gap_df.to_csv(os.path.join(RESULTS_DIR, "hybrid_generalization_gap.csv"), index=False)

        fig, ax = plt.subplots(figsize=(6, 5))
        for _, row in gap_df.iterrows():
            ax.scatter(row["val_R2"], row["test_R2"], s=90)
            ax.annotate(row["model"].replace("_24h", ""), (row["val_R2"], row["test_R2"]),
                        textcoords="offset points", xytext=(5, 4), fontsize=9)
        lim_min = min(gap_df["val_R2"].min(), gap_df["test_R2"].min()) - 0.01
        lim_max = max(gap_df["val_R2"].max(), gap_df["test_R2"].max()) + 0.01
        ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", lw=0.8)
        ax.set_xlabel("Validation R2")
        ax.set_ylabel("Test R2")
        ax.set_title("Hybrid Val vs Test R2")
        fig.tight_layout()
        out = os.path.join(PLOTS_DIR, "hybrid_val_vs_test_r2.png")
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print("Saved ->", out)
else:
    print("Generalization gap skipped because val or test metrics are missing.")
"""


COMPARE_SUMMARY = """\
print("=" * 64)
if len(test_df):
    best = test_df.iloc[0]
    print(f"Best hybrid by test MAE: {best['model']}")
    print(f"MAE={best['MAE']:.4f} | RMSE={best['RMSE']:.4f} | R2={best['R2']:.4f}")
else:
    print("No test metrics available.")
print("Comparison CSV ->", os.path.join(RESULTS_DIR, "hybrid_model_comparison.csv"))
print("=" * 64)
"""


nb07 = nb([
    md(ARCH_REVIEW),
    code(TRAIN_IMPORTS),
    code(MEMORY_CELL),
    code(TRAIN_DATA),
    code(MODEL_CODE),
    code(TRAIN_INSTANTIATE),
    code(SMOKE_TEST),
    code(TRAIN_LOOP),
    code(EVAL_METRICS),
    code(SAVE_TRAIN_RESULTS),
    code(STATION_TEMPORAL),
    code(AQI_SUMMARY),
    code(TRAIN_SUMMARY),
])

nb08 = nb([
    md(EVAL_MD),
    code(EVAL_IMPORTS),
    code(MEMORY_CELL),
    code(EVAL_LOADERS),
    code(MODEL_CODE),
    code(EVAL_LOAD_MODEL),
    code(SMOKE_TEST),
    code(EVAL_METRICS),
    code(EVAL_SAVE_RESULTS),
    code(STATION_TEMPORAL.replace("if SHORT_RUN:\n    subset_indices = np.array(test_loader.dataset.indices)\n    target_rows = full_test_idx[subset_indices] + 1\nelse:\n    target_rows = full_test_idx + 1", "target_rows = full_test_idx + 1")),
    code(AQI_SUMMARY),
    code(EVAL_SUMMARY),
])

nb09 = nb([
    md(COMPARE_MD),
    code(COMPARE_IMPORTS),
    code(COMPARE_LOAD),
    code(COMPARE_TABLES),
    code(COMPARE_PLOTS),
    code(COMPARE_GENERALIZATION),
    code(COMPARE_SUMMARY),
])


outputs = {
    "07_train_cnn_transformer.ipynb": nb07,
    "08_eval_cnn_transformer.ipynb": nb08,
    "09_compare_hybrid_models.ipynb": nb09,
}

for filename, notebook in outputs.items():
    path = os.path.join(BASE, filename)
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(notebook, f)
    print(f"Written: {filename}")
