"""Shared utilities for Version 4 baseline model training."""
import os, json, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

BASE = os.path.dirname(os.path.abspath(__file__))
SEQ_DIR = os.path.join(BASE, "Dataset", "sequences")
RESULTS_DIR = os.path.join(BASE, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots", "modeling")
CKPT_DIR = os.path.join(BASE, "models", "checkpoints")
METRICS_CSV = os.path.join(RESULTS_DIR, "model_metrics.csv")
COMPARISON_CSV = os.path.join(RESULTS_DIR, "model_comparison.csv")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class AQSequenceDataset(Dataset):
    """Reads sequences lazily from a memory-mapped scaled-data array."""

    def __init__(self, memmap_path, indices, seq_len, n_features, pm25_col_idx):
        self.data = np.memmap(memmap_path, dtype='float32', mode='r',
                              shape=(self._count_rows(memmap_path, n_features), n_features))
        self.indices = indices          # global index of last window row
        self.seq_len = seq_len
        self.pm25_col_idx = pm25_col_idx

    @staticmethod
    def _count_rows(path, n_features):
        return os.path.getsize(path) // (n_features * 4)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        end = int(self.indices[i])
        x = self.data[end - self.seq_len + 1: end + 1].copy()   # (T, F)
        y = float(self.data[end + 1, self.pm25_col_idx])
        return torch.from_numpy(x), torch.tensor([y], dtype=torch.float32)


def load_meta():
    with open(os.path.join(SEQ_DIR, "meta.json")) as f:
        return json.load(f)


def make_loaders(seq_len, batch_size, num_workers=0):
    meta = load_meta()
    n_features = meta['n_features']
    pm25_col_idx = meta['pm25_col_idx']
    mm_path = os.path.join(SEQ_DIR, "scaled_data.dat")
    name = f"{seq_len}h"

    def _ds(split):
        idx = np.load(os.path.join(SEQ_DIR, f"idx_{split}_{name}.npy"))
        return AQSequenceDataset(mm_path, idx, seq_len, n_features, pm25_col_idx)

    train_ds = _ds("train")
    val_ds   = _ds("val")
    test_ds  = _ds("test")

    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=False)
    return (
        DataLoader(train_ds, shuffle=True,  **kw),
        DataLoader(val_ds,   shuffle=False, **kw),
        DataLoader(test_ds,  shuffle=False, **kw),
        meta,
    )


# ---------------------------------------------------------------------------
# Finite-value validation
# ---------------------------------------------------------------------------

def _tensor_nonfinite_summary(tensor):
    detached = tensor.detach()
    return (
        int(torch.isnan(detached).sum().item()),
        int(torch.isposinf(detached).sum().item()),
        int(torch.isneginf(detached).sum().item()),
    )


def _raise_if_not_finite_tensor(name, tensor, batch_idx=None):
    if torch.isfinite(tensor).all():
        return
    nan_count, posinf_count, neginf_count = _tensor_nonfinite_summary(tensor)
    where = f" at batch {batch_idx}" if batch_idx is not None else ""
    raise ValueError(
        f"{name}{where} contains non-finite values: "
        f"NaN={nan_count:,}, +Inf={posinf_count:,}, -Inf={neginf_count:,}"
    )


def _raise_if_not_finite_loss(loss, batch_idx):
    if torch.isfinite(loss).item():
        return
    value = float(loss.detach().cpu().item())
    raise ValueError(f"loss at batch {batch_idx} is not finite: {value}")


def _raise_if_not_finite_gradients(model, batch_idx):
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        if torch.isfinite(param.grad).all():
            continue
        nan_count, posinf_count, neginf_count = _tensor_nonfinite_summary(param.grad)
        raise ValueError(
            f"gradient for parameter '{name}' at batch {batch_idx} contains "
            f"non-finite values: NaN={nan_count:,}, "
            f"+Inf={posinf_count:,}, -Inf={neginf_count:,}"
        )


def validate_loader_finite(loader, split_name, max_batches=None):
    """Validate that a loader yields finite X and y tensors before training."""
    checked = 0
    for batch_idx, (x, y) in enumerate(loader, start=1):
        _raise_if_not_finite_tensor(f"{split_name} X", x, batch_idx)
        _raise_if_not_finite_tensor(f"{split_name} y", y, batch_idx)
        checked += 1
        if max_batches is not None and checked >= max_batches:
            break
    return checked


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    def __init__(self, patience=15, min_delta=1e-5, path="checkpoint.pt"):
        self.patience = patience
        self.min_delta = min_delta
        self.path = path
        self.counter = 0
        self.best = float('inf')
        self.stop = False

    def __call__(self, val_loss, model):
        if val_loss < self.best - self.min_delta:
            self.best = val_loss
            self.counter = 0
            torch.save(model.state_dict(), self.path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer, device, clip_norm=1.0, train=True):
    model.train(train)
    total_loss = 0.0
    n = 0
    with torch.set_grad_enabled(train):
        for batch_idx, (x, y) in enumerate(loader, start=1):
            x, y = x.to(device), y.to(device)
            _raise_if_not_finite_tensor("X", x, batch_idx)
            _raise_if_not_finite_tensor("y", y, batch_idx)
            pred = model(x)
            _raise_if_not_finite_tensor("prediction", pred, batch_idx)
            loss = criterion(pred, y)
            _raise_if_not_finite_loss(loss, batch_idx)
            if train:
                optimizer.zero_grad()
                loss.backward()
                _raise_if_not_finite_gradients(model, batch_idx)
                nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                _raise_if_not_finite_gradients(model, batch_idx)
                optimizer.step()
            total_loss += loss.item() * len(x)
            n += len(x)
    return total_loss / n


def train_model(model, train_loader, val_loader, cfg, model_name):
    device = cfg['device']
    model = model.to(device)
    os.makedirs(CKPT_DIR, exist_ok=True)

    if cfg.get('validate_finite', True):
        max_batches = cfg.get('validate_finite_batches')
        train_checked = validate_loader_finite(train_loader, "train", max_batches)
        val_checked = validate_loader_finite(val_loader, "val", max_batches)
        suffix = "" if max_batches is None else f" (first {max_batches} batches)"
        print(f"  Finite check passed for train={train_checked:,} and val={val_checked:,} batches{suffix}.")

    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5, min_lr=1e-6)

    ckpt_path = os.path.join(CKPT_DIR, f"{model_name}.pt")
    es = EarlyStopping(patience=cfg['patience'], path=ckpt_path)

    history = {'train_loss': [], 'val_loss': []}
    t0 = time.time()

    for epoch in range(1, cfg['max_epochs'] + 1):
        tr = run_epoch(model, train_loader, criterion, optimizer, device,
                       clip_norm=cfg.get('grad_clip', 1.0), train=True)
        if not np.isfinite(tr):
            raise ValueError(f"train loss at epoch {epoch} is not finite: {tr}")
        vl = run_epoch(model, val_loader,   criterion, optimizer, device,
                       clip_norm=cfg.get('grad_clip', 1.0), train=False)
        if not np.isfinite(vl):
            raise ValueError(f"validation loss at epoch {epoch} is not finite: {vl}")
        scheduler.step(vl)
        history['train_loss'].append(tr)
        history['val_loss'].append(vl)
        es(vl, model)
        if epoch == 1 or epoch % 5 == 0 or es.stop:
            print(f"  Epoch {epoch:3d}  train={tr:.5f}  val={vl:.5f}  lr={optimizer.param_groups[0]['lr']:.2e}")
        if es.stop:
            print(f"  Early stop at epoch {epoch} (best val={es.best:.5f})")
            break

    train_time = time.time() - t0
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return model, history, train_time


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def get_predictions(model, loader, device, meta):
    """Return (y_true_raw, y_pred_raw) in µg/m³ after denormalization."""
    pm25_median = meta['pm25_median']
    pm25_iqr    = meta['pm25_iqr']

    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            p = model(x).cpu().numpy().flatten()
            t = y.numpy().flatten()
            preds.append(p)
            trues.append(t)

    y_pred_scaled = np.concatenate(preds)
    y_true_scaled = np.concatenate(trues)

    # Denormalize (RobustScaler: x_raw = x_scaled * IQR + median)
    y_pred = y_pred_scaled * pm25_iqr + pm25_median
    y_true = y_true_scaled * pm25_iqr + pm25_median
    return y_true, y_pred


def compute_metrics(y_true, y_pred):
    mae   = float(np.mean(np.abs(y_true - y_pred)))
    rmse  = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    r2    = float(r2_score(y_true, y_pred))
    # MAPE — avoid division by zero
    nz = y_true > 0.1
    mape  = float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100)
    # SMAPE
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    nz2 = denom > 0.1
    smape = float(np.mean(np.abs(y_true[nz2] - y_pred[nz2]) / denom[nz2]) * 100)
    return dict(MAE=mae, RMSE=rmse, R2=r2, MAPE=mape, SMAPE=smape)


def pm25_to_aqi_cat(pm25):
    cats = np.full(len(pm25), 'Good', dtype=object)
    cats[pm25 >  12] = 'Moderate'
    cats[pm25 >  35] = 'USG'
    cats[pm25 >  55] = 'Unhealthy'
    cats[pm25 > 150] = 'VeryUnhealthy'
    cats[pm25 > 250] = 'Hazardous'
    return cats


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def save_all_plots(y_true, y_pred, model_name, seq_len, df_meta=None):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    prefix = os.path.join(PLOTS_DIR, f"{model_name}_{seq_len}h")

    # 1. Pred vs Actual scatter (sample for speed)
    n = min(10_000, len(y_true))
    idx = np.random.choice(len(y_true), n, replace=False)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true[idx], y_pred[idx], alpha=0.2, s=4)
    lim = (0, max(y_true[idx].max(), y_pred[idx].max()) * 1.05)
    ax.plot(lim, lim, 'r--', lw=1)
    ax.set_xlabel('Actual PM2.5 (µg/m³)')
    ax.set_ylabel('Predicted PM2.5 (µg/m³)')
    ax.set_title(f'{model_name} {seq_len}h — Pred vs Actual')
    fig.tight_layout()
    fig.savefig(f"{prefix}_pred_vs_actual.png", dpi=120)
    plt.close(fig)

    # 2. Residual plot
    residuals = y_pred - y_true
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(y_true[idx], residuals[idx], alpha=0.2, s=4)
    ax.axhline(0, color='r', lw=1)
    ax.set_xlabel('Actual PM2.5 (µg/m³)')
    ax.set_ylabel('Residual (pred − actual)')
    ax.set_title(f'{model_name} {seq_len}h — Residuals')
    fig.tight_layout()
    fig.savefig(f"{prefix}_residuals.png", dpi=120)
    plt.close(fig)

    # 3. Loss curve
    return prefix


def save_loss_curve(history, model_name, seq_len):
    prefix = os.path.join(PLOTS_DIR, f"{model_name}_{seq_len}h")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history['train_loss'], label='Train')
    ax.plot(history['val_loss'],   label='Val')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Huber Loss')
    ax.set_title(f'{model_name} {seq_len}h — Training Curve')
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{prefix}_loss_curve.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Results persistence
# ---------------------------------------------------------------------------

def append_metrics(row_dict):
    import pandas as pd
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df_new = pd.DataFrame([row_dict])
    if os.path.exists(METRICS_CSV):
        df_old = pd.read_csv(METRICS_CSV)
        # Remove existing entry for the same model+seq_len+split only.
        mask = ~((df_old['model'] == row_dict['model']) &
                 (df_old['seq_len'] == row_dict['seq_len']) &
                 (df_old['split'] == row_dict['split']))
        df_old = df_old[mask]
        df_out = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_out = df_new
    df_out.to_csv(METRICS_CSV, index=False)


def save_comparison():
    import pandas as pd
    if not os.path.exists(METRICS_CSV):
        return
    df = pd.read_csv(METRICS_CSV)
    if len(df) == 0:
        return
    cols_order = ['model', 'seq_len', 'split', 'MAE', 'RMSE', 'R2', 'MAPE', 'SMAPE', 'train_time_s', 'n_params']
    cols_order = [c for c in cols_order if c in df.columns]
    df = df[cols_order]
    df = df.sort_values(['split', 'MAE'])
    df.to_csv(COMPARISON_CSV, index=False)
    print("Comparison saved →", COMPARISON_CSV)
    return df
