"""Generate all Version 4 modeling notebooks."""
import nbformat as nbf
import os

BASE = os.path.dirname(os.path.abspath(__file__))


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = cells
    return n

def md(src):  return nbf.v4.new_markdown_cell(src)
def code(src): return nbf.v4.new_code_cell(src)


# ===========================================================================
# 01_prepare_sequences.ipynb
# ===========================================================================

CELL_01_IMPORTS = """\
import os, sys, json, time
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import RobustScaler, StandardScaler

BASE = os.getcwd()
SEQ_DIR    = os.path.join(BASE, "Dataset", "sequences")
SCALER_DIR = os.path.join(BASE, "models", "scalers")
os.makedirs(SEQ_DIR,    exist_ok=True)
os.makedirs(SCALER_DIR, exist_ok=True)

PARQUET     = os.path.join(BASE, "Dataset", "taiwan_aq_features.parquet")
SEQ_LENGTHS = [24, 48, 72]
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
SEED = 42
np.random.seed(SEED)

print("Loading parquet...")
t0 = time.time()
df = pd.read_parquet(PARQUET)
print(f"  Loaded {df.shape} in {time.time()-t0:.1f}s")
print(f"  Memory: {df.memory_usage(deep=True).sum()/1e9:.2f} GB")
"""

CELL_01_SORT = """\
df = df.sort_values(['sitename', 'DateTime']).reset_index(drop=True)

DROP_COLS   = ['DateTime', 'sitename', 'county', 'AQI_Category']
feature_cols = [c for c in df.columns if c not in DROP_COLS]
n_features   = len(feature_cols)
n_rows       = len(df)
print(f"Feature columns: {n_features}  (first 5: {feature_cols[:5]})")
"""

CELL_01_SPLIT = """\
dt_arr       = df['DateTime'].values
sorted_dates = np.sort(dt_arr)
train_cutoff = sorted_dates[int(n_rows * TRAIN_RATIO)]
val_cutoff   = sorted_dates[int(n_rows * (TRAIN_RATIO + VAL_RATIO))]
print(f"Train: up to {pd.Timestamp(train_cutoff)}")
print(f"Val:   up to {pd.Timestamp(val_cutoff)}")

split_mask = np.zeros(n_rows, dtype=np.int8)   # 0=train, 1=val, 2=test
split_mask[dt_arr >= train_cutoff] = 1
split_mask[dt_arr >= val_cutoff]   = 2

n_train = int((split_mask == 0).sum())
n_val   = int((split_mask == 1).sum())
n_test  = int((split_mask == 2).sum())
print(f"Rows  — train: {n_train:,}  val: {n_val:,}  test: {n_test:,}")
"""

CELL_01_SCALER_GROUPS = """\
NO_SCALE = {'hour_sin','hour_cos','month_sin','month_cos','dow_sin','dow_cos','is_weekend'}
STANDARD_SCALE = {
    'latitude','longitude',
    'Temperature','RelativeHumidity','WindSpeed','WindDirection',
    'dewpoint_C','absolute_humidity_gm3','vapor_pressure_deficit_kpa',
    'heat_index','temperature_x_rh','wind_u','wind_v','wind_speed_x_pm25',
    'year','month','day','hour','dayofweek',
}
# RobustScaler: pollutants, lags, rolling stats, interactions, spatial — everything else
ROBUST_SCALE = [c for c in feature_cols if c not in NO_SCALE and c not in STANDARD_SCALE]

robust_idx   = [feature_cols.index(c) for c in ROBUST_SCALE]
standard_idx = [feature_cols.index(c) for c in feature_cols if c in STANDARD_SCALE]
pm25_col_idx = feature_cols.index('PM2.5')

print(f"RobustScaler  : {len(robust_idx)} features")
print(f"StandardScaler: {len(standard_idx)} features")
print(f"No scaling    : {len([c for c in feature_cols if c in NO_SCALE])} features")
print(f"PM2.5 col idx : {pm25_col_idx}")
"""

CELL_01_FIT_SCALERS = """\
# Fit on a 500k-row sample from train split
train_positions = np.where(split_mask == 0)[0]
sample_size = min(500_000, len(train_positions))
rng = np.random.default_rng(SEED)
sample_idx = np.sort(rng.choice(train_positions, size=sample_size, replace=False))

print(f"Fitting scalers on {sample_size:,} train rows...")
X_sample = df.iloc[sample_idx][feature_cols].values.astype(np.float32)

robust_scaler   = RobustScaler()
standard_scaler = StandardScaler()
robust_scaler.fit(X_sample[:, robust_idx])
standard_scaler.fit(X_sample[:, standard_idx])
del X_sample

joblib.dump(robust_scaler,   os.path.join(SCALER_DIR, "robust_scaler.pkl"))
joblib.dump(standard_scaler, os.path.join(SCALER_DIR, "standard_scaler.pkl"))
print("Scalers saved.")

pm25_local_idx = ROBUST_SCALE.index('PM2.5')
pm25_median    = float(robust_scaler.center_[pm25_local_idx])
pm25_iqr       = float(robust_scaler.scale_[pm25_local_idx])
print(f"PM2.5 — median: {pm25_median:.3f}  IQR: {pm25_iqr:.3f}")
"""

CELL_01_MEMMAP = """\
mm_path = os.path.join(SEQ_DIR, "scaled_data.dat")
mm = np.memmap(mm_path, dtype='float32', mode='w+', shape=(n_rows, n_features))

CHUNK = 100_000
t1 = time.time()
for start in range(0, n_rows, CHUNK):
    end   = min(start + CHUNK, n_rows)
    chunk = df.iloc[start:end][feature_cols].values.astype(np.float32)
    chunk[:, robust_idx]   = robust_scaler.transform(chunk[:, robust_idx])
    chunk[:, standard_idx] = standard_scaler.transform(chunk[:, standard_idx])
    mm[start:end] = chunk
    if start % 1_000_000 == 0:
        print(f"  {start:>7,}/{n_rows:,}  ({time.time()-t1:.0f}s)")

mm.flush()
del mm
sz = os.path.getsize(mm_path)/1e9
print(f"Memmap: {sz:.2f} GB  |  {time.time()-t1:.0f}s  →  {mm_path}")
"""

CELL_01_SEQ_IDX = """\
print("Building station boundaries...")
station_info = {}
current = 0
for name, grp in df.groupby('sitename', sort=False):
    n_s = len(grp)
    station_info[name] = (current, current + n_s)
    current += n_s

for seq_len in SEQ_LENGTHS:
    label = f"{seq_len}h"
    parts = []
    for sname, (s_start, s_end) in station_info.items():
        n_s = s_end - s_start
        if n_s < seq_len + 1:
            continue
        local_lasts  = np.arange(seq_len - 1, n_s - 1, dtype=np.int32)
        global_lasts = local_lasts + s_start
        target_rows  = global_lasts + 1
        sp = split_mask[target_rows].astype(np.int32)
        parts.append(np.stack([global_lasts, sp], axis=1))

    all_idx = np.concatenate(parts, axis=0)
    for sid, sname in [(0,'train'),(1,'val'),(2,'test')]:
        arr = all_idx[all_idx[:,1] == sid, 0]
        np.save(os.path.join(SEQ_DIR, f"idx_{sname}_{label}.npy"), arr)
        print(f"  {label} {sname}: {len(arr):,}")

print("Sequence indices saved.")
"""

CELL_01_META = """\
meta = {
    'feature_cols' : feature_cols,
    'n_features'   : n_features,
    'n_rows'       : n_rows,
    'pm25_col_idx' : pm25_col_idx,
    'pm25_median'  : pm25_median,
    'pm25_iqr'     : pm25_iqr,
    'train_cutoff' : str(pd.Timestamp(train_cutoff)),
    'val_cutoff'   : str(pd.Timestamp(val_cutoff)),
    'seq_lengths'  : SEQ_LENGTHS,
    'split_rows'   : {'train': n_train, 'val': n_val, 'test': n_test},
    'robust_cols'  : ROBUST_SCALE,
    'standard_cols': [c for c in feature_cols if c in STANDARD_SCALE],
    'no_scale_cols': [c for c in feature_cols if c in NO_SCALE],
    'data_shape'   : [n_rows, n_features],
}
with open(os.path.join(SEQ_DIR, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print("\\n=== Summary ===")
print(f"Dataset : {n_rows:,} rows x {n_features} features")
print(f"Scalers : Robust({len(meta['robust_cols'])}), Standard({len(meta['standard_cols'])}), NoScale({len(meta['no_scale_cols'])})")
print(f"Splits  : train={n_train:,}  val={n_val:,}  test={n_test:,}")
for sl in SEQ_LENGTHS:
    nm = f"{sl}h"
    tr = len(np.load(os.path.join(SEQ_DIR, f"idx_train_{nm}.npy")))
    vl = len(np.load(os.path.join(SEQ_DIR, f"idx_val_{nm}.npy")))
    ts = len(np.load(os.path.join(SEQ_DIR, f"idx_test_{nm}.npy")))
    print(f"  seq={sl}h  train={tr:,}  val={vl:,}  test={ts:,}")
print("\\nReady for training notebooks.")
"""

nb01 = nb([
    md("# 01 — Prepare Sequences\n\nConverts `taiwan_aq_features.parquet` → memory-mapped scaled array + sequence index files.\n\n**Run once before any training notebook.**"),
    code(CELL_01_IMPORTS),
    code(CELL_01_SORT),
    code(CELL_01_SPLIT),
    code(CELL_01_SCALER_GROUPS),
    code(CELL_01_FIT_SCALERS),
    code(CELL_01_MEMMAP),
    code(CELL_01_SEQ_IDX),
    code(CELL_01_META),
])


# ===========================================================================
# Model architectures
# ===========================================================================

ANN_CLASS = """\
class ANNBaseline(nn.Module):
    def __init__(self, n_features, seq_len):
        super().__init__()
        in_dim = seq_len * n_features
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 256),    nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 128),    nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 64),                          nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64,  32),                          nn.GELU(),
            nn.Linear(32, 1),
        )
    def forward(self, x): return self.net(x)
"""

RNN_CLASS = """\
class RNNBaseline(nn.Module):
    def __init__(self, n_features, seq_len, hidden=128, n_layers=2, dropout=0.2):
        super().__init__()
        self.rnn  = nn.RNN(n_features, hidden, n_layers, batch_first=True,
                           dropout=dropout if n_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64), nn.GELU(),
            nn.Linear(64,     32), nn.GELU(),
            nn.Linear(32,      1),
        )
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(self.drop(out[:, -1, :]))
"""

GRU_CLASS = """\
class GRUBaseline(nn.Module):
    def __init__(self, n_features, seq_len, hidden=128, n_layers=2, dropout=0.2):
        super().__init__()
        self.gru  = nn.GRU(n_features, hidden, n_layers, batch_first=True,
                           dropout=dropout if n_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64), nn.GELU(),
            nn.Linear(64,     32), nn.GELU(),
            nn.Linear(32,      1),
        )
    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(self.drop(out[:, -1, :]))
"""

LSTM_CLASS = """\
class LSTMBaseline(nn.Module):
    def __init__(self, n_features, seq_len, hidden=128, n_layers=2, dropout=0.2):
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
"""

MODELS = {
    "ann":  ("ANNBaseline",  ANN_CLASS),
    "rnn":  ("RNNBaseline",  RNN_CLASS),
    "gru":  ("GRUBaseline",  GRU_CLASS),
    "lstm": ("LSTMBaseline", LSTM_CLASS),
}


def make_train_nb(model_key, seq_len=24):
    class_name, class_code = MODELS[model_key]
    model_file = f"{model_key}_{seq_len}h"

    setup_cell = (
        "import os, sys, json\n"
        "import numpy as np\n"
        "import torch\n"
        "import torch.nn as nn\n"
        "import pandas as pd\n"
        "\n"
        "BASE = os.getcwd()\n"
        "sys.path.insert(0, BASE)\n"
        "from pytorch_utils import (\n"
        "    make_loaders, train_model, get_predictions,\n"
        "    compute_metrics, save_all_plots, save_loss_curve,\n"
        "    append_metrics, save_comparison, set_seed, load_meta,\n"
        "    PLOTS_DIR, CKPT_DIR, pm25_to_aqi_cat\n"
        ")\n"
        "\n"
        f"SEQ_LEN    = {seq_len}\n"
        f"BATCH_SIZE = 256\n"
        f'MODEL_NAME = "{model_file}"\n'
        "SEED       = 42\n"
        "set_seed(SEED)\n"
        "\n"
        "device = torch.device('mps' if torch.backends.mps.is_available()\n"
        "                       else 'cuda' if torch.cuda.is_available()\n"
        "                       else 'cpu')\n"
        "print('Device:', device)\n"
        "\n"
        "train_loader, val_loader, test_loader, meta = make_loaders(SEQ_LEN, BATCH_SIZE)\n"
        "n_features = meta['n_features']\n"
        "print(f'Features: {n_features}  | Train batches: {len(train_loader):,}')\n"
    )

    instantiate_cell = (
        f"model = {class_name}(n_features=n_features, seq_len=SEQ_LEN)\n"
        "n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)\n"
        "print(f'Parameters: {n_params:,}')\n"
        "print(model)\n"
    )

    train_cell = (
        "cfg = dict(lr=1e-3, weight_decay=1e-5, max_epochs=100, patience=15, device=device)\n"
        "model, history, train_time = train_model(\n"
        "    model, train_loader, val_loader, cfg, model_name=MODEL_NAME)\n"
        "print(f'Done in {train_time:.1f}s')\n"
    )

    eval_cell = """\
y_true_val,  y_pred_val  = get_predictions(model, val_loader,  device, meta)
y_true_test, y_pred_test = get_predictions(model, test_loader, device, meta)

val_metrics  = compute_metrics(y_true_val,  y_pred_val)
test_metrics = compute_metrics(y_true_test, y_pred_test)

print("--- Validation ---")
for k, v in val_metrics.items():  print(f"  {k}: {v:.4f}")
print("--- Test ---")
for k, v in test_metrics.items(): print(f"  {k}: {v:.4f}")
"""

    save_cell = """\
save_loss_curve(history, model_name=MODEL_NAME, seq_len=SEQ_LEN)
save_all_plots(y_true_val,  y_pred_val,  model_name=MODEL_NAME+"_val",  seq_len=SEQ_LEN)
save_all_plots(y_true_test, y_pred_test, model_name=MODEL_NAME+"_test", seq_len=SEQ_LEN)

for split, mt in [('val', val_metrics), ('test', test_metrics)]:
    row = dict(model=MODEL_NAME, seq_len=SEQ_LEN, split=split,
               train_time_s=round(train_time, 1), n_params=n_params, **mt)
    append_metrics(row)
print("Metrics saved. Plots →", PLOTS_DIR)
"""

    station_cell = """\
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEQ_DIR = os.path.join(BASE, "Dataset", "sequences")
test_idx = np.load(os.path.join(SEQ_DIR, f"idx_test_{SEQ_LEN}h.npy"))
df_meta  = pd.read_parquet(os.path.join(BASE, "Dataset", "taiwan_aq_features.parquet"),
                           columns=['DateTime', 'sitename'])
df_meta  = df_meta.sort_values(['sitename','DateTime']).reset_index(drop=True)

target_rows   = test_idx + 1
station_names = df_meta.iloc[target_rows]['sitename'].values
abs_err       = np.abs(y_true_test - y_pred_test)

df_err      = pd.DataFrame({'sitename': station_names, 'abs_err': abs_err})
station_err = df_err.groupby('sitename')['abs_err'].mean().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(14, 5))
station_err.plot(kind='bar', ax=ax)
ax.set_title(f'{MODEL_NAME} — MAE by Station (Test)')
ax.set_ylabel('MAE (µg/m³)')
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, f'{MODEL_NAME}_station_mae.png'), dpi=100)
plt.close(fig)
station_err.to_csv(os.path.join(BASE, 'results', f'{MODEL_NAME}_station_err.csv'))
print("Top 5 worst stations:")
print(station_err.head())
"""

    temporal_cell = """\
dt_target = df_meta.iloc[target_rows]['DateTime'].values
df_time   = pd.DataFrame({'dt': pd.to_datetime(dt_target), 'abs_err': abs_err})

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df_time.groupby(df_time['dt'].dt.year)['abs_err'].mean().plot(ax=axes[0], marker='o')
axes[0].set_title('MAE by Year')
axes[0].set_ylabel('MAE (µg/m³)')
df_time.groupby(df_time['dt'].dt.month)['abs_err'].mean().plot(ax=axes[1], marker='o')
axes[1].set_title('MAE by Month')
axes[1].set_xticks(range(1, 13))
axes[1].set_xticklabels(['J','F','M','A','M','J','J','A','S','O','N','D'])
fig.suptitle(f'{MODEL_NAME} — Temporal Error Analysis')
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, f'{MODEL_NAME}_temporal_err.png'), dpi=100)
plt.close(fig)

# AQI category accuracy
cat_true = pm25_to_aqi_cat(y_true_test)
cat_pred = pm25_to_aqi_cat(y_pred_test)
aqi_acc  = float((cat_true == cat_pred).mean()) * 100
print(f"AQI category accuracy: {aqi_acc:.2f}%")
for c in ['Good','Moderate','USG','Unhealthy','VeryUnhealthy','Hazardous']:
    mask = cat_true == c
    if mask.sum() == 0: continue
    acc_c = float((cat_pred[mask] == c).mean()) * 100
    print(f"  {c:15s}: {acc_c:5.1f}%  (n={mask.sum():,})")
print("Temporal analysis saved.")
"""

    return nb([
        md(f"# {model_key.upper()} Baseline (seq={seq_len}h)\n\nTarget: PM2.5 at t+1 in µg/m³"),
        code(setup_cell),
        code(class_code),
        code(instantiate_cell),
        code(train_cell),
        code(eval_cell),
        code(save_cell),
        code(station_cell),
        code(temporal_cell),
    ])


# ===========================================================================
# 06_compare_baseline_models.ipynb
# ===========================================================================

COMPARE_LOAD = """\
import os, sys
import pandas as pd
import numpy as np

BASE = os.getcwd()
sys.path.insert(0, BASE)
from pytorch_utils import METRICS_CSV, COMPARISON_CSV, PLOTS_DIR, save_comparison
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
os.makedirs(PLOTS_DIR, exist_ok=True)

df = pd.read_csv(METRICS_CSV)
print(df.to_string())
"""

COMPARE_TABLE = """\
test_df = df[df['split'] == 'test'].copy().sort_values('MAE')
cols = ['model','seq_len','MAE','RMSE','R2','MAPE','SMAPE','train_time_s','n_params']
cols = [c for c in cols if c in test_df.columns]
print("\\n=== TEST SET ===")
print(test_df[cols].to_string(index=False))
cmp = save_comparison()
print("\\n=== VALIDATION SET ===")
val_df = df[df['split'] == 'val'].sort_values('MAE')
print(val_df[cols].to_string(index=False))
"""

COMPARE_BAR = """\
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, metric in zip(axes, ['MAE','RMSE','R2']):
    sub = test_df.sort_values(metric, ascending=(metric != 'R2'))
    labels = sub['model'].str.replace(r'_\\d+h','',regex=True)
    bars   = ax.bar(labels, sub[metric])
    ax.set_title(metric)
    ax.set_ylabel(metric + (' (µg/m³)' if metric in ['MAE','RMSE'] else ''))
    ax.tick_params(axis='x', rotation=45)
    for bar, v in zip(bars, sub[metric]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()*1.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=8)
fig.suptitle('Baseline Model Comparison — Test Set', fontsize=13, fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, 'baseline_comparison.png'), dpi=120)
plt.close(fig)
print("Comparison chart →", os.path.join(PLOTS_DIR, 'baseline_comparison.png'))
"""

COMPARE_SCATTER = """\
val_by_model = df[df['split']=='val'].set_index('model')[['R2','MAE']]
fig, ax = plt.subplots(figsize=(6, 5))
for _, row in test_df.iterrows():
    m = row['model']
    if m not in val_by_model.index: continue
    vr2 = val_by_model.loc[m,'R2']
    ax.scatter(vr2, row['R2'], s=90, zorder=5)
    ax.annotate(m.split('_')[0], (vr2, row['R2']),
                textcoords='offset points', xytext=(5,3), fontsize=9)
lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]) - 0.01,
       max(ax.get_xlim()[1], ax.get_ylim()[1]) + 0.01]
ax.plot(lim, lim, 'k--', lw=0.8)
ax.set_xlabel('Validation R²')
ax.set_ylabel('Test R²')
ax.set_title('Val vs Test R²')
fig.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, 'val_vs_test_r2.png'), dpi=120)
plt.close(fig)
"""

COMPARE_BEST = """\
best = test_df.iloc[0]
print("\\n=== BEST BASELINE MODEL ===")
print(f"  Model      : {best['model']}")
print(f"  Seq length : {int(best['seq_len'])}h")
print(f"  MAE        : {best['MAE']:.4f} µg/m³")
print(f"  RMSE       : {best['RMSE']:.4f} µg/m³")
print(f"  R²         : {best['R2']:.4f}")
print(f"  MAPE       : {best['MAPE']:.2f}%")
print(f"  SMAPE      : {best['SMAPE']:.2f}%")
print(f"  Train time : {best['train_time_s']:.0f}s")
print(f"  Params     : {int(best['n_params']):,}")
print("\\nRecommended next model: CNN-LSTM-Attention or Transformer/Informer.")
"""

nb06 = nb([
    md("# 06 — Compare Baseline Models\n\nLoads `results/model_metrics.csv` and generates comparison table + plots."),
    code(COMPARE_LOAD),
    code(COMPARE_TABLE),
    code(COMPARE_BAR),
    code(COMPARE_SCATTER),
    code(COMPARE_BEST),
])


# ===========================================================================
# Write all notebooks
# ===========================================================================

output_files = {
    "01_prepare_sequences.ipynb":       nb01,
    "02_train_ann_baseline.ipynb":      make_train_nb("ann",  24),
    "03_train_rnn_baseline.ipynb":      make_train_nb("rnn",  24),
    "04_train_gru_baseline.ipynb":      make_train_nb("gru",  24),
    "05_train_lstm_baseline.ipynb":     make_train_nb("lstm", 24),
    "06_compare_baseline_models.ipynb": nb06,
}

for fname, notebook in output_files.items():
    path = os.path.join(BASE, fname)
    with open(path, "w") as f:
        nbf.write(notebook, f)
    print(f"Written: {fname}")

print("\nAll notebooks generated.")
