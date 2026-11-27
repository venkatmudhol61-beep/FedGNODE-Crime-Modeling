import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count()))   # silences joblib core-count warning on Windows
import time, copy, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torchdiffeq import odeint

warnings.filterwarnings("ignore")
torch.set_num_threads(os.cpu_count())

# ─── SETTINGS ────────────────────────────────────────────────────────
DATASET   = os.environ.get("DATASET", "chicago_beats")   # chicago_beats | chicago_districts | nyc_precincts
SEEDS     = [42, 43, 44]
PART_SEED = 42                                   # same client split as the federated GNODE script
N_CLIENTS = {"chicago_beats": 24, "chicago_districts": 6, "nyc_precincts": 8}[DATASET]   # must match the federated runs
HIST      = 12                                   # must equal HIST of the federated runs (file names contain _h12_)

SELECT    = "mae"        # validation criterion used by EVERY baseline for model selection: "mae" | "mse"

RUN_CLASSICAL, RUN_SARIMA = True, True          # SARIMA: slow, needs statsmodels
RUN_VAR_PCA               = True                # weak baseline, off by default
RUN_NEURAL, RUN_GRAPH_ODE = True, True
RUN_FED_NEURAL            = True
LOAD_FED_GNODE            = True                 # load federated AND central GNODE predictions written by the training file
FED_TAG                   = "v2"                 # tag in the prediction file names
REF_VARIANT               = "latent"             # DM reference GNODE variant: "spatial" | "latent"

TRAIN_RATIO, VAL_RATIO = 0.7, 0.1
SEASON, LOOK_BACK, LAGS = 12, 12, 12             # LOOK_BACK = 12: neural baselines see the same history as GNODE
NN_EPOCHS, NN_PATIENCE, NN_BATCH = 200, 20, 16
FED_ROUNDS, FED_PATIENCE, FED_LR, FEDPROX_MU = 60, 10, 1e-3, 0.01

RIDGE_GRID = (1e-2, 1e-1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6)
REF_CANDIDATES = [f"Fed-GNODE[{REF_VARIANT}] fedavg/spectral{N_CLIENTS}",
                  f"Fed-GNODE[{REF_VARIANT}] fedavg/central"]
# ─────────────────────────────────────────────────────────────────────

CONFIGS = {
    "chicago_beats": dict(crime="data/processed/chicago_beats_crime_timeseries.csv",
                          arrest="data/processed/chicago_beats_arrest_timeseries.csv",
                          order="data/raw/graph_beat_order.csv",
                          adj="data/processed/chicago_beats_adjacency_spatial.npy"),
    "chicago_districts": dict(crime="data/processed/chicago_districts_crime_timeseries.csv",
                              arrest="data/processed/chicago_districts_arrest_timeseries.csv",
                              order="data/raw/graph_district_order.csv",
                              adj="data/processed/chicago_districts_adjacency_spatial.npy"),
    "nyc_precincts": dict(crime="data/processed/nyc_precincts_crime_timeseries.csv",
                          arrest="data/processed/nyc_precincts_arrest_timeseries.csv",
                          order="data/raw/graph_precinct_order.csv",
                          adj="data/processed/nyc_precincts_adjacency_spatial.npy"),
}
cfg = CONFIGS[DATASET]
os.makedirs("data/processed", exist_ok=True)
assert SELECT in ("mae", "mse")

# ═════════════════════════════════════════════════════════════════════
# 1. DATA  (identical conventions to the GNODE scripts)
# ═════════════════════════════════════════════════════════════════════
crime   = pd.read_csv(cfg["crime"])
arrest  = pd.read_csv(cfg["arrest"])
regions = pd.read_csv(cfg["order"]).iloc[:, 0].astype(int).tolist()
crime["region_id"], arrest["region_id"] = crime["region_id"].astype(int), arrest["region_id"].astype(int)
months  = sorted(crime["month"].unique())
N, T    = len(regions), len(months)

try:
    moy = [pd.Period(str(m), freq="M").month - 1 for m in months]
except Exception:
    print("WARNING: month labels not parsable; assuming the series starts in January")
    moy = [i % 12 for i in range(T)]
moy_arr = np.array(moy)


def build_matrix(df, col):
    pv = df.pivot_table(index="month", columns="region_id", values=col, aggfunc="first")
    return pv.reindex(index=months, columns=regions).fillna(0).values.astype(np.float32)


C_all, L_all = build_matrix(crime, "C"), build_matrix(arrest, "L")     # (T, N)
C_t, L_t = torch.tensor(C_all), torch.tensor(L_all)

A_raw = np.load(cfg["adj"])
assert A_raw.shape == (N, N), f"adjacency {A_raw.shape} != ({N},{N})"
B = (A_raw > 0).astype(np.float32)
B = np.maximum(B, B.T)
np.fill_diagonal(B, 0.0)
Anorm = (B / np.maximum(B.sum(1, keepdims=True), 1.0)).astype(np.float32)

n_train, n_val = int(T * TRAIN_RATIO), int(T * VAL_RATIO)
train_pairs = list(range(n_train - 1))                                  # pair g: month g -> g+1
val_pairs   = list(range(n_train, n_train + n_val - 1))
test_pairs  = list(range(n_train + n_val - 1, T - 1))
print(f"{DATASET}: N={N} T={T} | train={n_train} val={n_val} test={T - n_train - n_val} | "
      f"seeds={SEEDS} | clients=spectral{N_CLIENTS} | hist={HIST} look_back={LOOK_BACK} | "
      f"validation criterion = {SELECT.upper()}")


def tgt(pairs):
    return C_all[[g + 1 for g in pairs]]


Y_val, Y_test = tgt(val_pairs), tgt(test_pairs)
unit_mean = C_all[:n_train].mean(0)


def build_windows(X, k):
    """(T, ...) tensor -> (T, k, ...): months t-k+1..t, oldest first, front-padded. Causal."""
    idx = (torch.arange(X.shape[0])[:, None] + torch.arange(-k + 1, 1)[None, :]).clamp(min=0)
    return X[idx]


# ═════════════════════════════════════════════════════════════════════
# 2. METRICS / SELECTION CRITERION / RECORDING / PARTITION
# ═════════════════════════════════════════════════════════════════════
def crit(P, Y):
    P, Y = np.asarray(P), np.asarray(Y)
    return float(np.mean(np.abs(P - Y))) if SELECT == "mae" else float(np.mean((P - Y) ** 2))


def tcrit(P, Y):
    return (P - Y).abs().mean() if SELECT == "mae" else ((P - Y) ** 2).mean()


def metrics(y, p):
    mae = mean_absolute_error(y, p)
    rmse = float(np.sqrt(mean_squared_error(y, p)))
    r2 = r2_score(y, p)
    smape = float(np.mean(2 * np.abs(p - y) / (np.abs(y) + np.abs(p) + 1e-8)) * 100)
    return mae, rmse, r2, smape


ROWS, PRED = [], {}


def record(method, family, seed, Pv, Pt, n_params=np.nan, sec=np.nan):
    Pv, Pt = np.asarray(Pv, np.float32), np.asarray(Pt, np.float32)
    mae, rmse, r2, smape = metrics(Y_test.ravel(), Pt.ravel())
    row = {"dataset": DATASET, "family": family, "method": method, "seed": seed,
           "val_MAE": float(np.mean(np.abs(Pv - Y_val))),
           "val_MSE": float(np.mean((Pv - Y_val) ** 2)),
           "test_MAE": mae, "test_RMSE": rmse, "test_R2": r2, "test_sMAPE": smape,
           "pred_min": float(Pt.min()), "pred_max": float(Pt.max()),
           "n_params": n_params, "sec": sec}
    ROWS.append(row)
    PRED[(method, seed)] = Pt
    print(f"  [{method:<40}] seed={seed:<3} MAE={mae:.4f} RMSE={rmse:.4f} "
          f"R2={r2:.4f} sMAPE={smape:.2f}%")


def record_fn(method, family, seed, fn, **kw):
    record(method, family, seed, fn(val_pairs), fn(test_pairs), **kw)


def print_merged(method):
    """Merged line (mean ± std over the seeds run so far) - call after a method's seed loop."""
    d = pd.DataFrame([r for r in ROWS if r["method"] == method])
    if len(d) < 2:
        return
    f = lambda c, k=4: f"{d[c].mean():.{k}f} ± {d[c].std(ddof=1):.{k}f}"
    print(f"  >>> {method} | {len(d)} seeds | MAE={f('test_MAE')}  RMSE={f('test_RMSE')}  "
          f"R2={f('test_R2')}  sMAPE={f('test_sMAPE', 2)}%\n")


def make_partition(mode):
    if mode == "central":
        return np.zeros(N, dtype=int)
    if mode == "node":
        return np.arange(N)
    deg = B.sum(1)
    d = 1.0 / np.sqrt(np.maximum(deg, 1.0))
    Lsym = np.eye(N) - d[:, None] * B * d[None, :]
    _, v = np.linalg.eigh(Lsym)
    X = v[:, :N_CLIENTS]
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return KMeans(n_clusters=N_CLIENTS, n_init=10, random_state=PART_SEED).fit_predict(X).astype(int)


# ═════════════════════════════════════════════════════════════════════
# 3. NAIVE + SEASONAL  (deterministic -> seed 0)
# ═════════════════════════════════════════════════════════════════════
print("\n== Naive / seasonal ==")
record_fn("Persistence", "naive", 0, lambda p: C_all[p])
MA3 = build_windows(C_t, 3).mean(dim=1).numpy()
record_fn("Moving-average-3", "naive", 0, lambda p: MA3[p])
record_fn(f"Seasonal-naive-{SEASON}", "naive", 0, lambda p: C_all[[max(g + 1 - SEASON, 0) for g in p]])
record_fn("Train-mean per unit", "seasonal", 0, lambda p: np.tile(unit_mean, (len(p), 1)))

clim = np.zeros((12, N), dtype=np.float32)                      # TRAIN months only
for m in range(12):
    ids = [t for t in range(n_train) if moy[t] == m]
    clim[m] = C_all[ids].mean(0) if ids else unit_mean
record_fn("Monthly climatology", "seasonal", 0, lambda p: clim[[moy[g + 1] for g in p]])

anom = np.stack([C_all[t] - clim[moy[t]] for t in range(n_train)])
phi = float((anom[:-1] * anom[1:]).sum() / max((anom[:-1] ** 2).sum(), 1e-12))
print(f"  seasonal-AR1 phi={phi:.3f}")
record_fn("Seasonal-AR1 (anomaly)", "seasonal", 0,
          lambda p: np.stack([clim[moy[g + 1]] + phi * (C_all[g] - clim[moy[g]]) for g in p]))

# ═════════════════════════════════════════════════════════════════════
# 4. CLASSICAL + FEATURE ML  (tuned on the validation criterion only)
# ═════════════════════════════════════════════════════════════════════
if RUN_CLASSICAL:
    print("\n== Classical / feature-based ==")
    Cw12 = build_windows(C_t, LAGS).numpy()                     # (T, LAGS, N)
    Lw2 = build_windows(L_t, 2).numpy()                         # (T, 2, N)

    def make_features(use_L, use_space, n_lags=LAGS, use_season=True):
        G = T - 1
        parts = [Cw12[:G, -n_lags:].transpose(0, 2, 1)]                         # own lags
        if use_space:
            nb = np.einsum("ij,tkj->tki", Anorm, Cw12[:G])
            parts.append(nb[:, -3:, :].transpose(0, 2, 1))                      # neighbour mean
        if use_L:
            parts.append(Lw2[:G].transpose(0, 2, 1))                            # arrests g, g-1
        if use_season:
            ang = 2 * np.pi * moy_arr[1:G + 1] / 12.0                           # target month
            sc = np.stack([np.sin(ang), np.cos(ang)], 1)
            parts.append(np.broadcast_to(sc[:, None, :], (G, N, 2)))
        parts.append(np.broadcast_to(unit_mean[None, :, None], (G, N, 1)))
        return np.concatenate(parts, axis=2).astype(np.float32)

    def flat(X, pairs):
        return X[pairs].reshape(-1, X.shape[2])

    def delta(pairs):                                           # target = change vs persistence
        return (tgt(pairs) - C_all[pairs]).ravel()

    def run_ridge(name, use_L, use_space, n_lags=LAGS, use_season=True):
        X = make_features(use_L, use_space, n_lags, use_season)
        sc = StandardScaler().fit(flat(X, train_pairs))
        Xtr, ytr = sc.transform(flat(X, train_pairs)), delta(train_pairs)
        Xva, yva = sc.transform(flat(X, val_pairs)), delta(val_pairs)
        best = None
        for a in RIDGE_GRID:
            m = Ridge(alpha=a).fit(Xtr, ytr)
            v = crit(m.predict(Xva), yva)
            if best is None or v < best[0]:
                best = (v, m, a)
        edge = "  <-- at grid edge, widen RIDGE_GRID" if best[2] in (RIDGE_GRID[0], RIDGE_GRID[-1]) else ""
        print(f"  {name}: alpha={best[2]}{edge}")
        m = best[1]
        record_fn(name, "feature-ML", 0,
                  lambda p: C_all[p] + m.predict(sc.transform(flat(X, p))).reshape(len(p), N),
                  n_params=X.shape[2] + 1)

    def run_hgb(name, use_L, use_space):
        X = make_features(use_L, use_space)
        kw = dict(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                  l2_regularization=1.0, early_stopping=False, random_state=0)
        m = HistGradientBoostingRegressor(max_iter=400, **kw).fit(flat(X, train_pairs), delta(train_pairs))
        yva = delta(val_pairs)
        errs = [crit(q, yva) for q in m.staged_predict(flat(X, val_pairs))]
        n_best = int(np.argmin(errs)) + 1                       # early stopping on VALIDATION criterion
        print(f"  {name}: best iteration={n_best}")
        m = HistGradientBoostingRegressor(max_iter=n_best, **kw).fit(flat(X, train_pairs), delta(train_pairs))
        record_fn(name, "feature-ML", 0,
                  lambda p: C_all[p] + m.predict(flat(X, p)).reshape(len(p), N))

    run_ridge("Ridge (lag12 + mean + season)", False, False)
    run_ridge("Ridge (+arrests +neighbours)", True, True)
    run_hgb("GradBoost (+arrests +neighbours)", True, True)

    def run_var_pca():
        best = None
        for k in (5, 10, 20):
            k = min(k, N - 1)
            pca = PCA(n_components=k).fit(C_all[:n_train])      # components from TRAIN only
            Z = pca.transform(C_all).astype(np.float32)
            for lag in (1, 2, 3):
                Zw = build_windows(torch.tensor(Z), lag).reshape(T, -1).numpy()
                Ztr = Z[[g + 1 for g in train_pairs]]
                for a in (0.1, 1, 10):
                    m = Ridge(alpha=a).fit(Zw[train_pairs], Ztr)
                    fn = lambda p, m=m, Zw=Zw, pca=pca: pca.inverse_transform(m.predict(Zw[p]))
                    v = crit(fn(val_pairs), Y_val)
                    if best is None or v < best[0]:
                        best = (v, fn, (k, lag, a))
        print(f"  VAR-PCA chosen (k, lag, alpha) = {best[2]}")
        record_fn("VAR-PCA", "classical", 0, best[1])

    if RUN_VAR_PCA:
        run_var_pca()

    if RUN_SARIMA:
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            P_sar = np.zeros((T - 1, N), dtype=np.float32)
            t0 = time.time()
            for i in range(N):
                y = C_all[:, i].astype(float)
                try:
                    res = SARIMAX(y[:n_train], order=(1, 0, 1), seasonal_order=(1, 0, 0, 12), trend="c",
                                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=200)
                    P_sar[:, i] = np.asarray(res.apply(y).fittedvalues)[1:]
                except Exception:
                    P_sar[:, i] = y[:-1]
            print(f"  SARIMA fitted {N} units in {time.time() - t0:.0f}s")
            record_fn("SARIMA(1,0,1)(1,0,0)12", "classical", 0, lambda p: P_sar[p])
        except ImportError:
            print("  statsmodels missing - SARIMA skipped")

# ═════════════════════════════════════════════════════════════════════
# 5. NEURAL TENSORS + MODELS
# ═════════════════════════════════════════════════════════════════════
sn = torch.tensor(np.sin(2 * np.pi * moy_arr / 12.0), dtype=torch.float32)
cs = torch.tensor(np.cos(2 * np.pi * moy_arr / 12.0), dtype=torch.float32)
_idx = (torch.arange(T)[:, None] + torch.arange(-LOOK_BACK + 1, 1)[None, :]).clamp(min=0)   # (T, K)
Cw, Lw = C_t[_idx], L_t[_idx]                                                               # (T, K, N)
SN, CS = sn[_idx][:, :, None].expand(-1, -1, N), cs[_idx][:, :, None].expand(-1, -1, N)
S_all = torch.stack([Cw, Lw, SN, CS], dim=-1)                       # (T, K, N, 4): C, L, sin, cos
NW = torch.einsum("ij,tkj->tki", torch.tensor(Anorm), Cw)           # neighbour mean of C (relayed halo)
U_all = torch.stack([Cw, Lw, NW, SN, CS], dim=-1)                   # (T, K, N, 5) for federated GRU


class Base(nn.Module):
    """All neural baselines predict a CHANGE from the last observed C (starts at persistence)."""
    def forward(self, S):
        return S[:, -1, :, 0] + self.core(S)


class LSTMNet(Base):
    def __init__(self, n, hidden=64):
        super().__init__()
        self.rnn = nn.LSTM(n, hidden, 2, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden, n)
    def core(self, S):
        return self.fc(self.rnn(S[..., 0])[0][:, -1])


class GRUNet(Base):
    def __init__(self, n, hidden=64):
        super().__init__()
        self.rnn = nn.GRU(n, hidden, 2, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden, n)
    def core(self, S):
        return self.fc(self.rnn(S[..., 0])[0][:, -1])


class CausalConv1d(nn.Module):
    def __init__(self, i, o, k, d):
        super().__init__()
        self.pad = (k - 1) * d
        self.conv = nn.Conv1d(i, o, k, dilation=d, padding=self.pad)
    def forward(self, x):
        out = self.conv(x)
        return out[:, :, :-self.pad] if self.pad > 0 else out


class TCNBlock(nn.Module):
    def __init__(self, i, o, k=3, d=1):
        super().__init__()
        self.net = nn.Sequential(CausalConv1d(i, o, k, d), nn.ReLU(), CausalConv1d(o, o, k, d), nn.ReLU())
        self.res = nn.Conv1d(i, o, 1) if i != o else nn.Identity()
    def forward(self, x):
        return self.net(x) + self.res(x)


class TCNNet(Base):
    def __init__(self, n, hidden=64, layers=4):
        super().__init__()
        blocks, ch = [], n
        for i in range(layers):
            blocks.append(TCNBlock(ch, hidden, 3, 2 ** i))
            ch = hidden
        self.net, self.fc = nn.Sequential(*blocks), nn.Linear(hidden, n)
    def core(self, S):
        return self.fc(self.net(S[..., 0].permute(0, 2, 1))[:, :, -1])


class TransformerNet(Base):
    def __init__(self, n, d_model=64, nhead=4, layers=2):
        super().__init__()
        self.proj = nn.Linear(n, d_model)
        self.pos = nn.Parameter(torch.zeros(1, LOOK_BACK, d_model))      # positional encoding
        enc = nn.TransformerEncoderLayer(d_model, nhead, d_model * 4, dropout=0.1, batch_first=True)
        self.enc, self.fc = nn.TransformerEncoder(enc, layers), nn.Linear(d_model, n)
    def core(self, S):
        return self.fc(self.enc(self.proj(S[..., 0]) + self.pos)[:, -1])


def _diffuse(x, sups, hops=2):
    out = [x]
    for A in sups:                                   # each support separately, `hops` steps
        xk = x
        for _ in range(hops):
            xk = torch.einsum("ij,bjf->bif", A, xk)
            out.append(xk)
    return torch.cat(out, dim=-1)


class DCRNNCell(nn.Module):
    def __init__(self, N_, in_d, hidden, n_sup=2, hops=2):
        super().__init__()
        self.N, self.hidden = N_, hidden
        feat = (in_d + hidden) * (1 + n_sup * hops)
        self.gate, self.upd = nn.Linear(feat, 2 * hidden), nn.Linear(feat, hidden)
    def forward(self, x, h, sups):
        Bt = x.size(0)
        d = _diffuse(torch.cat([x, h], -1), sups).reshape(Bt * self.N, -1)
        r, u = torch.sigmoid(self.gate(d)).split(self.hidden, dim=1)
        xr = torch.cat([x, r.reshape(Bt, self.N, -1) * h], -1)
        c = torch.tanh(self.upd(_diffuse(xr, sups).reshape(Bt * self.N, -1)))
        return (u * h.reshape(Bt * self.N, -1) + (1 - u) * c).reshape(Bt, self.N, self.hidden)


class DCRNNNet(Base):
    def __init__(self, N_, A, hidden=32, layers=2):
        super().__init__()
        At = torch.tensor(A, dtype=torch.float32)
        self.register_buffer("fw", At / At.sum(1, keepdim=True).clamp(min=1))
        self.register_buffer("bw", At.T / At.T.sum(1, keepdim=True).clamp(min=1))
        self.cells = nn.ModuleList([DCRNNCell(N_, 1 if i == 0 else hidden, hidden) for i in range(layers)])
        self.hidden, self.fc = hidden, nn.Linear(hidden, 1)
    def core(self, S):
        x = S[..., 0]
        Bt, K, n = x.shape
        hs = [x.new_zeros(Bt, n, self.hidden) for _ in self.cells]
        for t in range(K):
            inp = x[:, t].unsqueeze(-1)
            for i, cell in enumerate(self.cells):
                inp = cell(inp, hs[i], [self.fw, self.bw])
                hs[i] = inp
        return self.fc(hs[-1]).squeeze(-1)


class GWLayer(nn.Module):
    def __init__(self, ch, dil, n_sup):
        super().__init__()
        self.dil = dil
        self.f, self.g = nn.Conv2d(ch, ch, (1, 2), dilation=(1, dil)), nn.Conv2d(ch, ch, (1, 2), dilation=(1, dil))
        self.mix = nn.Conv2d(ch * (n_sup + 1), ch, 1)
    def forward(self, x, sups):
        xp = F.pad(x, (self.dil, 0, 0, 0))
        h = torch.tanh(self.f(xp)) * torch.sigmoid(self.g(xp))
        return x + self.mix(torch.cat([h] + [torch.einsum("vw,bcwt->bcvt", A, h) for A in sups], 1))


class GraphWaveNetLite(Base):
    def __init__(self, N_, A, hidden=32, emb=10):
        super().__init__()
        At = torch.tensor(A, dtype=torch.float32)
        self.register_buffer("fw", At / At.sum(1, keepdim=True).clamp(min=1))
        self.register_buffer("bw", At.T / At.T.sum(1, keepdim=True).clamp(min=1))
        self.E1, self.E2 = nn.Parameter(torch.randn(N_, emb) * 0.1), nn.Parameter(torch.randn(N_, emb) * 0.1)
        self.start = nn.Conv2d(1, hidden, 1)
        self.layers = nn.ModuleList([GWLayer(hidden, d, 3) for d in (1, 2)])
        self.end = nn.Sequential(nn.ReLU(), nn.Conv2d(hidden, hidden, 1), nn.ReLU(), nn.Conv2d(hidden, 1, 1))
    def core(self, S):
        adp = torch.softmax(torch.relu(self.E1 @ self.E2.T), dim=1)
        h = self.start(S[..., 0].permute(0, 2, 1).unsqueeze(1))
        for lyr in self.layers:
            h = lyr(h, [self.fw, self.bw, adp])
        return self.end(h[..., -1:]).squeeze(-1).squeeze(1)


class STGCNLite(Base):
    """Temporal gated conv -> graph conv -> temporal gated conv -> output conv."""
    def __init__(self, A, hidden=32):
        super().__init__()
        self.register_buffer("A", torch.tensor(A, dtype=torch.float32))
        self.t1, self.th = nn.Conv2d(1, 2 * hidden, (1, 2)), nn.Conv2d(hidden, hidden, 1)
        self.t2, self.out = nn.Conv2d(hidden, 2 * hidden, (1, 2)), nn.Conv2d(hidden, 1, (1, LOOK_BACK - 2))
    def core(self, S):
        x = S[..., 0].permute(0, 2, 1).unsqueeze(1)                  # (B, 1, N, K)
        a, b = self.t1(x).chunk(2, 1)
        h = a * torch.sigmoid(b)
        h = F.relu(self.th(torch.einsum("ij,bcjt->bcit", self.A, h)))
        a, b = self.t2(h).chunk(2, 1)
        return self.out(a * torch.sigmoid(b)).squeeze(-1).squeeze(1)


class UnitRNN(Base):
    """Unit-wise GRU shared across units; input channels (C, L, ...). Optional one-hop hidden mixing."""
    def __init__(self, in_dim, A=None, hidden=32):
        super().__init__()
        self.use_graph = A is not None
        if self.use_graph:
            self.register_buffer("A", torch.tensor(A, dtype=torch.float32))
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden * (2 if self.use_graph else 1), hidden), nn.Tanh(),
                                  nn.Linear(hidden, 1))
    def core(self, S):
        Bt, K, n, f = S.shape
        _, h = self.gru(S.permute(0, 2, 1, 3).reshape(Bt * n, K, f))
        h = h[0].reshape(Bt, n, -1)
        if self.use_graph:
            h = torch.cat([h, torch.einsum("ij,bjh->bih", self.A, h)], dim=-1)
        return self.head(h).squeeze(-1)


class BlackBoxODE(Base):
    """Unconstrained (black-box) neural ODE. dC/dt = f_theta([C, (A C), C-(A C), L, sin, cos, emb]).
    use_graph=False -> Neural ODE; True -> Graph Neural ODE. No positivity / invariance structure."""
    def __init__(self, N_, A, use_graph, d_e=8, hidden=32):
        super().__init__()
        self.use_graph = use_graph
        self.register_buffer("A", torch.tensor(A, dtype=torch.float32))
        self.register_buffer("idx", torch.arange(N_))
        self.register_buffer("t_span", torch.tensor([0.0, 1.0]))
        self.emb = nn.Embedding(N_, d_e)
        self.f = nn.Sequential(nn.Linear(1 + (2 if use_graph else 0) + 3 + d_e, hidden), nn.Tanh(),
                               nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        with torch.no_grad():
            self.f[4].weight.mul_(0.1)
            self.f[4].bias.zero_()
        self._ctx = None
    def _f(self, t, C):
        Bt = C.shape[0]
        Lc, sc, cc = self._ctx
        feats = [C.unsqueeze(-1)]
        if self.use_graph:
            nb = torch.einsum("ij,bj->bi", self.A, C)
            feats += [nb.unsqueeze(-1), (C - nb).unsqueeze(-1)]
        feats += [Lc.unsqueeze(-1), sc.unsqueeze(-1), cc.unsqueeze(-1),
                  self.emb(self.idx)[None].expand(Bt, -1, -1)]
        return self.f(torch.cat(feats, -1)).squeeze(-1)
    def core(self, S):
        C0 = S[:, -1, :, 0]
        self._ctx = (S[:, -1, :, 1], S[:, -1, :, 2], S[:, -1, :, 3])
        sol = odeint(self._f, C0, self.t_span, method="rk4", options={"step_size": 0.25})[-1]
        return sol - C0


def n_par(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def train_nn(model, lr):
    """Trains with MSE; model selection / early stopping / LR schedule use the validation criterion (SELECT)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=8, factor=0.5, min_lr=1e-6)
    train_loss = lambda p: F.mse_loss(model(S_all[p]), C_t[[g + 1 for g in p]])
    val_c = lambda: tcrit(model(S_all[val_pairs]), C_t[[g + 1 for g in val_pairs]]).item()
    best, bad, bw = float("inf"), 0, None
    for _ in range(NN_EPOCHS):
        model.train()
        order = np.random.permutation(len(train_pairs))
        for s in range(0, len(order), NN_BATCH):
            b = [train_pairs[o] for o in order[s:s + NN_BATCH]]
            opt.zero_grad()
            train_loss(b).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = val_c()
        sch.step(vl)
        if vl < best:
            best, bad, bw = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= NN_PATIENCE:
                break
    model.load_state_dict(bw)
    return model.eval()


def run_zoo(zoo, family):
    for name, (make, lr) in zoo.items():
        for s in SEEDS:
            torch.manual_seed(s); np.random.seed(s)
            t0 = time.time()
            m = train_nn(make(), lr)
            def pred(p, m=m):
                with torch.no_grad():
                    return m(S_all[p]).numpy()
            record_fn(name, family, s, pred, n_params=n_par(m), sec=time.time() - t0)
        print_merged(name)


if RUN_NEURAL:
    print("\n== Deep baselines (centralised, multi-seed) ==")
    run_zoo({
        "LSTM":              (lambda: LSTMNet(N), 1e-3),
        "GRU":               (lambda: GRUNet(N), 1e-3),
        "TCN":               (lambda: TCNNet(N), 1e-3),
        "Transformer":       (lambda: TransformerNet(N), 5e-4),
        "DCRNN-style":       (lambda: DCRNNNet(N, B), 5e-4),
        "GraphWaveNet-lite": (lambda: GraphWaveNetLite(N, B), 5e-4),
        "STGCN-lite":        (lambda: STGCNLite(B), 5e-4),
        "GRU-unit (+arrests)":     (lambda: UnitRNN(4), 1e-3),
        "GRU+GCN (+arrests)":      (lambda: UnitRNN(4, Anorm), 1e-3),
    }, "deep")

if RUN_GRAPH_ODE:
    print("\n== Black-box neural ODE baselines (multi-seed) ==")
    run_zoo({
        "Neural ODE (black-box, +arrests)":       (lambda: BlackBoxODE(N, Anorm, False), 1e-3),
        "Graph Neural ODE (black-box, +arrests)": (lambda: BlackBoxODE(N, Anorm, True), 1e-3),
    }, "neural-ODE")

# ═════════════════════════════════════════════════════════════════════
# 6. FEDERATED NON-ODE BASELINES (same client split as the federated GNODE)
# ═════════════════════════════════════════════════════════════════════
def run_fed_gru(name, mode, algo, use_nbr, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    part = make_partition(mode)
    chans = [0, 1, 2, 3, 4] if use_nbr else [0, 1, 3, 4]               # 2 = relayed neighbour values
    U = U_all[..., chans]
    owns = [np.where(part == c)[0] for c in sorted(set(part.tolist()))]
    tl = [torch.as_tensor(o, dtype=torch.long) for o in owns]
    U_c, Y_c = [U[:, :, o] for o in tl], [C_t[:, o] for o in tl]
    wts = np.array([len(o) for o in owns], dtype=float)
    agg = algo in ("fedavg", "fedprox")
    models = [UnitRNN(len(chans)) for _ in owns]
    if agg:
        for m in models[1:]:
            m.load_state_dict(models[0].state_dict())
    opts = [torch.optim.Adam(m.parameters(), lr=FED_LR) for m in models]
    glob = copy.deepcopy(models[0].state_dict())
    tgt_idx = lambda b: [g + 1 for g in b]

    def local(ci):
        m, o = models[ci], opts[ci]
        m.train()
        ref = {k: v.clone() for k, v in glob.items()} if algo == "fedprox" else None
        order = np.random.permutation(len(train_pairs))
        for s in range(0, len(order), NN_BATCH):
            b = [train_pairs[x] for x in order[s:s + NN_BATCH]]
            o.zero_grad()
            loss = F.mse_loss(m(U_c[ci][b]), Y_c[ci][tgt_idx(b)])
            if ref is not None:
                loss = loss + 0.5 * FEDPROX_MU * sum(((p - ref[k]) ** 2).sum() for k, p in m.named_parameters())
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            o.step()

    def val_c():                                   # unit-weighted validation criterion (SELECT)
        tot = 0.0
        with torch.no_grad():
            for ci, m in enumerate(models):
                m.eval()
                tot += wts[ci] * float(tcrit(m(U_c[ci][val_pairs]), Y_c[ci][tgt_idx(val_pairs)]))
        return tot / wts.sum()

    best, bad, bstate, t0 = float("inf"), 0, None, time.time()
    for r in range(FED_ROUNDS):
        for ci in range(len(models)):
            if agg:
                models[ci].load_state_dict(glob)
            local(ci)
        if agg:
            sds = [m.state_dict() for m in models]
            glob = {k: sum(float(w / wts.sum()) * sd[k] for w, sd in zip(wts, sds)) for k in glob}
            for m in models:
                m.load_state_dict(glob)
        vl = val_c()
        if vl < best:
            best, bad = vl, 0
            bstate = [copy.deepcopy(m.state_dict()) for m in models]
        else:
            bad += 1
            if bad >= FED_PATIENCE:
                break
    for m, sd in zip(models, bstate):
        m.load_state_dict(sd)
        m.eval()
    P_all = np.zeros((T - 1, N), dtype=np.float32)
    with torch.no_grad():
        for ci, m in enumerate(models):
            P_all[:, owns[ci]] = m(U_c[ci][list(range(T - 1))]).numpy()
    record_fn(name, "federated-neural", seed, lambda p: P_all[p], n_params=n_par(models[0]),
              sec=time.time() - t0)


if RUN_FED_NEURAL:
    print(f"\n== Federated non-ODE baselines (clients: spectral{N_CLIENTS}) ==")
    for name, mode, algo, nbr in [
        ("GRU-unit central (+halo feat)", "central",  "fedavg",  True),
        ("Local-GRU",                     "spectral", "local",   True),
        ("FedAvg-GRU",                    "spectral", "fedavg",  True),
        ("FedProx-GRU",                   "spectral", "fedprox", True),
        ("FedAvg-GRU (no halo)",          "spectral", "fedavg",  False)]:
        for s in SEEDS:
            run_fed_gru(name, mode, algo, nbr, s)
        print_merged(name)

# ═════════════════════════════════════════════════════════════════════
# 7. GNODE (central AND federated): LOADED from the predictions written by the training file
#    central  = training file with CLIENT_MODE="central"  -> row "Fed-GNODE[variant] fedavg/central"
#    federated = training file with CLIENT_MODE="spectral" -> row "Fed-GNODE[variant] fedavg/spectral<N>"
# ═════════════════════════════════════════════════════════════════════
if LOAD_FED_GNODE:
    print("\n== GNODE (central + federated, loaded from saved predictions) ==")
    for variant in ("spatial", "latent"):
        for algo, mode, nc in [("fedavg", "central", 0), ("local", "spectral", N_CLIENTS),
                               ("fedavg", "spectral", N_CLIENTS), ("fedprox", "spectral", N_CLIENTS),
                               ("fedavg", "node", 0)]:
            part_tag = f"{mode}{nc}" if mode == "spectral" else mode
            name = f"Fed-GNODE[{variant}] {algo}/{part_tag}"
            for s in SEEDS:
                path = (f"data/processed/{DATASET}_fed_{variant}_{algo}_{part_tag}_"
                        f"{FED_TAG}_h{HIST}_seed{s}_predictions.csv")
                if not os.path.exists(path):
                    print(f"  missing: {path}")
                    continue
                d = pd.read_csv(path)
                d["month"] = d["month"].astype(str)
                Pm = (d.pivot(index="month", columns="region_id", values="C_gnode")
                        .reindex(index=[str(m) for m in months[1:]], columns=regions).values)
                record_fn(name, "GNODE (ours)", s, lambda p, Pm=Pm: Pm[p])
            print_merged(name)

# ═════════════════════════════════════════════════════════════════════
# 8. SUMMARY (mean ± std over seeds) + DIEBOLD-MARIANO
# ═════════════════════════════════════════════════════════════════════
df = pd.DataFrame(ROWS)
df.to_csv(f"data/processed/{DATASET}_all_methods_runs.csv", index=False)       # per seed, incl. val columns

g = df.groupby(["family", "method"])


def fmt(s, d=4):
    return f"{s.mean():.{d}f} ± {s.std(ddof=1):.{d}f}" if len(s) > 1 else f"{s.mean():.{d}f}"


full = pd.DataFrame({
    "val_MAE": g["val_MAE"].apply(lambda s: fmt(s, 5)),
    "val_MSE": g["val_MSE"].apply(lambda s: fmt(s, 6)),
    "MAE": g["test_MAE"].apply(fmt), "RMSE": g["test_RMSE"].apply(fmt),
    "R2": g["test_R2"].apply(fmt), "sMAPE": g["test_sMAPE"].apply(lambda s: fmt(s, 2)),
    "seeds": g.size(), "params": g["n_params"].first(), "sec": g["sec"].mean().round(0)})
full["_sort"] = g["test_MAE"].mean()
full = full.sort_values("_sort").drop(columns="_sort")
full.to_csv(f"data/processed/{DATASET}_summary.csv")                           # val columns kept here

show = full[["MAE", "RMSE", "R2", "sMAPE", "seeds", "params", "sec"]]
pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 30)
print("\n" + "=" * 112)
print(f"ALL METHODS  {DATASET} | TEST, one-step-ahead | mean ± std over seeds | baselines selected on validation "
      f"{SELECT.upper()} | sorted by MAE")
print("=" * 112)
print(show.to_string())


def dm_test(p_ref, p_other, y):
    """Diebold-Mariano with Harvey-Leybourne-Newbold correction (h=1). dm<0: ref has lower error."""
    d = np.mean((p_ref - y) ** 2, axis=1) - np.mean((p_other - y) ** 2, axis=1)
    n = len(d)
    var = np.var(d, ddof=1) / n
    if var < 1e-16:
        return 0.0, 1.0
    dm = d.mean() / np.sqrt(var) * np.sqrt((n - 1) / n)
    return float(dm), float(2 * (1 - stats.t.cdf(abs(dm), df=n - 1)))


REF = next((r for r in REF_CANDIDATES if any(k[0] == r for k in PRED)), None)
if REF is None:
    print("\nDM skipped: no GNODE reference rows found (run the training file first; check the 'missing:' lines above).")
else:
    out = []
    for mth in sorted({k[0] for k in PRED} - {REF}):
        res = []
        for s in SEEDS:
            pr = PRED.get((REF, s))
            pm = PRED.get((mth, s), PRED.get((mth, 0)))
            if pr is not None and pm is not None:
                res.append(dm_test(pr, pm, Y_test))
        if res:
            out.append({"vs": mth, "mean_DM": np.mean([r[0] for r in res]),
                        "max_p": max(r[1] for r in res),
                        "ref_better_sig": sum(r[0] < 0 and r[1] < 0.05 for r in res),
                        "other_better_sig": sum(r[0] > 0 and r[1] < 0.05 for r in res),
                        "seeds": len(res)})
    dmdf = pd.DataFrame(out).sort_values("mean_DM")
    dmdf.to_csv(f"data/processed/{DATASET}_dm_vs_ref.csv", index=False)
    print(f"\nDiebold-Mariano (squared error, one-step, HLN), reference = {REF}")
    print("(mean_DM < 0: reference has lower error; ref_better_sig / other_better_sig = seeds with p<0.05)")
    print(dmdf.round(4).to_string(index=False))

np.savez_compressed(f"data/processed/{DATASET}_all_methods_test_preds.npz",
                    Y=Y_test, **{f"{k[0]}|{k[1]}": v for k, v in PRED.items()})
print(f"\nSaved -> data/processed/{DATASET}_all_methods_runs.csv (per seed) / _summary.csv / _dm_vs_ref.csv")