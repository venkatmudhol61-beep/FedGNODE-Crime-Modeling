#$env:USE_TREND="0"
#python src/train_fedgnode_ablation.py 42

#$env:LAMBDA_L="0"
#python src/train_fedgnode_4_seeds.py 42

#$env:NO_ARREST="1"
#python src/train_fedgnode_4_seeds.py 42

import copy
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torchdiffeq import odeint

from model.fed_gnode_2 import FedGNODE


def _env_bool(name, default):
    v = os.environ.get(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes")


# ─── CHANGE THESE LINES ONLY ─────────────────────────────────────────
DATASET     = os.environ.get("DATASET", "chicago_beats")   # chicago_beats | chicago_districts | nyc_precincts | la_divisions
VARIANT     = os.environ.get("VARIANT", "latent")          # "spatial" | "latent"
ALGO        = os.environ.get("ALGO", "fedavg")             # "fedavg" | "fedprox" | "local"
CLIENT_MODE = os.environ.get("CLIENT_MODE", "spectral")    # "map" | "spectral" | "node" | "central"
N_CLIENTS   = int(os.environ.get("N_CLIENTS", {"chicago_beats": 24, "chicago_districts": 6,
                                               "nyc_precincts": 8, "la_divisions": 6}[DATASET]))
CLIENT_MAP_CSV = None            # used by "map": csv with columns region_id, client_id
SEEDS       = [42, 43, 44]       # override from terminal: python train.py 42   (run 3 terminals in parallel)
PART_SEED   = 42                 # fixed -> same client split for every seed

ROUNDS       = 100
LOCAL_EPOCHS = 1
PATIENCE     = 15
CLIENT_FRAC  = 1.0
FEDPROX_MU   = 0.01

# ── ablation switches (defaults = full model; override from terminal) ──
HALO_MODE    = os.environ.get("HALO_MODE", "relay")        # "relay" | "none"
CLIP_HALO    = _env_bool("CLIP_HALO", True)
HIST         = int(os.environ.get("HIST", 12))             # 1 = plain C_t, >1 = learned causal smoother
SEASONAL     = _env_bool("SEASONAL", True)                 # seasonal growth rate on/off
USE_TREND    = _env_bool("USE_TREND", True)                # latent only
NO_ARREST    = _env_bool("NO_ARREST", False)               # True = arrest input L set to 0
LAMBDA_L     = float(os.environ.get("LAMBDA_L", 5e-3))     # 0 = no smoothness penalty (latent only)

# ── speed options ────────────────────────────────────────────────────
NUM_THREADS  = 1                 # tiny tensors: 1-2 threads is usually fastest (try 1, 2, 4)
VAL_EVERY    = 1                 # 1 = validate every round (same as before); 2 = faster, changes early stopping
# ─────────────────────────────────────────────────────────────────────

LR_BASE     = 1e-3
LR_L        = 5e-3
GRAD_CLIP   = 1.0
BATCH_PAIRS = 16
ODE_STEP    = 0.25               # 0.5 = ~2x faster but results may change slightly
TRAIN_RATIO = 0.7
VAL_RATIO   = 0.1
SEASON      = 12
AGG         = ALGO in ("fedavg", "fedprox")

# seeds from command line: python train.py 42 43
CLI_SEEDS = [int(a) for a in sys.argv[1:] if a.lstrip("-").isdigit()]
if CLI_SEEDS:
    SEEDS = CLI_SEEDS

torch.set_num_threads(NUM_THREADS)

CONFIGS = {
    "chicago_beats": {
        "crime":  "data/processed/chicago_beats_crime_timeseries.csv",
        "arrest": "data/processed/chicago_beats_arrest_timeseries.csv",
        "order":  "data/raw/graph_beat_order.csv",
        "adj_sp": "data/processed/chicago_beats_adjacency_spatial.npy",
    },
    "chicago_districts": {
        "crime":  "data/processed/chicago_districts_crime_timeseries.csv",
        "arrest": "data/processed/chicago_districts_arrest_timeseries.csv",
        "order":  "data/raw/graph_district_order.csv",
        "adj_sp": "data/processed/chicago_districts_adjacency_spatial.npy",
    },
    "nyc_precincts": {
        "crime":  "data/processed/nyc_precincts_crime_timeseries.csv",
        "arrest": "data/processed/nyc_precincts_arrest_timeseries.csv",
        "order":  "data/raw/graph_precinct_order.csv",
        "adj_sp": "data/processed/nyc_precincts_adjacency_spatial.npy",
    },
    "la_divisions": {
        "crime":  "data/processed/la_divisions_crime_timeseries.csv",
        "arrest": "data/processed/la_divisions_arrest_timeseries.csv",
        "order":  "data/raw/graph_la_division_order.csv",
        "adj_sp": "data/processed/la_divisions_adjacency_spatial.npy",
    },
}
cfg = CONFIGS[DATASET]
os.makedirs("data/processed", exist_ok=True)

# ablation suffix: empty for the full model, so main file names are unchanged
_abl = []
if not SEASONAL:
    _abl.append("noseason")
if VARIANT == "latent" and not USE_TREND:
    _abl.append("notrend")
if HALO_MODE != "relay":
    _abl.append("nohalo")
if HALO_MODE == "relay" and not CLIP_HALO:
    _abl.append("noclip")
if NO_ARREST:
    _abl.append("noarrest")
if VARIANT == "latent" and LAMBDA_L == 0:
    _abl.append("nosmooth")
abl_tag = ("_abl-" + "-".join(_abl)) if _abl else ""

part_tag = f"{CLIENT_MODE}{N_CLIENTS}" if CLIENT_MODE == "spectral" else CLIENT_MODE
base_tag = f"{DATASET}_fed_{VARIANT}_{ALGO}_{part_tag}_v2_h{HIST}{abl_tag}"
print(f"Federated GNODE v2 | dataset={DATASET} variant={VARIANT} algo={ALGO} clients={part_tag} "
      f"rounds={ROUNDS} local_epochs={LOCAL_EPOCHS} halo={HALO_MODE} clip_halo={CLIP_HALO} hist={HIST} "
      f"seasonal={SEASONAL} trend={USE_TREND} no_arrest={NO_ARREST} lambda_L={LAMBDA_L} "
      f"seeds={SEEDS} part_seed={PART_SEED} threads={NUM_THREADS} ode_step={ODE_STEP} "
      f"ablation='{abl_tag or 'none (full model)'}'")

# ── 1. DATA (loaded once) ───────────────────────────────────────────
crime   = pd.read_csv(cfg["crime"])
arrest  = pd.read_csv(cfg["arrest"])
regions = pd.read_csv(cfg["order"]).iloc[:, 0].astype(int).tolist()
crime["region_id"]  = crime["region_id"].astype(int)
arrest["region_id"] = arrest["region_id"].astype(int)
months  = sorted(crime["month"].unique())
N, T    = len(regions), len(months)

# the arrest series must cover the same months as the crime series
_miss = sorted(set(months) - set(arrest["month"].unique()))
if _miss:
    print(f"WARNING: arrest series has no rows for {len(_miss)} crime months "
          f"(first: {_miss[:3]}, last: {_miss[-3:]}); they will be filled with 0. "
          f"Rebuild the arrest series with the same year window as the crime series.")

try:
    moy = [pd.Period(str(m), freq="M").month - 1 for m in months]
except Exception:
    print("WARNING: could not parse month labels; assuming the series starts in January")
    moy = [i % 12 for i in range(T)]


def build_matrix(df, col):
    pivot = df.pivot_table(index="month", columns="region_id", values=col, aggfunc="first")
    pivot = pivot.reindex(index=months, columns=regions)
    return pivot.fillna(0).values.astype(np.float32)


C_all = build_matrix(crime, "C")      # (T, N)
L_all = build_matrix(arrest, "L")     # (T, N)
assert C_all.sum() > 0 and L_all.sum() > 0, "C or L is all zeros - check region_id / month matching"
if NO_ARREST:
    L_all = np.zeros_like(L_all)      # ablation: remove the arrest / enforcement input
    print("ABLATION: arrest input L set to 0")
print(f"Regions: {N}   Months: {T}")
print(f"C range: [{C_all.min():.4f}, {C_all.max():.4f}]  mean={C_all.mean():.4f}")

A_raw = np.load(cfg["adj_sp"])
if A_raw.shape != (N, N):
    raise ValueError(f"Adjacency {A_raw.shape} does not match the order file ({N} regions).")
B = (A_raw > 0).astype(np.float32)
B = np.maximum(B, B.T)
np.fill_diagonal(B, 0.0)

n_train = int(T * TRAIN_RATIO)
n_val   = int(T * VAL_RATIO)
train_pairs = list(range(n_train - 1))
val_pairs   = list(range(n_train, n_train + n_val - 1))
test_pairs  = list(range(n_train + n_val - 1, T - 1))
print(f"Split: train={n_train} val={n_val} test={T - n_train - n_val}")

C_t = torch.tensor(C_all)
L_t = torch.tensor(L_all)
t_span = torch.tensor([0.0, 1.0])
loss_fn = nn.MSELoss()


def build_windows(C, k):
    """(T, k, N): months t-k+1 .. t (oldest first), front-padded. Causal."""
    idx = (torch.arange(C.shape[0])[:, None] + torch.arange(-k + 1, 1)[None, :]).clamp(min=0)
    return C[idx]


Cwin_all = build_windows(C_t, HIST)                          # (T, HIST, N)


# ── 2. CLIENT PARTITION (fixed for all seeds) ───────────────────────
def make_partition():
    if CLIENT_MODE == "central":
        return np.zeros(N, dtype=int)
    if CLIENT_MODE == "node":
        return np.arange(N)
    if CLIENT_MODE == "map":
        if CLIENT_MAP_CSV is None:
            raise ValueError("Set CLIENT_MAP_CSV for CLIENT_MODE='map'")
        m = pd.read_csv(CLIENT_MAP_CSV)
        mp = dict(zip(m["region_id"].astype(int), m["client_id"]))
        missing = [r for r in regions if r not in mp]
        if missing:
            raise ValueError(f"{len(missing)} regions missing from the client map, e.g. {missing[:10]}")
        return pd.factorize(pd.Series([mp[r] for r in regions]))[0].astype(int)
    if N_CLIENTS >= N:
        raise ValueError(f"N_CLIENTS={N_CLIENTS} must be < N={N} for spectral mode. "
                         f"Use CLIENT_MODE='node' for one client per unit.")
    deg = B.sum(1)
    d = 1.0 / np.sqrt(np.maximum(deg, 1.0))
    Lsym = np.eye(N) - d[:, None] * B * d[None, :]
    _, v = np.linalg.eigh(Lsym)
    X = v[:, :N_CLIENTS]
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return KMeans(n_clusters=N_CLIENTS, n_init=10, random_state=PART_SEED).fit_predict(X).astype(int)


part = make_partition()
client_ids = sorted(set(part.tolist()))
print(f"Clients: {len(client_ids)}   units per client: min={np.bincount(part).min()} "
      f"max={np.bincount(part).max()}")


# ── 3. HELPERS ──────────────────────────────────────────────────────
def make_opt(model):
    lat  = [p for n, p in model.named_parameters() if n.startswith("L_net")]
    base = [p for n, p in model.named_parameters() if not n.startswith("L_net")]
    groups = [{"params": base, "lr": LR_BASE}]
    if lat:
        groups.append({"params": lat, "lr": LR_L})
    return torch.optim.Adam(groups)


def shared_names(model):
    return [n for n, _ in model.named_parameters() if not n.startswith("emb.")]


def shared_state(model):
    p = dict(model.named_parameters())
    return {k: p[k].detach().clone() for k in shared_names(model)}


@torch.no_grad()
def load_shared(model, state):
    p = dict(model.named_parameters())
    for k, v in state.items():
        p[k].copy_(v)


def build_clients():
    """Fresh models for every seed (call AFTER seeding)."""
    clients = []
    for cid in client_ids:
        own = np.where(part == cid)[0]
        if HALO_MODE == "relay":
            nbr = np.where(B[own].sum(0) > 0)[0]
            halo = np.setdiff1d(nbr, own)
        else:                                   # HALO_MODE == "none": no cross-client neighbour info
            halo = np.array([], dtype=int)
        A_oo = B[np.ix_(own, own)]
        A_oh = B[np.ix_(own, halo)] if len(halo) else np.zeros((len(own), 0), dtype=np.float32)

        model = FedGNODE(A_oo, A_oh, T, VARIANT, hist=HIST,
                         seasonal=SEASONAL, use_trend=USE_TREND)
        model.set_calendar(moy, n_train=n_train)

        own_t  = torch.as_tensor(own,  dtype=torch.long)
        halo_t = torch.as_tensor(halo, dtype=torch.long)
        W_halo = Cwin_all[:, :, halo_t]
        if CLIP_HALO:
            W_halo = W_halo.clamp(0.0, 1.0)
        clients.append({
            "cid": cid, "own": own, "halo": halo, "model": model, "opt": make_opt(model),
            "C_own":  C_t[:, own_t],
            "L_own":  L_t[:, own_t],
            "W_own":  Cwin_all[:, :, own_t],
            "W_halo": W_halo,
            "w": float(len(own)),
        })
    return clients


def solve(model, c, gi):
    model.set_context(c["L_own"][gi], c["W_halo"][gi], gi)
    C0 = model.init_state(c["W_own"][gi])
    return odeint(model, C0, t_span, method="rk4",
                  options={"step_size": ODE_STEP})[-1]


def local_train(c, global_state, epochs):
    model, opt = c["model"], c["opt"]
    model.train()
    params = dict(model.named_parameters())
    names = shared_names(model)
    ref = ({k: global_state[k].detach().clone() for k in names}
           if (ALGO == "fedprox" and global_state is not None) else None)
    total, count = 0.0, 0
    for _ in range(epochs):
        order = np.random.permutation(len(train_pairs))
        for s in range(0, len(order), BATCH_PAIRS):
            batch = [train_pairs[o] for o in order[s:s + BATCH_PAIRS]]
            opt.zero_grad()
            losses = [loss_fn(solve(model, c, gi), c["C_own"][gi + 1]) for gi in batch]
            loss = torch.stack(losses).mean()
            data_loss = loss.item()
            if model.variant == "latent":
                loss = loss + LAMBDA_L * model.smoothness_loss(n_train)
            if ref is not None:
                prox = sum(((params[k] - ref[k]) ** 2).sum() for k in names)
                loss = loss + 0.5 * FEDPROX_MU * prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            total += data_loss * len(batch)
            count += len(batch)
    return total / max(count, 1)


@torch.no_grad()
def val_loss(clients, global_state, pair_list):
    tot, wsum = 0.0, 0.0
    for c in clients:
        m = c["model"]
        m.eval()
        if AGG:
            load_shared(m, global_state)
        s = sum(((solve(m, c, gi) - c["C_own"][gi + 1]) ** 2).mean().item() for gi in pair_list)
        tot += c["w"] * s / len(pair_list)
        wsum += c["w"]
    return tot / wsum


def aggregate(states, weights):
    w = torch.tensor(weights, dtype=torch.float32)
    w = w / w.sum()
    return {k: sum(wi * s[k] for wi, s in zip(w, states)) for k in states[0]}


@torch.no_grad()
def predict_all(clients, pair_list):
    out = np.zeros((len(pair_list), N), dtype=np.float32)
    for c in clients:
        m = c["model"]
        m.eval()
        for k, gi in enumerate(pair_list):
            out[k, c["own"]] = solve(m, c, gi).numpy()
    return out


def metrics(y, p):
    mae = mean_absolute_error(y, p)
    rmse = float(np.sqrt(mean_squared_error(y, p)))
    r2 = r2_score(y, p)
    smape = float(np.mean(2 * np.abs(p - y) / (np.abs(y) + np.abs(p) + 1e-8)) * 100)
    return mae, rmse, r2, smape


def show(name, P, Y):
    mae, rmse, r2, smape = metrics(Y.ravel(), P.ravel())
    print(f"  [{name:<34}] MAE={mae:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}  sMAPE={smape:.2f}%")
    return mae, rmse


# ── 4. ONE FULL RUN FOR ONE SEED ────────────────────────────────────
Y_test = C_all[[g + 1 for g in test_pairs]]
P_per  = C_all[test_pairs]
P_sea  = C_all[[max(g + 1 - SEASON, 0) for g in test_pairs]]


def run_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)
    tag = f"{base_tag}_seed{seed}"
    print("\n" + "#" * 70 + f"\n# SEED {seed}\n" + "#" * 70)

    clients = build_clients()
    global_shared = shared_state(clients[0]["model"])
    for c in clients[1:]:
        load_shared(c["model"], global_shared)
    n_shared = sum(v.numel() for v in global_shared.values())
    print(f"Shared parameters (communicated): {n_shared:,}")
    print(f"Model summary (client 0): {clients[0]['model'].summary()}")

    best_val, bad, best_round, best = float("inf"), 0, 0, None
    t0 = time.time()
    rounds_run = 0
    print(f"{'Round':>6} {'TrainMSE':>12} {'ValMSE':>12} {'best':>6} {'sec':>8}")

    for r in range(1, ROUNDS + 1):
        rounds_run = r
        if CLIENT_FRAC < 1.0:
            k = max(1, int(round(CLIENT_FRAC * len(clients))))
            sel = sorted(rng.choice(len(clients), k, replace=False).tolist())
        else:
            sel = list(range(len(clients)))
        states, wts, tl, tw = [], [], 0.0, 0.0
        for ci in sel:
            c = clients[ci]
            if AGG:
                load_shared(c["model"], global_shared)
            l = local_train(c, global_shared if AGG else None, LOCAL_EPOCHS)
            tl += l * c["w"]
            tw += c["w"]
            if AGG:
                states.append(shared_state(c["model"]))
                wts.append(c["w"])
        if AGG:
            global_shared = aggregate(states, wts)

        # validate (every VAL_EVERY rounds; always on the last round)
        if (r % VAL_EVERY == 0) or (r == ROUNDS):
            vl = val_loss(clients, global_shared, val_pairs)
            improved = vl < best_val
            if improved:
                best_val, bad, best_round = vl, 0, r
                best = {"global": copy.deepcopy(global_shared),
                        "clients": [copy.deepcopy(c["model"].state_dict()) for c in clients]}
            else:
                bad += 1
            print(f"{r:>6}  {tl / tw:>12.6f}  {vl:>12.6f}  {'*' if improved else '':>6}  "
                  f"{time.time() - t0:>8.0f}")
            if bad >= PATIENCE:
                print(f"Early stopping at round {r}")
                break
        else:
            print(f"{r:>6}  {tl / tw:>12.6f}  {'-':>12}  {'':>6}  {time.time() - t0:>8.0f}")

    for c, s in zip(clients, best["clients"]):
        c["model"].load_state_dict(s)
    global_shared = best["global"]
    print(f"\nBest validation MSE : {best_val:.6f}  (round {best_round})")
    print(f"Shared model summary: {clients[0]['model'].summary()}")

    torch.save({"global": global_shared, "clients": best["clients"], "partition": part,
                "regions": regions}, f"data/processed/{tag}_best.pt")

    # ---- test ----
    P_fed = predict_all(clients, test_pairs)
    print(f"\n===== {DATASET.upper()} FED-{VARIANT.upper()} {ALGO} clients={part_tag} seed={seed} "
          f"{abl_tag or '(full model)'} - TEST =====")
    f_mae, f_rmse = show("Federated (frozen halo)", P_fed, Y_test)

    if AGG:
        joint = FedGNODE(B, np.zeros((N, 0), dtype=np.float32), T, VARIANT, hist=HIST,
                         seasonal=SEASONAL, use_trend=USE_TREND)
        joint.set_calendar(moy, n_train=n_train)
        load_shared(joint, shared_state(clients[0]["model"]))
        with torch.no_grad():
            for c in clients:
                joint.emb.weight[torch.as_tensor(c["own"], dtype=torch.long)] = c["model"].emb.weight
            P_joint = np.zeros((len(test_pairs), N), dtype=np.float32)
            for k, gi in enumerate(test_pairs):
                joint.set_context(L_t[gi], torch.zeros(HIST, 0), gi)
                C0 = joint.init_state(Cwin_all[gi])
                P_joint[k] = odeint(joint, C0, t_span, method="rk4",
                                    options={"step_size": ODE_STEP})[-1].numpy()
        show("Global model, joint ODE (diagnostic)", P_joint, Y_test)

    p_mae, p_rmse = show("Persistence", P_per, Y_test)
    show(f"Seasonal-naive-{SEASON}", P_sea, Y_test)
    skill_mse = 1.0 - (f_rmse ** 2) / (p_rmse ** 2)
    print(f"  Skill vs persistence: MAE {100 * (1 - f_mae / p_mae):+.1f}%  "
          f"RMSE {100 * (1 - f_rmse / p_rmse):+.1f}%  MSE {100 * skill_mse:+.1f}%")

    # per-client table (same beat count as before)
    pc_rows = []
    for c in clients:
        idx = c["own"]
        mf = float(np.abs(P_fed[:, idx] - Y_test[:, idx]).mean())
        mp = float(np.abs(P_per[:, idx] - Y_test[:, idx]).mean())
        pc_rows.append({"client": int(c["cid"]), "areas": len(idx), "halo": len(c["halo"]),
                        "MAE_fed": mf, "MAE_persist": mp, "better": mf < mp})
    pc = pd.DataFrame(pc_rows).sort_values("MAE_fed").reset_index(drop=True)
    beat = int(pc["better"].sum())
    print(f"  Clients beating persistence (MAE): {beat}/{len(clients)}")
    print("\n  Per-client test MAE (8 lowest federated error):")
    print(pc.head(8).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()

    # ---- save predictions (compatible with src/eval_all.py) ----
    all_pairs = list(range(T - 1))
    P_all = predict_all(clients, all_pairs)
    split = np.array(["train" if g + 1 < n_train else "val" if g + 1 < n_train + n_val else "test"
                      for g in all_pairs])
    pd.DataFrame({
        "month":     np.repeat([months[g + 1] for g in all_pairs], N),
        "region_id": np.tile(np.array(regions), len(all_pairs)),
        "C_gnode":   P_all.ravel(),
        "C_persist": C_all[all_pairs].ravel(),
        "split":     np.repeat(split, N),
        "client_id": np.tile(part, len(all_pairs)),
    }).to_csv(f"data/processed/{tag}_predictions.csv", index=False)

    mae, rmse, r2, smape = metrics(Y_test.ravel(), P_fed.ravel())
    return {"seed": seed, "best_val": best_val, "best_round": best_round,
            "MAE": mae, "RMSE": rmse, "R2": r2, "sMAPE": smape,
            "skill_mse": skill_mse, "clients_beat_persist": beat,
            "n_clients": len(clients), "rounds_run": rounds_run,
            "sec": time.time() - t0}


# ── 5. RUN ALL SEEDS + SUMMARY ──────────────────────────────────────
rows = [run_seed(s) for s in SEEDS]
df = pd.DataFrame(rows)
df.insert(0, "setting", base_tag)
seed_suffix = ("_seeds" + "-".join(str(s) for s in SEEDS)) if CLI_SEEDS else ""
out_csv = f"data/processed/{base_tag}_multiseed{seed_suffix}.csv"
df.to_csv(out_csv, index=False)

print("\n" + "=" * 70)
print(f"SUMMARY  {base_tag}   seeds={SEEDS}   (test, one-step-ahead)")
print("=" * 70)
print(df.drop(columns=["setting"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
cols = ["best_val", "MAE", "RMSE", "R2", "sMAPE", "skill_mse", "clients_beat_persist"]
print("\nmean +- std over seeds:")
for k in cols:
    std = df[k].std(ddof=1) if len(df) > 1 else float("nan")
    print(f"  {k:<22} {df[k].mean():.4f} +- {std:.4f}")

p_mae, p_rmse, p_r2, _ = metrics(Y_test.ravel(), P_per.ravel())
print(f"\nPersistence (no seed): MAE={p_mae:.4f} RMSE={p_rmse:.4f} R2={p_r2:.4f}")
print(f"Saved -> {out_csv}")