"""graphs_fed_multiseed.py - one figure: mean over all units.
FedGN-ODE prediction (mean over seeds) against the real series."""
import pandas as pd
import matplotlib.pyplot as plt

# ─── MUST MATCH THE TRAINING RUN ─────────────────────────────────────
DATASET    = "nyc_precincts"   # chicago_beats | chicago_districts | nyc_precincts | la_divisions
VARIANT    = "latent"          # "spatial" | "latent"
ALGO       = "fedavg"          # "fedavg" | "fedprox" | "local"
PART_TAG   = "spectral8"      # spectral24 | spectral6 | spectral8 | central | node
HIST       = 12
ABL        = ""                # suffix after h{HIST} in your file tag, e.g. "_res"; "" if none
SEEDS      = [42, 43, 44]
CLIP_PRED  = True              # clip predictions at 0 for display (say so in the caption)
SHOW_TITLE = True              # False: no title, describe the figure in the LaTeX caption
# ─────────────────────────────────────────────────────────────────────

NAMES = {"chicago_beats": "Chicago Beats", "chicago_districts": "Chicago Districts",
         "nyc_precincts": "NYC Precincts", "la_divisions": "Los Angeles Divisions"}
VARIANT_NAMES = {"latent": "Latent Enforcement", "spatial": "Spatial Enforcement"}  # match your table
ALGO_NAMES    = {"fedavg": "FedAvg", "fedprox": "FedProx", "local": "Local"}
MODEL = f"{VARIANT_NAMES[VARIANT]} FedGN-ODE"

TAG  = f"{DATASET}_fed_{VARIANT}_{ALGO}_{PART_TAG}_v2_h{HIST}{ABL}"
REAL = f"data/processed/{DATASET}_crime_timeseries.csv"
OUT  = f"{TAG}_multiseed"


def to_month(s):
    return pd.to_datetime(s.astype(str)).dt.to_period("M").dt.to_timestamp()


# ── load the per-seed prediction files and the real series ──────────
frames = []
for s in SEEDS:
    f = pd.read_csv(f"data/processed/{TAG}_seed{s}_predictions.csv")
    f["seed"] = s
    frames.append(f)
D = pd.concat(frames, ignore_index=True)
D["month"] = to_month(D["month"])

real = pd.read_csv(REAL)
real["month"] = to_month(real["month"])
D = D.merge(real[["month", "region_id", "C"]], on=["month", "region_id"], how="left")
if CLIP_PRED:
    D["C_gnode"] = D["C_gnode"].clip(lower=0)

val_start  = D.loc[D["split"] == "val", "month"].min()
test_start = D.loc[D["split"] == "test", "month"].min()

# ── mean over all units (and over seeds for the prediction) ─────────
S = pd.DataFrame({
    "real": D.groupby("month")["C"].mean(),
    "pred": D.groupby("month")["C_gnode"].mean(),
}).sort_index()

# ── plot ────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(S.index, S["real"], color="steelblue", lw=1.5, label="Real")
ax.plot(S.index, S["pred"], color="darkorange", lw=2,
        label=f"{MODEL} (mean of {len(SEEDS)} seeds)")
ax.axvline(val_start, ls="--", color="green", alpha=0.8,
           label=f"Validation start ({val_start:%d %b %Y})")
ax.axvline(test_start, ls="--", color="red", alpha=0.8,
           label=f"Test start ({test_start:%d %b %Y})")
if SHOW_TITLE:
    ax.set_title(f"{NAMES[DATASET]} (All Units)", fontsize=12)
ax.set_xlabel("Time")
ax.set_ylabel("Crime intensity (normalised)")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved: {OUT}.png")