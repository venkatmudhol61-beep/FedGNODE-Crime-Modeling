import glob
import pandas as pd


#Your current run	chicago_beats_fed_latent_fedavg_spectral24_v2_h12
#Spatial variant	chicago_beats_fed_spatial_fedavg_spectral24_v2_h12
#FedProx	chicago_beats_fed_latent_fedprox_spectral24_v2_h12
#Local (no aggregation)	chicago_beats_fed_latent_local_spectral24_v2_h12
#Central	chicago_beats_fed_latent_fedavg_central_v2_h12
#One client per unit	chicago_beats_fed_latent_fedavg_node_v2_h12
#Districts dataset	chicago_districts_fed_latent_fedavg_spectral6_v2_h12
#NYC dataset	nyc_precincts_fed_latent_fedavg_spectral8_v2_h12
#LA dataset	la_divisions_fed_latent_fedavg_spectral6_v2_h12
#chicago_beats_fed_latent_fedavg_spectral24_v2_h12_abl-notrend
#chicago_beats_fed_latent_fedavg_spectral24_v2_h12_abl-nosmooth
#chicago_beats_fed_latent_fedavg_spectral24_v2_h12_abl-noarrest
tag = "chicago_beats_fed_latent_fedavg_spectral24_v2_h12_abl-notrend"   # change for other settings
files = sorted(glob.glob(f"data/processed/{tag}_multiseed_seeds*.csv"))
print("Files found:", files)
assert len(files) == 3, "Expected 3 files (seeds 42, 43, 44) - wait for all runs to finish"

df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
print(df.drop(columns=["setting"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

print("\nmean +- std over seeds:")
for k in ["best_val", "MAE", "RMSE", "R2", "sMAPE", "skill_mse", "clients_beat_persist"]:
    print(f"  {k:<22} {df[k].mean():.4f} +- {df[k].std(ddof=1):.4f}")

df.to_csv(f"data/processed/{tag}_multiseed_merged.csv", index=False)
print(f"\nSaved -> data/processed/{tag}_multiseed_merged.csv")