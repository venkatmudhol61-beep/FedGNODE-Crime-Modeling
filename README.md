# Data Preprocessing

This step converts raw crime and arrest records into the normalized monthly series and the
spatial contiguity graphs used by FedGN-ODE (observed and latent variants).

| Dataset | Units (N) | Period | Months (T) |
|---|---|---|---|
| Chicago beats | 274 | Jan 2006 – Dec 2024 | 228 |
| Chicago districts | 23 | Jan 2006 – Dec 2024 | 228 |
| NYC precincts | 77 | Jan 2006 – Dec 2024 | 228 |
| Los Angeles divisions | 21 | Jan 2016 – Dec 2023 | 96 |

## 1. Download the raw data

Place all files in `data/raw/`. Record the download date for each file.

**Chicago**
- Crime and arrest records (City of Chicago Data Portal):
  https://data.cityofchicago.org/Public-Safety/City-of-Chicago-Crime-Data/v9q9-3dm2 **[check]**
  → `data/raw/chicago_crimes.csv`
- Police beat boundaries:
  https://data.cityofchicago.org/Public-Safety/Boundaries-Police-Beats-current-/aerh-rz74
  → `data/raw/chicago_beats.*`

**New York City**
- NYC crime records → `data/raw/nyc_crime.csv`
- NYPD Arrests Data (Historic) → `data/raw/nypd_arrests_historic.csv`
- Precinct polygons (NYC Open Data) → `data/raw/nyc_precincts.*`

**Los Angeles**
- LAPD crime records, two files (2010–2019 and 2020 onwards) → `data/raw/la_crime_2010_2019.csv`, `data/raw/la_crime_2020_present.csv`
- LAPD arrest records, two files:
  https://data.lacity.org/Public-Safety/Arrest-Data-from-2010-to-2019/yru6-6re4
  → `data/raw/la_arrest_2010_2019.csv`, `data/raw/la_arrest_2020_present.csv`
- LAPD Divisions layer (Los Angeles GeoHub) → `data/raw/lapd_divisions.*`

Required fields: incident or arrest date, the unit identifier (beat, district, precinct,
division) and the geometry or coordinates. The exact URLs are listed in the paper's reference list.

## 2. What preprocessing does

For every dataset, the pipeline:

1. **Cleans the records.**
   - Chicago: keeps the beats that have a polygon (274 of 304 beat codes).
   - NYC: de-duplicates arrests by arrest key and keeps NYPD jurisdiction only.
   - LA: concatenates the two files and drops repeated report numbers (`DR_NO`).
2. **Aggregates** incidents and arrests into monthly counts per unit by occurrence date.
   Unit-months with no records are set to zero.
3. **Normalizes** with one constant shared by all units, computed on the training months only:
   `C_i(t) = n_{i,t} / max_{i',t' in train} n_{i',t'}`, and the same for arrests with
   their own training maximum. Validation and test values can therefore exceed 1.
4. **Builds the contiguity graph.**
   - Polygons are projected to UTM (EPSG:32616 Chicago, EPSG:32618 NYC, EPSG:32611 LA).
   - Two units are adjacent if their boundaries share a segment of at least 20 m
     (5 m snapping tolerance). Shorter corner contacts are ignored.
   - Chicago districts are obtained by dissolving the beat polygons by district.
   - NYC has three components. The two smaller ones are each joined to the largest by one
     edge between their nearest polygons, so the final graph is connected.
5. **Writes a fixed unit ordering file**, so row/column `i` of the adjacency matrix and
   row `i` of every time-series file refer to the same unit.

Resulting graphs: 687 / 47 / 162 / 43 edges for beats / districts / precincts / divisions.

## 3. Run preprocessing

```bash
python src/data/preprocess_crime.py            # Chicago beats and districts   [check]
python src/data/preprocess_nyc.py              # NYC precincts                 [check]
python src/data/preprocess_la.py               # Los Angeles divisions         [check]
```

Replace the script names with the ones in your repository.

## 4. Output files

Written to `data/processed/` (`{ds}` is `chicago_beats`, `chicago_districts`,
`nyc_precincts` or `la_divisions`):

| File | Description |
|---|---|
| `{ds}_crime_timeseries.csv` | columns `region_id, month, C` |
| `{ds}_arrest_timeseries.csv` | columns `region_id, month, L` |
| `{ds}_adjacency_spatial.npy` | binary symmetric adjacency, shape (N, N), zero diagonal |
| `graph_{unit}_order.csv` | ordered `region_id`s matching the adjacency rows and columns |

The baseline script reads the order files from `data/raw/` (`graph_beat_order.csv`,
`graph_district_order.csv`, `graph_precinct_order.csv`). Keep them there or change
`CONFIGS` in that script. Its `CONFIGS` has no LA entry yet. Add one with the same keys
(`crime`, `arrest`, `order`, `adj`) if you want baselines on LA.

## 5. Data splits

Chronological 70% / 10% / 20%.

| Dataset | Train | Validation | Test |
|---|---|---|---|
| Chicago, NYC (T=228) | months 1–159 (Jan 2006 – Mar 2019) | 160–181 (Apr 2019 – Jan 2021) | 182–228 (Feb 2021 – Dec 2024), 47 one-step predictions |
| Los Angeles (T=96) | months 1–67 (Jan 2016 – Jul 2021) | 68–76 (Aug 2021 – Apr 2022) | 77–96 (May 2022 – Dec 2023), 20 one-step predictions |

Both the normalization constants and the graph use no validation or test information
beyond public geography.

## 6. Training

Federated GN-ODE (three seeds, 42–44):

```bash
python src/train_fedgnode.py 42                # main model   [check script name]
```

Ablations (PowerShell; clear all switches before each run):

```powershell
Remove-Item Env:LAMBDA_L, Env:USE_TREND, Env:NO_ARREST -ErrorAction SilentlyContinue
$env:LAMBDA_L="0"
python src/train_fedgnode_ablation.py 42
```

Baselines and Diebold–Mariano tests:

```bash
DATASET=chicago_beats python src/baselines.py  # also chicago_districts, nyc_precincts   [check]
```

Results are written to `data/processed/` (`*_summary.csv`, `*_dm_vs_ref.csv`).