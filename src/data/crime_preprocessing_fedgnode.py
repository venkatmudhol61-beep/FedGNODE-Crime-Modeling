import os
import unicodedata

import pandas as pd

os.makedirs("data/processed", exist_ok=True)

TRAIN_RATIO = 0.7   # MUST match TRAIN_RATIO in the training / adjacency scripts

LA_CRIME_1 = os.environ.get("LA_CRIME_CSV_1", r"D:\datasets\la_2009_2019.csv")
LA_CRIME_2 = os.environ.get("LA_CRIME_CSV_2", r"D:\datasets\la_2020_2026.csv")

# NOTE: century_fix is False everywhere. NYC dates use a 4-digit year, so shifting
# years < 2000 by +100 would wrongly turn erroneous 1906-1924 records into 2006-2024.
CONFIGS = {
    "chicago_districts": {
        "path": "data/raw/crimes.csv", "date_col": "Date", "region_col": "District",
        "date_fmt": "mixed", "year_min": 2006, "year_max": 2024, "century_fix": False,
        "region_min": None, "region_max": None,
        "graph_order": "data/raw/graph_district_order.csv",
    },
    "chicago_beats": {
        "path": "data/raw/crimes.csv", "date_col": "Date", "region_col": "Beat",
        "date_fmt": "mixed", "year_min": 2006, "year_max": 2024, "century_fix": False,
        "region_min": None, "region_max": None,
        "graph_order": "data/raw/graph_beat_order.csv",
    },
    "nyc_precincts": {
        "path": "data/raw/nyc_crimes.csv", "date_col": "CMPLNT_FR_DT", "region_col": "ADDR_PCT_CD",
        "date_fmt": "%m/%d/%Y", "year_min": 2006, "year_max": 2024, "century_fix": False,
        "region_min": 1, "region_max": 123,
        "graph_order": "data/raw/graph_precinct_order.csv",
    },
    "la_divisions": {
        "path": [LA_CRIME_1, LA_CRIME_2],             # 2010-2019 and 2020+ files
        "usecols": ["DR_NO", "DATE OCC", "AREA"],     # canonical names; matched to real headers
        "alias": {"AREA": ["AREA", "AREA ID", "AREA_ID"]},
        "dedupe_col": "DR_NO",                        # drops duplicates across the two files
        "date_col": "DATE OCC", "region_col": "AREA",
        "date_fmt": ["%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y",
                     "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"],
        "year_min": 2016, "year_max": 2023,           # stops before the March-2024 records-system change
        "century_fix": False,
        "region_min": 1, "region_max": 21,
        "graph_order": "data/raw/graph_la_division_order.csv",
    },
}


def normalize_id(val):
    if isinstance(val, str):
        return unicodedata.normalize("NFC", val.strip())
    return val


def _norm(c):
    return " ".join(str(c).split()).upper()          # strip, collapse spaces, upper-case


def load_raw(cfg):
    want = cfg.get("usecols")
    alias = cfg.get("alias", {})
    paths = cfg["path"] if isinstance(cfg["path"], list) else [cfg["path"]]
    frames = []
    for p in paths:
        header = list(pd.read_csv(p, nrows=0).columns)
        print(f"  {os.path.basename(p)} columns: {header}")
        norm_to_real = {_norm(c): c for c in header}
        if want:
            real, rename = [], {}
            for w in want:
                hit = next((norm_to_real[_norm(a)] for a in alias.get(w, [w])
                            if _norm(a) in norm_to_real), None)
                if hit is None:
                    if w == cfg.get("dedupe_col"):
                        print(f"    (optional column {w} not found, skipping)")
                        continue
                    raise KeyError(f"{os.path.basename(p)}: no column matching '{w}'. Available: {header}")
                real.append(hit)
                rename[hit] = w
            d = pd.read_csv(p, low_memory=False, usecols=real).rename(columns=rename)
        else:
            d = pd.read_csv(p, low_memory=False)
        print(f"  {os.path.basename(p)}: {len(d):,} rows")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    k = cfg.get("dedupe_col")
    if k and k in df.columns:
        n0 = len(df)
        df = df.drop_duplicates(subset=[k])
        print(f"  Dedupe on {k}: {n0:,} -> {len(df):,}")
    return df


def parse_dates(s, fmt):
    """Parse the whole column once per format and merge; never relies on masked assignment."""
    s = s.astype(str).str.strip()
    s = s.mask(s.str.lower().isin(["nan", "nat", "none", ""]))      # real missing values
    if isinstance(fmt, list):
        out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
        for f in fmt:
            if out.notna().all():
                break
            out = out.fillna(pd.to_datetime(s, format=f, errors="coerce"))
        if out.isna().any():                                        # fallback 1: date part only (MM/DD/YYYY)
            out = out.fillna(pd.to_datetime(s.str[:10], format="%m/%d/%Y", errors="coerce"))
        if out.isna().any():                                        # fallback 2: infer per value
            out = out.fillna(pd.to_datetime(s, format="mixed", errors="coerce"))
        return out
    if fmt == "mixed":
        out = pd.to_datetime(s, format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
        return out.fillna(pd.to_datetime(s, format="mixed", errors="coerce"))
    return pd.to_datetime(s, format=fmt, errors="coerce")


def _need_rows(df, dataset_name, step):
    if len(df) == 0:
        raise ValueError(f"{dataset_name}: no rows left after '{step}'. Check the config for that step.")


def preprocess(dataset_name):
    cfg = CONFIGS[dataset_name]
    print(f"\nProcessing: {dataset_name}")

    df = load_raw(cfg)
    print(f"  Raw rows: {len(df):,}")
    for c in (cfg["date_col"], cfg["region_col"]):
        if c not in df.columns:
            raise KeyError(f"{dataset_name}: column '{c}' missing. Available: {df.columns.tolist()}")

    raw_dates = df[cfg["date_col"]].copy()
    print(f"  Sample raw {cfg['date_col']} values: "
          f"{raw_dates.dropna().astype(str).sample(5, random_state=0).tolist()}")
    df[cfg["date_col"]] = parse_dates(raw_dates, cfg["date_fmt"])
    n_bad = int(df[cfg["date_col"]].isna().sum())
    if n_bad:
        print(f"  Unparseable dates dropped: {n_bad:,} ({100 * n_bad / len(df):.2f}%)")
    if n_bad > 0.2 * len(df):
        bad_samples = raw_dates[df[cfg["date_col"]].isna()].astype(str).head(8).tolist()
        raise ValueError(f"{dataset_name}: {100 * n_bad / len(df):.1f}% of dates unparseable. "
                         f"Examples: {bad_samples}. Fix date_fmt in CONFIGS.")
    df = df.dropna(subset=[cfg["date_col"]])
    _need_rows(df, dataset_name, "date parsing")

    if cfg["century_fix"]:
        wrong = df[cfg["date_col"]].dt.year < 2000
        print(f"  Century-fixed rows: {wrong.sum():,}")
        df.loc[wrong, cfg["date_col"]] += pd.DateOffset(years=100)

    yrs = df[cfg["date_col"]].dt.year
    print(f"  Parsed year range in files: {int(yrs.min())} -> {int(yrs.max())}")
    df = df[(yrs >= cfg["year_min"]) & (yrs <= cfg["year_max"])]
    _need_rows(df, dataset_name, f"year filter {cfg['year_min']}-{cfg['year_max']}")

    df = df.dropna(subset=[cfg["region_col"]])
    if df[cfg["region_col"]].dtype == object:
        df[cfg["region_col"]] = df[cfg["region_col"]].apply(normalize_id)

    df["region_id"] = pd.to_numeric(df[cfg["region_col"]], errors="coerce")
    df = df.dropna(subset=["region_id"])
    df["region_id"] = df["region_id"].astype(int)
    _need_rows(df, dataset_name, "region parsing")

    if cfg["region_min"] is not None:
        df = df[df["region_id"] >= cfg["region_min"]]
    if cfg["region_max"] is not None:
        df = df[df["region_id"] <= cfg["region_max"]]
    _need_rows(df, dataset_name, "region range")

    graph_path = cfg.get("graph_order")
    if graph_path and os.path.exists(graph_path):
        valid_ids = set(pd.read_csv(graph_path).iloc[:, 0].astype(int).tolist())
        before = df["region_id"].nunique()
        df = df[df["region_id"].isin(valid_ids)]
        print(f"  Graph filter: {before} -> {df['region_id'].nunique()} regions")
        _need_rows(df, dataset_name, "graph filter")
    else:
        print(f"  Graph filter: skipped (not found: {graph_path})")

    df["month"] = df[cfg["date_col"]].dt.to_period("M").astype(str)
    df = df[(df["month"] >= f"{cfg['year_min']}-01") & (df["month"] <= f"{cfg['year_max']}-12")]
    _need_rows(df, dataset_name, "month filter")

    crime = df.groupby(["region_id", "month"]).size().reset_index(name="count")

    # Train-only max normalisation (no val/test leakage into the scale)
    months_sorted = sorted(crime["month"].unique())
    n_train = int(len(months_sorted) * TRAIN_RATIO)
    train_months = set(months_sorted[:n_train])

    train_max = crime.loc[crime["month"].isin(train_months), "count"].max()
    if pd.isna(train_max) or train_max == 0:
        raise ValueError(f"{dataset_name}: train-period max count is 0 or NaN "
                         f"- check date filtering / region filtering upstream.")

    crime["C"] = crime["count"] / train_max          # val/test months may exceed 1 (reported, not clipped)
    crime = crime[["month", "region_id", "C"]]

    expected = crime["region_id"].nunique() * len(months_sorted)
    if len(crime) < expected:
        print(f"  WARNING: {expected - len(crime)} missing (region, month) cells; "
              f"the training scripts fill them with 0")

    out_path = f"data/processed/{dataset_name}_crime_timeseries.csv"
    crime.to_csv(out_path, index=False)

    print(f"  Regions : {crime['region_id'].nunique()}")
    print(f"  Months  : {crime['month'].nunique()}")
    print(f"  Range   : {crime['month'].min()} -> {crime['month'].max()}")
    print(f"  Train months     : {len(train_months)} / {len(months_sorted)}")
    print(f"  Train-period max : {train_max}")
    print(f"  C min/max/mean   : {crime['C'].min():.4f} / {crime['C'].max():.4f} / {crime['C'].mean():.4f}")
    over_one = int((crime["C"] > 1.0).sum())
    if over_one:
        print(f"  NOTE: {over_one} rows have C > 1.0 (val/test counts above the train-period max)")
    print(f"  Rows    : {len(crime):,}")
    print(f"  Saved  -> {out_path}")


if __name__ == "__main__":
    ONLY = os.environ.get("ONLY")                     # e.g. set ONLY=la_divisions to run one dataset
    for name in ([ONLY] if ONLY else list(CONFIGS)):
        preprocess(name)
    print("\nDone.")