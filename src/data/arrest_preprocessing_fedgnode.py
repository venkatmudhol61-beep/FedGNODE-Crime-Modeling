import os
import unicodedata

import pandas as pd

os.makedirs("data/processed", exist_ok=True)

TRAIN_RATIO = 0.7   # MUST match the other preprocessing / training scripts

# "count": L = arrests per region-month / train-period max  (same definition as NYC and LA)
# "rate" : L = fraction of crimes with arrest (Chicago only; call it an "arrest-rate proxy")
CHICAGO_L_MODE = "count"

LA_ARR_1 = os.environ.get("LA_ARREST_CSV_1", r"D:\datasets\la_arrests_2010_2019.csv")
LA_ARR_2 = os.environ.get("LA_ARREST_CSV_2", r"D:\datasets\la_arrests_2020_2025.csv")

CONFIGS = {
    "chicago_districts": {
        "path": "data/raw/crimes.csv", "date_col": "Date", "region_col": "District",
        "arrest_col": "Arrest", "date_fmt": "mixed", "year_min": 2006, "year_max": 2024,
        "region_min": None, "region_max": None,
        "graph_order": "data/raw/graph_district_order.csv",
    },
    "chicago_beats": {
        "path": "data/raw/crimes.csv", "date_col": "Date", "region_col": "Beat",
        "arrest_col": "Arrest", "date_fmt": "mixed", "year_min": 2006, "year_max": 2024,
        "region_min": None, "region_max": None,
        "graph_order": "data/raw/graph_beat_order.csv",
    },
    "nyc_precincts": {
        "path": "data/raw/nyc_arrests.csv", "date_col": "ARREST_DATE", "region_col": "ARREST_PRECINCT",
        "arrest_col": None, "date_fmt": "%m/%d/%Y", "year_min": 2006, "year_max": 2024,
        "region_min": 1, "region_max": 123,
        "graph_order": "data/raw/graph_precinct_order.csv",
        "filters": {
            "dedupe_col": "ARREST_KEY",
            "jurisdiction_col": "JURISDICTION_CODE", "jurisdiction_max": 2,
            "law_cat_col": "LAW_CAT_CD", "law_cats": None,
        },
    },
    "la_divisions": {
        "path": [LA_ARR_1, LA_ARR_2],                  # LAPD arrest files 2010-2019 and 2020+
        # candidate names (matched ignoring case and extra spaces): the first one found is used
        "date_col": ["Arrest Date", "ARREST_DATE"],
        "region_col": ["Area ID", "AREA", "Area_ID"],
        "arrest_col": None,                            # every row is an arrest -> counts
        "date_fmt": ["%Y %b %d %I:%M:%S %p", "%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S",
                     "%m/%d/%Y", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"],
        "year_min": 2016, "year_max": 2023,            # same window as the LA crime series
        "region_min": 1, "region_max": 21,
        "graph_order": "data/raw/graph_la_division_order.csv",
        "filters": {"dedupe_col": ["Report ID", "Report_ID"]},
    },
}


def normalize_id(val):
    if isinstance(val, str):
        return unicodedata.normalize("NFC", val.strip())
    return val


def _norm(c):
    return " ".join(str(c).split()).upper()            # strip, collapse spaces, upper-case


def pick_col(df, cands, what, optional=False):
    cands = cands if isinstance(cands, list) else [cands]
    lookup = {_norm(c): c for c in df.columns}
    for c in cands:
        if _norm(c) in lookup:
            return lookup[_norm(c)]
    if optional:
        return None
    raise KeyError(f"No {what} column among {cands}. Available: {df.columns.tolist()}")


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


def load_raw(cfg):
    paths = cfg["path"] if isinstance(cfg["path"], list) else [cfg["path"]]
    frames = []
    for p in paths:
        d = pd.read_csv(p, low_memory=False)
        d.columns = [" ".join(str(c).split()) for c in d.columns]   # clean header spacing
        print(f"  {os.path.basename(p)}: {len(d):,} rows | columns: {d.columns.tolist()}")
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def _need_rows(df, dataset_name, step):
    if len(df) == 0:
        raise ValueError(f"{dataset_name}: no rows left after '{step}'. Check the config for that step.")


def preprocess_arrest(dataset_name):
    cfg = CONFIGS[dataset_name]
    print(f"\nProcessing: {dataset_name}")

    months = [str(p) for p in pd.period_range(f"{cfg['year_min']}-01", f"{cfg['year_max']}-12", freq="M")]
    month_set = set(months)
    train_months = set(months[:int(len(months) * TRAIN_RATIO)])

    df = load_raw(cfg)
    print(f"  Raw rows: {len(df):,}")

    date_col = pick_col(df, cfg["date_col"], "date")
    region_col = pick_col(df, cfg["region_col"], "region")
    arrest_col = cfg["arrest_col"]
    if arrest_col is not None:
        arrest_col = pick_col(df, arrest_col, "arrest flag")

    flt = cfg.get("filters")
    if flt:
        n0 = len(df)
        kc = pick_col(df, flt["dedupe_col"], "dedupe key", optional=True) if flt.get("dedupe_col") else None
        if kc:
            df = df.drop_duplicates(subset=[kc])
            print(f"  Dedupe on {kc}: {n0:,} -> {len(df):,} rows")
        elif flt.get("dedupe_col"):
            print("  Dedupe: no key column found, skipped (check for overlap between files)")
        jc = pick_col(df, flt["jurisdiction_col"], "jurisdiction", optional=True) if flt.get("jurisdiction_col") else None
        if jc:
            code = pd.to_numeric(df[jc], errors="coerce")
            print(f"  {jc} counts: {code.value_counts().sort_index().head(8).to_dict()}")
            if flt.get("jurisdiction_max") is not None:
                df = df[code <= flt["jurisdiction_max"]]
        lc = pick_col(df, flt["law_cat_col"], "law category", optional=True) if flt.get("law_cat_col") else None
        if lc:
            print(f"  {lc} counts: {df[lc].value_counts().to_dict()}")
            if flt.get("law_cats"):
                df = df[df[lc].isin(flt["law_cats"])]
        print(f"  Filters kept {len(df):,} of {n0:,} rows")
        _need_rows(df, dataset_name, "filters")

    raw_dates = df[date_col].copy()
    print(f"  Sample raw {date_col} values: {raw_dates.dropna().astype(str).sample(5, random_state=0).tolist()}")
    df[date_col] = parse_dates(raw_dates, cfg["date_fmt"])
    n_bad = int(df[date_col].isna().sum())
    if n_bad:
        print(f"  Unparseable dates dropped: {n_bad:,} ({100 * n_bad / len(df):.2f}%)")
    if n_bad > 0.2 * len(df):
        bad_samples = raw_dates[df[date_col].isna()].astype(str).head(8).tolist()
        raise ValueError(f"{dataset_name}: {100 * n_bad / len(df):.1f}% of dates unparseable. "
                         f"Examples: {bad_samples}. Fix date_fmt in CONFIGS.")
    df = df.dropna(subset=[date_col])
    _need_rows(df, dataset_name, "date parsing")

    yrs = df[date_col].dt.year
    print(f"  Parsed year range in files: {int(yrs.min())} -> {int(yrs.max())}")
    df = df[(yrs >= cfg["year_min"]) & (yrs <= cfg["year_max"])]
    _need_rows(df, dataset_name, f"year filter {cfg['year_min']}-{cfg['year_max']}")

    df = df.dropna(subset=[region_col])
    if df[region_col].dtype == object:
        df[region_col] = df[region_col].apply(normalize_id)
    df["region_id"] = pd.to_numeric(df[region_col], errors="coerce")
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

    df["month"] = df[date_col].dt.to_period("M").astype(str)
    df = df[df["month"].isin(month_set)]
    _need_rows(df, dataset_name, "month filter")

    use_count = (arrest_col is None) or (CHICAGO_L_MODE == "count")

    if use_count:
        if arrest_col is not None:                     # Chicago: keep only rows that ended in arrest
            is_arrest = df[arrest_col].astype(str).str.strip().str.lower().isin(["true", "1", "y", "yes"])
            print(f"  Arrest rows kept: {is_arrest.sum():,} / {len(df):,}")
            df = df[is_arrest]
            _need_rows(df, dataset_name, "arrest flag")
        arrest = df.groupby(["region_id", "month"]).size().reset_index(name="count")
        train_max = arrest.loc[arrest["month"].isin(train_months), "count"].max()
        if pd.isna(train_max) or train_max == 0:
            raise ValueError(f"{dataset_name}: train-period max arrests is 0 or NaN")
        arrest["L"] = arrest["count"] / train_max
        print(f"  L definition : normalised arrest count (train max = {train_max})")
    else:
        col = df[arrest_col]
        if col.dtype == object:
            col = (col.astype(str).str.strip().str.lower()
                      .map({"true": 1, "false": 0, "1": 1, "0": 0, "y": 1, "n": 0}))
        df[arrest_col] = pd.to_numeric(col, errors="coerce")
        df = df.dropna(subset=[arrest_col])
        arrest = df.groupby(["region_id", "month"])[arrest_col].mean().reset_index(name="L")
        print("  L definition : arrest rate (proxy)")

    arrest = arrest[["month", "region_id", "L"]]

    expected = arrest["region_id"].nunique() * len(months)
    if len(arrest) < expected:
        print(f"  WARNING: {expected - len(arrest)} missing (region, month) cells; "
              f"the training scripts fill them with 0")

    out_path = f"data/processed/{dataset_name}_arrest_timeseries.csv"
    arrest.to_csv(out_path, index=False)

    print(f"  Regions : {arrest['region_id'].nunique()}")
    print(f"  Months  : {arrest['month'].nunique()} (expected {len(months)})")
    print(f"  Range   : {arrest['month'].min()} -> {arrest['month'].max()}")
    print(f"  L min/max/mean : {arrest['L'].min():.4f} / {arrest['L'].max():.4f} / {arrest['L'].mean():.4f}")
    over_one = int((arrest["L"] > 1.0).sum())
    if over_one:
        print(f"  NOTE: {over_one} rows have L > 1.0 (val/test counts above the train-period max)")
    print(f"  Rows    : {len(arrest):,}")
    print(f"  Saved  -> {out_path}")


if __name__ == "__main__":
    ONLY = os.environ.get("ONLY")                       # e.g. set ONLY=la_divisions to run one dataset
    for name in ([ONLY] if ONLY else list(CONFIGS)):
        preprocess_arrest(name)
    print("\nDone.")