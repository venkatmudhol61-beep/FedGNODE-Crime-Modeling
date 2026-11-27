"""Build graph-order files directly from the RAW crime files, not from processed timeseries.

Rule: a region is kept if
  1. it appears in the raw crime file within the study window of that dataset,
  2. it exists in the boundary/geo file (Chicago only),
  3. it has at least one crime record in the TRAINING months.
Output: one CSV per dataset with a single column of sorted integer region ids.

Each dataset has its own window (start/end), so LA (2010-2023) and Chicago/NYC (2006-2024)
get the correct training months.
"""
import os
import pandas as pd

os.makedirs("data/raw", exist_ok=True)

DEFAULT_START, DEFAULT_END = "2006-01", "2024-12"   # used when a config has no start/end
TRAIN_RATIO  = 0.7                                  # MUST match the preprocessing / training scripts
MIN_COVERAGE = None                                 # e.g. 0.9 drops regions present in <90% of months
CHUNK        = 500_000                              # rows per chunk (raw files are large)

LA_CRIME_1 = os.environ.get("LA_CRIME_CSV_1", r"D:\datasets\la_2009_2019.csv")
LA_CRIME_2 = os.environ.get("LA_CRIME_CSV_2", r"D:\datasets\la_2020_2026.csv")

# ---- CHECK THESE COLUMN NAMES AGAINST YOUR RAW FILE HEADERS ----------
CONFIGS = {
    "chicago_districts": {
        "raw_path": "data/raw/crimes.csv",
        "region_col": "District", "date_col": "Date",
        "date_fmt": "%m/%d/%Y %I:%M:%S %p",
        "out_path": "data/raw/graph_district_order.csv", "col_name": "district",
        "geo_path": "data/raw/beats.csv", "geo_col": "DISTRICT",
    },
    "chicago_beats": {
        "raw_path": "data/raw/crimes.csv",
        "region_col": "Beat", "date_col": "Date",
        "date_fmt": "%m/%d/%Y %I:%M:%S %p",
        "out_path": "data/raw/graph_beat_order.csv", "col_name": "beat",
        "geo_path": "data/raw/beats.csv", "geo_col": "BEAT_NUM",
    },
    "nyc_precincts": {
        "raw_path": "data/raw/nyc_crimes.csv",
        "region_col": "ADDR_PCT_CD", "date_col": "CMPLNT_FR_DT",
        "date_fmt": "%m/%d/%Y",
        "out_path": "data/raw/graph_precinct_order.csv", "col_name": "precinct",
        "geo_path": None, "geo_col": None,
    },
    "la_divisions": {
        "raw_path": [LA_CRIME_1, LA_CRIME_2],            # 2010-2019 and 2020+ files
        "region_col": "AREA", "date_col": "DATE OCC",    # "AREA " (trailing space) is matched automatically
        "date_fmt": ["%Y %b %d %I:%M:%S %p", "%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y"],
        "start": "2010-01", "end": "2023-12",            # stops before the March-2024 records-system change
        "out_path": "data/raw/graph_la_division_order.csv", "col_name": "division",
        "geo_path": None, "geo_col": None,
        "region_min": 1, "region_max": 21,               # LAPD has exactly 21 geographic areas
    },
}


def _norm(c):
    return " ".join(str(c).split()).upper()              # strip, collapse spaces, upper-case


def window(cfg):
    start = cfg.get("start", DEFAULT_START)
    end = cfg.get("end", DEFAULT_END)
    months = [str(p) for p in pd.period_range(start, end, freq="M")]
    train = set(months[:int(len(months) * TRAIN_RATIO)])
    return months, set(months), train


def parse_dates(s, fmt):
    s = s.astype(str).str.strip()
    s = s.mask(s.str.lower().isin(["nan", "nat", "none", ""]))
    fmts = fmt if isinstance(fmt, list) else [fmt]
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for f in fmts:
        if out.notna().all():
            break
        out = out.fillna(pd.to_datetime(s, format=f, errors="coerce"))
    return out


def scan_raw(cfg):
    """Return {region_id: set(months)} from the raw file(s), read in chunks."""
    months, all_months, _ = window(cfg)
    seen = {}
    paths = cfg["raw_path"] if isinstance(cfg["raw_path"], list) else [cfg["raw_path"]]
    for path in paths:
        header = list(pd.read_csv(path, nrows=0).columns)
        lookup = {_norm(c): c for c in header}
        for need in (cfg["region_col"], cfg["date_col"]):
            if _norm(need) not in lookup:
                raise KeyError(f"{os.path.basename(path)}: column '{need}' not found. Available: {header}")
        rc, dc = lookup[_norm(cfg["region_col"])], lookup[_norm(cfg["date_col"])]
        n_rows = n_bad_dates = 0
        for chunk in pd.read_csv(path, usecols=[rc, dc], chunksize=CHUNK, low_memory=False):
            chunk = chunk.rename(columns={rc: "reg", dc: "dt"})
            reg = pd.to_numeric(chunk["reg"], errors="coerce")
            dt = parse_dates(chunk["dt"], cfg["date_fmt"])
            n_rows += len(chunk)
            n_bad_dates += int(dt.isna().sum())
            ok = reg.notna() & dt.notna()
            reg = reg[ok].astype(int)
            mon = dt[ok].dt.to_period("M").astype(str)
            part = pd.DataFrame({"r": reg.values, "m": mon.values}).drop_duplicates()
            part = part[part["m"].isin(all_months)]
            if cfg.get("region_min") is not None:
                part = part[part["r"] >= cfg["region_min"]]
            if cfg.get("region_max") is not None:
                part = part[part["r"] <= cfg["region_max"]]
            for r, m in zip(part["r"], part["m"]):
                seen.setdefault(r, set()).add(m)
        pct = 100 * n_bad_dates / max(n_rows, 1)
        print(f"    {os.path.basename(path)}: {n_rows:,} rows, unparseable dates {pct:.2f}%")
        if pct > 20:
            raise ValueError(f"{os.path.basename(path)}: {pct:.1f}% of dates unparseable. Fix date_fmt.")
    return seen


if __name__ == "__main__":
    only = os.environ.get("ONLY")                        # e.g. set ONLY=la_divisions to build one file
    scan_cache = {}                                      # Chicago beats/districts share one raw file
    for name, cfg in CONFIGS.items():
        if only and name != only:
            continue
        months, _, train_months = window(cfg)
        key = (str(cfg["raw_path"]), cfg["region_col"], cfg.get("start"), cfg.get("end"))
        if key not in scan_cache:
            print(f"  [{name}] scanning {cfg['raw_path']} ...")
            scan_cache[key] = scan_raw(cfg)
        seen = scan_cache[key]
        crime_ids = set(seen)

        if cfg["geo_path"] is not None:
            geo = pd.read_csv(cfg["geo_path"])
            geo_ids = set(pd.to_numeric(geo[cfg["geo_col"]], errors="coerce")
                          .dropna().astype(int).unique())
            valid_ids = sorted(crime_ids & geo_ids)
            dropped = crime_ids - geo_ids
            if dropped:
                print(f"  [{name}] dropped {len(dropped)} region(s) missing from geo: {sorted(dropped)}")
        else:
            valid_ids = sorted(crime_ids)

        # regions with no training-period crime cannot get a training-period centroid
        no_train = [r for r in valid_ids if not (seen[r] & train_months)]
        if no_train:
            print(f"  [{name}] dropped {len(no_train)} region(s) with no training-period data: {no_train}")
            valid_ids = [r for r in valid_ids if r not in set(no_train)]

        coverage = pd.Series({r: len(seen[r]) / len(months) for r in valid_ids})
        print(f"  [{name}] window {months[0]} -> {months[-1]} ({len(months)} months), "
              f"regions with <100% month coverage: {int((coverage < 1.0).sum())}")
        if MIN_COVERAGE is not None:
            low = set(coverage[coverage < MIN_COVERAGE].index)
            valid_ids = [r for r in valid_ids if r not in low]
            print(f"  [{name}] dropped {len(low)} region(s) below coverage {MIN_COVERAGE}")

        pd.DataFrame(valid_ids, columns=[cfg["col_name"]]).to_csv(cfg["out_path"], index=False)
        print(f"{os.path.basename(cfg['out_path'])} -> {len(valid_ids)} nodes")

    print("\nGraph order files created.")