import os
import json
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely import wkt
from shapely.geometry import shape
from shapely.validation import make_valid
from scipy.sparse.csgraph import connected_components

# =========================
# SETTINGS
# =========================
TOL_M        = 5.0     # snapping tolerance (m)
MIN_SHARED_M = 20.0    # ignore corner-only contacts shorter than this (m)
ONLY         = None    # e.g. ["nyc_precincts"] to build just one dataset

LA_NAME_TO_ID = {
    "CENTRAL": 1, "RAMPART": 2, "SOUTHWEST": 3, "HOLLENBECK": 4, "HARBOR": 5,
    "HOLLYWOOD": 6, "WILSHIRE": 7, "WEST LA": 8, "WEST LOS ANGELES": 8,
    "VAN NUYS": 9, "WEST VALLEY": 10, "NORTHEAST": 11, "77TH STREET": 12, "77TH": 12,
    "NEWTON": 13, "PACIFIC": 14, "N HOLLYWOOD": 15, "NORTH HOLLYWOOD": 15,
    "FOOTHILL": 16, "DEVONSHIRE": 17, "SOUTHEAST": 18, "MISSION": 19,
    "OLYMPIC": 20, "TOPANGA": 21,
}

# "connect": None -> pure shared-boundary graph (unchanged)
#            "components" -> join every disconnected piece to the main graph by its nearest polygon pair
#            "isolated"   -> link only isolated nodes to their nearest polygon
CONFIGS = {
    "chicago_beats": {
        "geo_path": "data/raw/beats.csv", "id_col": ["BEAT_NUM"],
        "order": "data/raw/graph_beat_order.csv", "crs": "EPSG:32616", "K": 4,
        "connect": None,
        "out_sp": "data/processed/chicago_beats_adjacency_spatial.npy",
    },
    "chicago_districts": {
        "geo_path": "data/raw/beats.csv", "id_col": ["DISTRICT"],   # beats dissolved by DISTRICT
        "order": "data/raw/graph_district_order.csv", "crs": "EPSG:32616", "K": 2,
        "connect": None,
        "out_sp": "data/processed/chicago_districts_adjacency_spatial.npy",
    },
    "nyc_precincts": {
        "geo_path": "data/raw/nyc_precincts_geo.csv", "id_col": ["Precinct"],
        "order": "data/raw/graph_precinct_order.csv", "crs": "EPSG:32618", "K": 2,
        "connect": "components",          # separated precincts (e.g. Staten Island) have no shared boundary
        "out_sp": "data/processed/nyc_precincts_adjacency_spatial.npy",
    },
    "la_divisions": {
        "geo_path": "data/raw/la_boundary_division_3.geojson",   # the 21-polygon LAPD Divisions file
        "id_col": ["PREC"], "name_col": ["APREC"],
        "order": "data/raw/graph_la_division_order.csv", "make_order": True,
        "crs": "EPSG:32611", "K": 2,
        "connect": None,
        "out_sp": "data/processed/la_divisions_adjacency_spatial.npy",
    },
}


# =========================
# LOADING (no fiona needed for .geojson / .csv)
# =========================
def _read_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".geojson", ".json"):
        with open(path, encoding="utf-8") as f:
            feats = json.load(f)["features"]
        df = pd.DataFrame([dict(ft.get("properties") or {}) for ft in feats])
        geom = [shape(ft["geometry"]) if ft.get("geometry") else None for ft in feats]
        return df, geom, "EPSG:4326"
    if ext in (".shp", ".gpkg"):
        g = gpd.read_file(path)
        if g.crs is None:
            g = g.set_crs("EPSG:4326")
        return pd.DataFrame(g.drop(columns="geometry")), list(g.geometry.values), g.crs
    df = pd.read_csv(path)
    gc = None
    for c in df.columns:
        s = df[c].dropna().astype(str)
        if len(s) and s.iloc[0].lstrip().upper().startswith(("MULTIPOLYGON", "POLYGON")):
            gc = c
            break
    if gc is None:
        raise ValueError(f"{path}: no WKT polygon column. Columns: {list(df.columns)}")
    df = df[df[gc].notna()].reset_index(drop=True)
    return df, [wkt.loads(s) for s in df[gc].astype(str)], "EPSG:4326"


def load_geo(path, id_cols, name_cols=()):
    df, geom, crs = _read_table(path)
    cols = {c.lower(): c for c in df.columns}
    ids = None
    for c in id_cols:
        if c.lower() in cols:
            v = pd.to_numeric(df[cols[c.lower()]], errors="coerce")
            if v.notna().any():
                ids = v
                break
    if ids is None:
        for c in name_cols:
            if c.lower() in cols:
                v = df[cols[c.lower()]].astype(str).str.strip().str.upper().map(LA_NAME_TO_ID)
                if v.notna().any():
                    ids = v
                    break
    if ids is None:
        raise ValueError(f"{path}: no usable id column among {list(id_cols) + list(name_cols)}. "
                         f"Columns: {list(df.columns)}")
    out = gpd.GeoDataFrame({"_id": ids.values}, geometry=geom, crs=crs)
    out = out[out["_id"].notna() & out.geometry.notna()].copy()
    out["_id"] = out["_id"].astype(int)
    out["geometry"] = out.geometry.apply(make_valid).buffer(0)
    return out


# =========================
# GRAPH CONSTRUCTION
# =========================
def row_norm(B):
    """Divide rows by their sums; all-zero rows stay zero."""
    s = B.sum(axis=1, keepdims=True)
    return np.divide(B, s, out=np.zeros_like(B), where=s > 0)


def shared_boundary_adjacency(geoms):
    N = len(geoms)
    A = np.zeros((N, N), dtype=np.float64)
    bufs = [g.buffer(TOL_M) for g in geoms]
    sindex = gpd.GeoSeries(geoms).sindex
    for i in range(N):
        bi = geoms[i].boundary
        for j in sindex.query(bufs[i], predicate="intersects"):
            if j <= i:
                continue
            shared = bi.intersection(bufs[j]).length
            if shared >= MIN_SHARED_M:
                A[i, j] = A[j, i] = shared
    return A


def connect_by_distance(A_raw, geoms, ids, mode):
    """Join polygons separated by water/gaps using the nearest polygon-to-polygon distance (metres).
    Added edges get the median shared-boundary length (the models only use the pattern A > 0)."""
    N = len(geoms)
    w = float(np.median(A_raw[A_raw > 0])) if (A_raw > 0).any() else MIN_SHARED_M
    D = np.full((N, N), np.inf)
    for i in range(N):
        for j in range(i + 1, N):
            D[i, j] = D[j, i] = geoms[i].distance(geoms[j])
    added = []
    if mode == "isolated":
        for i in np.where((A_raw > 0).sum(axis=1) == 0)[0]:
            j = int(np.argmin(D[i]))
            A_raw[i, j] = A_raw[j, i] = w
            added.append((ids[i], ids[j], D[i, j]))
    elif mode == "components":
        while True:
            n, lab = connected_components(A_raw > 0)
            if n == 1:
                break
            main = np.bincount(lab).argmax()
            inside, outside = np.where(lab == main)[0], np.where(lab != main)[0]
            sub = D[np.ix_(outside, inside)]
            a, b = np.unravel_index(np.argmin(sub), sub.shape)
            i, j = outside[a], inside[b]
            A_raw[i, j] = A_raw[j, i] = w
            added.append((ids[i], ids[j], D[i, j]))
    else:
        raise ValueError(f"unknown connect mode: {mode}")
    for a, b, d in added:
        print(f"  connect: {a} <-> {b}  (gap {d:.0f} m)")
    print(f"  Added {len(added)} edge(s) by nearest-polygon distance (mode='{mode}')")
    return A_raw


def knn_graph(centroids, K):
    """Diagnostic only (not saved): used to compare edge overlap with the contiguity graph."""
    N = len(centroids)
    d = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
    k = min(K, N - 1)
    A = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        A[i, [j for j in np.argsort(d[i]) if j != i][:k]] = 1
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)
    return A


def describe(label, A_bin, ids):
    deg = A_bin.sum(axis=1)
    n_comp, labels = connected_components(A_bin > 0)
    print(f"  [{label}] edges={int(A_bin.sum() // 2)}  neighbours min/mean/max="
          f"{int(deg.min())}/{deg.mean():.2f}/{int(deg.max())}  components={n_comp}")
    iso = np.where(deg == 0)[0]
    if len(iso):
        print(f"    isolated nodes: {[ids[k] for k in iso]}")
    if n_comp > 1:
        for c in range(n_comp):
            m = [ids[k] for k in np.where(labels == c)[0]]
            print(f"    comp {c} ({len(m)}): {m if len(m) <= 12 else m[:12] + ['...']}")
    return n_comp


def get_region_ids(cfg, gdf, name):
    if os.path.exists(cfg["order"]):
        ids = pd.read_csv(cfg["order"]).iloc[:, 0].astype(int).tolist()
        print(f"Nodes (existing order file): {len(ids)}")
        return ids
    if not cfg.get("make_order"):
        raise FileNotFoundError(f"{name}: order file {cfg['order']} not found")
    ids = sorted(int(i) for i in gdf.index)
    os.makedirs(os.path.dirname(cfg["order"]), exist_ok=True)
    pd.DataFrame({"region_id": ids}).to_csv(cfg["order"], index=False)
    print(f"Nodes (order file CREATED): {len(ids)} -> {cfg['order']}")
    print("  Re-run the LA crime and arrest preprocessing so the graph filter uses it.")
    return ids


# =========================
# BUILD
# =========================
def build(name):
    cfg = CONFIGS[name]
    print(f"\n=== {name} ===")

    gdf = load_geo(cfg["geo_path"], cfg["id_col"], cfg.get("name_col", ())).to_crs(cfg["crs"])
    gdf = gdf.dissolve(by="_id", as_index=True)

    region_ids = get_region_ids(cfg, gdf, name)
    missing = [r for r in region_ids if r not in gdf.index]
    if missing:
        raise ValueError(f"{name}: {len(missing)} ids in order file have no geometry: {missing}")

    geoms = list(gdf.loc[region_ids].geometry.values)
    A_raw = shared_boundary_adjacency(geoms)
    assert np.allclose(A_raw, A_raw.T)

    cent = np.array([[g.centroid.x, g.centroid.y] for g in geoms])

    # report the pure-contiguity graph first, then apply the optional connection rule
    describe("contiguity (before connect)", (A_raw > 0).astype(np.float32), region_ids)
    mode = cfg.get("connect")
    if mode:
        A_raw = connect_by_distance(A_raw, geoms, region_ids, mode)

    A_bin = (A_raw > 0).astype(np.float32)
    n_comp = describe("contiguity (final)", A_bin, region_ids)

    A_tilde = row_norm(A_raw)
    np.fill_diagonal(A_tilde, 0.0)
    print(f"  Row sums spatial {A_tilde.sum(1).min():.3f}-{A_tilde.sum(1).max():.3f}")

    # diagnostic comparison with a KNN graph (not saved)
    A_knn = knn_graph(cent, cfg["K"])
    describe(f"KNN K={cfg['K']} (comparison)", A_knn, region_ids)
    both = int(((A_bin > 0) & (A_knn > 0)).sum() // 2)
    only_c = int(((A_bin > 0) & (A_knn == 0)).sum() // 2)
    only_k = int(((A_bin == 0) & (A_knn > 0)).sum() // 2)
    print(f"  edge overlap: shared={both}  contiguity-only={only_c}  KNN-only={only_k}")

    os.makedirs("data/processed", exist_ok=True)
    np.save(cfg["out_sp"], A_tilde.astype(np.float32))
    print(f"  Saved -> {cfg['out_sp']}")
    if n_comp > 1:
        print("  NOTE: more than one component remains; describe this in the paper.")


if __name__ == "__main__":
    for n in (ONLY or list(CONFIGS)):
        build(n)
    print("\nDone.")