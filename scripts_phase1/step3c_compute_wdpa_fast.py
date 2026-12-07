"""Step 3C (Fast Vectorized ProcessPool): Compute exact local-AEQD metric distances (km) from all 25,962
geolocated PREDICTS sites to the 916 cached UNEP-WCMC WDPA terrestrial/coastal cells using shapely 2.0
vectorized C GEOS distance + STRtree dwithin + 16-core ProcessPoolExecutor (zero GIL)."""
import concurrent.futures
import gzip
import json
import os
from pathlib import Path
import time
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pyreadr
import shapely
from shapely.geometry import Point, shape

warnings.filterwarnings("ignore")

CACHE = str(Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache"))
WDPA_DIR = os.path.join(CACHE, "wdpa_predicts_cells")
PROJ = str(Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1]))
OUT_PARQUET = os.path.join(PROJ, "data_processed", "predicts_wdpa_distances.parquet")
os.makedirs(os.path.dirname(OUT_PARQUET), exist_ok=True)

STRICT_IUCN = ("Ia", "Ib", "II")
MULTI_IUCN = ("III", "IV", "V", "VI")


def compute_cell_distances(args):
    cell_id, ssbs_arr, lat_arr, lon_arr, syr_arr = args
    cache_path = os.path.join(WDPA_DIR, f"cell_{cell_id}.json.gz")
    clat = float(np.mean(lat_arr))
    clon = float(np.mean(lon_arr))
    aeqd = f"+proj=aeqd +lat_0={clat:.6f} +lon_0={clon:.6f} +datum=WGS84 +units=m +no_defs"

    pts_s = gpd.GeoSeries(shapely.points(lon_arr, lat_arr), crs="EPSG:4326").to_crs(aeqd)
    pts_geoms = pts_s.to_numpy()

    polys_geom = []
    pa_sid = []
    pa_iucn = []
    pa_syr = []
    pa_area = []

    if os.path.exists(cache_path):
        with gzip.open(cache_path, "rt", encoding="utf-8") as f:
            fc = json.load(f)
        for ft in fc.get("features", []):
            geom = ft.get("geometry")
            if not geom:
                continue
            try:
                g = shape(geom)
                if g.is_empty:
                    continue
                p = ft.get("properties") or {}
                polys_geom.append(g)
                pa_sid.append(p.get("site_id"))
                pa_iucn.append(p.get("iucn_cat") or "")
                pa_syr.append(int(p.get("status_yr") or 0))
                pa_area.append(float(p.get("gis_area") or np.nan))
            except Exception:
                continue

    n_pts = len(ssbs_arr)
    if not polys_geom:
        return [
            {
                "SSBS": ssbs_arr[i],
                "dist_pa_pre_km": np.nan,
                "depth_inside_pre_km": 0.0,
                "nearest_pre_wdpaid": np.nan,
                "nearest_pre_iucn": None,
                "nearest_pre_status_yr": np.nan,
                "nearest_pre_gis_area": np.nan,
                "dist_pa_pre_or_unk_km": np.nan,
                "depth_inside_pre_or_unk_km": 0.0,
                "nearest_preunk_wdpaid": np.nan,
                "nearest_preunk_iucn": None,
                "dist_pa_all_km": np.nan,
                "dist_pa_future_placebo_km": np.nan,
                "dist_pa_strict_pre_km": np.nan,
                "dist_pa_multi_pre_km": np.nan,
                "n_pa_within_5km_pre": 0,
            }
            for i in range(n_pts)
        ]

    pa_geoms = gpd.GeoSeries(polys_geom, crs="EPSG:4326").to_crs(aeqd).to_numpy()
    pa_sid = np.array(pa_sid, dtype=object)
    pa_iucn = np.array(pa_iucn, dtype=object)
    pa_syr = np.array(pa_syr, dtype=np.int32)
    pa_area = np.array(pa_area, dtype=np.float64)

    # Batch STRtree dwithin query in C across all points at once (36 km radius)!
    tree = shapely.STRtree(pa_geoms)
    pt_idx_arr, poly_idx_arr = tree.query(pts_geoms, predicate="dwithin", distance=36000.0)

    # Compute ALL candidate distances in a single vectorized C call!
    if len(pt_idx_arr) > 0:
        cand_dists_m = shapely.distance(pts_geoms[pt_idx_arr], pa_geoms[poly_idx_arr])
        # Group by pt_idx via sorting
        order = np.argsort(pt_idx_arr, kind="mergesort")
        pt_idx_arr = pt_idx_arr[order]
        poly_idx_arr = poly_idx_arr[order]
        cand_dists_m = cand_dists_m[order]
        starts = np.searchsorted(pt_idx_arr, np.arange(n_pts), side="left")
        ends = np.searchsorted(pt_idx_arr, np.arange(n_pts), side="right")
    else:
        starts = np.zeros(n_pts, dtype=np.int64)
        ends = np.zeros(n_pts, dtype=np.int64)
        cand_dists_m = np.empty(0, dtype=np.float64)

    is_strict_all = np.isin(pa_iucn, STRICT_IUCN)
    is_multi_all = np.isin(pa_iucn, MULTI_IUCN)

    rows = []
    for i in range(n_pts):
        s0, s1 = starts[i], ends[i]
        if s0 == s1:
            rows.append({
                "SSBS": ssbs_arr[i],
                "dist_pa_pre_km": np.nan,
                "depth_inside_pre_km": 0.0,
                "nearest_pre_wdpaid": np.nan,
                "nearest_pre_iucn": None,
                "nearest_pre_status_yr": np.nan,
                "nearest_pre_gis_area": np.nan,
                "dist_pa_pre_or_unk_km": np.nan,
                "depth_inside_pre_or_unk_km": 0.0,
                "nearest_preunk_wdpaid": np.nan,
                "nearest_preunk_iucn": None,
                "dist_pa_all_km": np.nan,
                "dist_pa_future_placebo_km": np.nan,
                "dist_pa_strict_pre_km": np.nan,
                "dist_pa_multi_pre_km": np.nan,
                "n_pa_within_5km_pre": 0,
            })
            continue

        pidx = poly_idx_arr[s0:s1]
        dists_m = cand_dists_m[s0:s1]
        c_syr = pa_syr[pidx]
        syr_val = int(syr_arr[i]) if not np.isnan(syr_arr[i]) else 2006
        pt = pts_geoms[i]

        # 1. Strictly pre-sampling PA (status_yr > 0 and status_yr <= sample_year)
        m_pre = (c_syr > 0) & (c_syr <= syr_val)
        if np.any(m_pre):
            sub_d = dists_m[m_pre]
            j = int(np.argmin(sub_d))
            orig_k = pidx[np.flatnonzero(m_pre)[j]]
            d_pre = float(sub_d[j]) / 1000.0
            depth_pre = float(shapely.distance(pt, pa_geoms[orig_k].boundary)) / 1000.0 if d_pre == 0.0 else 0.0
            pre_wdpaid = pa_sid[orig_k]
            pre_iucn = pa_iucn[orig_k] or None
            pre_syr = int(pa_syr[orig_k])
            pre_area = float(pa_area[orig_k])
            n_5km = int(np.sum(sub_d <= 5000.0))
        else:
            d_pre = np.nan
            depth_pre = 0.0
            pre_wdpaid = np.nan
            pre_iucn = None
            pre_syr = np.nan
            pre_area = np.nan
            n_5km = 0

        # 2. Pre-sampling OR unknown status_yr == 0 (excluding strictly post-sampling)
        m_preunk = (c_syr == 0) | (c_syr <= syr_val)
        if np.any(m_preunk):
            sub_d = dists_m[m_preunk]
            j = int(np.argmin(sub_d))
            orig_k = pidx[np.flatnonzero(m_preunk)[j]]
            d_preunk = float(sub_d[j]) / 1000.0
            depth_preunk = float(shapely.distance(pt, pa_geoms[orig_k].boundary)) / 1000.0 if d_preunk == 0.0 else 0.0
            preunk_wdpaid = pa_sid[orig_k]
            preunk_iucn = pa_iucn[orig_k] or None
        else:
            d_preunk = np.nan
            depth_preunk = 0.0
            preunk_wdpaid = np.nan
            preunk_iucn = None

        # 3. All designated PAs
        d_all = float(np.min(dists_m)) / 1000.0

        # 4. Future-designated placebo PAs (status_yr > sample_year)
        m_fut = c_syr > syr_val
        d_fut = float(np.min(dists_m[m_fut])) / 1000.0 if np.any(m_fut) else np.nan

        # 5. Strict IUCN (Ia/Ib/II) vs Multiple-Use (III-VI) pre-or-unk
        m_strict = m_preunk & is_strict_all[pidx]
        d_strict = float(np.min(dists_m[m_strict])) / 1000.0 if np.any(m_strict) else np.nan

        m_multi = m_preunk & is_multi_all[pidx]
        d_multi = float(np.min(dists_m[m_multi])) / 1000.0 if np.any(m_multi) else np.nan

        rows.append({
            "SSBS": ssbs_arr[i],
            "dist_pa_pre_km": d_pre,
            "depth_inside_pre_km": depth_pre,
            "nearest_pre_wdpaid": pre_wdpaid,
            "nearest_pre_iucn": pre_iucn,
            "nearest_pre_status_yr": pre_syr,
            "nearest_pre_gis_area": pre_area,
            "dist_pa_pre_or_unk_km": d_preunk,
            "depth_inside_pre_or_unk_km": depth_preunk,
            "nearest_preunk_wdpaid": preunk_wdpaid,
            "nearest_preunk_iucn": preunk_iucn,
            "dist_pa_all_km": d_all,
            "dist_pa_future_placebo_km": d_fut,
            "dist_pa_strict_pre_km": d_strict,
            "dist_pa_multi_pre_km": d_multi,
            "n_pa_within_5km_pre": n_5km,
        })
    return rows


def main():
    t0 = time.time()
    print("Loading PREDICTS geolocated sites...", flush=True)
    d = pyreadr.read_r(os.path.join(CACHE, "predicts", "predicts_newbold.rds"))
    df = next(iter(d.values()))
    sites = df[["SS", "SSB", "SSBS", "Latitude", "Longitude", "Sample_midpoint"]].drop_duplicates("SSBS")
    sites = sites.dropna(subset=["Latitude", "Longitude"]).copy()
    sites["Sample_year"] = pd.to_datetime(sites["Sample_midpoint"], errors="coerce").dt.year.astype(float)
    sites["cell_id"] = np.floor(sites["Longitude"]).astype(int).astype(str) + "_" + np.floor(sites["Latitude"]).astype(int).astype(str)

    tasks = []
    for cid, grp in sites.groupby("cell_id"):
        tasks.append((
            cid,
            grp["SSBS"].to_numpy(),
            grp["Latitude"].to_numpy(dtype=np.float64),
            grp["Longitude"].to_numpy(dtype=np.float64),
            grp["Sample_year"].to_numpy(dtype=np.float64),
        ))
    print(f"Dispatching {len(tasks)} cells across 16 CPU processes (vectorized C GEOS STRtree)...", flush=True)

    all_rows = []
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(compute_cell_distances, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            all_rows.extend(fut.result())
            done += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"  Progress: {done}/{len(tasks)} cells ({time.time()-t0:.1f}s)", flush=True)

    out_df = pd.DataFrame(all_rows)
    out_df.to_parquet(OUT_PARQUET, index=False)
    print(f"SAVED {len(out_df)} site WDPA distances -> {OUT_PARQUET} in {time.time()-t0:.1f}s", flush=True)
    for col in ["dist_pa_pre_km", "dist_pa_pre_or_unk_km", "dist_pa_future_placebo_km"]:
        s = out_df[col]
        bins = {
            "Interior (0 km)": int((s == 0).sum()),
            "0-2 km": int(((s > 0) & (s <= 2)).sum()),
            "2-5 km": int(((s > 2) & (s <= 5)).sum()),
            "5-10 km": int(((s > 5) & (s <= 10)).sum()),
            "10-25 km": int(((s > 10) & (s <= 25)).sum()),
            ">25 km / Unprotected": int((s.isna() | (s > 25)).sum()),
        }
        print(f"Ring distribution [{col}]: {bins}", flush=True)


if __name__ == "__main__":
    main()
