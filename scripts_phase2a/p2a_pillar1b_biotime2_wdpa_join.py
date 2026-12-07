"""Phase 2A Pillar 1B: 16-Core Vectorized STRtree Local-AEQD WDPA Join + Staggered Designation
History for all 35,255 Terrestrial BioTIME 2.0 Plots.

Reads WDPA cells from BOTH Phase 1 (wdpa_predicts_cells) and Phase 2A (phase2a/wdpa_extra_cells).
Strictly read-only on the configured data cache / .
Writes ONLY inside phase2a_longitudinal_baci_and_capad\\data_processed\\.
"""
import concurrent.futures
import gzip
import json
import os
import sys
import time
import warnings
from pathlib import Path

import pyarrow.parquet as pq
import numpy as np
import pandas as pd

if os.name == "nt" and (Path(sys.prefix) / "Library/bin/gdal.dll").exists():
    _lib = Path(sys.prefix) / "Library"
    os.environ["PATH"] = str(_lib / "bin") + os.pathsep + os.environ["PATH"]
    _dll_dir = os.add_dll_directory(str(_lib / "bin"))
    os.environ["PROJ_DATA"] = str(_lib / "share/proj")
    os.environ["GDAL_DATA"] = str(_lib / "share/gdal")

import geopandas as gpd
import shapely
from shapely.geometry import shape

warnings.filterwarnings("ignore")

CACHE = Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache")
WDPA_DIR_P1 = CACHE / "wdpa_predicts_cells"
WDPA_DIR_P2 = CACHE / "phase2a" / "wdpa_extra_cells"
DATA_DIR = (Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1]) / 'phase2a_longitudinal_baci_and_capad/data_processed')

STRICT_IUCN = ("Ia", "Ib", "II")
MULTI_IUCN = ("III", "IV", "V", "VI")


def find_cell_path(cell_id: str):
    p1 = WDPA_DIR_P1 / f"cell_{cell_id}.json.gz"
    if p1.exists():
        return str(p1)
    p2 = WDPA_DIR_P2 / f"cell_{cell_id}.json.gz"
    if p2.exists():
        return str(p2)
    return None


def compute_cell_biotime_wdpa(args):
    cell_id, pid_arr, lat_arr, lon_arr, start_arr, end_arr = args
    cache_path = find_cell_path(cell_id)
    n_pts = len(pid_arr)

    def _empty_row(i, has_cell):
        return {
            "plot_id": pid_arr[i],
            "wdpa_cell_cached": has_cell,
            "dist_pa_pre_start_km": np.nan,
            "nearest_pre_wdpaid": np.nan,
            "nearest_pre_iucn": None,
            "nearest_pre_status_yr": np.nan,
            "nearest_pre_gis_area": np.nan,
            "dist_pa_preunk_start_km": np.nan,
            "nearest_preunk_wdpaid": np.nan,
            "nearest_preunk_iucn": None,
            "dist_pa_strict_pre_km": np.nan,
            "dist_pa_multi_pre_km": np.nan,
            "dist_pa_all_km": np.nan,
            "nearest_all_wdpaid": np.nan,
            "nearest_all_iucn": None,
            "nearest_all_status_yr": np.nan,
            "nearest_all_gis_area": np.nan,
            "dist_pa_future_after_end_km": np.nan,
            "first_interior_desig_yr": np.nan,
            "first_interior_wdpaid": np.nan,
            "first_interior_iucn": None,
            "first_edge_0_2km_desig_yr": np.nan,
            "first_edge_0_5km_desig_yr": np.nan,
            "first_edge_0_5km_wdpaid": np.nan,
            "first_edge_0_5km_iucn": None,
            "first_edge_0_5km_dist_km": np.nan,
            "first_edge_5_10km_desig_yr": np.nan,
            "n_pa_within_5km_pre": 0,
            "n_pa_within_5km_all": 0,
        }

    if cache_path is None:
        return [_empty_row(i, False) for i in range(n_pts)]

    polys_geom = []
    pa_sid = []
    pa_iucn = []
    pa_syr = []
    pa_area = []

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
            p = ft.get("properties") or ft.get("attributes") or {}
            polys_geom.append(g)
            pa_sid.append(p.get("site_id"))
            pa_iucn.append(p.get("iucn_cat") or "")
            pa_syr.append(int(p.get("status_yr") or 0))
            pa_area.append(float(p.get("gis_area") or np.nan))
        except Exception:
            continue

    if not polys_geom:
        return [_empty_row(i, True) for i in range(n_pts)]

    clat = float(np.mean(lat_arr))
    clon = float(np.mean(lon_arr))
    aeqd = f"+proj=aeqd +lat_0={clat:.6f} +lon_0={clon:.6f} +datum=WGS84 +units=m +no_defs"

    pts_geoms = gpd.GeoSeries(shapely.points(lon_arr, lat_arr), crs="EPSG:4326").to_crs(aeqd).to_numpy()
    pa_geoms = gpd.GeoSeries(polys_geom, crs="EPSG:4326").to_crs(aeqd).to_numpy()
    pa_sid = np.array(pa_sid, dtype=object)
    pa_iucn = np.array(pa_iucn, dtype=object)
    pa_syr = np.array(pa_syr, dtype=np.int32)
    pa_area = np.array(pa_area, dtype=np.float64)

    tree = shapely.STRtree(pa_geoms)
    pt_idx_arr, poly_idx_arr = tree.query(pts_geoms, predicate="dwithin", distance=36000.0)

    if len(pt_idx_arr) > 0:
        cand_dists_m = shapely.distance(pts_geoms[pt_idx_arr], pa_geoms[poly_idx_arr])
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
            rows.append(_empty_row(i, True))
            continue

        pidx = poly_idx_arr[s0:s1]
        dists_m = cand_dists_m[s0:s1]
        c_syr = pa_syr[pidx]
        yr0 = int(start_arr[i])
        yr1 = int(end_arr[i])

        # 1. Pre-start_year (strictly dated: 0 < status_yr <= start_year)
        m_pre = (c_syr > 0) & (c_syr <= yr0)
        if np.any(m_pre):
            sub_d = dists_m[m_pre]
            j = int(np.argmin(sub_d))
            ok = pidx[np.flatnonzero(m_pre)[j]]
            d_pre = float(sub_d[j]) / 1000.0
            pre_sid, pre_iucn, pre_syr, pre_area = pa_sid[ok], (pa_iucn[ok] or None), int(pa_syr[ok]), float(pa_area[ok])
            n5_pre = int(np.sum(sub_d <= 5000.0))
        else:
            d_pre, pre_sid, pre_iucn, pre_syr, pre_area, n5_pre = np.nan, np.nan, None, np.nan, np.nan, 0

        # 2. Pre-start_year OR unknown status_yr == 0
        m_preunk = (c_syr == 0) | (c_syr <= yr0)
        if np.any(m_preunk):
            sub_d = dists_m[m_preunk]
            j = int(np.argmin(sub_d))
            ok = pidx[np.flatnonzero(m_preunk)[j]]
            d_preunk = float(sub_d[j]) / 1000.0
            preunk_sid, preunk_iucn = pa_sid[ok], (pa_iucn[ok] or None)
        else:
            d_preunk, preunk_sid, preunk_iucn = np.nan, np.nan, None

        m_strict = m_preunk & is_strict_all[pidx]
        d_strict = float(np.min(dists_m[m_strict])) / 1000.0 if np.any(m_strict) else np.nan
        m_multi = m_preunk & is_multi_all[pidx]
        d_multi = float(np.min(dists_m[m_multi])) / 1000.0 if np.any(m_multi) else np.nan

        # 3. All PAs (2025 snapshot)
        j_all = int(np.argmin(dists_m))
        ok_all = pidx[j_all]
        d_all = float(dists_m[j_all]) / 1000.0
        all_sid = pa_sid[ok_all]
        all_iucn = pa_iucn[ok_all] or None
        all_syr = int(pa_syr[ok_all]) if pa_syr[ok_all] > 0 else np.nan
        all_area = float(pa_area[ok_all])
        n5_all = int(np.sum(dists_m <= 5000.0))

        # 4. Future placebo (strictly after end_year)
        m_fut = c_syr > yr1
        d_fut = float(np.min(dists_m[m_fut])) / 1000.0 if np.any(m_fut) else np.nan

        # 5. Staggered Designation Event History (known status_yr > 0)
        m_int = (dists_m == 0.0) & (c_syr > 0)
        if np.any(m_int):
            idxs = np.flatnonzero(m_int)
            best = idxs[int(np.argmin(c_syr[idxs]))]
            ok_i = pidx[best]
            first_int_yr = int(pa_syr[ok_i])
            first_int_sid = pa_sid[ok_i]
            first_int_iucn = pa_iucn[ok_i] or None
        else:
            first_int_yr, first_int_sid, first_int_iucn = np.nan, np.nan, None

        m_e2 = (dists_m > 0.0) & (dists_m <= 2000.0) & (c_syr > 0)
        first_e2_yr = int(np.min(c_syr[m_e2])) if np.any(m_e2) else np.nan

        m_e5 = (dists_m > 0.0) & (dists_m <= 5000.0) & (c_syr > 0)
        if np.any(m_e5):
            idxs = np.flatnonzero(m_e5)
            # Earliest designation year among 0-5 km PAs (tie-break by closest distance)
            min_yr = int(np.min(c_syr[idxs]))
            tie = idxs[c_syr[idxs] == min_yr]
            best = tie[int(np.argmin(dists_m[tie]))]
            ok_e = pidx[best]
            first_e5_yr = int(pa_syr[ok_e])
            first_e5_sid = pa_sid[ok_e]
            first_e5_iucn = pa_iucn[ok_e] or None
            first_e5_dist = float(dists_m[best]) / 1000.0
        else:
            first_e5_yr, first_e5_sid, first_e5_iucn, first_e5_dist = np.nan, np.nan, None, np.nan

        m_e10 = (dists_m > 5000.0) & (dists_m <= 10000.0) & (c_syr > 0)
        first_e10_yr = int(np.min(c_syr[m_e10])) if np.any(m_e10) else np.nan

        rows.append({
            "plot_id": pid_arr[i],
            "wdpa_cell_cached": True,
            "dist_pa_pre_start_km": d_pre,
            "nearest_pre_wdpaid": pre_sid,
            "nearest_pre_iucn": pre_iucn,
            "nearest_pre_status_yr": pre_syr,
            "nearest_pre_gis_area": pre_area,
            "dist_pa_preunk_start_km": d_preunk,
            "nearest_preunk_wdpaid": preunk_sid,
            "nearest_preunk_iucn": preunk_iucn,
            "dist_pa_strict_pre_km": d_strict,
            "dist_pa_multi_pre_km": d_multi,
            "dist_pa_all_km": d_all,
            "nearest_all_wdpaid": all_sid,
            "nearest_all_iucn": all_iucn,
            "nearest_all_status_yr": all_syr,
            "nearest_all_gis_area": all_area,
            "dist_pa_future_after_end_km": d_fut,
            "first_interior_desig_yr": first_int_yr,
            "first_interior_wdpaid": first_int_sid,
            "first_interior_iucn": first_int_iucn,
            "first_edge_0_2km_desig_yr": first_e2_yr,
            "first_edge_0_5km_desig_yr": first_e5_yr,
            "first_edge_0_5km_wdpaid": first_e5_sid,
            "first_edge_0_5km_iucn": first_e5_iucn,
            "first_edge_0_5km_dist_km": first_e5_dist,
            "first_edge_5_10km_desig_yr": first_e10_yr,
            "n_pa_within_5km_pre": n5_pre,
            "n_pa_within_5km_all": n5_all,
        })
    return rows


def main():
    t0 = time.time()
    meta = pq.read_table(DATA_DIR / "biotime2_plot_meta_env.parquet").to_pandas()
    print(f"Loaded {len(meta):,} BioTIME 2.0 plots across {meta['cell_id'].nunique()} 1-deg cells", flush=True)

    tasks = []
    for cid, grp in meta.groupby("cell_id"):
        tasks.append((
            cid,
            grp["plot_id"].to_numpy(),
            grp["LATITUDE"].to_numpy(dtype=np.float64),
            grp["LONGITUDE"].to_numpy(dtype=np.float64),
            grp["start_year"].to_numpy(dtype=np.int32),
            grp["end_year"].to_numpy(dtype=np.int32),
        ))

    print(f"Dispatching {len(tasks)} cells across 16 CPU processes...", flush=True)
    all_rows = []
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(compute_cell_biotime_wdpa, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            all_rows.extend(fut.result())
            done += 1
            if done % 200 == 0 or done == len(tasks):
                print(f"  Progress: {done}/{len(tasks)} cells ({time.time()-t0:.1f}s)", flush=True)

    wdpa_df = pd.DataFrame(all_rows)
    merged = meta.merge(wdpa_df, on="plot_id", how="left")

    # Classify clean BACI cohorts!
    # 1. Interior switcher: monitored strictly before AND on/after first interior PA designation
    merged["baci_interior_switcher"] = (
        merged["first_interior_desig_yr"].notna()
        & (merged["start_year"] < merged["first_interior_desig_yr"])
        & (merged["end_year"] >= merged["first_interior_desig_yr"])
        & (merged["n_years"] >= 2)
    )
    # 2. Clean 0-5 km Edge switcher: NOT inside any PA during monitoring, no pre-existing <=5km PA at start,
    #    and a new PA is designated 0-5 km away strictly inside [start_year+1, end_year]
    not_inside = merged["first_interior_desig_yr"].isna() | (merged["first_interior_desig_yr"] > merged["end_year"])
    no_pre_5km = merged["dist_pa_preunk_start_km"].isna() | (merged["dist_pa_preunk_start_km"] > 5.0)
    merged["baci_edge_0_5km_clean_switcher"] = (
        not_inside
        & no_pre_5km
        & merged["first_edge_0_5km_desig_yr"].notna()
        & (merged["start_year"] < merged["first_edge_0_5km_desig_yr"])
        & (merged["end_year"] >= merged["first_edge_0_5km_desig_yr"])
        & (merged["n_years"] >= 2)
    )
    merged["baci_edge_0_5km_any_switcher"] = (
        not_inside
        & merged["first_edge_0_5km_desig_yr"].notna()
        & (merged["start_year"] < merged["first_edge_0_5km_desig_yr"])
        & (merged["end_year"] >= merged["first_edge_0_5km_desig_yr"])
        & (merged["n_years"] >= 2)
    )
    merged["baci_never_treated_far"] = (
        merged["wdpa_cell_cached"]
        & (merged["dist_pa_all_km"].isna() | (merged["dist_pa_all_km"] > 25.0))
    )

    out_path = DATA_DIR / "biotime2_plot_meta_env_wdpa.parquet"
    merged.to_parquet(out_path, index=False)
    print(f"SAVED {len(merged):,} BioTIME 2.0 plots with WDPA + BACI cohorts -> {out_path} in {time.time()-t0:.1f}s", flush=True)
    print(f"  WDPA cell coverage: {merged['wdpa_cell_cached'].sum():,} / {len(merged):,} ({100*merged['wdpa_cell_cached'].mean():.2f}%)", flush=True)
    print(f"  BACI Interior Switchers: {merged['baci_interior_switcher'].sum():,} plots across {merged.loc[merged['baci_interior_switcher'], 'STUDY_ID'].nunique()} studies", flush=True)
    print(f"  BACI 0-5km Clean Edge Switchers: {merged['baci_edge_0_5km_clean_switcher'].sum():,} plots across {merged.loc[merged['baci_edge_0_5km_clean_switcher'], 'STUDY_ID'].nunique()} studies", flush=True)
    print(f"  BACI 0-5km Any Edge Switchers: {merged['baci_edge_0_5km_any_switcher'].sum():,} plots across {merged.loc[merged['baci_edge_0_5km_any_switcher'], 'STUDY_ID'].nunique()} studies", flush=True)
    print(f"  BACI Never-Treated >25km Controls: {merged['baci_never_treated_far'].sum():,} plots across {merged.loc[merged['baci_never_treated_far'], 'STUDY_ID'].nunique()} studies", flush=True)

    # Ring distribution (pre-or-unk at start_year, multi-year >=3yr plots)
    m3 = merged[merged["wdpa_cell_cached"] & (merged["n_years"] >= 3)]
    d = m3["dist_pa_preunk_start_km"]
    rings = {
        "Interior (0 km)": int((d == 0).sum()),
        "0-2 km": int(((d > 0) & (d <= 2)).sum()),
        "2-5 km": int(((d > 2) & (d <= 5)).sum()),
        "5-10 km": int(((d > 5) & (d <= 10)).sum()),
        "10-25 km": int(((d > 10) & (d <= 25)).sum()),
        ">25 km": int((d.isna() | (d > 25)).sum()),
    }
    print(f"  Multi-year (>=3 yr, n={len(m3):,}) ring distribution: {rings}", flush=True)


if __name__ == "__main__":
    main()
