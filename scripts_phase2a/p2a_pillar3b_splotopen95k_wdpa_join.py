"""Phase 2A Pillar 3B: 16-Core Vectorized STRtree Local-AEQD WDPA Join for ALL 95,104 Global sPlotOpen Plots.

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


def compute_cell_splot_wdpa(args):
    cell_id, oid_arr, lat_arr, lon_arr, yr_arr = args
    cache_path = find_cell_path(cell_id)
    n_pts = len(oid_arr)

    def _empty_row(i, has_cell):
        return {
            "PlotObservationID": int(oid_arr[i]),
            "wdpa_cell_cached": has_cell,
            "dist_pa_pre_km": np.nan,
            "nearest_pre_wdpaid": np.nan,
            "nearest_pre_iucn": None,
            "nearest_pre_status_yr": np.nan,
            "nearest_pre_gis_area": np.nan,
            "dist_pa_preunk_km": np.nan,
            "nearest_preunk_wdpaid": np.nan,
            "nearest_preunk_iucn": None,
            "dist_pa_strict_pre_km": np.nan,
            "dist_pa_multi_pre_km": np.nan,
            "dist_pa_all_km": np.nan,
            "dist_pa_future_placebo_km": np.nan,
            "n_pa_within_5km_pre": 0,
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
        syr_val = int(yr_arr[i]) if not np.isnan(yr_arr[i]) else 2005

        m_pre = (c_syr > 0) & (c_syr <= syr_val)
        if np.any(m_pre):
            sub_d = dists_m[m_pre]
            j = int(np.argmin(sub_d))
            ok = pidx[np.flatnonzero(m_pre)[j]]
            d_pre = float(sub_d[j]) / 1000.0
            pre_sid, pre_iucn, pre_syr, pre_area = pa_sid[ok], (pa_iucn[ok] or None), int(pa_syr[ok]), float(pa_area[ok])
            n5_pre = int(np.sum(sub_d <= 5000.0))
        else:
            d_pre, pre_sid, pre_iucn, pre_syr, pre_area, n5_pre = np.nan, np.nan, None, np.nan, np.nan, 0

        m_preunk = (c_syr == 0) | (c_syr <= syr_val)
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

        d_all = float(np.min(dists_m)) / 1000.0
        m_fut = (c_syr > syr_val) if not np.isnan(yr_arr[i]) else np.zeros(len(c_syr), dtype=bool)
        d_fut = float(np.min(dists_m[m_fut])) / 1000.0 if np.any(m_fut) else np.nan

        rows.append({
            "PlotObservationID": int(oid_arr[i]),
            "wdpa_cell_cached": True,
            "dist_pa_pre_km": d_pre,
            "nearest_pre_wdpaid": pre_sid,
            "nearest_pre_iucn": pre_iucn,
            "nearest_pre_status_yr": pre_syr,
            "nearest_pre_gis_area": pre_area,
            "dist_pa_preunk_km": d_preunk,
            "nearest_preunk_wdpaid": preunk_sid,
            "nearest_preunk_iucn": preunk_iucn,
            "dist_pa_strict_pre_km": d_strict,
            "dist_pa_multi_pre_km": d_multi,
            "dist_pa_all_km": d_all,
            "dist_pa_future_placebo_km": d_fut,
            "n_pa_within_5km_pre": n5_pre,
        })
    return rows


def main():
    t0 = time.time()
    panel = pq.read_table(DATA_DIR / "splotopen95k_env_biodiv_alien.parquet").to_pandas()
    print(f"Loaded {len(panel):,} sPlotOpen plots across {panel['cell_id'].nunique()} 1-deg cells", flush=True)

    tasks = []
    for cid, grp in panel.groupby("cell_id"):
        tasks.append((
            cid,
            grp["PlotObservationID"].to_numpy(dtype=np.int64),
            grp["Latitude"].to_numpy(dtype=np.float64),
            grp["Longitude"].to_numpy(dtype=np.float64),
            grp["Plot_year"].to_numpy(dtype=np.float64),
        ))

    print(f"Dispatching {len(tasks)} cells across 16 CPU processes...", flush=True)
    all_rows = []
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(compute_cell_splot_wdpa, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            all_rows.extend(fut.result())
            done += 1
            if done % 300 == 0 or done == len(tasks):
                print(f"  Progress: {done}/{len(tasks)} cells ({time.time()-t0:.1f}s)", flush=True)

    wdpa_df = pd.DataFrame(all_rows)
    merged = panel.merge(wdpa_df, on="PlotObservationID", how="left")

    # Assign standard concentric rings on dist_pa_preunk_km
    def _ring(s):
        return np.select(
            [s == 0.0, (s > 0.0) & (s <= 2.0), (s > 2.0) & (s <= 5.0), (s > 5.0) & (s <= 10.0), (s > 10.0) & (s <= 25.0)],
            ["Interior", "0-2km", "2-5km", "5-10km", "10-25km"],
            default=">25km",
        )

    merged["ring_preunk"] = _ring(merged["dist_pa_preunk_km"])
    merged["ring_pre_strict_dated"] = _ring(merged["dist_pa_pre_km"])
    merged["ring_strict_iucn"] = _ring(merged["dist_pa_strict_pre_km"])
    merged["ring_multi_iucn"] = _ring(merged["dist_pa_multi_pre_km"])
    merged["ring_all"] = _ring(merged["dist_pa_all_km"])

    out_path = DATA_DIR / "splotopen95k_global_panel.parquet"
    merged.to_parquet(out_path, index=False)
    print(f"SAVED {len(merged):,} global sPlotOpen plots -> {out_path} in {time.time()-t0:.1f}s", flush=True)
    print(f"  WDPA cell coverage: {merged['wdpa_cell_cached'].sum():,} / {len(merged):,} ({100*merged['wdpa_cell_cached'].mean():.2f}%)", flush=True)
    fine = merged[merged["wdpa_cell_cached"] & (merged["Location_uncertainty"].isna() | (merged["Location_uncertainty"] <= 1000))]
    print(f"  Fine-resolution (<=1km) cached plots: {len(fine):,}", flush=True)
    print("  Ring distribution (preunk, <=1km):", fine["ring_preunk"].value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()
