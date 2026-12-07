"""Step 3E: Independent Second Global Validation Cohort — sPlotOpen (18,358 fine-location global vegetation
plots across 62 GIVD datasets falling inside our 916 cached UNEP-WCMC WDPA cells).
Computes exact local-AEQD WDPA distances, EarthEnv 1-km Tree/Vegetation cover (B1), Mu2022 HFP & Li2020 NTL,
plant richness (B2), global PA-blind Range-Size Rarity & TRY functional dispersion/ruderalization (B3),
and within-dataset plant compositional uniqueness LCBD (B4). Zero synthetic data; zero extra HTTP calls."""
import concurrent.futures
import glob
import gzip
import json
import os
import sys
from pathlib import Path
import pyarrow.parquet as _pq  # load before osgeo.gdal to avoid Windows DLL conflict
if os.name == "nt" and (Path(sys.prefix) / "Library/bin/gdal.dll").exists():
    _lib = Path(sys.prefix) / "Library"
    os.environ["PATH"] = str(_lib / "bin") + os.pathsep + os.environ["PATH"]
    _dll_dir = os.add_dll_directory(str(_lib / "bin"))
    os.environ["PROJ_DATA"] = str(_lib / "share/proj")
    os.environ["GDAL_DATA"] = str(_lib / "share/gdal")
    from osgeo import gdal
import time
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from shapely.geometry import shape

warnings.filterwarnings("ignore")

CACHE = str(Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache"))
SPLOT_DIR = os.path.join(CACHE, "splotopen", "unpacked")
WDPA_DIR = os.path.join(CACHE, "wdpa_predicts_cells")
PROJ = str(Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1]))
OUT_PARQUET = os.path.join(PROJ, "data_processed", "splotopen_validation_panel.parquet")


def sample_raster(tif_path, lons, lats, lo=None, hi=None):
    with rasterio.open(tif_path) as src:
        crs = src.crs
        if crs is not None and crs.to_epsg() != 4326:
            tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
            xs, ys = tr.transform(lons, lats)
        else:
            xs, ys = lons, lats
        vals = np.fromiter((v[0] for v in src.sample(zip(xs, ys))), dtype=np.float64, count=len(lons))
        nd = src.nodata
        if nd is not None and not np.isnan(nd):
            vals[vals == nd] = np.nan
        if lo is not None:
            vals[vals < lo] = np.nan
        if hi is not None:
            vals[vals > hi] = np.nan
        return vals


def wdpa_cell_worker(args):
    cell_id, pid_arr, lat_arr, lon_arr, syr_arr = args
    cache_path = os.path.join(WDPA_DIR, f"cell_{cell_id}.json.gz")
    clat = float(np.mean(lat_arr))
    clon = float(np.mean(lon_arr))
    aeqd = f"+proj=aeqd +lat_0={clat:.6f} +lon_0={clon:.6f} +datum=WGS84 +units=m +no_defs"
    pts_geoms = gpd.GeoSeries(shapely.points(lon_arr, lat_arr), crs="EPSG:4326").to_crs(aeqd).to_numpy()

    polys_geom, pa_syr, pa_iucn = [], [], []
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
                pa_syr.append(int(p.get("status_yr") or 0))
                pa_iucn.append(p.get("iucn_cat") or "")
            except Exception:
                continue

    n_pts = len(pid_arr)
    if not polys_geom:
        return [(pid_arr[i], np.nan, np.nan, np.nan) for i in range(n_pts)]

    pa_geoms = gpd.GeoSeries(polys_geom, crs="EPSG:4326").to_crs(aeqd).to_numpy()
    pa_syr = np.array(pa_syr, dtype=np.int32)
    tree = shapely.STRtree(pa_geoms)
    pt_i, poly_i = tree.query(pts_geoms, predicate="dwithin", distance=36000.0)
    if len(pt_i) > 0:
        cd = shapely.distance(pts_geoms[pt_i], pa_geoms[poly_i])
        order = np.argsort(pt_i, kind="mergesort")
        pt_i, poly_i, cd = pt_i[order], poly_i[order], cd[order]
        starts = np.searchsorted(pt_i, np.arange(n_pts), side="left")
        ends = np.searchsorted(pt_i, np.arange(n_pts), side="right")
    else:
        starts = np.zeros(n_pts, dtype=np.int64)
        ends = np.zeros(n_pts, dtype=np.int64)
        cd = np.empty(0, dtype=np.float64)

    out = []
    for i in range(n_pts):
        s0, s1 = starts[i], ends[i]
        if s0 == s1:
            out.append((pid_arr[i], np.nan, np.nan, np.nan))
            continue
        pidx = poly_i[s0:s1]
        dists = cd[s0:s1]
        c_syr = pa_syr[pidx]
        syr_v = int(syr_arr[i]) if not np.isnan(syr_arr[i]) else 2005
        m_pre = (c_syr > 0) & (c_syr <= syr_v)
        m_preunk = (c_syr == 0) | (c_syr <= syr_v)
        m_fut = c_syr > syr_v
        d_pre = float(np.min(dists[m_pre])) / 1000.0 if np.any(m_pre) else np.nan
        d_preunk = float(np.min(dists[m_preunk])) / 1000.0 if np.any(m_preunk) else np.nan
        d_fut = float(np.min(dists[m_fut])) / 1000.0 if np.any(m_fut) else np.nan
        out.append((pid_arr[i], d_pre, d_preunk, d_fut))
    return out


def main():
    t0 = time.time()
    wdpa_cells = set(
        os.path.basename(p).replace("cell_", "").replace(".json.gz", "")
        for p in glob.glob(os.path.join(WDPA_DIR, "cell_*.json.gz"))
    )
    print(f"Loading sPlotOpen header & CWM/CWV (95,104 global plots)...", flush=True)
    hdr_cols = [
        "PlotObservationID", "GIVD_ID", "Continent", "Country", "Biome", "Date_of_recording",
        "Latitude", "Longitude", "Location_uncertainty", "Releve_area", "Elevation",
        "is_forest", "Naturalness", "Cover_total", "Cover_tree_layer", "Cover_herb_layer",
        "SoilClim_PC1", "SoilClim_PC2",
    ]
    hdr = pd.read_csv(os.path.join(SPLOT_DIR, "sPlotOpen_header(3).txt"), sep="\t", usecols=hdr_cols, low_memory=False)
    hdr = hdr.dropna(subset=["Latitude", "Longitude"]).copy()
    hdr["cell_id"] = np.floor(hdr["Longitude"]).astype(int).astype(str) + "_" + np.floor(hdr["Latitude"]).astype(int).astype(str)
    hdr["Sample_year"] = pd.to_datetime(hdr["Date_of_recording"], errors="coerce").dt.year.astype(float)

    # Compute GLOBAL PA-blind species 1x1-deg range size across ALL 95,104 sPlotOpen plots!
    print("Computing global PA-blind plant species range-size rarity across ALL 95,104 plots...", flush=True)
    dt = pd.read_csv(os.path.join(SPLOT_DIR, "sPlotOpen_DT(2).txt"), sep="\t", usecols=["PlotObservationID", "Species", "Relative_cover"], low_memory=False, encoding="latin1")
    dt = dt.dropna(subset=["Species"])
    dt = dt[dt["Relative_cover"].fillna(0) > 0].copy()
    plot_cell = hdr.set_index("PlotObservationID")["cell_id"]
    dt["cell_id"] = dt["PlotObservationID"].map(plot_cell)
    sp_cells = dt.dropna(subset=["cell_id"]).groupby("Species")["cell_id"].nunique()
    dt["n_cells_1deg"] = dt["Species"].map(sp_cells).astype(np.float64)
    dt["inv_range"] = 1.0 / dt["n_cells_1deg"]
    dt["is_narrow"] = (dt["n_cells_1deg"] <= 2).astype(np.float64)
    dt["is_widespread"] = (dt["n_cells_1deg"] >= 20).astype(np.float64)

    # Filter focal plots inside cached WDPA cells with Location_uncertainty <= 1000 m
    fine_mask = hdr["cell_id"].isin(wdpa_cells) & (hdr["Location_uncertainty"].isna() | (hdr["Location_uncertainty"] <= 1000))
    sub = hdr.loc[fine_mask].copy()
    focal_ids = set(sub["PlotObservationID"].values)
    print(f"Focal sPlotOpen plots (in cached WDPA cells, loc_unc<=1km): {len(sub)} across {sub['GIVD_ID'].nunique()} GIVD datasets", flush=True)

    # Aggregate B2 & B3 plant RSR metrics for focal plots
    dt_sub = dt[dt["PlotObservationID"].isin(focal_ids)].copy()
    dt_sub["w_inv_range"] = dt_sub["Relative_cover"] * dt_sub["inv_range"]
    dt_sub["w_narrow"] = dt_sub["Relative_cover"] * dt_sub["is_narrow"]
    dt_sub["w_widespread"] = dt_sub["Relative_cover"] * dt_sub["is_widespread"]

    agg = dt_sub.groupby("PlotObservationID").agg(
        plant_richness=("Species", "nunique"),
        rsr_mean=("inv_range", "mean"),
        narrow_sp_share=("is_narrow", "mean"),
        widespread_sp_share=("is_widespread", "mean"),
        sum_cov=("Relative_cover", "sum"),
        sum_w_rsr=("w_inv_range", "sum"),
        sum_w_narrow=("w_narrow", "sum"),
        sum_w_widespread=("w_widespread", "sum"),
    ).reset_index()
    agg["rsr_cover_w"] = agg["sum_w_rsr"] / agg["sum_cov"].replace(0, np.nan)
    agg["narrow_cover_share"] = agg["sum_w_narrow"] / agg["sum_cov"].replace(0, np.nan)
    agg["widespread_cover_share"] = agg["sum_w_widespread"] / agg["sum_cov"].replace(0, np.nan)
    agg["log_plant_richness"] = np.log1p(agg["plant_richness"])
    sub = sub.merge(agg.drop(columns=["sum_cov", "sum_w_rsr", "sum_w_narrow", "sum_w_widespread"]), on="PlotObservationID", how="left")

    # Merge TRY CWM & CWV functional traits (SLA, PlantHeight, SeedMass, LDMC, StemDens)
    cwm_cols = [
        "PlotObservationID", "Species_richness", "TraitCoverage_cover",
        "SLA_CWM", "PlantHeight_CWM", "SeedMass_CWM", "LDMC_CWM", "StemDens_CWM",
        "SLA_CWV", "PlantHeight_CWV", "SeedMass_CWV", "LDMC_CWV",
    ]
    cwm = pd.read_csv(os.path.join(SPLOT_DIR, "sPlotOpen_CWM_CWV(2).txt"), sep="\t", usecols=cwm_cols, low_memory=False)
    sub = sub.merge(cwm, on="PlotObservationID", how="left")

    # Compute within-GIVD_ID Hellinger LCBD (B4 compositional uniqueness)
    print("Computing within-GIVD_ID Hellinger LCBD for focal plots...", flush=True)
    dt_sub = dt_sub.merge(sub[["PlotObservationID", "GIVD_ID"]], on="PlotObservationID", how="inner")
    lcbd_rows = []
    for gid, gdt in dt_sub.groupby("GIVD_ID"):
        pids, p_inv = np.unique(gdt["PlotObservationID"].values, return_inverse=True)
        sps, s_inv = np.unique(gdt["Species"].values, return_inverse=True)
        n_p, n_s = len(pids), len(sps)
        if n_p < 4 or n_s < 2:
            continue
        from scipy.sparse import csr_matrix
        mat = csr_matrix((gdt["Relative_cover"].values.astype(np.float64), (p_inv, s_inv)), shape=(n_p, n_s))
        row_sums = np.asarray(mat.sum(axis=1)).ravel()
        valid = row_sums > 0
        if valid.sum() < 4:
            continue
        mat = mat[valid]
        pids = pids[valid]
        rs = row_sums[valid]
        # Hellinger transform: sqrt(p_ij / row_sum_i)
        mat_h = mat.multiply(1.0 / rs[:, None]).sqrt()
        col_means = np.asarray(mat_h.mean(axis=0)).ravel()
        # ||x_i - mu||^2 = ||x_i||^2 - 2 x_i.mu + ||mu||^2; for Hellinger ||x_i||^2 = 1!
        mu_norm2 = float(np.dot(col_means, col_means))
        dot_x_mu = np.asarray(mat_h.dot(col_means)).ravel()
        ss_i = np.maximum(0.0, 1.0 - 2.0 * dot_x_mu + mu_norm2)
        ss_tot = float(ss_i.sum())
        if ss_tot > 0:
            lcbd_ratio = (ss_i / ss_tot) * len(pids)
            for pid_v, lr in zip(pids, lcbd_ratio):
                lcbd_rows.append((pid_v, float(lr)))
    sub = sub.merge(pd.DataFrame(lcbd_rows, columns=["PlotObservationID", "lcbd_ratio"]), on="PlotObservationID", how="left")

    # WDPA distances using 16-core STRtree on cached cells
    print("Computing exact local-AEQD WDPA distances for sPlotOpen focal plots...", flush=True)
    tasks = []
    for cid, grp in sub.groupby("cell_id"):
        tasks.append((
            cid,
            grp["PlotObservationID"].to_numpy(),
            grp["Latitude"].to_numpy(dtype=np.float64),
            grp["Longitude"].to_numpy(dtype=np.float64),
            grp["Sample_year"].to_numpy(dtype=np.float64),
        ))
    w_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        for res in ex.map(wdpa_cell_worker, tasks):
            w_rows.extend(res)
    wdf = pd.DataFrame(w_rows, columns=["PlotObservationID", "dist_pa_pre_km", "dist_pa_pre_or_unk_km", "dist_pa_future_placebo_km"])
    sub = sub.merge(wdf, on="PlotObservationID", how="left")

    # Extract EarthEnv 1-km Tree/Vegetation Cover + Mu2022 HFP (2000 & 2010 & 2020) + Li2020 NTL (2010)
    print("Extracting EarthEnv 1-km Tree Cover & Mu2022 HFP / Li2020 NTL for sPlotOpen plots...", flush=True)
    lons = sub["Longitude"].to_numpy(dtype=np.float64)
    lats = sub["Latitude"].to_numpy(dtype=np.float64)
    ee = {}
    for c in [1, 2, 3, 4, 5, 6, 7, 9]:
        ee[c] = sample_raster(os.path.join(CACHE, "earthenv", f"consensus_full_class_{c}.tif"), lons, lats, lo=0, hi=100)
    sub["earthenv_tree_cover_pct"] = ee[1] + ee[2] + ee[3] + ee[4]
    sub["earthenv_nat_veg_pct"] = sub["earthenv_tree_cover_pct"] + ee[5] + ee[6]
    sub["earthenv_cropland_pct"] = ee[7]
    sub["earthenv_urban_pct"] = ee[9]

    # Sample unpacked HFP if already unpacked by Step 3D, else use zipfile
    hfp_unpacked = glob.glob(os.path.join(CACHE, "hfp", "unpacked", "*.tif"))
    for yr in [2000, 2010, 2020]:
        cands = [p for p in hfp_unpacked if str(yr) in os.path.basename(p)]
        if cands:
            sub[f"hfp_{yr}"] = sample_raster(cands[0], lons, lats, lo=0, hi=50)
    if "hfp_2000" in sub.columns and "hfp_2020" in sub.columns:
        sub["delta_hfp_2000_2020"] = sub["hfp_2020"] - sub["hfp_2000"]
    ntl10 = glob.glob(os.path.join(CACHE, "ntl", "*_2010_*.tif"))
    if ntl10:
        sub["ntl_2010"] = sample_raster(ntl10[0], lons, lats, lo=0, hi=63)

    sub.to_parquet(OUT_PARQUET, index=False)
    print(f"SAVED {len(sub)} sPlotOpen validation plots -> {OUT_PARQUET} in {time.time()-t0:.1f}s", flush=True)
    s = sub["dist_pa_pre_or_unk_km"]
    bins = {
        "Interior (0 km)": int((s == 0).sum()),
        "0-2 km": int(((s > 0) & (s <= 2)).sum()),
        "2-5 km": int(((s > 2) & (s <= 5)).sum()),
        "5-10 km": int(((s > 5) & (s <= 10)).sum()),
        "10-25 km": int(((s > 10) & (s <= 25)).sum()),
        ">25 km / Unprotected": int((s.isna() | (s > 25)).sum()),
    }
    print("sPlotOpen Ring distribution [dist_pa_pre_or_unk_km]:", bins, flush=True)


if __name__ == "__main__":
    main()
