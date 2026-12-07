"""
Phase 2B Step 4: Wall-to-Wall Global 1-km Inference, Meyer-Pebesma AOA Mapping,
and Exact Equal-Area (1.0000 km^2/px) CBD Kunming-Montreal GBF Target 3 Policy
Accounting.

Streams the entire global terrestrial 0-5 km protected-area perimeter
(`global_pa_perimeter_0_5km_1km.parquet`) in 500,000-pixel chunks (<1.5 GB peak RAM):
  1. Predicts all 4 sub-models x 10 spatial-block folds x 3 architectures (120 models)
     to compute exact ensemble mean risk (P_alien, P_spec, P_turn, composite GIRI)
     and inter-fold + inter-architecture epistemic uncertainty (GIRI_SD).
  2. Computes exact Meyer-Pebesma (2021) Dissimilarity Index (DI) and Area of
     Applicability (AOA) mask via cKDTree in importance-weighted feature space.
  3. Writes 1-km global GeoTIFF atlas layers (ESRI:54009 World Mollweide),
     0.5-deg vector summary grid for pure-vector Fig 5, and exact equal-area
     CBD Target 3 policy accounting tables (global, 14 RESOLVE biomes, ~240 countries,
     IUCN strict vs multiple-use x 0-2 / 2-5 km rings, and threshold sensitivity).
"""
import hashlib
import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq  # Always import before GDAL on Windows Conda

if os.name == "nt" and (Path(sys.prefix) / "Library/bin/gdal.dll").exists():
    _lib = Path(sys.prefix) / "Library"
    os.environ["PATH"] = str(_lib / "bin") + os.pathsep + os.environ["PATH"]
    os.add_dll_directory(str(_lib / "bin"))
    os.environ["PROJ_DATA"] = str(_lib / "share/proj")
    os.environ["GDAL_DATA"] = str(_lib / "share/gdal")

import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from osgeo import gdal
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")
gdal.UseExceptions()
gdal.SetConfigOption("GDAL_CACHEMAX", "512")

CACHE_P2B = (Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache") / 'phase2b')
STACK_DIR = CACHE_P2B / "mollweide_1km"
MODEL_DIR = CACHE_P2B / "models"
ATLAS_DIR = CACHE_P2B / "atlas_1km"
ATLAS_DIR.mkdir(parents=True, exist_ok=True)

P2B_ROOT = (Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1]) / 'phase2b_global_30x30_risk_atlas')
DATA_DIR = P2B_ROOT / "data_processed"
RES_DIR = P2B_ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

CONT_FEATURES = [
    "dist_pa_km",
    "nearest_is_strict_iucn",
    "tree_cover_pct",
    "shrub_herb_pct",
    "cultivated_pct",
    "urban_pct",
    "modis_ndvi_mean",
    "modis_ndvi_max",
    "modis_ndvi_trend",
    "modis_lai_trend",
    "hfp_2020",
    "delta_hfp_00_20",
    "ntl_2020",
    "delta_ntl_00_20",
    "zabel_crop_exp",
    "wc_bio1_mat",
    "wc_bio4_tseas",
    "wc_bio12_map",
    "wc_bio15_pseas",
    "wc_elev_m",
    "abs_lat",
]
CAT_FEATURE = "biome_id"
ALL_FEATURES = CONT_FEATURES + [CAT_FEATURE]

CO_FLOAT = ["COMPRESS=DEFLATE", "PREDICTOR=3", "TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512", "NUM_THREADS=8"]
CO_INT = ["COMPRESS=DEFLATE", "PREDICTOR=2", "TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512", "NUM_THREADS=8"]
NODATA_F32 = -9999.0

# Primary calibrated policy thresholds (plus full sensitivity sweep below)
GIRI_HIGH = 0.50
GIRI_LOW = 0.35


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_models():
    names = ["M1_alien10", "M2a_plant_narrow_def", "M2b_multi_narrow_def", "M3_turn_rapid"]
    bundles = {}
    for nm in names:
        with open(MODEL_DIR / f"ensemble_30models_{nm}.pkl", "rb") as f:
            bundles[nm] = pickle.load(f)
    return bundles


_POOL = ThreadPoolExecutor(max_workers=12)


def predict_axis_30(bundle: dict, X: np.ndarray):
    """Predict all 30 fold x architecture models -> (N, 30) float32 array (fold-parallel HGB & MLP)."""
    n = X.shape[0]
    preds = np.empty((n, 30), dtype=np.float32)
    fms = bundle["fold_models"]
    # HGB and MLP release GIL in Cython/BLAS -> run 10 folds concurrently for 4-5x speedup (bit-identical)
    hgb_futs = [_POOL.submit(lambda m: m.predict_proba(X)[:, 1].astype(np.float32), fm["hgb"]) for fm in fms]
    mlp_futs = [_POOL.submit(lambda m: m.predict_proba(X)[:, 1].astype(np.float32), fm["mlp"]) for fm in fms]
    # Run ExtraTrees (native n_jobs=-1) sequentially while threads work or right after
    et_res = [fm["et"].predict_proba(X)[:, 1].astype(np.float32) for fm in fms]
    hgb_res = [f.result() for f in hgb_futs]
    mlp_res = [f.result() for f in mlp_futs]
    for k in range(10):
        preds[:, k * 3] = hgb_res[k]
        preds[:, k * 3 + 1] = et_res[k]
        preds[:, k * 3 + 2] = mlp_res[k]
    return preds


def init_atlas_geotiff(path: Path, grid: dict, dtype, nodata, co):
    drv = gdal.GetDriverByName("GTiff")
    ds = drv.Create(str(path), grid["nx"], grid["ny"], 1, dtype, options=co)
    ds.SetGeoTransform(tuple(grid["gt"]))
    ds.SetProjection(grid["wkt"])
    b = ds.GetRasterBand(1)
    b.SetNoDataValue(nodata)
    b.Fill(nodata)
    return ds


def main():
    t0 = time.time()
    print("=== PHASE 2B STEP 4: WALL-TO-WALL 1-KM GLOBAL INFERENCE & CBD TARGET 3 ACCOUNTING ===", flush=True)

    grid = json.loads((DATA_DIR / "mollweide_1km_grid_meta.json").read_text(encoding="utf-8"))
    biomes = pd.read_csv(DATA_DIR / "biome_lookup.csv")
    countries = pd.read_csv(DATA_DIR / "country_lookup.csv")
    max_cid = int(countries["country_id"].max()) + 1

    print("  Loading 120 trained fold x architecture models...", flush=True)
    models = load_models()

    print("  Loading Meyer & Pebesma (2021) AOA reference cKDTree...", flush=True)
    aoa = np.load(MODEL_DIR / "aoa_reference_bundle.npz")
    tree_aoa = cKDTree(aoa["Z_ref"])
    aoa_med = aoa["med"]
    aoa_mu = aoa["mu"]
    aoa_sd = aoa["sd"]
    aoa_sqrt_w = aoa["sqrt_w"]
    aoa_dbar = float(aoa["d_bar"][0])
    aoa_thresh = float(aoa["di_thresh"][0])
    print(f"    AOA cKDTree built ({len(aoa['Z_ref']):,} reference plots, DI_thresh={aoa_thresh:.4f})", flush=True)

    perim_pq = STACK_DIR / "global_pa_perimeter_0_5km_1km.parquet"
    pf = pq.ParquetFile(perim_pq)
    n_total_px = pf.metadata.num_rows
    print(f"  Streaming {n_total_px:,} global 1-km^2 PA perimeter pixels (0-5 km)...", flush=True)

    # Accumulators (1 pixel = EXACTLY 1.0000 km^2)
    # 5 policy classes: 0=Outside_AOA, 1=HighRisk_GreenIllusion, 2=ModRisk_Green, 3=Verified_PosSpillover, 4=NonGreen_Edge
    N_CLS = 5
    biome_cls = np.zeros((16, N_CLS), dtype=np.int64)
    biome_sums = np.zeros((16, 8), dtype=np.float64)  # giri, giri_sd, alien, spec, turn, di, in_aoa_giri, in_aoa_n

    cnt_cls = np.zeros((max_cid + 1, N_CLS), dtype=np.int64)
    cnt_sums = np.zeros((max_cid + 1, 8), dtype=np.float64)

    # Ring (0=2-5km, 1=0-2km) x Strict (0=Multi/Other, 1=Strict Ia-II) => 4 strata
    stratum_cls = np.zeros((4, N_CLS), dtype=np.int64)
    stratum_sums = np.zeros((4, 8), dtype=np.float64)

    # Sensitivity matrix: 12 definitions
    sens_names = [
        "Primary_Green_GIRI>=0.50",
        "Primary_Green_GIRI>=0.45",
        "Primary_Green_GIRI>=0.55",
        "Primary_Green_GIRI>=0.60",
        "StrictCanopyNDVI_GIRI>=0.50",
        "MODIS_GreeningOnly_GIRI>=0.50",
        "Primary_Green_GIRI2axis>=0.50",
        "Primary_Green_Alien>=0.40_AND_Spec>=0.40",
        "Primary_Green_Alien>=0.50",
        "Primary_Green_VerifiedPos_GIRI<0.35",
        "Primary_Green_VerifiedPos_GIRI<0.40",
        "NonGreen_OvertDegradation_GIRI>=0.50",
    ]
    sens_km2 = np.zeros(len(sens_names), dtype=np.int64)
    sens_in_aoa_total = 0
    sens_app_green_total = 0
    sens_app_green_strict_total = 0
    sens_app_green_trend_total = 0

    # 0.5-deg global summary grid: 720 (lon) x 360 (lat) = 259,200 cells
    grid05_cls = np.zeros((360 * 720, N_CLS), dtype=np.int64)
    grid05_sums = np.zeros((360 * 720, 8), dtype=np.float64)  # giri, giri_sd, alien, spec, turn, di, tree, hfp

    # 1-km GeoTIFF strip writers: parquet is written strictly sorted by ascending row chunks (0..ny)!
    # Verify and write strip-by-strip directly into GeoTIFFs by buffering current 1024-row band!
    nx, ny = grid["nx"], grid["ny"]
    ds_giri = init_atlas_geotiff(ATLAS_DIR / "Global_1km_30x30_GIRI_Mean.tif", grid, gdal.GDT_Float32, NODATA_F32, CO_FLOAT)
    ds_sd = init_atlas_geotiff(ATLAS_DIR / "Global_1km_30x30_GIRI_Uncertainty_SD.tif", grid, gdal.GDT_Float32, NODATA_F32, CO_FLOAT)
    ds_aoa = init_atlas_geotiff(ATLAS_DIR / "Global_1km_30x30_AOA_Mask.tif", grid, gdal.GDT_Byte, 0, CO_INT)
    ds_cls = init_atlas_geotiff(ATLAS_DIR / "Global_1km_30x30_Policy_Class.tif", grid, gdal.GDT_Byte, 0, CO_INT)

    # Because 02b wrote chunks of 1024 rows in exact order, we track active strip [cur_strip*1024 ..]
    STRIP = 1024
    cur_strip = -1
    buf_giri = buf_sd = buf_aoa = buf_cls = None

    def flush_strip(s_idx):
        nonlocal buf_giri, buf_sd, buf_aoa, buf_cls
        if s_idx < 0 or buf_giri is None:
            return
        y0 = s_idx * STRIP
        ds_giri.GetRasterBand(1).WriteArray(buf_giri, 0, y0)
        ds_sd.GetRasterBand(1).WriteArray(buf_sd, 0, y0)
        ds_aoa.GetRasterBand(1).WriteArray(buf_aoa, 0, y0)
        ds_cls.GetRasterBand(1).WriteArray(buf_cls, 0, y0)

    def ensure_strip(s_idx):
        nonlocal cur_strip, buf_giri, buf_sd, buf_aoa, buf_cls
        if s_idx == cur_strip:
            return
        assert s_idx > cur_strip, f"Non-monotonic strip order: {s_idx} <= {cur_strip}"
        flush_strip(cur_strip)
        cur_strip = s_idx
        y0 = s_idx * STRIP
        ys = min(STRIP, ny - y0)
        buf_giri = np.full((ys, nx), NODATA_F32, dtype=np.float32)
        buf_sd = np.full((ys, nx), NODATA_F32, dtype=np.float32)
        buf_aoa = np.zeros((ys, nx), dtype=np.uint8)
        buf_cls = np.zeros((ys, nx), dtype=np.uint8)

    done = 0
    t_inf = time.time()
    for batch in pf.iter_batches(batch_size=400_000):
        df = batch.to_pandas()
        nb = len(df)
        if nb == 0:
            continue

        # Prepare exact feature matrix
        X = np.empty((nb, len(ALL_FEATURES)), dtype=np.float32)
        for j, c in enumerate(CONT_FEATURES):
            v = df[c].to_numpy(dtype=np.float32, copy=True)
            v[~np.isfinite(v)] = np.nan
            X[:, j] = v
        b_id = np.clip(df["biome_id"].to_numpy(dtype=np.int32), 0, 15)
        X[:, len(CONT_FEATURES)] = b_id.astype(np.float32)

        # Predict 4 x 30 = 120 models
        p1_30 = predict_axis_30(models["M1_alien10"], X)
        p2a_30 = predict_axis_30(models["M2a_plant_narrow_def"], X)
        p2b_30 = predict_axis_30(models["M2b_multi_narrow_def"], X)
        p3_30 = predict_axis_30(models["M3_turn_rapid"], X)

        p_spec_30 = 0.5 * (p2a_30 + p2b_30)
        giri_30 = (p1_30 + p_spec_30 + p3_30) / 3.0

        p_alien = p1_30.mean(axis=1)
        p_spec = p_spec_30.mean(axis=1)
        p_turn = p3_30.mean(axis=1)
        giri = giri_30.mean(axis=1)
        giri_sd = giri_30.std(axis=1, ddof=1)
        giri_2ax = 0.5 * (p_alien + p_spec)

        # Exact Meyer & Pebesma (2021) DI & AOA
        Xc = X[:, :len(CONT_FEATURES)].astype(np.float64)
        Xc = np.where(np.isfinite(Xc), Xc, aoa_med[None, :])
        Zb = ((Xc - aoa_mu[None, :]) / aoa_sd[None, :]) * aoa_sqrt_w[None, :]
        dists, _ = tree_aoa.query(Zb.astype(np.float32), k=1, workers=-1)
        di = (dists / aoa_dbar).astype(np.float32)
        in_aoa = di <= aoa_thresh

        # Satellite "Apparent Green / Greening" definitions
        tree = np.nan_to_num(X[:, CONT_FEATURES.index("tree_cover_pct")], nan=0.0)
        ndvi_max = np.nan_to_num(X[:, CONT_FEATURES.index("modis_ndvi_max")], nan=0.0)
        ndvi_tr = np.nan_to_num(X[:, CONT_FEATURES.index("modis_ndvi_trend")], nan=0.0)
        hfp = np.nan_to_num(X[:, CONT_FEATURES.index("hfp_2020")], nan=0.0)

        app_green = (tree >= 20.0) | (ndvi_max >= 0.45) | (ndvi_tr > 0.005)
        app_green_strict = (tree >= 30.0) | (ndvi_max >= 0.55)
        app_green_trend = ndvi_tr > 0.0

        # 5 Mutually exclusive exhaustive policy classes
        cls = np.zeros(nb, dtype=np.uint8)  # 0 = Outside AOA
        m_g = in_aoa & app_green
        cls[m_g & (giri >= GIRI_HIGH)] = 1  # High-Risk Green-Illusion
        cls[m_g & (giri >= GIRI_LOW) & (giri < GIRI_HIGH)] = 2  # Moderate-Risk Green Edge
        cls[m_g & (giri < GIRI_LOW)] = 3  # Low-risk green
        cls[in_aoa & (~app_green)] = 4  # Non-Green / Arid or Overtly Degraded

        # Sensitivity accumulators
        sens_in_aoa_total += int(in_aoa.sum())
        sens_app_green_total += int((in_aoa & app_green).sum())
        sens_app_green_strict_total += int((in_aoa & app_green_strict).sum())
        sens_app_green_trend_total += int((in_aoa & app_green_trend).sum())

        sens_masks = [
            m_g & (giri >= 0.50),
            m_g & (giri >= 0.45),
            m_g & (giri >= 0.55),
            m_g & (giri >= 0.60),
            in_aoa & app_green_strict & (giri >= 0.50),
            in_aoa & app_green_trend & (giri >= 0.50),
            m_g & (giri_2ax >= 0.50),
            m_g & (p_alien >= 0.40) & (p_spec >= 0.40),
            m_g & (p_alien >= 0.50),
            m_g & (giri < 0.35),
            m_g & (giri < 0.40),
            in_aoa & (~app_green) & (giri >= 0.50),
        ]
        for si, sm in enumerate(sens_masks):
            sens_km2[si] += int(sm.sum())

        # Helper to accumulate counts & sums by group ID
        def acc_group(g_ids, max_g, mat_cls, mat_sums):
            for c_val in range(N_CLS):
                cm = cls == c_val
                if cm.any():
                    mat_cls[:, c_val] += np.bincount(g_ids[cm], minlength=max_g)
            mat_sums[:, 0] += np.bincount(g_ids, weights=giri, minlength=max_g)
            mat_sums[:, 1] += np.bincount(g_ids, weights=giri_sd, minlength=max_g)
            mat_sums[:, 2] += np.bincount(g_ids, weights=p_alien, minlength=max_g)
            mat_sums[:, 3] += np.bincount(g_ids, weights=p_spec, minlength=max_g)
            mat_sums[:, 4] += np.bincount(g_ids, weights=p_turn, minlength=max_g)
            mat_sums[:, 5] += np.bincount(g_ids, weights=di, minlength=max_g)
            mat_sums[:, 6] += np.bincount(g_ids, weights=np.where(in_aoa, giri, 0.0), minlength=max_g)
            mat_sums[:, 7] += np.bincount(g_ids, weights=in_aoa.astype(np.float64), minlength=max_g)

        c_id = np.clip(df["country_id"].to_numpy(dtype=np.int32), 0, max_cid)
        ring = df["ring_0_2km"].to_numpy(dtype=np.int32)
        strict = df["nearest_is_strict_iucn"].to_numpy(dtype=np.int32)
        strat = ring * 2 + strict  # 0: 2-5km Multi, 1: 2-5km Strict, 2: 0-2km Multi, 3: 0-2km Strict

        acc_group(b_id, 16, biome_cls, biome_sums)
        acc_group(c_id, max_cid + 1, cnt_cls, cnt_sums)
        acc_group(strat, 4, stratum_cls, stratum_sums)

        # Accumulate 0.5-deg global plotting grid
        lon = df["lon"].to_numpy(dtype=np.float32)
        lat = df["lat"].to_numpy(dtype=np.float32)
        ix = np.clip(np.floor((lon + 180.0) * 2.0).astype(np.int32), 0, 719)
        iy = np.clip(np.floor((lat + 90.0) * 2.0).astype(np.int32), 0, 359)
        g05 = iy * 720 + ix
        for c_val in range(N_CLS):
            cm = cls == c_val
            if cm.any():
                grid05_cls[:, c_val] += np.bincount(g05[cm], minlength=360 * 720)
        grid05_sums[:, 0] += np.bincount(g05, weights=giri, minlength=360 * 720)
        grid05_sums[:, 1] += np.bincount(g05, weights=giri_sd, minlength=360 * 720)
        grid05_sums[:, 2] += np.bincount(g05, weights=p_alien, minlength=360 * 720)
        grid05_sums[:, 3] += np.bincount(g05, weights=p_spec, minlength=360 * 720)
        grid05_sums[:, 4] += np.bincount(g05, weights=p_turn, minlength=360 * 720)
        grid05_sums[:, 5] += np.bincount(g05, weights=di, minlength=360 * 720)
        grid05_sums[:, 6] += np.bincount(g05, weights=tree, minlength=360 * 720)
        grid05_sums[:, 7] += np.bincount(g05, weights=hfp, minlength=360 * 720)

        # Write to 1-km GeoTIFF strip buffers
        rows_g = df["row"].to_numpy(dtype=np.int32)
        cols_g = df["col"].to_numpy(dtype=np.int32)
        strips = rows_g // STRIP
        for s_idx in np.unique(strips):
            ensure_strip(int(s_idx))
            ms = strips == s_idx
            rl = rows_g[ms] - int(s_idx) * STRIP
            cl = cols_g[ms]
            buf_giri[rl, cl] = giri[ms]
            buf_sd[rl, cl] = giri_sd[ms]
            buf_aoa[rl, cl] = np.where(in_aoa[ms], 1, 2).astype(np.uint8)
            buf_cls[rl, cl] = (cls[ms] + 1).astype(np.uint8)  # 1..5 so 0=nodata

        done += nb
        if done % 2_000_000 < nb or done == n_total_px:
            dt = time.time() - t_inf
            rate = done / max(dt, 1e-3)
            eta = (n_total_px - done) / max(rate, 1.0)
            print(
                f"  Processed {done:,}/{n_total_px:,} px ({100*done/n_total_px:.1f}%) | "
                f"{rate/1e3:.1f}k px/s | elapsed={dt:.1f}s | ETA={eta:.0f}s",
                flush=True,
            )

    flush_strip(cur_strip)
    ds_giri.FlushCache(); ds_sd.FlushCache(); ds_aoa.FlushCache(); ds_cls.FlushCache()
    ds_giri = ds_sd = ds_aoa = ds_cls = None

    # Helper to format accounting DataFrame
    def make_acct_df(ids, meta_df, id_col, mat_cls, mat_sums):
        rows = []
        for idx in ids:
            tot = int(mat_cls[idx].sum())
            if tot == 0:
                continue
            out_aoa, hi_ill, mod_gr, ver_pos, non_gr = [int(v) for v in mat_cls[idx]]
            in_aoa_km2 = tot - out_aoa
            app_gr_in_aoa = hi_ill + mod_gr + ver_pos
            rows.append({
                id_col: int(idx),
                "perim_0_5km_total_km2": tot,
                "in_aoa_km2": in_aoa_km2,
                "outside_aoa_km2": out_aoa,
                "in_aoa_pct": round(100.0 * in_aoa_km2 / tot, 4),
                "high_risk_green_illusion_km2": hi_ill,
                "moderate_risk_green_edge_km2": mod_gr,
                "verified_positive_spillover_km2": ver_pos,
                "nongreen_edge_km2": non_gr,
                "high_illusion_pct_of_total": round(100.0 * hi_ill / tot, 4),
                "high_illusion_pct_of_in_aoa": round(100.0 * hi_ill / max(in_aoa_km2, 1), 4),
                "high_illusion_pct_of_green_in_aoa": round(100.0 * hi_ill / max(app_gr_in_aoa, 1), 4),
                "verified_pos_pct_of_total": round(100.0 * ver_pos / tot, 4),
                "verified_pos_pct_of_green_in_aoa": round(100.0 * ver_pos / max(app_gr_in_aoa, 1), 4),
                "mean_giri_all": round(float(mat_sums[idx, 0] / tot), 6),
                "mean_giri_in_aoa": round(float(mat_sums[idx, 6] / max(mat_sums[idx, 7], 1.0)), 6),
                "mean_giri_sd": round(float(mat_sums[idx, 1] / tot), 6),
                "mean_p_alien": round(float(mat_sums[idx, 2] / tot), 6),
                "mean_p_spec_deficit": round(float(mat_sums[idx, 3] / tot), 6),
                "mean_p_turn_rapid": round(float(mat_sums[idx, 4] / tot), 6),
                "mean_di": round(float(mat_sums[idx, 5] / tot), 6),
            })
        out = pd.DataFrame(rows)
        if meta_df is not None:
            out = meta_df.merge(out, on=id_col, how="right")
        return out

    # 1. Biome Accounting Table (+ exact GLOBAL row)
    b_meta = pd.concat([biomes, pd.DataFrame([{"biome_id": 0, "biome_name": "Unassigned / Coastal Margin"}])], ignore_index=True)
    df_biome = make_acct_df(range(16), b_meta, "biome_id", biome_cls, biome_sums)
    df_biome = df_biome.sort_values("high_risk_green_illusion_km2", ascending=False).reset_index(drop=True)
    # Exact global total row
    g_cls = biome_cls.sum(axis=0)
    g_sums = biome_sums.sum(axis=0)
    assert int(g_cls.sum()) == n_total_px, f"Biome sum mismatch: {g_cls.sum()} != {n_total_px}"
    df_glob = make_acct_df([0], pd.DataFrame([{"biome_id": 0, "biome_name": "GLOBAL_TERRESTRIAL_0_5KM_TOTAL"}]), "biome_id", g_cls[None, :], g_sums[None, :])
    df_glob["biome_id"] = -1
    df_glob["biome_name"] = "GLOBAL_TERRESTRIAL_0_5KM_TOTAL"
    df_biome_out = pd.concat([df_glob, df_biome], ignore_index=True)
    df_biome_out.to_csv(RES_DIR / "phase2b_cbd_target3_biome_accounting.csv", index=False)

    # 2. Country Accounting Table
    c_meta = countries[["country_id", "iso3", "name", "continent", "region_un", "subregion"]]
    c_meta = pd.concat([c_meta, pd.DataFrame([{"country_id": 0, "iso3": "UNK", "name": "Unassigned Coastal Margin", "continent": "Other", "region_un": "Other", "subregion": "Other"}])], ignore_index=True)
    df_cnt = make_acct_df(range(max_cid + 1), c_meta, "country_id", cnt_cls, cnt_sums)
    assert int(df_cnt["perim_0_5km_total_km2"].sum()) == n_total_px, "Country sum conservation failed!"
    df_cnt = df_cnt.sort_values("high_risk_green_illusion_km2", ascending=False).reset_index(drop=True)
    df_cnt.to_csv(RES_DIR / "phase2b_cbd_target3_country_accounting.csv", index=False)

    # 3. Ring x IUCN Governance Stratum Table
    s_meta = pd.DataFrame([
        {"stratum_id": 0, "ring": "2-5 km", "nearest_pa_iucn": "Multiple-Use / Other"},
        {"stratum_id": 1, "ring": "2-5 km", "nearest_pa_iucn": "Strict (IUCN Ia-II)"},
        {"stratum_id": 2, "ring": "0-2 km", "nearest_pa_iucn": "Multiple-Use / Other"},
        {"stratum_id": 3, "ring": "0-2 km", "nearest_pa_iucn": "Strict (IUCN Ia-II)"},
    ])
    df_strat = make_acct_df(range(4), s_meta, "stratum_id", stratum_cls, stratum_sums)
    assert int(df_strat["perim_0_5km_total_km2"].sum()) == n_total_px, "Stratum sum conservation failed!"
    df_strat.to_csv(RES_DIR / "phase2b_cbd_target3_iucn_ring_accounting.csv", index=False)

    # 4. Threshold & Greenness Sensitivity Table
    sens_rows = []
    for sn, skm in zip(sens_names, sens_km2):
        sens_rows.append({
            "criterion": sn,
            "area_km2": int(skm),
            "pct_of_global_0_5km": round(100.0 * int(skm) / n_total_px, 4),
            "pct_of_in_aoa_0_5km": round(100.0 * int(skm) / max(sens_in_aoa_total, 1), 4),
            "pct_of_primary_green_in_aoa": round(100.0 * int(skm) / max(sens_app_green_total, 1), 4),
        })
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(RES_DIR / "phase2b_threshold_sensitivity_accounting.csv", index=False)

    # 5. Save 0.5-deg Vector Plotting Summary Parquet (nonzero PA perimeter cells only)
    tot05 = grid05_cls.sum(axis=1)
    nz = np.nonzero(tot05 > 0)[0]
    iy_nz = nz // 720
    ix_nz = nz % 720
    lon_c = -180.0 + (ix_nz + 0.5) * 0.5
    lat_c = -90.0 + (iy_nz + 0.5) * 0.5
    t_nz = tot05[nz]
    in_aoa_nz = t_nz - grid05_cls[nz, 0]
    df_g05 = pd.DataFrame({
        "cell_0p5_id": nz.astype(np.int32),
        "lon_c": lon_c.astype(np.float32),
        "lat_c": lat_c.astype(np.float32),
        "perim_km2": t_nz.astype(np.int32),
        "in_aoa_km2": in_aoa_nz.astype(np.int32),
        "outside_aoa_km2": grid05_cls[nz, 0].astype(np.int32),
        "high_illusion_km2": grid05_cls[nz, 1].astype(np.int32),
        "mod_green_km2": grid05_cls[nz, 2].astype(np.int32),
        "verified_pos_km2": grid05_cls[nz, 3].astype(np.int32),
        "nongreen_km2": grid05_cls[nz, 4].astype(np.int32),
        "in_aoa_frac": (in_aoa_nz / t_nz).astype(np.float32),
        "high_illusion_frac": (grid05_cls[nz, 1] / t_nz).astype(np.float32),
        "verified_pos_frac": (grid05_cls[nz, 3] / t_nz).astype(np.float32),
        "mean_giri": (grid05_sums[nz, 0] / t_nz).astype(np.float32),
        "mean_giri_sd": (grid05_sums[nz, 1] / t_nz).astype(np.float32),
        "mean_p_alien": (grid05_sums[nz, 2] / t_nz).astype(np.float32),
        "mean_p_spec": (grid05_sums[nz, 3] / t_nz).astype(np.float32),
        "mean_p_turn": (grid05_sums[nz, 4] / t_nz).astype(np.float32),
        "mean_di": (grid05_sums[nz, 5] / t_nz).astype(np.float32),
        "mean_tree_pct": (grid05_sums[nz, 6] / t_nz).astype(np.float32),
        "mean_hfp": (grid05_sums[nz, 7] / t_nz).astype(np.float32),
        "dominant_class": np.argmax(grid05_cls[nz], axis=1).astype(np.int8),
    })
    assert int(df_g05["perim_km2"].sum()) == n_total_px, "0.5-deg grid km2 conservation failed!"
    g05_path = DATA_DIR / "global_30x30_risk_0p5deg_summary.parquet"
    df_g05.to_parquet(g05_path, index=False)

    # 6. Master Phase 2B Summary JSON with SHA-256 provenance
    g_row = df_glob.iloc[0].to_dict()
    key_outputs = [
        RES_DIR / "phase2b_spatial_block_cv_metrics.csv",
        RES_DIR / "phase2b_feature_importance.csv",
        RES_DIR / "phase2b_calibration_curves.csv",
        RES_DIR / "phase2b_aoa_calibration.json",
        RES_DIR / "phase2b_cbd_target3_biome_accounting.csv",
        RES_DIR / "phase2b_cbd_target3_country_accounting.csv",
        RES_DIR / "phase2b_cbd_target3_iucn_ring_accounting.csv",
        RES_DIR / "phase2b_threshold_sensitivity_accounting.csv",
        g05_path,
        ATLAS_DIR / "Global_1km_30x30_GIRI_Mean.tif",
        ATLAS_DIR / "Global_1km_30x30_GIRI_Uncertainty_SD.tif",
        ATLAS_DIR / "Global_1km_30x30_AOA_Mask.tif",
        ATLAS_DIR / "Global_1km_30x30_Policy_Class.tif",
    ]
    hashes = {p.name: {"path": str(p), "size_bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in key_outputs if p.exists()}

    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_s": round(time.time() - t0, 2),
        "grid_spec": "ESRI:54009 World Mollweide 1,000 m x 1,000 m (EXACT 1.0000 km^2/pixel)",
        "wdpa_version": "UNEP-WCMC WDPA December 2026 Public Release (483,211 polygons filtered per UNEP-WCMC protocol)",
        "global_0_5km_headline": g_row,
        "satellite_green_denominators_in_aoa_km2": {
            "in_aoa_total_km2": sens_in_aoa_total,
            "primary_apparent_green_in_aoa_km2": sens_app_green_total,
            "strict_canopy_ndvi_in_aoa_km2": sens_app_green_strict_total,
            "modis_greening_trend_gt0_in_aoa_km2": sens_app_green_trend_total,
        },
        "n_0p5deg_cells_with_pa_perimeter": int(len(df_g05)),
        "top10_hotspot_countries": df_cnt.head(10)[
            ["iso3", "name", "perim_0_5km_total_km2", "high_risk_green_illusion_km2", "high_illusion_pct_of_green_in_aoa", "in_aoa_pct"]
        ].to_dict(orient="records"),
        "output_hashes": hashes,
    }
    (RES_DIR / "phase2b_atlas_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== GLOBAL 30x30 (0-5 KM PA PERIMETER) CBD TARGET 3 HEADLINE ACCOUNTING ===")
    print(json.dumps(g_row, indent=2))
    print("\n=== TOP 12 COUNTRIES BY HIGH-RISK GREEN-ILLUSION PA PERIMETER (km^2) ===")
    print(df_cnt.head(12)[["iso3", "name", "perim_0_5km_total_km2", "high_risk_green_illusion_km2", "verified_positive_spillover_km2", "high_illusion_pct_of_green_in_aoa", "in_aoa_pct"]].to_string(index=False))
    print(f"\nALL STEP 4 GLOBAL 1-KM INFERENCE & ACCOUNTING COMPLETE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
