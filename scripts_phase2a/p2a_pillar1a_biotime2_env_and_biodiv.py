"""Phase 2A Pillar 1A: Build BioTIME 2.0 Terrestrial Longitudinal Plot-Year Biodiversity,
Baseline Turnover (t0 -> t), PA-Blind Range-Size Rarity (RSR), and Environmental Raster Panel.

Strictly read-only on the configured data cache / .
Writes ONLY inside phase2a_longitudinal_baci_and_capad\\data_processed\\.
"""
import os
import sys
import time
import warnings
from pathlib import Path

# CRITICAL: Import pyarrow.parquet BEFORE osgeo.gdal to prevent Windows Conda DLL clashes
import pyarrow.parquet as pq
import numpy as np
import pandas as pd

if os.name == "nt" and (Path(sys.prefix) / "Library/bin/gdal.dll").exists():
    _lib = Path(sys.prefix) / "Library"
    os.environ["PATH"] = str(_lib / "bin") + os.pathsep + os.environ["PATH"]
    _dll_dir = os.add_dll_directory(str(_lib / "bin"))
    os.environ["PROJ_DATA"] = str(_lib / "share/proj")
    os.environ["GDAL_DATA"] = str(_lib / "share/gdal")
    from osgeo import gdal
    gdal.UseExceptions()
else:
    from osgeo import gdal
    gdal.UseExceptions()

from pyproj import Transformer

warnings.filterwarnings("ignore")

CACHE = Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache")
BT_PARQUET = CACHE / "phase2a" / "biotime2_terrestrial.parquet"
OUT_DIR = (Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1]) / 'phase2a_longitudinal_baci_and_capad/data_processed')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sample_raster_points(tif_path: Path, lons: np.ndarray, lats: np.ndarray,
                         reproject_from_wgs84: bool = False,
                         valid_min: float = None, valid_max: float = None,
                         scale: float = 1.0) -> np.ndarray:
    """Fast chunked/windowed or full-array GDAL point sampling without rasterio DLL issues."""
    ds = gdal.Open(str(tif_path), gdal.GA_ReadOnly)
    if ds is None:
        raise FileNotFoundError(f"Cannot open raster: {tif_path}")
    gt = ds.GetGeoTransform()
    xsize, ysize = ds.RasterXSize, ds.RasterYSize
    band = ds.GetRasterBand(1)
    nodata = band.GetNoDataValue()

    if reproject_from_wgs84:
        wkt = ds.GetProjection()
        tf = Transformer.from_crs("EPSG:4326", wkt, always_xy=True)
        xs, ys = tf.transform(lons, lats)
    else:
        xs, ys = lons, lats

    # Pixel coordinates: x = gt[0] + col*gt[1], y = gt[3] + row*gt[5]
    cols = np.floor((xs - gt[0]) / gt[1]).astype(np.int64)
    rows = np.floor((ys - gt[3]) / gt[5]).astype(np.int64)
    in_bounds = (cols >= 0) & (cols < xsize) & (rows >= 0) & (rows < ysize)

    vals = np.full(len(lons), np.nan, dtype=np.float64)
    if not np.any(in_bounds):
        ds = None
        return vals

    # Read full array if raster <= ~400 MB uncompressed, else read by tile blocks
    est_bytes = xsize * ysize * (gdal.GetDataTypeSize(band.DataType) // 8)
    if est_bytes <= 900_000_000:
        arr = band.ReadAsArray()
        raw = arr[rows[in_bounds], cols[in_bounds]].astype(np.float64)
    else:
        # Read unique (row_block, col_block) tiles of 512x512
        bsize = 512
        idx_valid = np.flatnonzero(in_bounds)
        r_v = rows[idx_valid]
        c_v = cols[idx_valid]
        rb = r_v // bsize
        cb = c_v // bsize
        keys = rb * ((xsize // bsize) + 2) + cb
        order = np.argsort(keys)
        keys_s = keys[order]
        idx_s = idx_valid[order]
        r_s = r_v[order]
        c_s = c_v[order]
        raw_out = np.full(len(idx_valid), np.nan, dtype=np.float64)
        splits = np.flatnonzero(np.diff(keys_s)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [len(keys_s)]))
        for s0, s1 in zip(starts, ends):
            r0 = int(r_s[s0] // bsize) * bsize
            c0 = int(c_s[s0] // bsize) * bsize
            rh = min(bsize, ysize - r0)
            cw = min(bsize, xsize - c0)
            tile = band.ReadAsArray(c0, r0, cw, rh)
            raw_out[order[s0:s1]] = tile[r_s[s0:s1] - r0, c_s[s0:s1] - c0].astype(np.float64)
        raw = raw_out

    if nodata is not None and not np.isnan(nodata):
        raw[np.isclose(raw, nodata, equal_nan=False)] = np.nan
    raw = raw * scale
    if valid_min is not None:
        raw[raw < valid_min] = np.nan
    if valid_max is not None:
        raw[raw > valid_max] = np.nan

    vals[in_bounds] = raw
    ds = None
    return vals


def extract_environmental_rasters(plots_df: pd.DataFrame) -> pd.DataFrame:
    t0 = time.time()
    lons = plots_df["LONGITUDE"].to_numpy(dtype=np.float64)
    lats = plots_df["LATITUDE"].to_numpy(dtype=np.float64)
    env = pd.DataFrame({"plot_id": plots_df["plot_id"].to_numpy()})

    # 1. EarthEnv 1-km tree cover (sum classes 1-4)
    ee_dir = CACHE / "earthenv"
    tc_sum = np.zeros(len(lons), dtype=np.float64)
    tc_valid = np.zeros(len(lons), dtype=bool)
    for cls in (1, 2, 3, 4):
        p = ee_dir / f"consensus_full_class_{cls}.tif"
        v = sample_raster_points(p, lons, lats, valid_min=0, valid_max=100)
        ok = ~np.isnan(v)
        tc_sum[ok] += v[ok]
        tc_valid |= ok
    tc_sum[~tc_valid] = np.nan
    env["tree_cover_earthenv"] = np.clip(tc_sum, 0.0, 100.0)
    # Also EarthEnv cultivated (class 7) and urban (class 9)
    for cls, col in ((7, "earthenv_cultivated"), (9, "earthenv_urban")):
        p = ee_dir / f"consensus_full_class_{cls}.tif"
        if p.exists():
            env[col] = sample_raster_points(p, lons, lats, valid_min=0, valid_max=100)
    print(f"  [ENV] EarthEnv done ({time.time()-t0:.1f}s), valid tree_cover={env['tree_cover_earthenv'].notna().sum()}", flush=True)

    # 2. OpenLandMap 2006 quarterly MODIS NDVI (Int16 * 0.0001, ignore .gaps_)
    ndvi_dir = CACHE / "modis_ndvi_level"
    q_files = sorted([
        p for p in ndvi_dir.glob("veg_ndvi_avhrr.mod09ga_p90_5km_s0..0cm_2006*01*.tif")
        if ".gaps_" not in p.name
    ])
    q_vals = []
    for qf in q_files:
        v = sample_raster_points(qf, lons, lats, valid_min=-1.0, valid_max=1.0, scale=0.0001)
        q_vals.append(v)
    if q_vals:
        env["modis_ndvi_2006"] = np.nanmean(np.vstack(q_vals), axis=0)
    print(f"  [ENV] MODIS 2006 NDVI done ({time.time()-t0:.1f}s), valid={env['modis_ndvi_2006'].notna().sum()}", flush=True)

    # 3. 2000-2019 MODIS NDVI & LAI Trends (CHARTER)
    tr_dir = CACHE / "modis_ndvi" / "unpacked"
    for rel, col in (
        ("NDVI_MODIS/CHARTER_MODIS_MaxNDVI_Trend.tif", "modis_maxndvi_trend"),
        ("NDVI_MODIS/CHARTER_MODIS_TI_NDVI_Trend.tif", "modis_tindvi_trend"),
        ("LAI_MODIS/CHARTER_MODIS_MaxLAI_Trend.tif", "modis_maxlai_trend"),
    ):
        p = tr_dir / rel
        if p.exists():
            env[col] = sample_raster_points(p, lons, lats, reproject_from_wgs84=True, valid_min=-10.0, valid_max=10.0)
        else:
            env[col] = np.nan
    print(f"  [ENV] MODIS 2000-2019 Trends done ({time.time()-t0:.1f}s), valid MaxNDVI_trend={env['modis_maxndvi_trend'].notna().sum()}", flush=True)

    # 4. Mu2022 1-km Human Footprint (ESRI:54009 Mollweide! Reproject from WGS84, valid [0, 50])
    hfp_dir = CACHE / "hfp" / "unpacked"
    for yr in (2000, 2005, 2010, 2015, 2020):
        p = hfp_dir / f"hfp{yr}.tif"
        if p.exists():
            env[f"hfp_{yr}"] = sample_raster_points(p, lons, lats, reproject_from_wgs84=True, valid_min=0.0, valid_max=50.0)
    env["delta_hfp_00_20"] = env["hfp_2020"] - env["hfp_2000"]
    print(f"  [ENV] Mu2022 HFP 2000-2020 done ({time.time()-t0:.1f}s), valid hfp_2020={env['hfp_2020'].notna().sum()}", flush=True)

    # 5. Li2020 Harmonized Nighttime Lights (2000-2020)
    ntl_dir = CACHE / "ntl"
    for yr, tag in ((2000, "calDMSP"), (2005, "calDMSP"), (2010, "calDMSP"), (2015, "simVIIRS"), (2020, "simVIIRS")):
        p = ntl_dir / f"Harmonized_DN_NTL_{yr}_{tag}.tif"
        if p.exists():
            env[f"ntl_{yr}"] = sample_raster_points(p, lons, lats, valid_min=0.0, valid_max=65.0)
    env["delta_ntl_00_20"] = env["ntl_2020"] - env["ntl_2000"]
    print(f"  [ENV] Li2020 NTL 2000-2020 done ({time.time()-t0:.1f}s), valid ntl_2020={env['ntl_2020'].notna().sum()}", flush=True)

    # 6. Zabel 2024 Cropland Expansion Pressure & Profitability Ranking
    zab_dir = CACHE / "zabel2024" / "unpacked" / "ExpansionAreas"
    for fn, col in (
        ("AreaExpPressure_30_EXPscenario.bil", "zabel_exp_pressure"),
        ("ProfitabilityRanking_1to30_EXPscenario.bil", "zabel_profit_rank"),
    ):
        p = zab_dir / fn
        if p.exists():
            env[col] = sample_raster_points(p, lons, lats, valid_min=0.0, valid_max=1e9)
    print(f"  [ENV] Zabel 2024 done ({time.time()-t0:.1f}s)", flush=True)
    return env


def build_biotime2_plot_year_and_turnover():
    t0 = time.time()
    print("Loading BioTIME 2.0 terrestrial parquet...", flush=True)
    df = pq.read_table(BT_PARQUET).to_pandas()
    print(f"Loaded {len(df):,} rows, {df['STUDY_ID'].nunique()} studies, {df['plot_id'].nunique():,} plots ({time.time()-t0:.1f}s)", flush=True)

    # Ensure clean types and positive abundance/biomass signal
    df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")
    df = df.dropna(subset=["YEAR", "LATITUDE", "LONGITUDE", "valid_name"]).copy()
    df["YEAR"] = df["YEAR"].astype(np.int32)
    df["ABUNDANCE"] = pd.to_numeric(df["ABUNDANCE"], errors="coerce")
    df["BIOMASS"] = pd.to_numeric(df["BIOMASS"], errors="coerce")

    # Positive quantity: prefer ABUNDANCE where > 0, else BIOMASS where > 0, else 1.0 (presence)
    abund_pos = df["ABUNDANCE"].where(df["ABUNDANCE"] > 0, np.nan)
    biom_pos = df["BIOMASS"].where(df["BIOMASS"] > 0, np.nan)
    df["qty"] = abund_pos.fillna(biom_pos).fillna(1.0)
    df["has_abund"] = abund_pos.notna()

    # Collapse duplicate (plot_id, YEAR, valid_name) rows (multiple sub-samples within a plot-year)
    print("Aggregating to unique (STUDY_ID, plot_id, YEAR, valid_name)...", flush=True)
    py_sp = (
        df.groupby(["STUDY_ID", "taxon", "plot_id", "YEAR", "valid_name"], sort=False, observed=True)
        .agg(qty=("qty", "sum"), has_abund=("has_abund", "any"))
        .reset_index()
    )
    print(f"Unique plot-year-species records: {len(py_sp):,} ({time.time()-t0:.1f}s)", flush=True)

    # 1. PA-BLIND Global Species Rarity (within each taxon group, strictly zero PA info!)
    sp_plot_counts = (
        py_sp[["taxon", "valid_name", "plot_id", "STUDY_ID"]]
        .drop_duplicates(["taxon", "valid_name", "plot_id"])
        .groupby(["taxon", "valid_name"], observed=True)
        .agg(n_plots_global=("plot_id", "nunique"), n_studies_global=("STUDY_ID", "nunique"))
        .reset_index()
    )
    sp_plot_counts["log_rsr"] = -np.log(sp_plot_counts["n_plots_global"].astype(np.float64))

    # Bottom 25% plot occupancy within each taxon (and also <= 25th percentile among species with >= 2 plots)
    q25_all = sp_plot_counts.groupby("taxon")["n_plots_global"].transform(lambda s: s.quantile(0.25))
    sp_plot_counts["is_narrow_q25"] = (sp_plot_counts["n_plots_global"] <= np.maximum(q25_all, 1.0)).astype(np.int8)
    # Also strict narrow <= 5 plots globally OR <= 1 study globally (regional endemic/specialist proxy)
    sp_plot_counts["is_narrow_le5"] = (sp_plot_counts["n_plots_global"] <= 5).astype(np.int8)
    sp_plot_counts["is_single_study_sp"] = (sp_plot_counts["n_studies_global"] == 1).astype(np.int8)
    # Widespread generalist proxy: top 25% plot occupancy within taxon
    q75_all = sp_plot_counts.groupby("taxon")["n_plots_global"].transform(lambda s: s.quantile(0.75))
    sp_plot_counts["is_generalist_q75"] = (sp_plot_counts["n_plots_global"] >= np.maximum(q75_all, 2.0)).astype(np.int8)

    py_sp = py_sp.merge(
        sp_plot_counts[["taxon", "valid_name", "n_plots_global", "log_rsr", "is_narrow_q25", "is_narrow_le5", "is_single_study_sp", "is_generalist_q75"]],
        on=["taxon", "valid_name"],
        how="left",
    )

    # 2. Plot-Year Alpha Diversity, Abundance, Dominance, Rarity
    print("Computing plot-year biodiversity metrics...", flush=True)
    py_sp["qty_log_rsr"] = py_sp["qty"] * py_sp["log_rsr"]
    py_sp["qty_narrow_q25"] = py_sp["qty"] * py_sp["is_narrow_q25"]
    py_sp["qty_narrow_le5"] = py_sp["qty"] * py_sp["is_narrow_le5"]
    py_sp["qty_generalist_q75"] = py_sp["qty"] * py_sp["is_generalist_q75"]

    tot_qty = py_sp.groupby(["plot_id", "YEAR"], sort=False)["qty"].transform("sum")
    p_i = py_sp["qty"] / np.maximum(tot_qty, 1e-12)
    py_sp["neg_p_log_p"] = -p_i * np.log(np.maximum(p_i, 1e-12))

    py_metrics = (
        py_sp.groupby(["STUDY_ID", "taxon", "plot_id", "YEAR"], sort=False, observed=True)
        .agg(
            richness=("valid_name", "count"),
            total_qty=("qty", "sum"),
            max_qty=("qty", "max"),
            has_abund=("has_abund", "any"),
            narrow_q25_richness=("is_narrow_q25", "sum"),
            narrow_le5_richness=("is_narrow_le5", "sum"),
            generalist_q75_richness=("is_generalist_q75", "sum"),
            single_study_sp_richness=("is_single_study_sp", "sum"),
            mean_log_rsr=("log_rsr", "mean"),
            sum_qty_log_rsr=("qty_log_rsr", "sum"),
            sum_qty_narrow_q25=("qty_narrow_q25", "sum"),
            sum_qty_narrow_le5=("qty_narrow_le5", "sum"),
            sum_qty_generalist_q75=("qty_generalist_q75", "sum"),
            shannon_H=("neg_p_log_p", "sum"),
        )
        .reset_index()
    )
    py_metrics["log_richness"] = np.log1p(py_metrics["richness"].astype(np.float64))
    py_metrics["log_abundance"] = np.log1p(py_metrics["total_qty"].astype(np.float64))
    py_metrics["dominant_sp_share"] = py_metrics["max_qty"] / np.maximum(py_metrics["total_qty"], 1e-12)
    py_metrics["narrow_q25_sp_share"] = py_metrics["narrow_q25_richness"] / py_metrics["richness"]
    py_metrics["narrow_le5_sp_share"] = py_metrics["narrow_le5_richness"] / py_metrics["richness"]
    py_metrics["generalist_q75_sp_share"] = py_metrics["generalist_q75_richness"] / py_metrics["richness"]
    py_metrics["narrow_q25_abund_share"] = py_metrics["sum_qty_narrow_q25"] / np.maximum(py_metrics["total_qty"], 1e-12)
    py_metrics["narrow_le5_abund_share"] = py_metrics["sum_qty_narrow_le5"] / np.maximum(py_metrics["total_qty"], 1e-12)
    py_metrics["generalist_q75_abund_share"] = py_metrics["sum_qty_generalist_q75"] / np.maximum(py_metrics["total_qty"], 1e-12)
    py_metrics["abund_weighted_log_rsr"] = py_metrics["sum_qty_log_rsr"] / np.maximum(py_metrics["total_qty"], 1e-12)
    py_metrics["pielou_J"] = np.where(
        py_metrics["richness"] > 1,
        py_metrics["shannon_H"] / np.log(np.maximum(py_metrics["richness"], 2)),
        np.nan,
    )
    py_metrics.drop(columns=["sum_qty_log_rsr", "sum_qty_narrow_q25", "sum_qty_narrow_le5", "sum_qty_generalist_q75"], inplace=True)

    # 3. Exact Within-Plot Longitudinal Turnover Relative to Plot Baseline Year t0
    print("Computing exact within-plot temporal turnover relative to baseline year t0 (Jaccard, Bray-Curtis, Baselga beta_sim/beta_sne, Specialist vs Generalist Retention)...", flush=True)
    # Integer-encode species for ultra-fast dictionary/set operations
    sp_codes, _ = pd.factorize(py_sp["valid_name"])
    py_sp["sp_code"] = sp_codes.astype(np.int32)
    py_sp_sorted = py_sp.sort_values(["plot_id", "YEAR"], kind="mergesort")

    # Group by (plot_id, YEAR) into contiguous slices via numpy
    pid_arr = py_sp_sorted["plot_id"].to_numpy()
    yr_arr = py_sp_sorted["YEAR"].to_numpy()
    sc_arr = py_sp_sorted["sp_code"].to_numpy()
    qt_arr = py_sp_sorted["qty"].to_numpy(dtype=np.float64)
    nr_arr = py_sp_sorted["is_narrow_q25"].to_numpy(dtype=np.int8)
    gn_arr = py_sp_sorted["is_generalist_q75"].to_numpy(dtype=np.int8)

    # Identify (plot_id, YEAR) boundaries
    change = np.empty(len(pid_arr), dtype=bool)
    change[0] = True
    change[1:] = (pid_arr[1:] != pid_arr[:-1]) | (yr_arr[1:] != yr_arr[:-1])
    b_idx = np.flatnonzero(change)
    b_ends = np.append(b_idx[1:], len(pid_arr))

    turn_rows = []
    cur_pid = None
    base_yr = None
    base_set = None
    base_dict = None
    base_sum = 0.0
    base_narrow = None
    base_gen = None

    for s0, s1 in zip(b_idx, b_ends):
        pid = pid_arr[s0]
        yr = int(yr_arr[s0])
        codes = sc_arr[s0:s1]
        qtys = qt_arr[s0:s1]
        nrs = nr_arr[s0:s1]
        gns = gn_arr[s0:s1]

        cur_set = set(codes.tolist())
        cur_dict = dict(zip(codes.tolist(), qtys.tolist()))
        cur_sum = float(qtys.sum())
        cur_narrow = set(codes[nrs == 1].tolist())
        cur_gen = set(codes[gns == 1].tolist())

        if pid != cur_pid:
            cur_pid = pid
            base_yr = yr
            base_set = cur_set
            base_dict = cur_dict
            base_sum = cur_sum
            base_narrow = cur_narrow
            base_gen = cur_gen
            turn_rows.append((
                pid, yr, base_yr, 0,
                1.0, 0.0, 0.0, 0.0, 1.0,
                1.0 if len(base_narrow) > 0 else np.nan,
                1.0 if len(base_gen) > 0 else np.nan,
                len(base_narrow), len(base_gen),
            ))
            continue

        # Pairwise comparison vs baseline year t0
        a = len(base_set & cur_set)
        b = len(base_set) - a
        c = len(cur_set) - a
        union = a + b + c
        jacc_sim = a / union if union > 0 else np.nan
        sor_dissim = (b + c) / (2 * a + b + c) if (2 * a + b + c) > 0 else np.nan
        min_bc = b if b < c else c
        beta_sim = min_bc / (a + min_bc) if (a + min_bc) > 0 else np.nan
        beta_sne = (sor_dissim - beta_sim) if (not np.isnan(sor_dissim) and not np.isnan(beta_sim)) else np.nan

        # Bray-Curtis similarity
        if base_sum + cur_sum > 0:
            if len(base_dict) <= len(cur_dict):
                bc_num = sum(min(v, cur_dict[k]) for k, v in base_dict.items() if k in cur_dict)
            else:
                bc_num = sum(min(v, base_dict[k]) for k, v in cur_dict.items() if k in base_dict)
            bc_sim = (2.0 * bc_num) / (base_sum + cur_sum)
        else:
            bc_sim = np.nan

        narrow_ret = len(base_narrow & cur_narrow) / len(base_narrow) if len(base_narrow) > 0 else np.nan
        gen_ret = len(base_gen & cur_gen) / len(base_gen) if len(base_gen) > 0 else np.nan

        turn_rows.append((
            pid, yr, base_yr, yr - base_yr,
            jacc_sim, sor_dissim, beta_sim, beta_sne, bc_sim,
            narrow_ret, gen_ret, len(base_narrow), len(base_gen),
        ))

    turn_df = pd.DataFrame(
        turn_rows,
        columns=[
            "plot_id", "YEAR", "start_year", "years_since_start",
            "jaccard_sim_t0", "sorensen_dissim_t0", "baselga_beta_sim_t0", "baselga_beta_sne_t0", "bc_sim_t0",
            "narrow_retention_t0", "generalist_retention_t0", "base_narrow_n", "base_gen_n",
        ],
    )
    py_metrics = py_metrics.merge(turn_df, on=["plot_id", "YEAR"], how="left")

    # Add plot metadata (LATITUDE, LONGITUDE, cell_id, n_years, span_years)
    plot_meta = (
        df.groupby("plot_id", sort=False)
        .agg(
            STUDY_ID=("STUDY_ID", "first"),
            taxon=("taxon", "first"),
            LATITUDE=("LATITUDE", "first"),
            LONGITUDE=("LONGITUDE", "first"),
            cell_id=("cell_id", "first"),
            start_year=("YEAR", "min"),
            end_year=("YEAR", "max"),
            n_years=("YEAR", "nunique"),
        )
        .reset_index()
    )
    plot_meta["span_years"] = plot_meta["end_year"] - plot_meta["start_year"]
    print(f"Plot-year panel built: {len(py_metrics):,} plot-years across {len(plot_meta):,} plots ({time.time()-t0:.1f}s)", flush=True)

    # 4. Extract environmental rasters for all 35,255 unique plots
    print("Sampling environmental rasters for all unique BioTIME 2.0 plots...", flush=True)
    env_df = extract_environmental_rasters(plot_meta)
    plot_meta = plot_meta.merge(env_df, on="plot_id", how="left")

    # Save plot-level metadata+env, plot-year metrics, and compact species occurrence table for temporal homogenization
    plot_meta.to_parquet(OUT_DIR / "biotime2_plot_meta_env.parquet", index=False)
    py_metrics.to_parquet(OUT_DIR / "biotime2_plot_year_metrics.parquet", index=False)
    py_sp[["STUDY_ID", "plot_id", "YEAR", "sp_code", "qty", "is_narrow_q25", "is_generalist_q75"]].to_parquet(
        OUT_DIR / "biotime2_plot_year_species_compact.parquet", index=False
    )
    print(f"DONE Pillar 1A in {time.time()-t0:.1f}s -> saved biotime2_plot_meta_env.parquet ({len(plot_meta):,}), "
          f"biotime2_plot_year_metrics.parquet ({len(py_metrics):,}), biotime2_plot_year_species_compact.parquet ({len(py_sp):,})", flush=True)


if __name__ == "__main__":
    build_biotime2_plot_year_and_turnover()
