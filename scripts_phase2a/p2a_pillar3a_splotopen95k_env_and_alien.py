"""Phase 2A Pillar 3A: Build Global 95,104-Plot sPlotOpen Biodiversity, Country-Matched GloNAF 2024
Alien Plant Share, TRY Functional Traits, and Environmental Raster Panel.

Strictly read-only on the configured data cache / .
Writes ONLY inside phase2a_longitudinal_baci_and_capad\\data_processed\\.
"""
import os
import re
import sys
import time
import warnings
from pathlib import Path

# CRITICAL: Import pyarrow.parquet BEFORE osgeo.gdal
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
SPLOT_DIR = CACHE / "splotopen" / "unpacked"
ALIEN_DIR = CACHE / "phase2a" / "alien_flora"
OUT_DIR = (Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1]) / 'phase2a_longitudinal_baci_and_capad/data_processed')
OUT_DIR.mkdir(parents=True, exist_ok=True)


# Exact mapping of sPlotOpen Country strings -> ISO3 codes matching GloNAF 2024 code prefixes
SPLOT_COUNTRY_TO_ISO3 = {
    "Albania": "ALB", "Algeria": "DZA", "Andorra, Principality of": "AND", "Angola": "AGO",
    "Argentina": "ARG", "Australia": "AUS", "Austria": "AUT", "Bangladesh": "BGD",
    "Belgium": "BEL", "Bolivia": "BOL", "Bosnia-Herzegovina": "BIH", "Botswana": "BWA",
    "Brazil": "BRA", "Bulgaria": "BGR", "Burkina Faso": "BFA", "Cameroon": "CMR",
    "Canada": "CAN", "Central African Republic": "CAF", "Chile": "CHL", "China": "CHN",
    "Colombia": "COL", "Congo, The Democratic Republic": "COD", "Costa Rica": "CRI",
    "Croatia": "HRV", "Cuba": "CUB", "Cyprus": "CYP", "Czech Republic": "CZE",
    "Denmark": "DNK", "Ecuador": "ECU", "Egypt": "EGY", "Estonia": "EST",
    "Ethiopia": "ETH", "Faroe Islands": "FRO", "Finland": "FIN", "France": "FRA",
    "French Guyana": "GUF", "Gabon": "GAB", "Germany": "DEU", "Great Britain": "GBR",
    "Greece": "GRC", "Greenland": "GRL", "Guinea": "GIN", "Guyana": "GUY",
    "Hungary": "HUN", "Iceland": "ISL", "India": "IND", "Indonesia": "IDN",
    "Iran": "IRN", "Ireland": "IRL", "Israel": "ISR", "Italy": "ITA",
    "Ivory Coast": "CIV", "Jamaica": "JAM", "Japan": "JPN", "Kazakhstan": "KAZ",
    "Kenya": "KEN", "Kosovo": "XKX", "Kyrgyz Republic (Kyrgyzstan)": "KGZ",
    "Latvia": "LVA", "Lebanon": "LBN", "Liberia": "LBR", "Libya": "LBY",
    "Lithuania": "LTU", "Macedonia": "MKD", "Madagascar": "MDG", "Malaysia": "MYS",
    "Mauritania": "MRT", "Mauritius": "MUS", "Mexico": "MEX", "Mongolia": "MNG",
    "Montenegro": "MNE", "Morocco": "MAR", "Namibia": "NAM", "Netherlands": "NLD",
    "New Caledonia (French)": "NCL", "New Zealand": "NZL", "Nicaragua": "NIC",
    "Norway": "NOR", "Panama": "PAN", "Papua New Guinea": "PNG", "Paraguay": "PRY",
    "Peru": "PER", "Poland": "POL", "Portugal": "PRT", "Puerto Rico": "PRI",
    "Romania": "ROU", "Russian Federation": "RUS", "Rwanda": "RWA", "San Marino": "SMR",
    "Saudi Arabia": "SAU", "Senegal": "SEN", "Serbia": "SRB", "Slovak Republic": "SVK",
    "Slovenia": "SVN", "South Africa": "ZAF", "South Korea": "KOR", "Spain": "ESP",
    "Svalbard and Jan Mayen Is": "SJM", "Sweden": "SWE", "Switzerland": "CHE",
    "Tadjikistan": "TJK", "Taiwan": "TWN", "Tanzania": "TZA", "Thailand": "THA",
    "Tunisia": "TUN", "Turkey": "TUR", "Uganda": "UGA", "Ukraine": "UKR",
    "United Kingdom": "GBR", "United States": "USA", "Uruguay": "URY",
    "Venezuela": "VEN", "Yemen": "YEM", "Zimbabwe": "ZWE",
}

_HYBRID_RE = re.compile(r"\b(x|×|cf\.?|aff\.?|sp\.?|spp\.?|subsp\.?|ssp\.?|var\.?|f\.?|agg\.?|s\.l\.?|s\.str\.?)\b", re.I)
_CLEAN_RE = re.compile(r"[^a-z\s-]")


def normalize_binomial_series(s: pd.Series) -> pd.Series:
    """Fast vectorized canonical lowercase 'genus species' binomial normalizer."""
    out = s.fillna("").astype(str).str.lower().str.replace("×", " ", regex=False)
    out = out.str.replace(_CLEAN_RE, " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    parts = out.str.split(" ", n=3)
    def _extract(toks):
        if not toks or len(toks) < 2:
            return ""
        g = toks[0]
        for t in toks[1:]:
            if t in ("x", "cf", "aff", "sp", "spp", "subsp", "ssp", "var", "f", "agg", "sensu", "sl"):
                continue
            if len(t) >= 2:
                return f"{g} {t}"
        return ""
    return parts.map(_extract)


def sample_raster_points(tif_path: Path, lons: np.ndarray, lats: np.ndarray,
                         reproject_from_wgs84: bool = False,
                         valid_min: float = None, valid_max: float = None,
                         scale: float = 1.0) -> np.ndarray:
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

    cols = np.floor((xs - gt[0]) / gt[1]).astype(np.int64)
    rows = np.floor((ys - gt[3]) / gt[5]).astype(np.int64)
    in_bounds = (cols >= 0) & (cols < xsize) & (rows >= 0) & (rows < ysize)

    vals = np.full(len(lons), np.nan, dtype=np.float64)
    if not np.any(in_bounds):
        ds = None
        return vals

    est_bytes = xsize * ysize * (gdal.GetDataTypeSize(band.DataType) // 8)
    if est_bytes <= 900_000_000:
        arr = band.ReadAsArray()
        raw = arr[rows[in_bounds], cols[in_bounds]].astype(np.float64)
    else:
        bsize = 512
        idx_valid = np.flatnonzero(in_bounds)
        r_v = rows[idx_valid]
        c_v = cols[idx_valid]
        rb = r_v // bsize
        cb = c_v // bsize
        keys = rb * ((xsize // bsize) + 2) + cb
        order = np.argsort(keys)
        keys_s = keys[order]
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


def build_glonaf_country_alien_index():
    """Build exact set of (ISO3, canonical_binomial) for all naturalized alien flora in GloNAF 2024."""
    t0 = time.time()
    reg = pd.read_csv(ALIEN_DIR / "glonaf_region.csv", usecols=["id", "code", "name"])
    reg["iso3"] = reg["code"].astype(str).str.split(".").str[0].str.upper()

    flora = pd.read_csv(ALIEN_DIR / "glonaf_flora2.csv", usecols=["taxon_wcvp_id", "region_id", "status"], low_memory=False)
    print(f"  GloNAF flora2 rows: {len(flora):,}, statuses: {flora['status'].value_counts(dropna=False).to_dict()}", flush=True)
    # Keep Naturalized (and Alien/Naturalized variants, exclude explicitly 'Native' if any)
    flora = flora[~flora["status"].astype(str).str.lower().isin(["native", "absent", "excluded"])].copy()

    tax = pd.read_csv(ALIEN_DIR / "glonaf_taxon_wcvp.csv", usecols=["id", "taxon_orig", "taxon_corrected", "taxa_accepted"], low_memory=False)
    tax["b_acc"] = normalize_binomial_series(tax["taxa_accepted"])
    tax["b_cor"] = normalize_binomial_series(tax["taxon_corrected"])
    tax["b_org"] = normalize_binomial_series(tax["taxon_orig"])

    fl_reg = flora.merge(reg[["id", "iso3"]], left_on="region_id", right_on="id", how="inner")
    fl_reg = fl_reg.merge(tax[["id", "b_acc", "b_cor", "b_org"]], left_on="taxon_wcvp_id", right_on="id", how="inner")

    iso3_covered = set(fl_reg["iso3"].unique())
    pairs = set()
    for col in ("b_acc", "b_cor", "b_org"):
        sub = fl_reg[["iso3", col]].dropna()
        sub = sub[sub[col] != ""]
        pairs.update(zip(sub["iso3"].tolist(), sub[col].tolist()))

    print(f"  Built GloNAF 2024 country-alien registry: {len(pairs):,} unique (ISO3, binomial) pairs across {len(iso3_covered)} ISO3 countries ({time.time()-t0:.1f}s)", flush=True)
    return pairs, iso3_covered


def main():
    t0 = time.time()
    print("=== Pillar 3A: Global 95,104-plot sPlotOpen + GloNAF 2024 Country-Alien + TRY + Rasters ===", flush=True)

    # 1. Load sPlotOpen header
    hdr = pd.read_csv(SPLOT_DIR / "sPlotOpen_header(3).txt", sep="\t", low_memory=False)
    print(f"Loaded sPlotOpen header: {len(hdr):,} plots across {hdr['GIVD_ID'].nunique()} GIVD datasets, {hdr['Biome'].nunique()} biomes", flush=True)
    hdr["Plot_year"] = pd.to_datetime(hdr["Date_of_recording"], errors="coerce").dt.year.astype(float)
    hdr["cell_id"] = np.floor(hdr["Longitude"]).astype(int).astype(str) + "_" + np.floor(hdr["Latitude"]).astype(int).astype(str)
    hdr["iso3"] = hdr["Country"].map(SPLOT_COUNTRY_TO_ISO3)

    # 2. Build GloNAF country-matched alien flora index
    alien_pairs, iso3_covered = build_glonaf_country_alien_index()
    hdr["country_in_glonaf"] = hdr["iso3"].isin(iso3_covered)
    print(f"  sPlotOpen plots in GloNAF-covered countries: {hdr['country_in_glonaf'].sum():,} / {len(hdr):,} ({100*hdr['country_in_glonaf'].mean():.2f}%)", flush=True)

    # 3. Load sPlotOpen_DT(2).txt (latin1) -> PA-blind RSR + Country-matched Alien metrics
    print("Loading sPlotOpen_DT(2).txt (encoding='latin1')...", flush=True)
    dt = pd.read_csv(
        SPLOT_DIR / "sPlotOpen_DT(2).txt",
        sep="\t",
        encoding="latin1",
        usecols=["PlotObservationID", "Species", "Relative_cover"],
        low_memory=False,
    )
    dt["Relative_cover"] = pd.to_numeric(dt["Relative_cover"], errors="coerce").fillna(0.0)
    dt = dt.dropna(subset=["PlotObservationID", "Species"]).copy()
    print(f"  Loaded DT: {len(dt):,} species-plot records ({time.time()-t0:.1f}s)", flush=True)

    # Normalize unique species names once (super fast!)
    uniq_sp = pd.Series(dt["Species"].unique())
    norm_map = dict(zip(uniq_sp, normalize_binomial_series(uniq_sp)))
    dt["binom"] = dt["Species"].map(norm_map)

    # Attach plot cell_id and iso3 for PA-blind global range & country alien match
    plot_lookup = hdr[["PlotObservationID", "cell_id", "iso3"]].drop_duplicates("PlotObservationID")
    dt = dt.merge(plot_lookup, on="PlotObservationID", how="inner")

    # PA-BLIND global species occupancy across ALL 95,104 plots (zero PA info!)
    sp_occ = (
        dt.groupby("Species", sort=False)
        .agg(
            n_plots_global=("PlotObservationID", "nunique"),
            n_cells_1deg=("cell_id", "nunique"),
        )
        .reset_index()
    )
    sp_occ["inv_range"] = 1.0 / np.maximum(sp_occ["n_cells_1deg"].astype(np.float64), 1.0)
    sp_occ["log_rsr"] = -np.log(np.maximum(sp_occ["n_plots_global"].astype(np.float64), 1.0))
    sp_occ["is_narrow_le5cells"] = (sp_occ["n_cells_1deg"] <= 5).astype(np.int8)
    sp_occ["is_widespread_ge20cells"] = (sp_occ["n_cells_1deg"] >= 20).astype(np.int8)
    dt = dt.merge(sp_occ, on="Species", how="left")

    # Exact Country-Matched GloNAF Alien Tagging
    # Check unique (iso3, binom) combinations once for instant vectorized tagging
    uniq_pairs = dt[["iso3", "binom"]].drop_duplicates()
    uniq_pairs["is_alien_glonaf"] = [
        1 if (iso, bn) in alien_pairs else 0
        for iso, bn in zip(uniq_pairs["iso3"].tolist(), uniq_pairs["binom"].tolist())
    ]
    dt = dt.merge(uniq_pairs, on=["iso3", "binom"], how="left")
    dt["is_alien_glonaf"] = dt["is_alien_glonaf"].fillna(0).astype(np.int8)
    dt["is_native_glonaf"] = (1 - dt["is_alien_glonaf"]).astype(np.int8)
    dt["is_narrow_native"] = (dt["is_native_glonaf"] & dt["is_narrow_le5cells"]).astype(np.int8)

    # Collapse to PlotObservationID biodiversity + alien + rarity metrics
    print("Aggregating plot-level plant richness, alien shares, and native narrow-range shares...", flush=True)
    dt["w_inv_range"] = dt["Relative_cover"] * dt["inv_range"]
    dt["w_log_rsr"] = dt["Relative_cover"] * dt["log_rsr"]
    dt["w_narrow"] = dt["Relative_cover"] * dt["is_narrow_le5cells"]
    dt["w_widespread"] = dt["Relative_cover"] * dt["is_widespread_ge20cells"]
    dt["w_alien"] = dt["Relative_cover"] * dt["is_alien_glonaf"]
    dt["w_native_narrow"] = dt["Relative_cover"] * dt["is_narrow_native"]
    dt["native_log_rsr_sp"] = np.where(dt["is_native_glonaf"] == 1, dt["log_rsr"], np.nan)

    agg = (
        dt.groupby("PlotObservationID", sort=False)
        .agg(
            plant_richness=("Species", "nunique"),
            native_richness=("is_native_glonaf", "sum"),
            alien_richness=("is_alien_glonaf", "sum"),
            narrow_richness=("is_narrow_le5cells", "sum"),
            native_narrow_richness=("is_narrow_native", "sum"),
            widespread_richness=("is_widespread_ge20cells", "sum"),
            total_rel_cover=("Relative_cover", "sum"),
            sum_w_inv_range=("w_inv_range", "sum"),
            sum_w_log_rsr=("w_log_rsr", "sum"),
            sum_w_narrow=("w_narrow", "sum"),
            sum_w_widespread=("w_widespread", "sum"),
            sum_w_alien=("w_alien", "sum"),
            sum_w_native_narrow=("w_native_narrow", "sum"),
            mean_log_rsr=("log_rsr", "mean"),
            native_mean_log_rsr=("native_log_rsr_sp", "mean"),
        )
        .reset_index()
    )
    denom_cov = np.where(agg["total_rel_cover"] > 0, agg["total_rel_cover"], np.nan)
    agg["log_plant_richness"] = np.log1p(agg["plant_richness"].astype(np.float64))
    agg["log_native_richness"] = np.log1p(agg["native_richness"].astype(np.float64))
    agg["alien_sp_share"] = agg["alien_richness"] / np.maximum(agg["plant_richness"], 1)
    agg["alien_cover_share"] = agg["sum_w_alien"] / denom_cov
    agg["has_any_alien"] = (agg["alien_richness"] > 0).astype(np.int8)
    agg["narrow_sp_share"] = agg["narrow_richness"] / np.maximum(agg["plant_richness"], 1)
    agg["narrow_cover_share"] = agg["sum_w_narrow"] / denom_cov
    agg["native_narrow_sp_share"] = agg["native_narrow_richness"] / np.maximum(agg["plant_richness"], 1)
    agg["native_narrow_cover_share"] = agg["sum_w_native_narrow"] / denom_cov
    agg["widespread_cover_share"] = agg["sum_w_widespread"] / denom_cov
    agg["w_inv_range"] = agg["sum_w_inv_range"] / denom_cov
    agg["w_log_rsr"] = agg["sum_w_log_rsr"] / denom_cov
    agg.drop(columns=["sum_w_inv_range", "sum_w_log_rsr", "sum_w_narrow", "sum_w_widespread", "sum_w_alien", "sum_w_native_narrow"], inplace=True)

    # Save compact integer-encoded species occurrence table for within-dataset pairwise composition
    sp_codes, _ = pd.factorize(dt["Species"])
    dt_compact = pd.DataFrame({
        "PlotObservationID": dt["PlotObservationID"].to_numpy(dtype=np.int32),
        "sp_code": sp_codes.astype(np.int32),
        "rel_cover": dt["Relative_cover"].to_numpy(dtype=np.float32),
        "is_alien_glonaf": dt["is_alien_glonaf"].to_numpy(dtype=np.int8),
    })
    dt_compact.to_parquet(OUT_DIR / "splotopen95k_species_compact.parquet", index=False)
    print(f"  Saved compact species table ({len(dt_compact):,} rows) ({time.time()-t0:.1f}s)", flush=True)
    del dt, dt_compact

    # 4. Merge TRY CWM/CWV functional traits
    tr_cols = [
        "PlotObservationID", "TraitCoverage_cover",
        "SLA_CWM", "LDMC_CWM", "PlantHeight_CWM", "SeedMass_CWM", "StemDens_CWM", "LeafN_CWM",
        "SLA_CWV", "LDMC_CWV", "PlantHeight_CWV", "SeedMass_CWV",
    ]
    tr = pd.read_csv(SPLOT_DIR / "sPlotOpen_CWM_CWV(2).txt", sep="\t", usecols=tr_cols, low_memory=False)
    panel = hdr.merge(agg, on="PlotObservationID", how="left").merge(tr, on="PlotObservationID", how="left")

    # Mask alien shares to NaN where country has no GloNAF checklist
    for c in ("alien_sp_share", "alien_cover_share", "has_any_alien"):
        panel.loc[~panel["country_in_glonaf"], c] = np.nan

    # 5. Extract global environmental rasters for all 95,104 plots
    print("Extracting environmental rasters for all 95,104 sPlotOpen plots...", flush=True)
    lons = panel["Longitude"].to_numpy(dtype=np.float64)
    lats = panel["Latitude"].to_numpy(dtype=np.float64)

    # EarthEnv 1-km
    ee_dir = CACHE / "earthenv"
    tc_sum = np.zeros(len(lons), dtype=np.float64)
    tc_valid = np.zeros(len(lons), dtype=bool)
    for cls in (1, 2, 3, 4):
        v = sample_raster_points(ee_dir / f"consensus_full_class_{cls}.tif", lons, lats, valid_min=0, valid_max=100)
        ok = ~np.isnan(v)
        tc_sum[ok] += v[ok]
        tc_valid |= ok
    tc_sum[~tc_valid] = np.nan
    panel["tree_cover_earthenv"] = np.clip(tc_sum, 0.0, 100.0)
    panel["earthenv_cultivated"] = sample_raster_points(ee_dir / "consensus_full_class_7.tif", lons, lats, valid_min=0, valid_max=100)
    panel["earthenv_urban"] = sample_raster_points(ee_dir / "consensus_full_class_9.tif", lons, lats, valid_min=0, valid_max=100)
    print(f"  [ENV] EarthEnv done ({time.time()-t0:.1f}s)", flush=True)

    # OpenLandMap 2006 quarterly MODIS NDVI
    ndvi_dir = CACHE / "modis_ndvi_level"
    q_files = sorted([p for p in ndvi_dir.glob("veg_ndvi_avhrr.mod09ga_p90_5km_s0..0cm_2006*01*.tif") if ".gaps_" not in p.name])
    q_vals = [sample_raster_points(qf, lons, lats, valid_min=-1.0, valid_max=1.0, scale=0.0001) for qf in q_files]
    panel["modis_ndvi_2006"] = np.nanmean(np.vstack(q_vals), axis=0)
    print(f"  [ENV] MODIS 2006 NDVI done ({time.time()-t0:.1f}s)", flush=True)

    # Mu2022 HFP 2000-2020 (Mollweide!)
    hfp_dir = CACHE / "hfp" / "unpacked"
    for yr in (2000, 2005, 2010, 2015, 2020):
        panel[f"hfp_{yr}"] = sample_raster_points(hfp_dir / f"hfp{yr}.tif", lons, lats, reproject_from_wgs84=True, valid_min=0.0, valid_max=50.0)
    panel["delta_hfp_00_20"] = panel["hfp_2020"] - panel["hfp_2000"]
    # Plot-year matched HFP (nearest of 2000/2005/2010/2015/2020)
    yr_s = panel["Plot_year"].fillna(2005)
    panel["hfp_matched"] = np.select(
        [yr_s <= 2002, yr_s <= 2007, yr_s <= 2012, yr_s <= 2017],
        [panel["hfp_2000"], panel["hfp_2005"], panel["hfp_2010"], panel["hfp_2015"]],
        default=panel["hfp_2020"],
    )
    print(f"  [ENV] Mu2022 HFP done ({time.time()-t0:.1f}s)", flush=True)

    # Li2020 NTL
    ntl_dir = CACHE / "ntl"
    for yr, tag in ((2000, "calDMSP"), (2005, "calDMSP"), (2010, "calDMSP"), (2015, "simVIIRS"), (2020, "simVIIRS")):
        panel[f"ntl_{yr}"] = sample_raster_points(ntl_dir / f"Harmonized_DN_NTL_{yr}_{tag}.tif", lons, lats, valid_min=0.0, valid_max=65.0)
    panel["delta_ntl_00_20"] = panel["ntl_2020"] - panel["ntl_2000"]
    panel["ntl_matched"] = np.select(
        [yr_s <= 2002, yr_s <= 2007, yr_s <= 2012, yr_s <= 2017],
        [panel["ntl_2000"], panel["ntl_2005"], panel["ntl_2010"], panel["ntl_2015"]],
        default=panel["ntl_2020"],
    )
    print(f"  [ENV] Li2020 NTL done ({time.time()-t0:.1f}s)", flush=True)

    # Zabel 2024 Cropland Expansion
    zab_dir = CACHE / "zabel2024" / "unpacked" / "ExpansionAreas"
    panel["zabel_exp_pressure"] = sample_raster_points(zab_dir / "AreaExpPressure_30_EXPscenario.bil", lons, lats, valid_min=0.0, valid_max=1e9)
    panel["zabel_profit_rank"] = sample_raster_points(zab_dir / "ProfitabilityRanking_1to30_EXPscenario.bil", lons, lats, valid_min=0.0, valid_max=1e9)

    out_path = OUT_DIR / "splotopen95k_env_biodiv_alien.parquet"
    panel.to_parquet(out_path, index=False)
    print(f"DONE Pillar 3A in {time.time()-t0:.1f}s -> saved {out_path} ({len(panel):,} plots x {len(panel.columns)} cols)", flush=True)
    print(f"  Global mean alien_sp_share={panel['alien_sp_share'].mean():.4f}, alien_cover_share={panel['alien_cover_share'].mean():.4f}, "
          f"any_alien_pct={100*panel['has_any_alien'].mean():.2f}%, valid_hfp2020={panel['hfp_2020'].notna().sum():,}", flush=True)


if __name__ == "__main__":
    main()
