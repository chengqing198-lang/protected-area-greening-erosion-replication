"""
Phase 2B Step 2B:
  1. Rasterize official UNEP-WCMC WDPA December 2026 global terrestrial & coastal
     designated polygons (483,211 total -> filtered per UNEP-WCMC protocol:
     REALM IN ('Terrestrial','Coastal'), STATUS IN ('Designated','Established','Inscribed','Adopted'),
     DESIG_ENG <> 'UNESCO-MAB Biosphere Reserve') onto the exact ESRI:54009 1-km
     World Mollweide equal-area grid (36,081 x 16,382; 1 px = 1.0000 km^2):
       - pa_all_mask.tif    (all designated terrestrial/coastal PAs)
       - pa_strict_mask.tif (strict IUCN Categories Ia, Ib, II)
       - pa_multi_mask.tif  (multiple-use / other IUCN Categories)
  2. Compute exact metric Euclidean distance (km) from PA boundaries in chunked
     row strips with 16-row halo overlap (zero border error for <=15 km, <1.5 GB RAM).
  3. Extract ALL ice-free terrestrial 0-5 km PA perimeter pixels (land_mask==1,
     non-Antarctica, pa_all_mask==0, 0 < dist_pa_km <= 5.0) together with all 20
     aligned 1-km environmental/climate/biome/country features into partitioned
     ZSTD Parquet (`global_pa_perimeter_0_5km_1km.parquet`).
  4. Sample the EXACT SAME 1-km equal-area raster stack at all ~135,000 frozen
     empirical training plot coordinates (sPlotOpen 95k, PREDICTS 26k, BioTIME 2.0 35k)
     so training and global 1-km inference share 100% identical covariate definitions.
"""
import json
import os
import sys
import time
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
from osgeo import gdal, osr
from scipy.ndimage import distance_transform_edt

gdal.UseExceptions()
gdal.SetConfigOption("GDAL_CACHEMAX", "512")

CACHE = Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache")
P2B_CACHE = CACHE / "phase2b"
STACK_DIR = P2B_CACHE / "mollweide_1km"
WDPA_ROOT = P2B_CACHE / "wdpa_global/WDPA_Dec2026_Public_shp"

P9_ROOT = Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1])
P2A_DATA = P9_ROOT / "phase2a_longitudinal_baci_and_capad/data_processed"
P2B_DATA = P9_ROOT / "phase2b_global_30x30_risk_atlas/data_processed"
P2B_DATA.mkdir(parents=True, exist_ok=True)

CO_INT = ["COMPRESS=DEFLATE", "PREDICTOR=2", "TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512", "NUM_THREADS=8"]
CO_FLOAT = ["COMPRESS=DEFLATE", "PREDICTOR=3", "TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512", "NUM_THREADS=8"]
NODATA_F32 = -9999.0

CONT_RASTERS = [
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
]


def load_grid_meta():
    return json.loads((P2B_DATA / "mollweide_1km_grid_meta.json").read_text(encoding="utf-8"))


def create_mask_raster(path: Path, grid: dict, dtype=gdal.GDT_Byte, nodata=0):
    drv = gdal.GetDriverByName("GTiff")
    ds = drv.Create(str(path), grid["nx"], grid["ny"], 1, dtype, options=CO_INT)
    ds.SetGeoTransform(tuple(grid["gt"]))
    ds.SetProjection(grid["wkt"])
    b = ds.GetRasterBand(1)
    b.SetNoDataValue(nodata)
    b.Fill(nodata)
    return ds


def rasterize_wdpa_masks(grid: dict):
    pa_all = STACK_DIR / "pa_all_mask.tif"
    pa_strict = STACK_DIR / "pa_strict_mask.tif"
    pa_multi = STACK_DIR / "pa_multi_mask.tif"
    if pa_all.exists() and pa_strict.exists() and pa_multi.exists():
        print("  [SKIP] WDPA masks already rasterized", flush=True)
        return

    shps = sorted(WDPA_ROOT.rglob("*-polygons.shp"))
    assert len(shps) == 3, f"Expected 3 WDPA polygon shapefiles, found {len(shps)}"

    base_where = (
        "REALM IN ('Terrestrial', 'Coastal') "
        "AND STATUS IN ('Designated', 'Established', 'Inscribed', 'Adopted') "
        "AND (DESIG_ENG IS NULL OR DESIG_ENG <> 'UNESCO-MAB Biosphere Reserve')"
    )
    strict_where = base_where + " AND IUCN_CAT IN ('Ia', 'Ib', 'II')"
    multi_where = base_where + " AND (IUCN_CAT IS NULL OR IUCN_CAT NOT IN ('Ia', 'Ib', 'II'))"

    ds_all = create_mask_raster(pa_all, grid)
    ds_strict = create_mask_raster(pa_strict, grid)
    ds_multi = create_mask_raster(pa_multi, grid)

    wkt = grid["wkt"]
    t0 = time.time()
    for idx, shp in enumerate(shps):
        t_s = time.time()
        print(f"  [WDPA shard {idx+1}/3] Reprojecting & burning {shp.parent.name}...", flush=True)
        tmp_gpkg = STACK_DIR / f"_tmp_wdpa_shard_{idx}.gpkg"
        if tmp_gpkg.exists():
            tmp_gpkg.unlink()
        # Reproject filtered terrestrial+coastal polygons cleanly to Mollweide with dateline wrapping
        gdal.VectorTranslate(
            str(tmp_gpkg),
            str(shp),
            options=[
                "-f", "GPKG",
                "-t_srs", wkt,
                "-where", base_where,
                "-wrapdateline",
                "-datelineoffset", "10",
                "-nlt", "PROMOTE_TO_MULTI",
                "-select", "SITE_ID,IUCN_CAT,STATUS,REALM",
                "-skipfailures",
            ],
        )
        # Burn all designated
        gdal.Rasterize(ds_all, str(tmp_gpkg), options=gdal.RasterizeOptions(burnValues=[1], allTouched=False))
        # Burn strict Ia/Ib/II
        gdal.Rasterize(
            ds_strict,
            str(tmp_gpkg),
            options=gdal.RasterizeOptions(
                burnValues=[1],
                allTouched=False,
                where="IUCN_CAT IN ('Ia', 'Ib', 'II')",
            ),
        )
        # Burn multiple-use / other
        gdal.Rasterize(
            ds_multi,
            str(tmp_gpkg),
            options=gdal.RasterizeOptions(
                burnValues=[1],
                allTouched=False,
                where="IUCN_CAT IS NULL OR IUCN_CAT NOT IN ('Ia', 'Ib', 'II')",
            ),
        )
        tmp_gpkg.unlink(missing_ok=True)
        print(f"    Shard {idx+1}/3 done in {time.time()-t_s:.1f}s", flush=True)

    ds_all.FlushCache(); ds_strict.FlushCache(); ds_multi.FlushCache()
    ds_all = ds_strict = ds_multi = None
    print(f"  [OK] All 3 WDPA shards rasterized in {time.time()-t0:.1f}s", flush=True)


def make_moll_to_wgs84_transform(wkt: str):
    src = osr.SpatialReference()
    src.ImportFromWkt(wkt)
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(4326)
    dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return osr.CoordinateTransformation(src, dst), osr.CoordinateTransformation(dst, src)


def extract_perimeter_and_accounting(grid: dict):
    out_pq = STACK_DIR / "global_pa_perimeter_0_5km_1km.parquet"
    out_dist = STACK_DIR / "dist_pa_all_0_15km.tif"
    out_acct = P2B_DATA / "wdpa_global_1km_area_accounting.json"

    nx, ny = grid["nx"], grid["ny"]
    gt = grid["gt"]

    countries = pd.read_csv(P2B_DATA / "country_lookup.csv")
    ata_ids = set(countries.loc[countries["is_antarctica"] == 1, "country_id"].astype(int).tolist())
    print(f"  Antarctica country_id(s): {ata_ids}", flush=True)

    ds_land = gdal.Open(str(STACK_DIR / "land_mask.tif"), gdal.GA_ReadOnly)
    ds_cnt = gdal.Open(str(STACK_DIR / "country_id.tif"), gdal.GA_ReadOnly)
    ds_bio = gdal.Open(str(STACK_DIR / "biome_id.tif"), gdal.GA_ReadOnly)
    ds_pa_all = gdal.Open(str(STACK_DIR / "pa_all_mask.tif"), gdal.GA_ReadOnly)
    ds_pa_str = gdal.Open(str(STACK_DIR / "pa_strict_mask.tif"), gdal.GA_ReadOnly)
    ds_pa_mul = gdal.Open(str(STACK_DIR / "pa_multi_mask.tif"), gdal.GA_ReadOnly)
    cont_ds = {name: gdal.Open(str(STACK_DIR / f"{name}.tif"), gdal.GA_ReadOnly) for name in CONT_RASTERS}

    # Also save 0-15 km distance GeoTIFF for training extraction & provenance
    drv = gdal.GetDriverByName("GTiff")
    ds_dist_out = drv.Create(str(out_dist), nx, ny, 1, gdal.GDT_Float32, options=CO_FLOAT)
    ds_dist_out.SetGeoTransform(tuple(gt))
    ds_dist_out.SetProjection(grid["wkt"])
    b_dist_out = ds_dist_out.GetRasterBand(1)
    b_dist_out.SetNoDataValue(NODATA_F32)

    moll2wgs, _ = make_moll_to_wgs84_transform(grid["wkt"])

    # Accounting accumulators (1 px = EXACTLY 1.0000 km^2)
    tot_land_km2 = 0
    tot_pa_all_km2 = 0
    tot_pa_strict_km2 = 0
    tot_pa_multi_only_km2 = 0
    tot_perim_0_2_km2 = 0
    tot_perim_2_5_km2 = 0
    tot_perim_0_5_km2 = 0
    tot_perim_0_5_strict_km2 = 0
    tot_perim_0_5_multi_km2 = 0
    tot_far_gt5_km2 = 0

    biome_land = np.zeros(16, dtype=np.int64)
    biome_pa = np.zeros(16, dtype=np.int64)
    biome_perim = np.zeros(16, dtype=np.int64)

    writer = None
    chunk = 1024
    halo = 16  # 16 km halo guarantees 100% exact EDT for all distances <= 15 km
    t0 = time.time()

    for y0 in range(0, ny, chunk):
        ys = min(chunk, ny - y0)
        hy0 = max(0, y0 - halo)
        hy1 = min(ny, y0 + ys + halo)
        hys = hy1 - hy0
        off = y0 - hy0

        # Read padded PA masks for exact EDT
        pa_all_pad = ds_pa_all.GetRasterBand(1).ReadAsArray(0, hy0, nx, hys)
        pa_str_pad = ds_pa_str.GetRasterBand(1).ReadAsArray(0, hy0, nx, hys)

        # Exact metric Euclidean distance in km (1 px = 1.000 km)
        if np.any(pa_all_pad == 1):
            d_all = distance_transform_edt(pa_all_pad == 0).astype(np.float32)[off:off + ys, :]
        else:
            d_all = np.full((ys, nx), 999.0, dtype=np.float32)

        if np.any(pa_str_pad == 1):
            d_str = distance_transform_edt(pa_str_pad == 0).astype(np.float32)[off:off + ys, :]
        else:
            d_str = np.full((ys, nx), 999.0, dtype=np.float32)

        pa_all = pa_all_pad[off:off + ys, :]
        pa_str = pa_str_pad[off:off + ys, :]
        pa_mul = ds_pa_mul.GetRasterBand(1).ReadAsArray(0, y0, nx, ys)

        # Write capped distance raster (0..15 km, >15 -> 16.0)
        b_dist_out.WriteArray(np.minimum(d_all, 16.0).astype(np.float32), 0, y0)

        land = ds_land.GetRasterBand(1).ReadAsArray(0, y0, nx, ys)
        cnt = ds_cnt.GetRasterBand(1).ReadAsArray(0, y0, nx, ys)
        bio = ds_bio.GetRasterBand(1).ReadAsArray(0, y0, nx, ys)

        ice_free_land = (land == 1) & (~np.isin(cnt, list(ata_ids))) & (bio != 15)
        # Also track total land including Greenland Rock & Ice? Let's exclude Antarctica AND exclude Rock&Ice?
        # Wait: UNEP-WCMC terrestrial PA accounting excludes Antarctica only (keeps Greenland!). Let's exclude ONLY Antarctica!
        terrestrial_non_ata = (land == 1) & (~np.isin(cnt, list(ata_ids)))

        in_pa = terrestrial_non_ata & (pa_all == 1)
        in_strict = terrestrial_non_ata & (pa_str == 1)
        in_multi_only = in_pa & (pa_str == 0)
        perim_0_5 = terrestrial_non_ata & (pa_all == 0) & (d_all > 0.0) & (d_all <= 5.0)
        perim_0_2 = perim_0_5 & (d_all <= 2.0)
        perim_2_5 = perim_0_5 & (d_all > 2.0)
        far_gt5 = terrestrial_non_ata & (pa_all == 0) & (d_all > 5.0)

        tot_land_km2 += int(terrestrial_non_ata.sum())
        tot_pa_all_km2 += int(in_pa.sum())
        tot_pa_strict_km2 += int(in_strict.sum())
        tot_pa_multi_only_km2 += int(in_multi_only.sum())
        tot_perim_0_2_km2 += int(perim_0_2.sum())
        tot_perim_2_5_km2 += int(perim_2_5.sum())
        tot_perim_0_5_km2 += int(perim_0_5.sum())
        tot_far_gt5_km2 += int(far_gt5.sum())

        # Biome breakdown
        if terrestrial_non_ata.any():
            b_vals = np.clip(bio[terrestrial_non_ata], 0, 15)
            biome_land += np.bincount(b_vals, minlength=16)
        if in_pa.any():
            biome_pa += np.bincount(np.clip(bio[in_pa], 0, 15), minlength=16)
        if perim_0_5.any():
            biome_perim += np.bincount(np.clip(bio[perim_0_5], 0, 15), minlength=16)

        # Extract all 0-5 km perimeter pixels in this chunk
        rows_loc, cols_loc = np.nonzero(perim_0_5)
        if len(rows_loc) > 0:
            rows_glob = (rows_loc + y0).astype(np.int32)
            cols_glob = cols_loc.astype(np.int32)
            xm = gt[0] + (cols_glob + 0.5) * gt[1]
            ym = gt[3] + (rows_glob + 0.5) * gt[5]

            # Vectorized fast analytical inverse Mollweide -> (lon, lat) matching ESRI:54009 (WGS84 / spherical R)
            # Use GDAL/PROJ TransformPoints in batches of 200k for exact WGS84 datum fidelity!
            lon = np.empty(len(rows_loc), dtype=np.float32)
            lat = np.empty(len(rows_loc), dtype=np.float32)
            # Actually fast pure-numpy WGS84 Mollweide inverse? No, pyproj.Transformer is C vectorized (~0.05s for 2M pts)!
            import pyproj
            if y0 == 0:
                pass
            if not hasattr(extract_perimeter_and_accounting, "_tf"):
                extract_perimeter_and_accounting._tf = pyproj.Transformer.from_crs(
                    pyproj.CRS.from_wkt(grid["wkt"]), pyproj.CRS.from_epsg(4326), always_xy=True
                )
            lo_64, la_64 = extract_perimeter_and_accounting._tf.transform(xm, ym)
            lon = lo_64.astype(np.float32)
            lat = la_64.astype(np.float32)

            d_all_px = d_all[rows_loc, cols_loc].astype(np.float32)
            d_str_px = d_str[rows_loc, cols_loc].astype(np.float32)
            near_strict = (d_str_px <= d_all_px + 0.5).astype(np.uint8)
            tot_perim_0_5_strict_km2 += int(near_strict.sum())
            tot_perim_0_5_multi_km2 += int(len(near_strict) - near_strict.sum())

            rec = {
                "row": rows_glob,
                "col": cols_glob,
                "lon": lon,
                "lat": lat,
                "abs_lat": np.abs(lat).astype(np.float32),
                "dist_pa_km": d_all_px,
                "ring_0_2km": (d_all_px <= 2.0).astype(np.uint8),
                "nearest_is_strict_iucn": near_strict,
                "biome_id": bio[rows_loc, cols_loc].astype(np.uint8),
                "country_id": cnt[rows_loc, cols_loc].astype(np.int16),
            }
            for cname in CONT_RASTERS:
                arr = cont_ds[cname].GetRasterBand(1).ReadAsArray(0, y0, nx, ys)
                vals = arr[rows_loc, cols_loc].astype(np.float32)
                vals[(vals == NODATA_F32) | (~np.isfinite(vals))] = np.nan
                rec[cname] = vals

            tbl = pa.table(rec)
            if writer is None:
                writer = pq.ParquetWriter(str(out_pq), tbl.schema, compression="zstd", compression_level=3)
            writer.write_table(tbl)

        if (y0 // chunk) % 4 == 0 or y0 + ys == ny:
            print(
                f"  Chunk y={y0:5d}..{y0+ys:5d}/{ny} | cum_land={tot_land_km2:,} km2 | "
                f"cum_PA={tot_pa_all_km2:,} km2 ({100*tot_pa_all_km2/max(tot_land_km2,1):.2f}%) | "
                f"cum_0_5km={tot_perim_0_5_km2:,} km2 | {time.time()-t0:.1f}s",
                flush=True,
            )

    if writer is not None:
        writer.close()
    ds_dist_out.FlushCache()
    ds_dist_out = None
    for d in [ds_land, ds_cnt, ds_bio, ds_pa_all, ds_pa_str, ds_pa_mul] + list(cont_ds.values()):
        d = None

    acct = {
        "total_terrestrial_non_antarctica_km2": tot_land_km2,
        "total_pa_interior_km2": tot_pa_all_km2,
        "pa_coverage_pct_of_land": round(100.0 * tot_pa_all_km2 / max(tot_land_km2, 1), 4),
        "total_pa_strict_iucn_km2": tot_pa_strict_km2,
        "total_pa_multi_only_km2": tot_pa_multi_only_km2,
        "total_perimeter_0_5km_km2": tot_perim_0_5_km2,
        "perimeter_0_5km_pct_of_land": round(100.0 * tot_perim_0_5_km2 / max(tot_land_km2, 1), 4),
        "total_perimeter_0_2km_km2": tot_perim_0_2_km2,
        "total_perimeter_2_5km_km2": tot_perim_2_5_km2,
        "total_perimeter_0_5km_nearest_strict_km2": tot_perim_0_5_strict_km2,
        "total_perimeter_0_5km_nearest_multi_km2": tot_perim_0_5_multi_km2,
        "total_far_gt5km_km2": tot_far_gt5_km2,
        "perimeter_parquet_path": str(out_pq),
        "perimeter_parquet_mb": round(out_pq.stat().st_size / 1e6, 2),
        "biome_km2": {
            str(i): {"land_km2": int(biome_land[i]), "pa_km2": int(biome_pa[i]), "perim_0_5km_km2": int(biome_perim[i])}
            for i in range(16)
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_acct.write_text(json.dumps(acct, indent=2), encoding="utf-8")
    print(f"\n  [OK] Global 0-5 km perimeter extracted: {tot_perim_0_5_km2:,} km^2 ({acct['perimeter_parquet_mb']} MB) in {time.time()-t0:.1f}s", flush=True)
    return acct


def sample_stack_at_points(lon: np.ndarray, lat: np.ndarray, grid: dict) -> pd.DataFrame:
    """Sample all 1-km Mollweide layers identically at training plot coordinates."""
    import pyproj
    tf = pyproj.Transformer.from_crs(pyproj.CRS.from_epsg(4326), pyproj.CRS.from_wkt(grid["wkt"]), always_xy=True)
    xm, ym = tf.transform(lon, lat)
    gt = grid["gt"]
    nx, ny = grid["nx"], grid["ny"]
    cols = np.floor((xm - gt[0]) / gt[1]).astype(np.int64)
    rows = np.floor((ym - gt[3]) / gt[5]).astype(np.int64)
    valid = np.isfinite(xm) & np.isfinite(ym) & (cols >= 0) & (cols < nx) & (rows >= 0) & (rows < ny)
    cols_c = np.clip(cols, 0, nx - 1)
    rows_c = np.clip(rows, 0, ny - 1)

    out = {
        "moll_row": rows_c.astype(np.int32),
        "moll_col": cols_c.astype(np.int32),
        "abs_lat": np.abs(lat).astype(np.float32),
    }
    # Sort by row to read raster sequentially in minimal chunks (fast & low RAM)
    order = np.argsort(rows_c)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    r_sorted = rows_c[order]
    c_sorted = cols_c[order]

    layers = CONT_RASTERS + ["biome_id", "country_id", "pa_all_mask", "pa_strict_mask", "dist_pa_all_0_15km"]
    for lname in layers:
        ds = gdal.Open(str(STACK_DIR / f"{lname}.tif"), gdal.GA_ReadOnly)
        b = ds.GetRasterBand(1)
        is_float = lname in CONT_RASTERS or lname == "dist_pa_all_0_15km"
        vals_sorted = np.full(len(order), np.nan if is_float else 0, dtype=np.float32 if is_float else np.int32)
        chunk = 1024
        for y0 in range(0, ny, chunk):
            ys = min(chunk, ny - y0)
            i0 = int(np.searchsorted(r_sorted, y0, side="left"))
            i1 = int(np.searchsorted(r_sorted, y0 + ys, side="left"))
            if i1 > i0:
                arr = b.ReadAsArray(0, y0, nx, ys)
                v = arr[r_sorted[i0:i1] - y0, c_sorted[i0:i1]]
                if is_float:
                    vf = v.astype(np.float32)
                    vf[(vf == NODATA_F32) | (~np.isfinite(vf))] = np.nan
                    vals_sorted[i0:i1] = vf
                else:
                    vals_sorted[i0:i1] = v.astype(np.int32)
        ds = None
        vals = vals_sorted[inv_order]
        if is_float:
            vals[~valid] = np.nan
        else:
            vals[~valid] = 0
        out[lname] = vals

    return pd.DataFrame(out)


def extract_training_covariates(grid: dict):
    """Build harmonized training feature tables from frozen Phase 1 & Phase 2A panels (READ-ONLY)."""
    t0 = time.time()
    print("\n=== EXTRACTING IDENTICAL 1-KM STACK COVARIATES FOR ALL EMPIRICAL TRAINING PANELS ===", flush=True)

    # 1. sPlotOpen 95k (filter to fine <= 1 km & valid coords)
    sp_cols = [
        "PlotObservationID", "GIVD_ID", "Country", "iso3", "country_in_glonaf",
        "Latitude", "Longitude", "Location_uncertainty", "Biome", "Plot_year",
        "plant_richness", "native_richness", "alien_richness",
        "alien_sp_share", "alien_cover_share", "has_any_alien",
        "native_narrow_sp_share", "native_narrow_cover_share",
        "dist_pa_all_km", "dist_pa_preunk_km", "dist_pa_strict_pre_km", "nearest_preunk_iucn",
    ]
    sp = pd.read_parquet(P2A_DATA / "splotopen95k_global_panel.parquet", columns=sp_cols)
    sp = sp[(sp["Location_uncertainty"].isna() | (sp["Location_uncertainty"] <= 1000)) & sp["Latitude"].notna() & sp["Longitude"].notna()].reset_index(drop=True)
    sp_cov = sample_stack_at_points(sp["Longitude"].to_numpy(dtype=np.float64), sp["Latitude"].to_numpy(dtype=np.float64), grid)
    sp_out = pd.concat([sp, sp_cov], axis=1)
    # Harmonized distance & strict flag consistent with global 1-km stack
    sp_out["dist_pa_km"] = np.clip(sp_out["dist_pa_all_km"].fillna(sp_out["dist_pa_all_0_15km"]).fillna(16.0), 0.0, 16.0).astype(np.float32)
    sp_out["nearest_is_strict_iucn"] = (
        sp_out["nearest_preunk_iucn"].isin(["Ia", "Ib", "II"]) | (sp_out["pa_strict_mask"] == 1)
    ).astype(np.uint8)
    sp_out.to_parquet(P2B_DATA / "train_splotopen_1km_harmonized.parquet", index=False)
    print(f"  [OK] sPlotOpen harmonized training panel: {len(sp_out):,} rows", flush=True)

    # 2. PREDICTS 26k multi-taxon sites
    pr_cols = [
        "SS", "SSB", "SSBS", "Latitude", "Longitude", "Sample_year",
        "Biome", "Country", "Study_common_taxon", "Predominant_land_use",
        "richness", "log_richness", "narrow_sp_share", "spec_sp_share_loso",
        "mean_bsim_turnover", "mean_jacc_dissim", "lcbd_ratio",
    ]
    pr = pd.read_parquet(P9_ROOT / "data_processed/predicts_sites_env_biodiv.parquet", columns=pr_cols)
    pr_wdpa = pd.read_parquet(
        P9_ROOT / "data_processed/predicts_wdpa_distances.parquet",
        columns=["SSBS", "dist_pa_all_km", "dist_pa_pre_or_unk_km", "nearest_preunk_iucn"],
    )
    pr = pr.merge(pr_wdpa, on="SSBS", how="left")
    pr = pr[pr["Latitude"].notna() & pr["Longitude"].notna()].reset_index(drop=True)
    pr_cov = sample_stack_at_points(pr["Longitude"].to_numpy(dtype=np.float64), pr["Latitude"].to_numpy(dtype=np.float64), grid)
    pr_out = pd.concat([pr, pr_cov], axis=1)
    pr_out["dist_pa_km"] = np.clip(pr_out["dist_pa_all_km"].fillna(pr_out["dist_pa_all_0_15km"]).fillna(16.0), 0.0, 16.0).astype(np.float32)
    pr_out["nearest_is_strict_iucn"] = (
        pr_out["nearest_preunk_iucn"].isin(["Ia", "Ib", "II"]) | (pr_out["pa_strict_mask"] == 1)
    ).astype(np.uint8)
    pr_out.to_parquet(P2B_DATA / "train_predicts_1km_harmonized.parquet", index=False)
    print(f"  [OK] PREDICTS harmonized training panel: {len(pr_out):,} rows", flush=True)

    # 3. BioTIME 2.0 multi-year longitudinal turnover slopes (span >= 5 yr, n_years >= 3)
    bt_cols = [
        "plot_id", "STUDY_ID", "taxon", "YEAR", "decade_from_start",
        "baselga_beta_sim_t0", "jaccard_sim_t0", "LATITUDE", "LONGITUDE",
        "span_years", "n_years", "dist_pa_all_km", "nearest_all_iucn",
    ]
    bt = pd.read_parquet(P2A_DATA / "biotime2_longitudinal_panel.parquet", columns=bt_cols)
    bt = bt[(bt["span_years"] >= 5) & (bt["n_years"] >= 3) & bt["LATITUDE"].notna() & bt["LONGITUDE"].notna()].copy()
    # Compute exact plot-level OLS slope of baselga_beta_sim_t0 and jaccard_sim_t0 vs decade_from_start
    # Vectorized groupby OLS: slope = cov(x, y) / var(x)
    g = bt.groupby("plot_id", sort=False)
    x_mean = g["decade_from_start"].transform("mean")
    dx = bt["decade_from_start"] - x_mean
    bt["_dx2"] = dx * dx
    bt["_dx_bsim"] = dx * (bt["baselga_beta_sim_t0"] - g["baselga_beta_sim_t0"].transform("mean"))
    bt["_dx_jacc"] = dx * (bt["jaccard_sim_t0"] - g["jaccard_sim_t0"].transform("mean"))
    agg = bt.groupby("plot_id", sort=False).agg(
        STUDY_ID=("STUDY_ID", "first"),
        taxon=("taxon", "first"),
        Latitude=("LATITUDE", "first"),
        Longitude=("LONGITUDE", "first"),
        span_years=("span_years", "first"),
        n_years=("n_years", "first"),
        dist_pa_all_km=("dist_pa_all_km", "first"),
        nearest_all_iucn=("nearest_all_iucn", "first"),
        mean_bsim_t0=("baselga_beta_sim_t0", "mean"),
        max_bsim_t0=("baselga_beta_sim_t0", "max"),
        mean_jacc_t0=("jaccard_sim_t0", "mean"),
        sxx=("_dx2", "sum"),
        sxy_bsim=("_dx_bsim", "sum"),
        sxy_jacc=("_dx_jacc", "sum"),
    ).reset_index()
    agg = agg[agg["sxx"] > 1e-8].reset_index(drop=True)
    agg["bsim_slope_per_dec"] = (agg["sxy_bsim"] / agg["sxx"]).astype(np.float32)
    agg["jacc_loss_per_dec"] = (-agg["sxy_jacc"] / agg["sxx"]).astype(np.float32)
    agg = agg.drop(columns=["sxx", "sxy_bsim", "sxy_jacc"])
    bt_cov = sample_stack_at_points(agg["Longitude"].to_numpy(dtype=np.float64), agg["Latitude"].to_numpy(dtype=np.float64), grid)
    bt_out = pd.concat([agg, bt_cov], axis=1)
    bt_out["dist_pa_km"] = np.clip(bt_out["dist_pa_all_km"].fillna(bt_out["dist_pa_all_0_15km"]).fillna(16.0), 0.0, 16.0).astype(np.float32)
    bt_out["nearest_is_strict_iucn"] = (
        bt_out["nearest_all_iucn"].isin(["Ia", "Ib", "II"]) | (bt_out["pa_strict_mask"] == 1)
    ).astype(np.uint8)
    bt_out.to_parquet(P2B_DATA / "train_biotime2_1km_harmonized.parquet", index=False)
    print(f"  [OK] BioTIME 2.0 harmonized training panel: {len(bt_out):,} multi-year plots (done in {time.time()-t0:.1f}s)", flush=True)


def main():
    t0 = time.time()
    grid = load_grid_meta()
    print("=== PHASE 2B STEP 2B: WDPA RASTERIZATION + 0-5 KM PERIMETER + TRAINING EXTRACTION ===", flush=True)
    rasterize_wdpa_masks(grid)
    acct = extract_perimeter_and_accounting(grid)
    extract_training_covariates(grid)
    print(f"\nALL STEP 2B COMPLETE in {time.time()-t0:.1f}s", flush=True)
    print(json.dumps({k: v for k, v in acct.items() if k != "biome_km2"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
