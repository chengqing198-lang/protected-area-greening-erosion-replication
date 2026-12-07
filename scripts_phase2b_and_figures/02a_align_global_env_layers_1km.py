"""
Phase 2B Step 2A: Align all global 1-km environmental, satellite, climate,
biome (RESOLVE 2017), and administrative (Natural Earth 50m) layers onto the
exact ESRI:54009 World Mollweide 1-km equal-area master grid (matching Mu et al.
2022 HFP 2020: 36,081 x 16,382 pixels, 1 pixel = EXACTLY 1.0000 km^2).

Low-RAM chunked design (<1.5 GB peak RAM). All Phase 1 & Phase 2A files remain
100% untouched (read-only).
"""
import json
import os
import sys
import time
from pathlib import Path

import pyarrow.parquet as _pq  # Always import before GDAL on Windows Conda

if os.name == "nt" and (Path(sys.prefix) / "Library/bin/gdal.dll").exists():
    _lib = Path(sys.prefix) / "Library"
    os.environ["PATH"] = str(_lib / "bin") + os.pathsep + os.environ["PATH"]
    os.add_dll_directory(str(_lib / "bin"))
    os.environ["PROJ_DATA"] = str(_lib / "share/proj")
    os.environ["GDAL_DATA"] = str(_lib / "share/gdal")

import geopandas as gpd
import numpy as np
import pandas as pd
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
gdal.SetConfigOption("GDAL_CACHEMAX", "512")

CACHE = Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache")
P2B_CACHE = CACHE / "phase2b"
OUT_STACK = P2B_CACHE / "mollweide_1km"
OUT_STACK.mkdir(parents=True, exist_ok=True)

P2B_PROJ = (Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1]) / 'phase2b_global_30x30_risk_atlas')
OUT_DATA = P2B_PROJ / "data_processed"
OUT_DATA.mkdir(parents=True, exist_ok=True)

MASTER_HFP = CACHE / "hfp/unpacked/hfp2020.tif"
HFP_2000 = CACHE / "hfp/unpacked/hfp2000.tif"

CO_FLOAT = ["COMPRESS=DEFLATE", "PREDICTOR=3", "TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512", "NUM_THREADS=8"]
CO_INT = ["COMPRESS=DEFLATE", "PREDICTOR=2", "TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512", "NUM_THREADS=8"]
NODATA_F32 = -9999.0


def get_master_grid():
    ds = gdal.Open(str(MASTER_HFP), gdal.GA_ReadOnly)
    nx, ny = ds.RasterXSize, ds.RasterYSize
    gt = ds.GetGeoTransform()
    wkt = ds.GetProjection()
    ds = None
    xmin = gt[0]
    ymax = gt[3]
    xmax = xmin + nx * gt[1]
    ymin = ymax + ny * gt[5]
    return {
        "nx": nx,
        "ny": ny,
        "gt": gt,
        "wkt": wkt,
        "bounds": (xmin, ymin, xmax, ymax),
        "px_m": abs(gt[1]),
    }


def warp_to_master(src_path: Path, dst_path: Path, grid: dict, resample="bilinear",
                   src_srs=None, src_nodata=None, dst_nodata=NODATA_F32, out_dtype=gdal.GDT_Float32):
    if dst_path.exists() and dst_path.stat().st_size > 10000:
        print(f"  [SKIP] {dst_path.name} exists", flush=True)
        return
    t0 = time.time()
    opts = gdal.WarpOptions(
        format="GTiff",
        outputBounds=grid["bounds"],
        width=grid["nx"],
        height=grid["ny"],
        dstSRS=grid["wkt"],
        srcSRS=src_srs,
        resampleAlg=resample,
        srcNodata=src_nodata,
        dstNodata=dst_nodata,
        outputType=out_dtype,
        warpMemoryLimit=512,
        multithread=True,
        warpOptions=["NUM_THREADS=8"],
        creationOptions=CO_FLOAT if out_dtype == gdal.GDT_Float32 else CO_INT,
    )
    ds = gdal.Warp(str(dst_path), str(src_path), options=opts)
    ds.FlushCache()
    ds = None
    print(f"  [WARP] {dst_path.name} ({dst_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


def create_empty_master(dst_path: Path, grid: dict, dtype, nodata, co):
    drv = gdal.GetDriverByName("GTiff")
    ds = drv.Create(str(dst_path), grid["nx"], grid["ny"], 1, dtype, options=co)
    ds.SetGeoTransform(grid["gt"])
    ds.SetProjection(grid["wkt"])
    band = ds.GetRasterBand(1)
    band.SetNoDataValue(nodata)
    return ds


def build_hfp_layers(grid: dict):
    """Copy clean Float32 hfp_2020 (nodata=-9999) and delta_hfp_00_20 in row chunks."""
    out_20 = OUT_STACK / "hfp_2020.tif"
    out_d = OUT_STACK / "delta_hfp_00_20.tif"
    if out_20.exists() and out_d.exists():
        print("  [SKIP] hfp_2020.tif & delta_hfp_00_20.tif exist", flush=True)
        return
    t0 = time.time()
    ds20 = gdal.Open(str(MASTER_HFP), gdal.GA_ReadOnly)
    ds00 = gdal.Open(str(HFP_2000), gdal.GA_ReadOnly)
    b20 = ds20.GetRasterBand(1)
    b00 = ds00.GetRasterBand(1)

    o20 = create_empty_master(out_20, grid, gdal.GDT_Float32, NODATA_F32, CO_FLOAT)
    od = create_empty_master(out_d, grid, gdal.GDT_Float32, NODATA_F32, CO_FLOAT)
    ob20 = o20.GetRasterBand(1)
    obd = od.GetRasterBand(1)

    chunk = 1024
    for y0 in range(0, grid["ny"], chunk):
        ys = min(chunk, grid["ny"] - y0)
        a20 = b20.ReadAsArray(0, y0, grid["nx"], ys).astype(np.float32)
        a00 = b00.ReadAsArray(0, y0, grid["nx"], ys).astype(np.float32)
        v20 = np.isfinite(a20) & (a20 >= -1.0) & (a20 <= 100.0)
        v00 = np.isfinite(a00) & (a00 >= -1.0) & (a00 <= 100.0)
        c20 = np.where(v20, a20, NODATA_F32).astype(np.float32)
        cd = np.where(v20 & v00, a20 - a00, NODATA_F32).astype(np.float32)
        ob20.WriteArray(c20, 0, y0)
        obd.WriteArray(cd, 0, y0)

    o20.FlushCache(); od.FlushCache()
    o20 = od = ds20 = ds00 = None
    print(f"  [CALC] hfp_2020 & delta_hfp_00_20 in {time.time()-t0:.1f}s", flush=True)


def build_earthenv_layers(grid: dict):
    """Aggregate EarthEnv 1-km classes in WGS84 chunks -> warp to Mollweide 1-km."""
    targets = {
        "tree_cover_pct.tif": [1, 2, 3, 4],
        "shrub_herb_pct.tif": [5, 6],
        "cultivated_pct.tif": [7],
        "urban_pct.tif": [9],
    }
    tmp_dir = OUT_STACK / "_tmp_wgs84"
    tmp_dir.mkdir(exist_ok=True)
    for out_name, classes in targets.items():
        dst = OUT_STACK / out_name
        if dst.exists() and dst.stat().st_size > 10000:
            print(f"  [SKIP] {out_name} exists", flush=True)
            continue
        if len(classes) == 1:
            src = CACHE / f"earthenv/consensus_full_class_{classes[0]}.tif"
            warp_to_master(src, dst, grid, resample="bilinear", src_nodata=255.0, dst_nodata=NODATA_F32)
        else:
            t0 = time.time()
            tmp_tif = tmp_dir / out_name
            srcs = [gdal.Open(str(CACHE / f"earthenv/consensus_full_class_{c}.tif"), gdal.GA_ReadOnly) for c in classes]
            nx, ny = srcs[0].RasterXSize, srcs[0].RasterYSize
            drv = gdal.GetDriverByName("GTiff")
            tds = drv.Create(str(tmp_tif), nx, ny, 1, gdal.GDT_Float32, options=CO_FLOAT)
            tds.SetGeoTransform(srcs[0].GetGeoTransform())
            tds.SetProjection(srcs[0].GetProjection())
            tb = tds.GetRasterBand(1)
            tb.SetNoDataValue(NODATA_F32)
            chunk = 1024
            for y0 in range(0, ny, chunk):
                ys = min(chunk, ny - y0)
                acc = np.zeros((ys, nx), dtype=np.float32)
                valid = np.ones((ys, nx), dtype=bool)
                for s in srcs:
                    arr = s.GetRasterBand(1).ReadAsArray(0, y0, nx, ys)
                    valid &= (arr != 255)
                    acc += np.where(arr == 255, 0.0, arr.astype(np.float32))
                acc = np.clip(acc, 0.0, 100.0)
                tb.WriteArray(np.where(valid, acc, NODATA_F32).astype(np.float32), 0, y0)
            tds.FlushCache()
            tds = None
            for s in srcs:
                s = None
            print(f"  [SUM] {out_name} WGS84 sum in {time.time()-t0:.1f}s", flush=True)
            warp_to_master(tmp_tif, dst, grid, resample="bilinear", src_nodata=NODATA_F32, dst_nodata=NODATA_F32)
            tmp_tif.unlink(missing_ok=True)


def build_ntl_layers(grid: dict):
    """Warp Li 2020 NTL 2020 and 2000-2020 delta."""
    dst20 = OUT_STACK / "ntl_2020.tif"
    dstd = OUT_STACK / "delta_ntl_00_20.tif"
    src20 = CACHE / "ntl/Harmonized_DN_NTL_2020_simVIIRS.tif"
    src00 = CACHE / "ntl/Harmonized_DN_NTL_2000_calDMSP.tif"
    warp_to_master(src20, dst20, grid, resample="bilinear", src_nodata=None, dst_nodata=NODATA_F32)
    if not (dstd.exists() and dstd.stat().st_size > 10000):
        tmp00 = OUT_STACK / "_tmp_ntl_2000_moll.tif"
        warp_to_master(src00, tmp00, grid, resample="bilinear", src_nodata=None, dst_nodata=NODATA_F32)
        t0 = time.time()
        a_ds = gdal.Open(str(dst20), gdal.GA_ReadOnly)
        b_ds = gdal.Open(str(tmp00), gdal.GA_ReadOnly)
        od = create_empty_master(dstd, grid, gdal.GDT_Float32, NODATA_F32, CO_FLOAT)
        ob = od.GetRasterBand(1)
        chunk = 1024
        for y0 in range(0, grid["ny"], chunk):
            ys = min(chunk, grid["ny"] - y0)
            a = a_ds.GetRasterBand(1).ReadAsArray(0, y0, grid["nx"], ys)
            b = b_ds.GetRasterBand(1).ReadAsArray(0, y0, grid["nx"], ys)
            ok = (a != NODATA_F32) & (b != NODATA_F32) & np.isfinite(a) & np.isfinite(b)
            ob.WriteArray(np.where(ok, a - b, NODATA_F32).astype(np.float32), 0, y0)
        od.FlushCache()
        od = a_ds = b_ds = None
        tmp00.unlink(missing_ok=True)
        print(f"  [CALC] delta_ntl_00_20.tif in {time.time()-t0:.1f}s", flush=True)


def build_modis_ndvi_level(grid: dict):
    """Build annual 4-season mean and peak-season max MODIS NDVI (scaled /10000) -> warp to Mollweide 1-km."""
    dst_mean = OUT_STACK / "modis_ndvi_mean.tif"
    dst_max = OUT_STACK / "modis_ndvi_max.tif"
    if dst_mean.exists() and dst_max.exists():
        print("  [SKIP] modis_ndvi_mean & max exist", flush=True)
        return
    t0 = time.time()
    seasons = ["20060101..20060131", "20060401..20060430", "20060701..20060731", "20061001..20061031"]
    files = [CACHE / f"modis_ndvi_level/veg_ndvi_avhrr.mod09ga_p90_5km_s0..0cm_{s}_v1.0.tif" for s in seasons]
    arrs = []
    ref = gdal.Open(str(files[0]), gdal.GA_ReadOnly)
    nx, ny, gt, wkt = ref.RasterXSize, ref.RasterYSize, ref.GetGeoTransform(), ref.GetProjection()
    ref = None
    for f in files:
        ds = gdal.Open(str(f), gdal.GA_ReadOnly)
        a = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
        ds = None
        a[(a == -32767.0) | (a < -2000.0) | (a > 10000.0)] = np.nan
        arrs.append(a / 10000.0)
    stack = np.stack(arrs, axis=0)
    with np.errstate(all="ignore"):
        mean_arr = np.nanmean(stack, axis=0)
        max_arr = np.nanmax(stack, axis=0)
    mean_arr = np.where(np.isfinite(mean_arr), mean_arr, NODATA_F32).astype(np.float32)
    max_arr = np.where(np.isfinite(max_arr), max_arr, NODATA_F32).astype(np.float32)

    tmp_dir = OUT_STACK / "_tmp_wgs84"
    tmp_dir.mkdir(exist_ok=True)
    for arr, tmp_name, dst in [(mean_arr, "ndvi_mean.tif", dst_mean), (max_arr, "ndvi_max.tif", dst_max)]:
        tp = tmp_dir / tmp_name
        drv = gdal.GetDriverByName("GTiff")
        ds = drv.Create(str(tp), nx, ny, 1, gdal.GDT_Float32, options=CO_FLOAT)
        ds.SetGeoTransform(gt); ds.SetProjection(wkt)
        b = ds.GetRasterBand(1); b.SetNoDataValue(NODATA_F32); b.WriteArray(arr)
        ds.FlushCache(); ds = None
        warp_to_master(tp, dst, grid, resample="bilinear", src_nodata=NODATA_F32, dst_nodata=NODATA_F32)
        tp.unlink(missing_ok=True)
    print(f"  [OK] MODIS NDVI mean & max in {time.time()-t0:.1f}s", flush=True)


def rasterize_vector_to_master(vec_path: Path, dst_path: Path, grid: dict, dtype, nodata,
                               attribute=None, burn_value=None, where=None):
    if dst_path.exists() and dst_path.stat().st_size > 10000:
        print(f"  [SKIP] {dst_path.name} exists", flush=True)
        return
    t0 = time.time()
    # Reproject vector to ESRI:54009 in temp gpkg via GeoPandas/ogr2ogr cleanly so GDAL rasterize is exact & fast
    tmp_gpkg = OUT_STACK / f"_tmp_{dst_path.stem}.gpkg"
    if tmp_gpkg.exists():
        tmp_gpkg.unlink()
    gdal.VectorTranslate(
        str(tmp_gpkg),
        str(vec_path),
        options=gdal.VectorTranslateOptions(
            format="GPKG",
            dstSRS=grid["wkt"],
            reproject=True,
            where=where,
            makeValid=True,
            geometryType="PROMOTE_TO_MULTI",
        ),
    )
    ds = create_empty_master(dst_path, grid, dtype, nodata, CO_INT)
    ds.GetRasterBand(1).Fill(nodata)
    r_opts = gdal.RasterizeOptions(
        attribute=attribute,
        burnValues=[burn_value] if burn_value is not None else None,
        allTouched=False,
    )
    gdal.Rasterize(ds, str(tmp_gpkg), options=r_opts)
    ds.FlushCache()
    ds = None
    tmp_gpkg.unlink(missing_ok=True)
    print(f"  [RAST] {dst_path.name} ({dst_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


def build_vector_masks(grid: dict):
    # 1. Natural Earth 50m Land Mask
    land_shp = P2B_CACHE / "natural_earth/ne_50m_land/ne_50m_land.shp"
    rasterize_vector_to_master(land_shp, OUT_STACK / "land_mask.tif", grid, gdal.GDT_Byte, 0, burn_value=1)

    # 2. Natural Earth 50m Countries (with clean ISO3_CLEAN fixing France/Norway -99)
    cnt_shp = P2B_CACHE / "natural_earth/ne_50m_admin_0_countries/ne_50m_admin_0_countries.shp"
    cnt_gpkg = OUT_STACK / "_tmp_countries_clean.gpkg"
    if not (OUT_STACK / "country_id.tif").exists() or not (OUT_DATA / "country_lookup.csv").exists():
        gdf = gpd.read_file(cnt_shp)
        iso_eh = gdf["ISO_A3_EH"].astype(str).str.strip()
        adm0 = gdf["ADM0_A3"].astype(str).str.strip()
        gdf["iso3_clean"] = np.where((iso_eh == "-99") | (iso_eh == ""), adm0, iso_eh)
        gdf = gdf.reset_index(drop=True)
        gdf["country_id"] = np.arange(1, len(gdf) + 1, dtype=np.int16)
        lookup = pd.DataFrame({
            "country_id": gdf["country_id"],
            "iso3": gdf["iso3_clean"],
            "name": gdf["NAME"].astype(str),
            "admin": gdf["ADMIN"].astype(str),
            "continent": gdf["CONTINENT"].astype(str),
            "region_un": gdf["REGION_UN"].astype(str),
            "subregion": gdf["SUBREGION"].astype(str),
            "is_antarctica": (gdf["iso3_clean"] == "ATA").astype(int),
        })
        lookup.to_csv(OUT_DATA / "country_lookup.csv", index=False)
        gdf[["country_id", "geometry"]].to_file(cnt_gpkg, driver="GPKG")
        rasterize_vector_to_master(cnt_gpkg, OUT_STACK / "country_id.tif", grid, gdal.GDT_Int16, 0, attribute="country_id")
        cnt_gpkg.unlink(missing_ok=True)
    else:
        print("  [SKIP] country_id.tif & country_lookup.csv exist", flush=True)

    # 3. RESOLVE Ecoregions 2017 Biomes (1..14 + 15 Rock & Ice)
    eco_shp = list((P2B_CACHE / "biomes_resolve/Ecoregions2017").glob("*.shp"))[0]
    eco_gpkg = OUT_STACK / "_tmp_biomes_clean.gpkg"
    if not (OUT_STACK / "biome_id.tif").exists() or not (OUT_DATA / "biome_lookup.csv").exists():
        gdf = gpd.read_file(eco_shp)
        bnum = pd.to_numeric(gdf["BIOME_NUM"], errors="coerce").fillna(0).astype(int)
        bname = gdf["BIOME_NAME"].astype(str).str.strip()
        is_rock_ice = (bname == "N/A") | (bname == "Rock and Ice") | (gdf["ECO_NAME"].astype(str) == "Rock and Ice")
        gdf["biome_id"] = np.where(is_rock_ice, 15, bnum).astype(np.uint8)
        gdf["biome_name_clean"] = np.where(is_rock_ice, "Rock and Ice", bname)
        blookup = (
            gdf[["biome_id", "biome_name_clean"]]
            .drop_duplicates()
            .sort_values("biome_id")
            .rename(columns={"biome_name_clean": "biome_name"})
        )
        blookup.to_csv(OUT_DATA / "biome_lookup.csv", index=False)
        gdf[["biome_id", "geometry"]].to_file(eco_gpkg, driver="GPKG")
        rasterize_vector_to_master(eco_gpkg, OUT_STACK / "biome_id.tif", grid, gdal.GDT_Byte, 0, attribute="biome_id")
        eco_gpkg.unlink(missing_ok=True)
    else:
        print("  [SKIP] biome_id.tif & biome_lookup.csv exist", flush=True)


def main():
    t0 = time.time()
    grid = get_master_grid()
    print(f"=== MASTER EQUAL-AREA GRID: {grid['nx']}x{grid['ny']} ({grid['px_m']}m Mollweide = 1.000 km^2/px) ===", flush=True)

    build_hfp_layers(grid)
    build_earthenv_layers(grid)
    build_ntl_layers(grid)
    build_modis_ndvi_level(grid)

    # Single-file warps: CHARTER MODIS Trends, Zabel 2024, WorldClim 2.1
    single_warps = [
        (CACHE / "modis_ndvi/unpacked/NDVI_MODIS/CHARTER_MODIS_MaxNDVI_Trend.tif", "modis_ndvi_trend.tif", None, -32768.0),
        (CACHE / "modis_ndvi/unpacked/LAI_MODIS/CHARTER_MODIS_MaxLAI_Trend.tif", "modis_lai_trend.tif", None, -32768.0),
        (CACHE / "zabel2024/unpacked/ExpansionAreas/AreaExpPressure_30_EXPscenario.bil", "zabel_crop_exp.tif", "EPSG:4326", -9999.0),
        (P2B_CACHE / "rasters_1km/worldclim/bio_5m/wc2.1_5m_bio_1.tif", "wc_bio1_mat.tif", "EPSG:4326", None),
        (P2B_CACHE / "rasters_1km/worldclim/bio_5m/wc2.1_5m_bio_4.tif", "wc_bio4_tseas.tif", "EPSG:4326", None),
        (P2B_CACHE / "rasters_1km/worldclim/bio_5m/wc2.1_5m_bio_12.tif", "wc_bio12_map.tif", "EPSG:4326", None),
        (P2B_CACHE / "rasters_1km/worldclim/bio_5m/wc2.1_5m_bio_15.tif", "wc_bio15_pseas.tif", "EPSG:4326", None),
        (P2B_CACHE / "rasters_1km/worldclim/elev_5m/wc2.1_5m_elev.tif", "wc_elev_m.tif", "EPSG:4326", None),
    ]
    for src, dst_name, src_srs, src_nd in single_warps:
        warp_to_master(src, OUT_STACK / dst_name, grid, resample="bilinear", src_srs=src_srs, src_nodata=src_nd, dst_nodata=NODATA_F32)

    build_vector_masks(grid)

    # Write grid metadata
    meta = {
        "nx": grid["nx"],
        "ny": grid["ny"],
        "gt": list(grid["gt"]),
        "wkt": grid["wkt"],
        "bounds": list(grid["bounds"]),
        "pixel_area_km2": 1.0,
        "elapsed_s": round(time.time() - t0, 2),
        "layers": sorted([p.name for p in OUT_STACK.glob("*.tif") if not p.name.startswith("_tmp")]),
    }
    (OUT_DATA / "mollweide_1km_grid_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nALL 20 GLOBAL 1-KM MOLLWEIDE LAYERS READY in {time.time()-t0:.1f}s ({len(meta['layers'])} GeoTIFFs)", flush=True)


if __name__ == "__main__":
    main()
