"""Build geolocated PREDICTS environmental and community baselines from the local cache.

Run with the ecosystem-services-scenarios Python interpreter. All non-Parquet
working files remain on the cache volume. Site IDs and study IDs are the original
PREDICTS strings (including significant internal and trailing spaces).
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import uuid
import zipfile
import zlib

PROJECT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache")
OUT = PROJECT / "data_processed"
YEARS = (2000, 2005, 2010, 2015, 2020)

# Direct execution on Windows needs the selected Conda environment's GDAL DLL.
if os.name == "nt" and (Path(sys.prefix) / "Library/bin/gdal.dll").exists():
    lib = Path(sys.prefix) / "Library"
    os.environ["PATH"] = str(lib / "bin") + os.pathsep + os.environ["PATH"]
    _dll_dir = os.add_dll_directory(str(lib / "bin"))
    os.environ["PROJ_DATA"] = str(lib / "share/proj")
    os.environ["GDAL_DATA"] = str(lib / "share/gdal")
    from osgeo import gdal

os.environ["GDAL_PAM_ENABLED"] = "NO"
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyreadr
import rasterio
from pyproj import CRS, Geod, Transformer
from rasterio.windows import Window
from rasterio.transform import from_origin
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits


def unpack(archive):
    """Stream members to sibling unpacked/, validating CRC before publication."""
    root = (archive.parent / "unpacked").resolve()
    files = []
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            path = (root / info.filename).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Invalid archive member {info.filename}")
            if info.is_dir():
                continue
            files.append(path)
            if path.is_file() and path.stat().st_size == info.file_size:
                with path.open("rb") as existing:
                    crc = 0
                    for block in iter(lambda: existing.read(4 << 20), b""):
                        crc = zlib.crc32(block, crc)
                if crc == info.CRC:
                    continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{uuid.uuid4().hex}.partial")
            print(f"Extracting {archive.name} / {info.filename}", flush=True)
            try:
                with z.open(info) as source, tmp.open("xb") as dest:
                    shutil.copyfileobj(source, dest, 4 << 20)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    return files


META = [
    "SS", "SSB", "SSBS", "Latitude", "Longitude", "Sample_year",
    "Predominant_land_use", "Use_intensity", "Biome", "Realm", "Country",
    "UN_subregion", "Ecoregion", "Hotspot", "Wilderness_area",
    "Study_common_taxon", "Diversity_metric_type", "Sampling_effort",
]
VALUE = "Effort_corrected_measurement"
BIN = "Best_guess_binomial"
KEY = "Taxon_key"
RDS_ROWS = 3_250_404
GEO_SITES = 25_962


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_community():
    """Bound the working set while decoding the factor-rich R data frame."""
    rds = CACHE / "predicts/predicts_newbold.rds"
    site_parts, obs_parts, measured_sites, known_genera = [], [], set(), set()
    chunk = 350_000
    nrows = 0
    meta_raw = ["Sample_midpoint" if c == "Sample_year" else c for c in META]
    for start in range(0, RDS_ROWS, chunk):
        # One extra row in the final slice detects a changed RDS snapshot.
        d = pyreadr.read_r(str(rds), row_offset=start, row_limit=chunk)[None]
        known_genera.update(d.Genus.cat.categories)
        nrows += len(d)
        geo = d.Latitude.notna() & d.Longitude.notna()
        metadata = d.loc[geo, meta_raw].drop_duplicates()
        metadata["Sample_year"] = pd.to_datetime(metadata.pop("Sample_midpoint")).dt.year.astype("Int16")
        site_parts.append(metadata)
        m = d[VALUE].to_numpy(dtype="float64")
        require(not np.isinf(m).any() and not (m < 0).any(), "Unexpected RDS measurement")
        measured_sites.update(d.loc[geo & np.isfinite(m), "SSBS"].unique())
        obs = d.loc[geo & (m > 0), ["SSBS", BIN, "Taxon_name_entered", VALUE]].copy()
        # Taxon_key follows the original nonblank binomial/fallback rule even
        # when a filled binomial field is actually a local morphospecies code.
        raw = obs[BIN].astype("string").str.strip()
        entered = obs.pop("Taxon_name_entered").astype("string").str.strip()
        obs[KEY] = raw.where(raw.fillna("").ne(""), entered).astype("category")
        require(obs[KEY].notna().all() and not obs[KEY].eq("").any(), "Missing positive taxon key")
        obs_parts.append(obs)
        print(f"RDS rows read {nrows:,}; positive geolocated records {len(obs):,} in batch", flush=True)
        del d, obs, m, raw, entered
    require(nrows == RDS_ROWS, f"Unexpected RDS length {nrows}")
    sites = pd.concat(site_parts, ignore_index=True).drop_duplicates().reset_index(drop=True)
    require(sites.SSBS.is_unique and sites.SSBS.notna().all(), "Conflicting site metadata")
    require(len(sites) == GEO_SITES, f"Unexpected site count {len(sites)}")
    require(sites.Latitude.between(-90, 90).all() and sites.Longitude.between(-180, 180).all(),
            "Invalid site coordinates")
    sites = sites[META].copy()
    sites["has_measurement"] = sites.SSBS.isin(measured_sites)
    raw = pd.concat(obs_parts, ignore_index=True)
    raw[KEY] = raw[KEY].astype("category")
    raw["site"] = pd.Index(sites.SSBS).get_indexer(raw.pop("SSBS")).astype("int32")
    require(raw.site.min() >= 0, "Unmatched SSBS")
    # Reject malformed names, coded morphospecies and identification qualifiers.
    # PREDICTS' field is a best guess, not a validated nomenclatural authority.
    names = raw[BIN].astype("category")
    valid = {s for s in names.cat.categories
             if re.fullmatch(r"[A-Z][a-z-]+ [a-z][a-z-]+", s)
             and s.split()[0] in known_genera
             and s.split()[1] not in {"sp", "spp", "cf", "aff", "nr", "indet", "species",
                                      "unknown", "unidentified", "juvenile", "group", "morph", "nov"}}
    raw[BIN] = names.cat.remove_categories([s for s in names.cat.categories if s not in valid])
    gc.collect()
    return sites, raw


def ratio(numerator, denominator):
    """Undefined ratios remain missing, including comparisons of empty assemblages."""
    a, b = np.broadcast_arrays(numerator, denominator)
    return np.divide(a, b, out=np.full(a.shape, np.nan, dtype="float64"), where=b > 0)


def mean_peers(values, start):
    values[np.arange(len(values)), start + np.arange(len(values))] = np.nan
    return ratio(np.nansum(values, axis=1), np.isfinite(values).sum(axis=1))


def composition(sites, taxa):
    fields = ["lcbd_ratio", "mean_jacc_dissim", "mean_bsim_turnover", "mean_bsne_nested", "mean_bc_dissim"]
    out = np.full((len(sites), len(fields)), np.nan)
    community = csr_matrix((taxa[VALUE], (taxa.site, taxa[KEY].cat.codes)),
                           shape=(len(sites), len(taxa[KEY].cat.categories)))
    eligible = 0
    for ids in sites.groupby("SS", observed=True, sort=False).indices.values():
        n = len(ids)
        sub = community[ids]
        cols = np.unique(sub.indices)
        if n < 4 or len(cols) < 2:
            continue
        eligible += 1
        measured = sub[:, cols].toarray()
        presence = csr_matrix((measured > 0).astype("float32"))
        counts = np.diff(presence.indptr)
        abundance = sites.Diversity_metric_type.iloc[ids[0]] == "Abundance"
        # Hellinger uses each site's relative effort-corrected measurements.
        # Jaccard and the Baselga components use the separate binary matrix.
        totals = measured.sum(axis=1)
        h = np.sqrt(measured / np.where(totals > 0, totals, 1)[:, None])
        if np.any(h != h[0]):
            h -= h.mean(axis=0)
            sq = np.einsum("ij,ij->i", h, h)
            if sq.sum() > 0:
                out[ids, 0] = sq / sq.mean()
        for i in range(0, n, 128):
            j = min(n, i + 128)
            idx = ids[i:j]
            a = (presence[i:j] @ presence.T).toarray()
            richness_sum = counts[i:j, None] + counts[None, :]
            mismatches = richness_sum - 2 * a
            least_unshared = np.minimum(counts[i:j, None], counts[None, :]) - a
            sim = ratio(least_unshared, a + least_unshared)
            sor = ratio(mismatches, richness_sum)
            out[idx, 1] = mean_peers(ratio(mismatches, richness_sum - a), i)
            out[idx, 3] = mean_peers(sor - sim, i)
            out[idx, 2] = mean_peers(sim, i)
            if abundance:
                out[idx, 4] = mean_peers(cdist(measured[i:j], measured, metric="braycurtis"), i)
    print(f"B4 eligible studies {eligible}; all within-study peers used", flush=True)
    return pd.DataFrame(out, columns=fields)


def biodiversity(sites, obs):
    ab = sites.Diversity_metric_type.eq("Abundance")
    require(sites.groupby("SS", observed=True).Diversity_metric_type.nunique().eq(1).all(),
            "A study mixes measurement types")
    taxa = obs.groupby(["site", KEY], as_index=False, observed=True, sort=False)[VALUE].sum()
    meas_ok = sites.pop("has_measurement")
    by_site = taxa.groupby("site", sort=False)
    sites["richness"] = by_site.size().reindex(sites.index, fill_value=0).astype("int32")
    sites["log_richness"] = np.log1p(sites.richness.astype("float64"))
    total = by_site[VALUE].sum().reindex(sites.index, fill_value=0)
    sites["total_abundance"] = total.where(ab & meas_ok)
    sites["log_abundance"] = np.log1p(sites.total_abundance)
    rel = taxa[VALUE] / total.to_numpy()[taxa.site]
    shannon = (-rel * np.log(rel)).groupby(taxa.site).sum()
    sites["shannon_H"] = shannon.reindex(sites.index).where(ab & (total > 0))

    sp = obs.dropna(subset=[BIN]).groupby(["site", BIN], observed=True, sort=False,
                                         as_index=False)[VALUE].sum()
    scope = sp.site.to_numpy()
    gx = np.floor(sites.Longitude).astype("int32").to_numpy()
    gy = np.floor(sites.Latitude).astype("int32").to_numpy()
    sp["cell"] = (gx[scope] + 180) * 181 + (gy[scope] + 90)
    ranges = sp.groupby(BIN, observed=True).cell.nunique()
    sp["cells"] = sp[BIN].map(ranges).astype("int32")
    obs["n_cells_1deg"] = obs[BIN].map(ranges).astype("Int16")
    study = sites.SS.cat.codes.to_numpy()
    lu = sites.Predominant_land_use
    primary = lu.eq("Primary vegetation").to_numpy(dtype="int32")
    modified = (lu.isin(["Plantation forest", "Cropland", "Pasture", "Urban"]) |
                lu.str.contains("secondary", case=False, na=False)).to_numpy(dtype="int32")
    denom = pd.DataFrame({"study": study, "den_p": primary, "den_m": modified}).groupby("study").sum()
    sp["study"] = study[scope]
    sp["num_p"], sp["num_m"] = primary[scope], modified[scope]
    by = sp.groupby([BIN, "study"], observed=True, sort=False)[["num_p", "num_m"]].sum()
    by = by.join(denom, on="study")
    # Each contributing study enters a binomial's pool just once. Subtracting
    # the focal row removes *both* its occurrences and its sampling opportunities.
    other = by.groupby(level=BIN, observed=True).transform("sum") - by
    rate_p = ratio(other.num_p, other.den_p)
    rate_m = ratio(other.num_m, other.den_m)
    affinity = pd.Series(ratio(rate_p, rate_p + rate_m), index=by.index, name="aff_loso")
    sp = sp.join(affinity, on=[BIN, "study"], validate="many_to_one")
    lookup = pd.MultiIndex.from_arrays([obs[BIN], study[obs.site]])
    obs["aff_loso"] = affinity.reindex(lookup).to_numpy()
    # Independently reconstruct the complete score vector by explicitly excluding
    # the focal study before pooling. This also checks all unscorable combinations.
    records = by.reset_index()
    for focal, held in records.groupby("study", sort=False):
        rest = records.loc[records.study != focal].groupby(BIN, observed=True)[by.columns].sum()
        ref = rest.reindex(held[BIN])
        p = ratio(ref.num_p, ref.den_p)
        m = ratio(ref.num_m, ref.den_m)
        np.testing.assert_allclose(affinity.to_numpy()[held.index], ratio(p, p + m),
                                   equal_nan=True, rtol=1e-13)

    # Each species contributes once per site. Shares use resolved or scored
    # species only. A defined group can have zero narrow/specialist abundance.
    sp["inverse"] = 1 / sp.cells
    sp["narrow"] = sp.cells <= 2
    sp["wide"] = sp.cells >= 10
    sp["rarity_mass"] = sp.inverse * sp[VALUE]
    sp["narrow_mass"] = sp.narrow * sp[VALUE]
    sp["wide_mass"] = sp.wide * sp[VALUE]
    r = sp.groupby("site", sort=False)
    sites["n_resolved_sp"] = r.size().reindex(sites.index, fill_value=0).astype("int32")
    sites["rsr_mean"] = r.inverse.mean()
    sites["narrow_sp_share"] = r.narrow.mean()
    sites["rsr_abund_w"] = (r.rarity_mass.sum() / r[VALUE].sum()).where(ab)
    sites["narrow_abund_share"] = (r.narrow_mass.sum() / r[VALUE].sum()).where(ab)
    sites["log_narrow_abund"] = np.log1p(r.narrow_mass.sum()).where(ab)
    sites["log_widespread_abund"] = np.log1p(r.wide_mass.sum()).where(ab)

    scored = sp.dropna(subset=["aff_loso"]).copy()
    scored["specialist"] = scored.aff_loso >= 0.65
    scored["generalist"] = scored.aff_loso <= 0.35
    scored["specialist_mass"] = scored.specialist * scored[VALUE]
    scored["generalist_mass"] = scored.generalist * scored[VALUE]
    scored["aff_mass"] = scored.aff_loso * scored[VALUE]
    s = scored.groupby("site", sort=False)
    sites["n_loso_sp"] = s.size().reindex(sites.index, fill_value=0).astype("int32")
    sites["csi_primary_loso"] = s.aff_loso.mean()
    sites["spec_sp_share_loso"] = s.specialist.mean()
    sites["csi_primary_abund_loso"] = (s.aff_mass.sum() / s[VALUE].sum()).where(ab)
    sites["spec_abund_share_loso"] = (s.specialist_mass.sum() / s[VALUE].sum()).where(ab)
    sites["gen_abund_share_loso"] = (s.generalist_mass.sum() / s[VALUE].sum()).where(ab)
    sites["log_spec_abund_loso"] = np.log1p(s.specialist_mass.sum()).where(ab)
    sites["log_gen_abund_loso"] = np.log1p(s.generalist_mass.sum()).where(ab)
    print(f"LOSO independently checked for all {len(by):,} species-study combinations; "
          f"{affinity.notna().sum():,} scored. Computing exact pairwise distances.", flush=True)
    sites = pd.concat([sites, composition(sites, taxa)], axis=1)
    for name in ["SS", "SSBS", "Diversity_metric_type"]:
        obs[name] = sites[name].array.take(obs.site.to_numpy())
    fields = ["SS", "SSBS", BIN, KEY, VALUE, "Diversity_metric_type", "n_cells_1deg", "aff_loso"]
    return sites, obs[fields]


def sample(path, sites, lo, hi, schema, *, grid=None, units, multiplier=1.0):
    """Transform WGS84 points then read each occupied native block/strip group once."""
    with rasterio.open(path) as ds:
        require(ds.count == 1, f"Unexpected band count: {path}")
        if grid is None:
            require(ds.crs is not None, f"Missing CRS for {path}")
            crs, transform = CRS.from_wkt(ds.crs.to_wkt()), ds.transform
        else:
            crs, transform = grid
        require(transform.a > 0 and transform.e < 0 and transform.b == 0 and transform.d == 0,
                f"Unexpected raster orientation: {path}")
        lon, lat = sites.Longitude.to_numpy(), sites.Latitude.to_numpy()
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat, errcheck=True)
        require(np.isfinite(x).all() and np.isfinite(y).all(), f"CRS transform failed: {path}")
        ci, ri = ~transform * (np.asarray(x), np.asarray(y))
        col, row = np.floor(ci).astype(int), np.floor(ri).astype(int)
        inside = np.flatnonzero((row >= 0) & (row < ds.height) & (col >= 0) & (col < ds.width))
        result = np.full(len(sites), np.nan)
        bh, bw = ds.block_shapes[0]
        if bh == 1:
            bh = 16
        across = (ds.width + bw - 1) // bw
        tile = row[inside] // bh * across + col[inside] // bw
        order = np.argsort(tile, kind="stable")
        sorted_sites = inside[order]
        cuts = np.r_[0, np.flatnonzero(np.diff(tile[order])) + 1, len(order)]
        for left, right in zip(cuts[:-1], cuts[1:]):
            if left == right:
                continue
            idx = sorted_sites[left:right]
            r0, c0 = row[idx[0]] // bh * bh, col[idx[0]] // bw * bw
            window = Window(c0, r0, min(bw, ds.width - c0), min(bh, ds.height - r0))
            raster = ds.read(1, window=window, masked=True)
            values = raster[row[idx] - r0, col[idx] - c0].astype("float64").filled(np.nan)
            result[idx] = (values * ds.scales[0] + ds.offsets[0]) * multiplier
        result[~np.isfinite(result) | (result < lo) | (result > hi)] = np.nan
        if grid is None and len(inside):
            # Independent Rasterio point sampler checks block gathering and pixel indexing.
            audit = inside[::max(1, len(inside) // 23)]
            ref = np.array([float(v.data[0]) if not np.ma.getmaskarray(v)[0] else np.nan
                            for v in ds.sample(zip(np.asarray(x)[audit], np.asarray(y)[audit]), masked=True)])
            ref = (ref * ds.scales[0] + ds.offsets[0]) * multiplier
            ref[~np.isfinite(ref) | (ref < lo) | (ref > hi)] = np.nan
            np.testing.assert_allclose(result[audit], ref, equal_nan=True)
        record = {"file": path.relative_to(CACHE).as_posix(), "band": 1, "driver": ds.driver,
                  "shape": [ds.height, ds.width], "dtype": ds.dtypes[0], "source_nodata": str(ds.nodata),
                  "source_crs": str(ds.crs), "sampling_crs": crs.to_string(), "affine": list(transform)[:6],
                  "band_description": ds.descriptions[0], "band_unit": ds.units[0],
                  "scale": ds.scales[0], "offset": ds.offsets[0], "extra_multiplier": multiplier,
                  "interpretation": units, "in_bounds": len(inside), "valid": int(np.isfinite(result).sum())}
        print(json.dumps(record, ensure_ascii=True), flush=True)
        schema.append(record)
        return result


def zabel(sites, schema):
    archive = CACHE / "zabel2024/ExpansionAreas.zip"
    members = unpack(archive)
    folder = next(p.parent for p in members if p.name == "data_description.txt")
    require("WGS84" in (folder / "data_description.txt").read_text(), "Unexpected Zabel CRS")
    # Verified against the archive's four NetCDF longitude/latitude arrays and
    # cell-by-cell equality of their values to the corresponding BIL arrays.
    # The BIL headers place centers a quarter degree east and south of NetCDF.
    nc_crc = {"AreaExpPressure_30_CONscenario.nc4": 0x806d1898,
              "AreaExpPressure_30_EXPscenario.nc4": 0x2399c339,
              "ProfitabilityRanking_1to30_CONscenario.netcdf": 0xbe59eafd,
              "ProfitabilityRanking_1to30_EXPscenario.netcdf": 0xc13443ba}
    with zipfile.ZipFile(archive) as z:
        for name, crc in nc_crc.items():
            require(z.getinfo("ExpansionAreas/" + name).CRC == crc, "Reinspect Zabel coordinate variables")
    grid = (CRS("EPSG:4326"), from_origin(-180, 90, 0.5, 0.5))
    geod = Geod(ellps="WGS84")
    north_edges = 90 - np.arange(360) * 0.5
    cell_km2 = np.array([abs(geod.polygon_area_perimeter(
        [0, .5, .5, 0], [y, y, y - .5, y - .5])[0]) / 1e6 for y in north_edges])
    for scenario in ["EXP", "CON"]:
        suffix = scenario.lower()
        area = folder / f"AreaExpPressure_30_{scenario}scenario.bil"
        csv = pd.read_csv(folder / f"AreaExpPressure_1to30_{scenario}scenario.csv",
                          sep=";", encoding="latin1")
        total_km2 = csv["Area under expansion pressure [km^2] 30 %"].sum()
        with rasterio.open(area) as src:
            raw = src.read(1, masked=True)
            require(raw.shape == (360, 720), "Unexpected Zabel dimensions")
            factor = raw.sum(dtype="float64") / total_km2
            require(abs(factor / 100 - 1) < 0.005, f"Zabel unit mismatch: {factor}")
            require(np.ma.all(raw * .01 <= 1.01 * cell_km2[:, None]), "Zabel exceeds cell area tolerance")
        # A raw pixel can exceed 300,000 in a half-degree cell. Both published
        # country totals and cell sizes support treating the stored numbers as ha.
        # The NetCDF's km² label is inconsistent with its actual numeric payload.
        print(f"Zabel {scenario}: raster sum / national km2 sum = {factor:.6f}; "
              f"CSV schema = {csv.columns.tolist()}", flush=True)
        sites[f"zabel_crop_{suffix}"] = sample(area, sites, 0, 3200, schema, grid=grid,
                                              units="km2/cell, stored area divided by 100", multiplier=.01)
        rank = folder / f"ProfitabilityRanking_1to30_{scenario}scenario.bil"
        sites[f"zabel_rank_{suffix}"] = sample(rank, sites, 1, 30, schema, grid=grid,
                                               units="global expansion percentile 1..30; zero is unranked")
    sites["zabel_crop_con_minus_exp"] = sites.zabel_crop_con - sites.zabel_crop_exp


def environment(sites):
    schema = []
    classes = {i: sample(CACHE / f"earthenv/consensus_full_class_{i}.tif", sites, 0, 100,
                         schema, units="percent consensus prevalence") for i in (1, 2, 3, 4, 5, 6, 7, 9)}
    for name, last in [("tree_cover", 4), ("woody", 5), ("nat_veg", 6)]:
        summed = np.sum([classes[i] for i in range(1, last + 1)], axis=0)
        print(f"EarthEnv {name}: finite sums above 100 clipped: {int((summed > 100).sum())}", flush=True)
        sites[f"earthenv_{name}_pct"] = np.clip(summed, 0, 100)
    sites["earthenv_cropland_pct"], sites["earthenv_urban_pct"] = classes[7], classes[9]

    trends = {"CHARTER_MODIS_MaxNDVI_Trend.tif": "modis_max_ndvi_trend_raw",
              "CHARTER_MODIS_TI_NDVI_Trend.tif": "modis_ti_ndvi_trend_raw",
              "CHARTER_MODIS_MaxLAI_Trend.tif": "modis_max_lai_trend_raw"}
    for name in ("NDVI_MODIS", "LAI_MODIS"):
        for path in unpack(CACHE / f"modis_ndvi/{name}.zip"):
            sites[trends[path.name]] = sample(path, sites, -np.inf, np.inf, schema,
                                              units="2000-2019 linear trend; native slope units undeclared")
    sites["modis_ndvi_mean"] = np.nan
    sites["modis_lai_mean"] = np.nan
    print("MODIS archives contain trend slopes only; physical NDVI/LAI means unavailable.", flush=True)

    year = sites.Sample_year.to_numpy(dtype="float64", na_value=np.nan)
    epochs = np.asarray(YEARS)
    nearest = np.abs(year[:, None] - epochs[None, :]).argmin(axis=1)
    have_year = np.isfinite(year)
    sites["pressure_match_year"] = pd.array(np.where(have_year, epochs[nearest], np.nan), dtype="Int16")
    for kind, hi, units in [("hfp", 50, "human footprint score"), ("ntl", 63, "harmonized DN")]:
        for y in YEARS:
            if kind == "hfp":
                path, = unpack(CACHE / f"hfp/hfp{y}.zip")
            else:
                path, = (CACHE / "ntl").glob(f"Harmonized_DN_NTL_{y}_*.tif")
            sites[f"{kind}_{y}"] = sample(path, sites, 0, hi, schema, units=units)
        values = sites[[f"{kind}_{y}" for y in YEARS]].to_numpy()
        sites[f"{kind}_matched"] = np.where(have_year, values[np.arange(len(sites)), nearest], np.nan)
        sites[f"delta_{kind}_2000_2020"] = sites[f"{kind}_2020"] - sites[f"{kind}_2000"]
    zabel(sites, schema)
    return schema


def validate(sites, sparse):
    require(len(sites) == GEO_SITES and sites.SSBS.is_unique, "Site key mismatch")
    require(len(sparse) == 402_057 and (sparse[VALUE] > 0).all(), "Positive record count/value mismatch")
    require(sparse.SSBS.isin(sites.SSBS).all(), "Orphan observation")
    require(sparse.n_cells_1deg.notna().equals(sparse[BIN].notna()), "Range support mismatch")
    present = sparse.loc[sparse[BIN].notna(), ["SSBS", BIN, "n_cells_1deg"]].drop_duplicates()
    coords = np.floor(sites.set_index("SSBS")[["Longitude", "Latitude"]]).astype("int32")
    cells = present.join(coords, on="SSBS")[[BIN, "Longitude", "Latitude"]].drop_duplicates()
    check_ranges = cells.groupby(BIN, observed=True).size()
    np.testing.assert_array_equal(present.n_cells_1deg.to_numpy(dtype="int32"),
                                  present[BIN].map(check_ranges).astype("int32"))
    require(not (sparse.aff_loso.notna() & sparse[BIN].isna()).any(), "Unresolved species has affinity")
    require((sites.n_loso_sp <= sites.n_resolved_sp).all() and (sites.n_resolved_sp <= sites.richness).all(),
            "Species support count mismatch")
    for field, n in [("rsr_mean", "n_resolved_sp"), ("narrow_sp_share", "n_resolved_sp"),
                     ("csi_primary_loso", "n_loso_sp"), ("spec_sp_share_loso", "n_loso_sp")]:
        require(sites[field].notna().equals(sites[n] > 0), f"Undefined {field} support")
    for frame in [sites, sparse]:
        for col in frame.select_dtypes("number"):
            require(not np.isinf(frame[col].to_numpy(dtype="float64", na_value=np.nan)).any(), f"Inf: {col}")
    first = sites.set_index("SSBS")
    observed = sparse.groupby("SSBS", observed=True)[KEY].nunique().reindex(first.index, fill_value=0)
    np.testing.assert_array_equal(first.richness, observed)
    sum_m = sparse.groupby("SSBS", observed=True)[VALUE].sum().reindex(first.index, fill_value=0)
    mask = first.Diversity_metric_type.eq("Abundance")
    np.testing.assert_allclose(first.total_abundance[mask], sum_m[mask])
    for field in ["total_abundance", "log_abundance", "shannon_H", "rsr_abund_w", "narrow_abund_share",
                  "log_narrow_abund", "log_widespread_abund", "csi_primary_abund_loso",
                  "spec_abund_share_loso", "gen_abund_share_loso", "log_spec_abund_loso",
                  "log_gen_abund_loso", "mean_bc_dissim"]:
        require(first.loc[~mask, field].isna().all(), f"Non-abundance values: {field}")
    require(first.shannon_H.notna().equals(mask & (first.total_abundance > 0)), "Shannon support mismatch")
    require((first.shannon_H.dropna() <= np.log(first.richness[first.shannon_H.notna()]) + 1e-12).all(),
            "Shannon exceeds log(number of taxa)")
    for col in ["rsr_mean", "rsr_abund_w", "narrow_sp_share", "narrow_abund_share", "csi_primary_loso",
                "csi_primary_abund_loso", "spec_sp_share_loso", "spec_abund_share_loso", "gen_abund_share_loso",
                "mean_jacc_dissim", "mean_bsim_turnover", "mean_bsne_nested", "mean_bc_dissim"]:
        require(sites[col].dropna().between(-1e-12, 1 + 1e-12).all(), f"Out of bounds: {col}")
    require(sparse.aff_loso.dropna().between(0, 1).all() and (sparse.n_cells_1deg.dropna() >= 1).all(),
            "Invalid species weight")
    for prefix, hi in [("hfp", 50), ("ntl", 63)]:
        for suffix in [*map(str, YEARS), "matched"]:
            require(sites[f"{prefix}_{suffix}"].dropna().between(0, hi).all(), f"Invalid {prefix}")
        np.testing.assert_allclose(sites[f"delta_{prefix}_2000_2020"],
                                   sites[f"{prefix}_2020"] - sites[f"{prefix}_2000"], equal_nan=True)
    lcbd = sites.groupby("SS", observed=True).lcbd_ratio.mean().dropna()
    np.testing.assert_allclose(lcbd, 1.0, atol=1e-12, rtol=0)
    print(f"LCBD study means {len(lcbd)}; max |mean-1| = {(lcbd-1).abs().max():.3g}", flush=True)


def summarize(frame, title):
    print(f"\n{title}: {len(frame):,} rows; coverage uses the whole table.")
    print("field | N | valid % | mean | SD | min | p25 | p50 | p75 | max")
    for name, s in frame.items():
        n = int(s.notna().sum())
        if pd.api.types.is_numeric_dtype(s):
            x = s.dropna().to_numpy(dtype="float64")
            if n:
                numbers = [x.mean(), x.std(ddof=1) if n > 1 else np.nan, *np.quantile(x, [0, .25, .5, .75, 1])]
                stats = " | ".join(f"{v:.9g}" for v in numbers)
            else:
                stats = "all null"
        else:
            stats = f"{s.nunique():,} distinct; {int(s.astype('string').str.strip().fillna('').ne('').sum()):,} nonblank"
        print(f"{name} | {n} | {100*n/len(s):.3f} | {stats}")


def parquet_bytes(frame, metadata):
    for col in frame.select_dtypes("category"):
        frame[col] = frame[col].cat.remove_unused_categories()
    table = pa.Table.from_pandas(frame, preserve_index=False)
    # Parquet's UTF8 dictionary representation restores 32-bit string offsets.
    # Canonicalize pandas' large_string dictionaries before exact equality checks.
    for i, field in enumerate(table.schema):
        typ = field.type
        if pa.types.is_dictionary(typ) and pa.types.is_large_string(typ.value_type):
            dtype = pa.dictionary(typ.index_type, pa.string(), ordered=typ.ordered)
            table = table.set_column(i, field.with_type(dtype), table.column(i).cast(dtype))
    table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                          b"step3d": json.dumps(metadata, ensure_ascii=True).encode()})
    buf = pa.BufferOutputStream()
    pq.write_table(table, buf, compression="zstd", compression_level=7, use_dictionary=True,
                   row_group_size=131072, write_page_checksum=True)
    data = buf.getvalue()
    restored = pq.read_table(pa.BufferReader(data), page_checksum_verification=True)
    require(restored.equals(table), "Parquet round-trip mismatch")
    for field in restored.schema:
        if pa.types.is_floating(field.type):
            import pyarrow.compute as pc
            require(not pc.any(pc.is_nan(restored[field.name])).as_py(), f"Non-null NaN in {field.name}")
    return data


def main():
    start = time.monotonic()
    sites, obs = read_community()
    with threadpool_limits(limits=2):
        sites, sparse = biodiversity(sites, obs)
    with rasterio.Env(GDAL_CACHEMAX=96 * 1024**2, GDAL_PAM_ENABLED="NO"):
        schema = environment(sites)
    validate(sites, sparse)
    provenance = {
        "source": "predicts/predicts_newbold.rds", "rds_rows": RDS_ROWS,
        "site_year": "Calendar year of PREDICTS Sample_midpoint. Nearest HFP/NTL epoch; ties earlier.",
        "bins": "Best-guess binomial syntax, non-placeholder epithet, genus attested in PREDICTS Genus. "
                "Retain original nonblank name or entered taxon as Taxon_key for richness/B4.",
        "rarity": "Distinct floored WGS84 degree cells of positive geolocated records; observed range proxy.",
        "loso": "Excludes focal SS from detections and habitat-specific site denominators. "
                "Only studies with a positive occurrence of that binomial contribute. Unknown LU unclassified.",
        "abundance": "Abundance studies only. Rarity/affinity abundance shares and logs use eligible taxa; "
                     "no eligible taxon gives missing, classified mass zero in a supported site gives log1p(0).",
        "b4": "Exact all peers within SS. Hellinger of relative effort-corrected measurements in each study; "
              "empty rows have zero vector. Zero-inertia LCBD and undefined zero-denominator distances "
              "are null. Self excluded. Pairwise means average defined peers per response.",
        "modis": "Zenodo 14644910 distributes only trend rasters; mean fields unavailable from supplied files. "
                 "Trend fields retain native values; embedded bands declare no physical slope units.",
        "zabel": "Zenodo 12505548 v1. NetCDF WGS84 cell centers override shifted BIL headers. "
                 "Stored area divided by 100 (inferred hectares, validated against country km2 totals). "
                 "Area is scenario pressure under +30% global cropland; zero = no modeled area. "
                 "CON minus EXP is signed. Ranks 1..30; zero unranked.",
        "rasters": schema,
    }
    outputs = {OUT / "predicts_sites_env_biodiv.parquet": parquet_bytes(sites, provenance),
               OUT / "predicts_species_site_sparse.parquet": parquet_bytes(sparse, provenance)}
    # Only the two named paths can be written on D:. Stage and validate in RAM,
    # retaining the previous lightweight contents for rollback on ordinary I/O failure.
    previous = {p: p.read_bytes() if p.exists() else None for p in outputs}
    touched = []
    try:
        for p, payload in outputs.items():
            touched.append(p)
            with p.open("wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            require(p.read_bytes() == payload.to_pybytes(), f"On-disk verification failed: {p.name}")
    except BaseException:
        for p in touched:
            if previous[p] is None:
                p.unlink(missing_ok=True)
            else:
                p.write_bytes(previous[p])
        raise
    for p in outputs:
        print(f"Verified {p.name}: {p.stat().st_size:,} bytes")
    summarize(sites, "SITE SUMMARY")
    summarize(sparse, "SPARSE SUMMARY")
    print(f"Zero infinities; zero non-null IEEE NaNs. Runtime {time.monotonic()-start:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
