"""Step 4. Site, paired-outcome and pairwise-community conservation benchmarks.

Run with the ecosystem-services-scenarios interpreter. All paths are relative to
the project except the four published NDVI GeoTIFFs. No network access needed.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
import pyarrow.parquet as pq  # Must precede GDAL on Windows.
import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data_processed", ROOT / "results_verified"
NDVI = (Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache") / 'modis_ndvi_level')
RINGS = ["Interior", "0-2 km", "2-5 km", "5-10 km", "10-25 km", ">25 km"]
DIST = {"pre": "dist_pa_pre_km", "pre_or_unk": "dist_pa_pre_or_unk_km"}
TREE, VEG, ND, RICH, AB = ("earthenv_tree_cover_pct", "earthenv_nat_veg_pct",
                            "modis_ndvi_2006_mean", "log_richness", "log_abundance")
CSI, RSR, SPEC, GEN, LC, JAC = ("csi_primary_loso", "rsr_mean", "spec_sp_share_loso",
                                "gen_abund_share_loso", "lcbd_ratio", "mean_jacc_dissim")
P_BASE = {
    "B1": [TREE, VEG, ND, "modis_max_ndvi_trend_raw"],
    "B2": [RICH, AB, "shannon_H"],
    "B3": [RSR, "rsr_abund_w", "narrow_sp_share", "narrow_abund_share", CSI,
           "csi_primary_abund_loso", SPEC, "spec_abund_share_loso", GEN,
           "log_spec_abund_loso", "log_gen_abund_loso"],
    "B4": [LC, JAC, "mean_bsim_turnover", "mean_bsne_nested", "mean_bc_dissim"],
    "Pressure": ["hfp_matched", "delta_hfp_2000_2020", "ntl_matched", "earthenv_cropland_pct",
                 "earthenv_urban_pct", "zabel_crop_exp", "zabel_crop_con_minus_exp"],
}
S_BASE = {"B1": [TREE, VEG, "Cover_tree_layer", ND], "B2": ["log_plant_richness"],
          "B3": [RSR, "narrow_sp_share", "widespread_sp_share", "SLA_CWM", "PlantHeight_CWM",
                 "SeedMass_CWM", "LDMC_CWM", "StemDens_CWM", "SLA_CWV", "PlantHeight_CWV",
                 "SeedMass_CWV", "LDMC_CWV"], "B4": [LC],
          "Pressure": ["hfp_2010", "delta_hfp_2000_2020", "ntl_2010", "earthenv_cropland_pct"]}
CORE = [TREE, ND, RICH, AB, CSI, SPEC, RSR, GEN, LC, JAC]
PAIRS = [(TREE, CSI), (TREE, RSR), (TREE, SPEC), (TREE, LC), (TREE, JAC), (RICH, CSI),
         (RICH, RSR), (AB, "csi_primary_abund_loso"), ("log_spec_abund_loso", "log_gen_abund_loso")]
BASE = {v: k for group in (P_BASE, S_BASE) for k, cols in group.items() for v in cols}
FILES = ["table1_predicts_main_rings_fe", "table2_paired_baseline_divergence",
         "table3_pressure_interaction_and_landuse", "table4_pairwise_beta_and_homogenization",
         "table5_causal_robustness_and_heterogeneity", "table6_splotopen_independent_replication"]
CAP, SEED = 50_000, 20261206
INFER = ["estimate", "se", "ci_low", "ci_high", "p_value"]


def check(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ring(distance):
    check(not (distance.dropna() < 0).any(), "Negative PA distance")
    codes = np.searchsorted([0, 2, 5, 10, 25], distance.fillna(np.inf))
    return pd.Categorical.from_codes(codes, RINGS, ordered=True)


def ndvi_files():
    paths = []
    for month in ("01", "04", "07", "10"):
        files = sorted(NDVI.glob(f"veg_ndvi_avhrr.mod09ga_p90_5km_s0..0cm_2006{month}01*.tif"))
        check(len(files) == 1, f"NDVI file for month {month}: {files}")
        paths.extend(files)
    return paths


def attach_ndvi(panels, paths):
    if os.name == "nt":
        lib = Path(sys.prefix) / "Library"
        os.environ["PATH"] = str(lib / "bin") + os.pathsep + os.environ["PATH"]
        handle = os.add_dll_directory(str(lib / "bin"))
        os.environ["PROJ_DATA"] = str(lib / "share/proj")
        os.environ["GDAL_DATA"] = str(lib / "share/gdal")
    from osgeo import gdal
    gdal.UseExceptions()
    gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")
    audit, fields = [], []
    for path in paths:
        published = ["400fb16d7d0f9cfcf48bcc6077f44266", "3d96fa517f26433142bd3e91bafc1d1e",
                     "30427f08ca6df714537dd4e5a0b0f3dd", "bfbaa7ea262adb9ecce764993f65027f"]
        with path.open("rb") as f:
            md5 = hashlib.file_digest(f, "md5").hexdigest()
        check(md5 == published[len(fields)], "Mismatch with public Zenodo archive")
        ds = gdal.Open(str(path), gdal.GA_ReadOnly)
        band, geom = ds.GetRasterBand(1), ds.GetGeoTransform()
        srs = ds.GetSpatialRef()
        check(srs.IsGeographic() and srs.GetAuthorityCode(None) == "4326" and
              geom[2] == geom[4] == 0 and geom[1] > 0 > geom[5], "Unexpected NDVI georeferencing")
        raw = band.ReadAsArray()
        nodata, tag_scale, tag_offset = band.GetNoDataValue(), band.GetScale(), band.GetOffset()
        check(raw.dtype == np.int16 and nodata == -32767, "Unexpected NDVI encoding")
        scale = 0.0001 if tag_scale is None else tag_scale
        offset = 0. if tag_offset is None else tag_offset
        check(np.isclose(scale, .0001) and offset == 0, "NDVI calibration changed")
        valid = raw[raw != nodata]
        qs = np.quantile(valid, [0, .01, .5, .99, 1])
        check(qs[2] > 1000 and 8000 < qs[3] <= 10000, "NDVI distribution inconsistent with x10000")
        name = "modis_ndvi_" + path.name.split("0cm_")[1][:6]
        fields.append(name)
        detail = dict(file=path.name, zenodo_md5=md5, raw_percentiles_0_1_50_99_100=qs.tolist(),
                      nodata=nodata, dtype=str(raw.dtype), tag_scale=tag_scale, tag_offset=tag_offset,
                      scale_applied=scale, offset_applied=offset, dataset_tags=ds.GetMetadata(),
                      band_tags=band.GetMetadata(), native_grid=list(geom), shape=list(raw.shape),
                      outside_physical_range_global=int(((valid < -2000) | (valid > 10000)).sum()))
        for cohort, panel in panels.items():
            x = np.floor((panel.Longitude - geom[0]) / geom[1]).to_numpy(int)
            y = np.floor((panel.Latitude - geom[3]) / geom[5]).to_numpy(int)
            check(((x >= 0) & (x < raw.shape[1]) & (y >= 0) & (y < raw.shape[0])).all(), "Off grid")
            v = raw[y, x].astype(float)
            invalid = (v != nodata) & ((v < -2000) | (v > 10000))
            detail[cohort] = dict(nodata=int((v == nodata).sum()), invalid=int(invalid.sum()))
            v[(v == nodata) | invalid] = np.nan
            panel[name] = v * scale + offset
        audit.append(detail)
        band = ds = None
    for panel in panels.values():
        q = panel[fields]
        panel["modis_ndvi_2006_n_quarters"] = q.count(axis=1).astype("int8")
        panel[ND] = q.mean(axis=1, skipna=False)
        panel["modis_ndvi_2006_max"] = q.max(axis=1, skipna=False)
        check(panel[ND].dropna().between(-.2, 1).all(), "Invalid physical NDVI")
    return audit


def pressure_strata(df, col, terciles=False):
    v = df[col]
    low, median, high = v.quantile([1/3, .5, 2/3])
    groups = {"all": df, "low_HFP": df.loc[v < median], "high_HFP": df.loc[v >= median]}
    if terciles:
        groups.update(bottom_tercile=df.loc[v <= low], top_tercile=df.loc[v >= high])
    return groups


def safe_ratio(a, b):
    return np.divide(a, b, out=np.full(np.shape(b), np.nan), where=b > 0)


def within(v, groups, counts):
    return v - (np.bincount(groups, weights=v, minlength=len(counts)) / counts)[groups]


def inference(row, beta, se, df):
    check(np.isfinite([beta, se]).all() and se > 0 and df >= 1, "Invalid Wald test")
    margin = stats.t.ppf(.975, df) * se
    row.update(estimate=beta, se=se, ci_low=beta-margin, ci_high=beta+margin,
               p_value=2*stats.t.sf(abs(beta/se), df), status="estimated")


def model(data, outcome, grouping, *, definition, analysis, levels=RINGS, stratum="all",
          fe="SS", cluster="SS", controls=(), interaction=None, binary=False, interior=False,
          units=("raw",), add_reference=False, timing="observed", baseline=None):
    """Absorbed OLS, CR1 with full dummy-model rank, t(G-1), exact Wald contrasts.

    SVD of the reduced QR factor detects aliased contrasts even when the reference
    is disconnected in the FE-by-ring graph. No dropped column is interpreted as zero.
    """
    keep = list(dict.fromkeys([grouping, outcome, fe, cluster, *controls] +
                              ([interaction] if interaction else [])))
    d = data[keep].dropna()
    series = d[grouping]
    if isinstance(series.dtype,pd.CategoricalDtype):
        cat = series.cat.set_categories(levels).cat.codes.to_numpy()
    else:
        cat = pd.Categorical(series, categories=levels).codes
    check((cat >= 0).all(), f"Unexpected category {grouping}")
    n, m = len(d), len(levels)-1
    f, f_names = pd.factorize(d[fe])
    g, g_names = pd.factorize(d[cluster])
    nf, ng = len(f_names), len(g_names)
    y = d[outcome].to_numpy(dtype=float)
    mean, sd = (float(y.mean()), float(y.std(ddof=1))) if n > 1 else (None, None)
    indicators = (cat[:, None] == np.arange(m)).astype(float)
    columns = list(indicators.T)
    pmean = psd = None
    if interaction:
        pressure = d[interaction].to_numpy(dtype=float)
        if n > 1:
            pmean, psd = float(pressure.mean()), float(pressure.std(ddof=1))
        if not binary and n:
            pressure = (pressure - pmean) / psd if psd and psd > 0 else np.zeros(n)
        columns.extend([pressure, *(indicators * pressure[:, None]).T])
    columns.extend(d[k].to_numpy(float) for k in controls)
    k = len(columns)
    # A contrast is represented on the original outcome scale.
    eye = np.eye(k)
    vectors = [*eye[:m], np.zeros(k)]
    contrasts = [("ring", j, m, vectors[j]) for j in range(m)]
    if add_reference:
        contrasts.append(("reference", m, m, vectors[m]))
    if interior:
        contrasts.extend(("ring_minus_interior", j, 0, vectors[j]-vectors[0]) for j in range(1, m+1))
    if interaction:
        contrasts.extend(("interaction", j, m, eye[m+1+j]) for j in range(m))
        contrasts.append(("pressure_slope_at_reference", m, m, eye[m]))
    counts = np.bincount(cat, minlength=m+1)
    means = safe_ratio(np.bincount(cat, weights=y, minlength=m+1), counts)
    incidence = np.bincount(f*(m+1)+cat, minlength=nf*(m+1)).reshape(nf, m+1) > 0
    multi = incidence.sum(1) > 1
    identifying_clusters = len(np.unique(g[multi[f]]))
    meta = dict(analysis=analysis, definition=definition, timing=timing, stratum=stratum,
                baseline=baseline or BASE.get(outcome, "paired"), outcome=outcome, fixed_effect=fe,
                cluster=cluster, controls="+".join(controls) or "none", moderator=interaction or "none",
                n=n, n_fe=nf, n_clusters=ng, n_multiring_fe=int(multi.sum()),
                n_multiring_clusters=identifying_clusters, clusters_ge20=ng >= 20,
                df_inference=max(ng-1, 0), y_mean=mean, y_sd=sd, moderator_mean=pmean,
                moderator_sd=psd)
    status = "insufficient_sample"
    if n > nf and ng >= 2:
        sizes = np.bincount(f)
        X = np.column_stack([within(v, f, sizes) for v in columns])
        yw = within(y, f, sizes)
        scale = np.linalg.norm(X, axis=0)
        # Numerically constant columns inside FE are absorbed.
        absorbed = scale <= 1e-11 * np.maximum(1., [np.linalg.norm(v) for v in columns])
        scale[absorbed] = 1.
        X /= scale
        X[:, absorbed] = 0.
        R = np.linalg.qr(X, mode="r")
        _, sv, vt = np.linalg.svd(R, full_matrices=False)
        use = sv > 1e-10 * max(1., sv[0])
        V = vt[use].T
        rank = int(use.sum())
        bread = (V / sv[use]**2) @ V.T
        coef = bread @ (X.T @ yw)
        resid = yw - X @ coef
        meta.update(design_rank=nf+rank, df_residual=n-nf-rank)
        if n > nf+rank:
            scores = np.column_stack([np.bincount(g, weights=x*resid) for x in X.T])
            correction = (ng/(ng-1))*((n-1)/(n-nf-rank))
            influence = scores @ bread * np.sqrt(correction)
            status = "fit"
            if np.linalg.norm(resid) <= 1e-11 * max(np.linalg.norm(yw), 1e-12):
                status = "zero_residual_variation"
    rows = []
    for term, j, b, c in contrasts:
        row = dict(meta, term=term, ring=levels[j], reference=levels[b], n_ring=int(counts[j]),
                   n_reference=int(counts[b]), observed_ring_mean=means[j], observed_ref_mean=means[b],
                   n_direct_fe=int((incidence[:,j] & incidence[:,b]).sum()), status=status)
        if term == "reference":
            row.update(status="reference_category", estimate=0.)
        elif status == "fit":
            c = c/scale
            if np.linalg.norm(c - V@(V.T@c)) > 1e-8*np.linalg.norm(c):
                row["status"] = "not_estimable_alias"
            else:
                beta = float(c @ coef)
                se = float(np.linalg.norm(influence @ c))
                loading = X @ (bread @ c)
                leverage = np.bincount(g, weights=loading**2)
                active = int((leverage > 1e-12*leverage.sum()).sum())
                row.update(n_identifying_clusters=active, estimate=beta)
                if active < 2 or se <= 1e-14*max(sd, 1e-12):
                    row["status"] = "insufficient_cluster_variation"
                else:
                    inference(row, beta, se, ng-1)
        for unit in units:
            out = dict(row, units=unit)
            if unit == "global_z":
                if sd is None or sd <= 0:
                    out.update(status="constant_outcome")
                    for col in INFER:
                        out.pop(col, None)
                else:
                    for col in ("estimate", "se", "ci_low", "ci_high"):
                        if col in out:
                            out[col] /= sd
            rows.append(out)
    return rows


def prepare(p, w, s):
    check(len(p) == len(w) == 25962 and p.SSBS.is_unique and w.SSBS.is_unique and
          set(p.SSBS) == set(w.SSBS), "PREDICTS key mismatch")
    p = p.merge(w, on="SSBS", validate="1:1", sort=False)
    check(len(s) == 18358 and s.PlotObservationID.is_unique and s.GIVD_ID.nunique() == 62,
          "sPlotOpen key mismatch")
    for d in (p, s):
        for key, col in DIST.items():
            d["ring_" + key] = ring(d[col])
        check((d[DIST["pre_or_unk"]].fillna(np.inf) <= d[DIST["pre"]].fillna(np.inf)+1e-8).all(),
              "Known-year and unknown-year PA sets not nested")
    near = p.dist_pa_pre_km.notna()
    check(p.Sample_year.notna().all() and p.loc[near, "nearest_pre_status_yr"].between(
        1, p.loc[near, "Sample_year"]).all(), "PREDICTS time alignment")
    p["log_abundance_raw"] = p[AB]
    p["abundance_outlier"] = (p.SS == "DL1_2012__CalvinoCancela 2") & (p.total_abundance > 1e12)
    check(p.abundance_outlier.sum() == 1, "Unexpected biovolume outlier count")
    p.loc[p.abundance_outlier, AB] = np.nan
    p["log_sampling_effort"] = np.log1p(p.Sampling_effort)
    p["hfp_increased"] = (p.delta_hfp_2000_2020 > 0).astype(float).where(p.delta_hfp_2000_2020.notna())
    s["log_releve_area"] = np.log1p(s.Releve_area)
    s["pa_year_observed"] = s.Sample_year.notna()
    s["pa_year_used_upstream"] = s.Sample_year.fillna(2005).astype(int)
    for key in DIST:
        col = "ring_"+key
        s[col+"_source_2005"] = s[col]
        s[col] = s[col].where(s.pa_year_observed)
    # Remove two all-null legacy placeholders so the frozen PREDICTS panel
    # unambiguously identifies the observed level and its four component months.
    obsolete = ["modis_ndvi_mean","modis_lai_mean"]
    check(p[obsolete].isna().all().all(),"Unexpected populated legacy fields")
    p = p.drop(columns=obsolete)
    # Reconstruct Step 3C query envelopes. sPlotOpen plots were selected by
    # degree cell, while WDPA queries were padded around PREDICTS extrema.
    bounds = p.groupby([np.floor(p.Latitude), np.floor(p.Longitude)]).agg(
        south=("Latitude","min"), north=("Latitude","max"), west=("Longitude","min"), east=("Longitude","max"))
    b = bounds.reindex(pd.MultiIndex.from_arrays([np.floor(s.Latitude), np.floor(s.Longitude)]))
    check(b.notna().all().all(), "Unexpected WDPA cell")
    pad_x = np.minimum(1.5, .35/np.maximum(.2, np.cos(np.deg2rad((b.south+b.north)/2))))
    lat, lon = s.Latitude.to_numpy(), s.Longitude.to_numpy()
    dy = 25/110.
    dx = dy/np.cos(np.deg2rad(abs(lat)+dy))
    s["wdpa_query_covers_25km"] = ((lat-dy >= b.south.to_numpy()-.35) &
        (lat+dy <= b.north.to_numpy()+.35) & (lon-dx >= (b.west-pad_x).to_numpy()) &
        (lon+dx <= (b.east+pad_x).to_numpy()))
    for d, col in ((p,"hfp_matched"), (s,"hfp_2010")):
        d["hfp_stratum"] = pd.Series(np.where(d[col] < d[col].median(), "low_HFP", "high_HFP"),
                                     index=d.index).where(d[col].notna())
    p["taxon_group"] = taxon_group(p.Study_common_taxon)
    biome = p.Biome.astype(str)
    p["biome_group"] = np.select([biome.str.startswith("Tropical & Subtropical") & biome.str.contains("Forests"),
                                  biome.str.startswith("Temperate") & biome.str.contains("Forests"),
                                  biome.str.contains("Grasslands")],
                                 ["Tropical/Subtropical Forests", "Temperate Forests",
                                  "Grasslands/Savannas/Shrublands"], default="Other")
    return p, s


def taxon_group(taxon):
    names = {
        "Plants": "Tracheophyta|Plantae|Bryophyta|Anogeissus|Maerua subcordata|Poaceae|Magnoliopsida|Dipteryx oleifera|Arecaceae|Swietenia macrophylla",
        "Vertebrates": "Aves|Chordata|Mammalia|Anura|Chiroptera|Passeriformes|Pongo pygmaeus|Strigiformes|Reptilia|Clethrionomys gapperi|Squamata|Cephalophus|Phasianidae|Lophophorus impejanus|Amphibia|Muridae|Pteropus tonganus|Soricidae|Colubridae|Vespertilionidae|Liolaemus|Oryctolagus cuniculus|Rodentia|Phyllostomidae|Diprotodontia|Primates|Panthera pardus|Odocoileus virginianus|Strabomantidae",
        "Invertebrates": "Hymenoptera|Arthropoda|Coleoptera|Lepidoptera|Formicidae|Insecta|Scarabaeidae|Bombus|Araneae|Sarcoptiformes|Gastropoda|Hemiptera|Carabidae|Bombus terrestris|Apidae|Collembola|Diptera|Orthoptera|Nematoda|Dorylus|Clitellata|Arachnida|Geometridae|Nymphalidae|Aenictus|Bombus pascuorum|Curculionidae|Isoptera|Sciomyzidae|Isopoda|Opiliones|Colletes floralis|Culicidae|Lumbricidae|Staphylinidae|Drosophilidae",
    }
    mapping = {v: group for group, vlist in names.items() for v in vlist.split("|")}
    other = {"Animalia", "", "Ascomycota", "Agaricomycetes", "Lecanoromycetes", "Glomeromycetes"}
    check(set(taxon.dropna().astype(str)).issubset(set(mapping) | other), "Unreviewed taxon label")
    return taxon.astype(str).map(mapping).fillna("Other/mixed")


def table1(p):
    rows = []
    for key, definition in DIST.items():
        for outcomes in P_BASE.values():
            for y in outcomes:
                rows += model(p, y, "ring_"+key, definition=definition, analysis="main",
                              interior=True, units=("raw", "global_z"))
    check(all(r["n_clusters"] >= 20 and r["n_multiring_clusters"] >= 20 for r in rows),
          "Insufficient Table 1 study support")
    return rows


def table2(p):
    rows = []
    fields = sorted({v for pair in PAIRS for v in pair})
    # Classify using the cohort median, then intersect ALL nine pairs.
    for group, subset in pressure_strata(p, "hfp_matched").items():
        d = subset.dropna(subset=fields).copy()
        z = (d[fields]-d[fields].mean())/d[fields].std(ddof=1)
        check(np.isfinite(z).all().all(), "Invalid paired standardization")
        for a, b in PAIRS:
            name = f"z({a}) - z({b})"
            d[name] = z[a]-z[b]
            for key, definition in DIST.items():
                for row in model(d, name, "ring_"+key, definition=definition, analysis="paired_divergence",
                                 stratum=group, units=("difference_of_z",)):
                    row.update(outcome_a=a, outcome_b=b, mean_a=d[a].mean(), sd_a=d[a].std(),
                               mean_b=d[b].mean(), sd_b=d[b].std())
                    rows.append(row)
    return rows


def table3(p):
    rows = []
    hfp = pressure_strata(p, "hfp_matched", True)
    lu = p.Predominant_land_use.astype(str)
    edge = ["Edge: Primary Veg", "Edge: Secondary Veg", "Edge: Plantation Forest",
            "Edge: Cropland/Pasture", "Edge: Urban"]
    levels = ["Interior: Primary Veg", *edge, RINGS[-1]]
    uses = np.select([lu == "Primary vegetation", lu.str.contains("secondary", case=False),
                      lu == "Plantation forest", lu.isin(["Cropland", "Pasture"]), lu == "Urban"],
                     edge, default="Excluded")
    for key, definition in DIST.items():
        col = "ring_"+key
        d = p.copy()
        d["edge_land_use"] = np.select([
            (d[col] == "Interior") & (lu == "Primary vegetation"), d[col].isin(RINGS[1:3]),
            d[col] == RINGS[-1]], [levels[0], uses, RINGS[-1]], default="Excluded")
        d = d[d.edge_land_use.isin(levels)]
        for y in CORE:
            for group, subset in hfp.items():
                if group != "all":
                    rows += model(subset, y, col, definition=definition, analysis="pressure_strata", stratum=group)
            for v in ("hfp_matched", "ntl_matched", "hfp_increased"):
                rows += model(p, y, col, definition=definition, analysis="pressure_interaction",
                              interaction=v, binary=(v == "hfp_increased"))
            rows += model(d, y, "edge_land_use", definition=definition, analysis="edge_land_use",
                          levels=levels, interior=True)
    return rows


def pair_indices(codes, part, rng):
    if part == "retention":
        inside, outside = np.flatnonzero(codes == 0), np.flatnonzero(codes != 0)
        total = len(inside)*len(outside)
        seq = rng.choice(total, CAP, replace=False) if total > CAP else np.arange(total)
        if total:
            return inside[seq//len(outside)], outside[seq % len(outside)], total
        return seq, seq, 0
    # Draw uniformly over eligible unordered pairs without constructing an n-by-n pool.
    groups = [np.flatnonzero(codes == j) for j in range(len(RINGS))]
    sizes = np.array([len(ids)*(len(ids)-1)//2 for ids in groups])
    ends = sizes.cumsum()
    total = int(ends[-1])
    seq = np.sort(rng.choice(total, CAP, replace=False)) if total > CAP else np.arange(total)
    left, right = np.empty(len(seq), int), np.empty(len(seq), int)
    for ids, stop, size in zip(groups, ends, sizes):
        if size:
            start = stop-size
            cut = slice(*np.searchsorted(seq, [start, stop]))
            pos = seq[cut]-start
            row_ends = np.cumsum(np.arange(len(ids)-1, 0, -1))
            i = np.searchsorted(row_ends, pos, side="right")
            j = i+1+pos-(row_ends[i]-(len(ids)-1-i))
            left[cut], right[cut] = ids[i], ids[j]
    return left, right, total


def geodesic_log(lat, lon, i, j):
    dlat, dlon = lat[j]-lat[i], lon[j]-lon[i]
    h = np.sin(dlat/2)**2 + np.cos(lat[i])*np.cos(lat[j])*np.sin(dlon/2)**2
    return np.log1p(2*6371.0088*np.arcsin(np.sqrt(np.clip(h, 0, 1))))


def table4(p, sparse, audit):
    value = "Effort_corrected_measurement"
    ids = pd.Index(p.SSBS)
    sites = ids.get_indexer(sparse.SSBS)
    taxa, keys = pd.factorize(sparse.Taxon_key)
    check(len(sparse) == 402057 and (sites >= 0).all() and (taxa >= 0).all() and
          (sparse[value] > 0).all() and np.array_equal(p.SS.astype(str).to_numpy()[sites],
          sparse.SS.astype(str).to_numpy()), "Species records do not match panel")
    shape = (len(p),len(keys))
    measure = csr_matrix((sparse[value].to_numpy(), (sites,taxa)), shape=shape)
    check(np.array_equal(np.diff(measure.indptr), p.richness), "Pair matrix richness mismatch")
    aff, cells = sparse.aff_loso, sparse.n_cells_1deg
    guilds = {}
    for name, mask in {"specialist": (aff >= .65) | (cells <= 2),
                       "generalist": (aff <= .35) | (cells >= 10)}.items():
        m = mask.fillna(False).to_numpy(bool)
        guilds[name] = csr_matrix((np.ones(m.sum()), (sites[m], taxa[m])), shape=shape)
        guilds[name].data[:] = 1.
    hfp = p.hfp_matched
    high = np.select([hfp < hfp.median(), hfp >= hfp.median()], [0,1], default=-1)
    lat, lon = np.deg2rad(p.Latitude.to_numpy()), np.deg2rad(p.Longitude.to_numpy())
    rows = []
    for key, definition in DIST.items():
        all_codes = p["ring_"+key].cat.codes.to_numpy()
        for part in ("retention", "within_ring"):
            frames, pool, capped = [], 0, []
            for study, idx in p.groupby("SS", sort=True, observed=True).indices.items():
                codes = all_codes[idx]
                seed = int.from_bytes(hashlib.sha256(f"{SEED}/{key}/{part}/{study}".encode()).digest()[:8],"little")
                i, j, total = pair_indices(codes, part, np.random.default_rng(seed))
                if not total:
                    continue
                pool += total
                if total > CAP:
                    capped.append(dict(SS=str(study), eligible=total, sampled=CAP))
                a = measure[idx]
                a = a[:,np.unique(a.indices)].toarray()
                pres = csr_matrix((a > 0).astype(float))
                count = np.diff(pres.indptr)
                common = (pres @ pres.T).toarray()[i,j]
                ssum, least = count[i]+count[j], np.minimum(count[i],count[j])
                jac = safe_ratio(common, ssum-common)
                bsim = safe_ratio(least-common, least)
                global_i, global_j = idx[i], idx[j]
                pressure = high[global_j].copy()
                if part == "within_ring":
                    pressure[high[global_i] != pressure] = -1
                values = dict(SS=study, ring=pd.Categorical.from_codes(codes[j], RINGS),
                              pressure_class=pressure, log_geo_km=geodesic_log(lat,lon,global_i,global_j), bsim=bsim)
                if part == "retention":
                    values["jaccard_similarity"] = jac
                    values["bsne"] = safe_ratio(ssum-2*common, ssum)-bsim
                    for guild, mat in guilds.items():
                        v = mat[idx]
                        sc = (v @ v.T).toarray()[i,j]
                        richness = np.diff(v.indptr)
                        values[guild+"_jaccard_similarity"] = safe_ratio(sc, richness[i]+richness[j]-sc)
                else:
                    values["jaccard_dissimilarity"] = 1-jac
                bc = np.full(len(i), np.nan)
                if p.Diversity_metric_type.iloc[idx[0]] == "Abundance":
                    mass = a.sum(axis=1)
                    batch = max(1, 250000//max(1,a.shape[1]))
                    for start in range(0,len(i),batch):
                        sl = slice(start,start+batch)
                        l, r = i[sl], j[sl]
                        bc[sl] = safe_ratio(abs(a[l]-a[r]).sum(axis=1), mass[l]+mass[r])
                if part == "retention":
                    values["bray_curtis_similarity"] = 1-bc
                else:
                    values["bray_curtis_dissimilarity"] = bc
                frames.append(pd.DataFrame(values))
            d = pd.concat(frames, ignore_index=True)
            d["SS"] = d.SS.astype("category")
            levels = RINGS[1:] if part == "retention" else RINGS
            metrics = d.columns.difference(["SS","ring","pressure_class","log_geo_km"])
            check(all(d[y].dropna().between(-1e-12,1+1e-12).all() for y in metrics),
                  "Pair metric out of range")
            audit[f"{key}_{part}"] = dict(eligible_pairs=pool, sampled_pairs=len(d), capped=capped,
                                         low_pairs=int((d.pressure_class == 0).sum()),
                                         high_pairs=int((d.pressure_class == 1).sum()))
            for group, sub in [("all",d),("low_HFP",d[d.pressure_class == 0]),
                               ("high_HFP",d[d.pressure_class == 1])]:
                for y in metrics:
                    rows += model(sub, y, "ring", definition=definition, analysis=part, levels=levels,
                                  controls=("log_geo_km",), stratum=group, add_reference=True,
                                  baseline="B3" if "_jaccard_" in y else "B4")
            print(f"Pairs {key} {part}: {len(d):,}/{pool:,}", flush=True)
    return rows


def matched(p, y, col, definition):
    """One control per treated site, with replacement. Original SS is the PSU.

    Estimate the ATT directly. The study score contains all treated and reused
    control contributions from that study. Inference conditions on this match.
    """
    covs = ["Latitude","Longitude","Sample_year"]
    d = p.dropna(subset=[y, "Biome", *covs]).sort_values("SSBS").reset_index(drop=True)
    x, v = d[covs].to_numpy(float), d[y].to_numpy(float)
    codes = d[col].cat.codes.to_numpy()
    matches = {j: [] for j in range(5)}
    for _, ids in d.groupby("Biome", observed=True).indices.items():
        ref = ids[codes[ids] == 5]
        treat = ids[codes[ids] < 5]
        if not len(ref) or not len(treat):
            continue
        # Pseudoinverse metric handles locally constant sampling year.
        eig, vec = np.linalg.eigh(np.cov(x[ids], rowvar=False))
        use = eig > max(float(eig.max()), 1)*1e-12
        if use.any():
            white = (x-x[ids].mean(0)) @ (vec[:,use] / np.sqrt(eig[use]))
            tree = cKDTree(white[ref])
            dist2, near2 = tree.query(white[treat], k=[1,2])
            dist, near = dist2[:,0], near2[:,0].copy()
            for pos in np.flatnonzero(np.isclose(dist, dist2[:,1], rtol=1e-12, atol=1e-14)):
                # Lexical SSBS tie break only among actual nearest neighbours.
                options = np.array(tree.query_ball_point(white[treat[pos]],dist[pos]*(1+1e-12)+1e-14))
                ds = np.linalg.norm(white[ref[options]]-white[treat[pos]], axis=1)
                near[pos] = options[np.isclose(ds, ds.min(), rtol=1e-12, atol=1e-14)].min()
        else:
            near, dist = np.zeros(len(treat), int), np.zeros(len(treat))
        for j in range(5):
            take = codes[treat] == j
            if take.any():
                matches[j].append((treat[take],ref[near[take]],dist[take]))
    rows = []
    for j, pieces in matches.items():
        row = dict(analysis="biome_mahalanobis_ATT", definition=definition, timing="observed",
                   stratum="all", baseline=BASE[y], outcome=y, fixed_effect="none; exact Biome match",
                   cluster="SS", controls="Latitude+Longitude+Sample_year", moderator="none", term="matched_ATT",
                   ring=RINGS[j], reference=RINGS[-1], units="raw", status="no_matches",
                   eligible_treated=int((codes == j).sum()))
        if pieces:
            t, c, distance = [np.concatenate(items) for items in zip(*pieces)]
            used, reuse = np.unique(c, return_counts=True)
            n = len(t)
            mt, mc = v[t].mean(), v[c].mean()
            distinct = np.r_[t,used]
            g, names = pd.factorize(d.SS.iloc[distinct])
            ng = len(names)
            score = np.bincount(g, weights=np.r_[v[t]-mt,-reuse*(v[used]-mc)])/n
            row.update(n=len(distinct), n_ring=n, n_reference=len(used), n_clusters=ng, clusters_ge20=ng>=20,
                       n_matched_pairs=n, max_control_reuse=int(reuse.max()), estimate=mt-mc,
                       observed_ring_mean=mt, observed_ref_mean=mc, df_inference=ng-1,
                       mean_match_distance=float(distance.mean()), max_match_distance=float(distance.max()),
                       status="insufficient_cluster_variation")
            for k, cov in enumerate(covs):
                row["matched_difference_"+cov] = (x[t,k]-x[c,k]).mean()
            if ng >= 2 and len(distinct)>2:
                se = np.linalg.norm(score)*np.sqrt(ng/(ng-1)*(len(distinct)-1)/(len(distinct)-2))
                if se > 0:
                    inference(row, mt-mc, se, ng-1)
        rows.append(row)
    return rows


def table5(p):
    rows = []
    active, future = p.dist_pa_pre_km.fillna(np.inf), p.dist_pa_future_placebo_km.fillna(np.inf)
    clean = p.dist_pa_pre_or_unk_km.fillna(np.inf) > 25
    for title, distance, eligible, definition in [
            ("active",active,np.ones(len(p),bool),DIST["pre"]),
            ("future_placebo",future,clean,"dist_pa_future_placebo_km")]:
        subset = p.loc[eligible & ((distance <= 5) | (distance > 25))].copy()
        subset["treatment"] = np.where(distance.loc[subset.index] <= 5, "<=5 km", RINGS[-1])
        for y in CORE:
            rows += model(subset, y, "treatment", definition=definition, analysis=title,
                          levels=["<=5 km", RINGS[-1]])
    joint = p.assign(treatment=np.select([active <= 5, clean & (future <= 5), clean & (future > 25)],
                         ["Active <=5 km","Future <=5 km",RINGS[-1]], default="Excluded"))
    for y in CORE:
        joint_rows = model(joint[joint.treatment != "Excluded"], y, "treatment", definition="active_and_future",
                           analysis="joint_active_future", levels=["Active <=5 km","Future <=5 km",RINGS[-1]],
                           interior=True)
        for row in joint_rows:
            if row["term"] == "ring_minus_interior":
                row["term"] = "level_minus_active"
        rows.extend(joint_rows)
    for key, definition in DIST.items():
        col = "ring_"+key
        for y in CORE:
            rows += matched(p, y, col, definition)
            for subtype in ("taxon_group", "biome_group"):
                for group, d in p.groupby(subtype, observed=True):
                    if not group.startswith("Other"):
                        rows += model(d, y, col, definition=definition, analysis=subtype, stratum=group)
            for label, fe, controls in [("effort","SS",("log_sampling_effort",)),
                                        ("block_fe","SSB",()), ("block_fe_effort","SSB",("log_sampling_effort",))]:
                rows += model(p, y, col, definition=definition, analysis=label, fe=fe, controls=controls)
        rows += model(p, "log_abundance_raw", col, definition=definition, analysis="outlier_retained", baseline="B2")
        rows += model(p[p.SS != "DL1_2012__CalvinoCancela 2"], AB, col,
                      definition=definition, analysis="whole_biovolume_study_excluded")
    for name, cats in [("strict", ["Ia","Ib","II"]),("multi", ["III","IV","V","VI"])]:
        definition = f"dist_pa_{name}_pre_km"
        d = p.assign(iucn_ring=ring(p[definition]))
        # The supplied class distances include unknown years (Step 3C). Also
        # report the subset where the dated class ring is provable from bounds.
        known_class = d.nearest_pre_iucn.isin(cats)
        certain_far = (active > 25) | (d[definition].fillna(np.inf) > 25)
        proven = d[known_class | certain_far].copy()
        proven["iucn_ring"] = ring(active.loc[proven.index].where(known_class.loc[proven.index]))
        for y in CORE:
            rows += model(d,y,"iucn_ring",definition=definition,analysis="IUCN_"+name,
                          timing="pre_or_unknown_in_source")
            rows += model(proven,y,"iucn_ring",definition=definition,analysis="IUCN_"+name+"_dated_subset",
                          timing="provable_from_nearest_dated_PA_or_far_bound")
    return rows


def table6(s):
    rows = []
    covariates = ("log_releve_area","SoilClim_PC1","SoilClim_PC2","Elevation")
    strata = pressure_strata(s,"hfp_2010")
    for timing in ("observed","source_2005_fallback","observed_and_query_covers_25km"):
        for stratum, subset in strata.items():
            d = subset if timing == "source_2005_fallback" else subset[subset.pa_year_observed]
            if timing == "observed_and_query_covers_25km":
                d = d[d.wdpa_query_covers_25km]
            for key, definition in DIST.items():
                col = "ring_"+key+("_source_2005" if timing == "source_2005_fallback" else "")
                for controls in ((), covariates):
                    for outcomes in S_BASE.values():
                        for y in outcomes:
                            opts = dict(definition=definition, timing=timing, fe="GIVD_ID",cluster="GIVD_ID",
                                        controls=controls, stratum=stratum)
                            rows += model(d,y,col,analysis="replication",interior=True,**opts)
                            if y == "hfp_2010":
                                # y is exactly its own rescaled moderator. Ring-HFP
                                # inference here would test a deterministic identity.
                                rr = model(d,y,col,analysis="replication_interaction",
                                           interaction="hfp_2010",**opts)
                                for r in rr:
                                    for stat in INFER:
                                        r.pop(stat,None)
                                    r["status"] = "outcome_equals_moderator"
                                rows.extend(rr)
                            else:
                                rows += model(d,y,col,analysis="replication_interaction",
                                              interaction="hfp_2010",**opts)
        print(f"sPlotOpen finished {timing}", flush=True)
    return rows


def verify_fe(p):
    """Independent full-dummy statsmodels check, including off-diagonal covariance."""
    from statsmodels.api import OLS
    multi = p.groupby("SS", observed=True).ring_pre.nunique()
    d = p[p.SS.isin(multi[multi >= 3].head(30).index)].copy()
    ids = pd.get_dummies(d.SS.astype(str), dtype=float).to_numpy()
    rings = pd.get_dummies(d.ring_pre, dtype=float).to_numpy()[:,:5]
    fit = OLS(d[TREE].to_numpy(),np.column_stack([rings,ids])).fit(
        cov_type="cluster", cov_kwds={"groups":d.SS.astype(str),"use_correction":True}, use_t=True)
    rows = model(d,TREE,"ring_pre",definition=DIST["pre"],analysis="verification",interior=True)
    err = []
    for row in rows:
        v = np.zeros(len(fit.params))
        for sign, label in [(1,row["ring"]),(-1,row["reference"])]:
            if label != RINGS[-1]:
                v[RINGS.index(label)] += sign
        test = fit.t_test(v)
        expected = np.r_[test.effect.ravel(), test.sd.ravel(), test.conf_int().ravel(), test.pvalue.ravel()]
        actual = np.array([row[c] for c in INFER])
        np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=1e-8)
        err.append(np.max(abs(actual-expected)))
    return dict(n=len(d), studies=d.SS.nunique(), contrasts=len(rows), max_absolute_error=float(max(err)))


def verify_affinity(p, sparse):
    """Independently reconstruct external-study presence rates from the two inputs."""
    species = "Best_guess_binomial"
    site = p.set_index("SSBS")
    primary = site.Predominant_land_use.eq("Primary vegetation")
    modified = (site.Predominant_land_use.isin(["Plantation forest","Cropland","Pasture","Urban"]) |
                site.Predominant_land_use.str.contains("secondary",case=False,na=False))
    support = pd.DataFrame({"p":primary.astype(int),"m":modified.astype(int)},index=site.index)
    denom = support.groupby(site.SS,observed=True).sum().rename(columns={"p":"np","m":"nm"})
    seen = sparse.dropna(subset=[species]).drop_duplicates(["SSBS",species]).join(support,on="SSBS")
    counts = seen.groupby([species,"SS"],observed=True)[["p","m"]].sum().join(denom,on="SS")
    others = counts.groupby(level=0,observed=True).transform("sum")-counts
    rate_p = safe_ratio(others.p.to_numpy(),others.np.to_numpy())
    rate_m = safe_ratio(others.m.to_numpy(),others.nm.to_numpy())
    affinity = pd.Series(safe_ratio(rate_p,rate_p+rate_m),index=counts.index)
    expected = affinity.reindex(pd.MultiIndex.from_frame(sparse[[species,"SS"]])).to_numpy()
    np.testing.assert_allclose(expected,sparse.aff_loso.to_numpy(),atol=1e-13,rtol=1e-13,equal_nan=True)
    csi = seen.groupby("SSBS",observed=True).aff_loso.mean().reindex(site.index)
    np.testing.assert_allclose(csi,site[CSI],atol=1e-13,rtol=1e-13,equal_nan=True)
    return dict(checked_occurrence_rows=len(sparse),species_study_combinations=len(affinity),
                scored_species_study_combinations=int(affinity.notna().sum()),site_scores_checked=len(site))


def check_table(df):
    ok = df.status.eq("estimated")
    check(ok.any(), "Table has no supported tests")
    a = df.loc[ok, INFER]
    check(np.isfinite(a).all().all() and a.se.gt(0).all() and a.p_value.between(0,1).all() and
          (a.ci_low <= a.estimate).all() and (a.estimate <= a.ci_high).all(), "Invalid inference")
    check(not np.isinf(df.select_dtypes("number").to_numpy(float)).any(), "Infinite numeric field")
    check(df.loc[~ok,["se","p_value","ci_low","ci_high"]].isna().all().all(), "Spurious Wald statistics")
    keys = ["analysis","definition","timing","stratum","outcome","term","ring","reference","units","controls","moderator"]
    check(not df.duplicated(keys).any(), "Duplicate result identity")


def records(df):
    return [{k: (v.item() if isinstance(v,np.generic) else v) for k,v in row.items() if pd.notna(v)}
            for row in df.to_dict("records")]


def headline(tables):
    """Fixed illustrative contrasts across all six tables, independent of p-values."""
    groups = []
    def take(i, outcomes, **criteria):
        d = tables[i-1]
        for col, val in criteria.items():
            d = d[d[col].isin(val if isinstance(val,list) else [val])]
        d = d[d.outcome.isin(outcomes)].copy()
        d.insert(0,"table",i)
        groups.append(d)
    main = dict(definition=DIST["pre"],stratum="all",term="ring",units="raw")
    take(1,CORE+["hfp_matched","delta_hfp_2000_2020","earthenv_cropland_pct"],ring=RINGS[:2],**main)
    take(1,[TREE,CSI,LC],definition=DIST["pre"],ring=RINGS[1],units="raw",term="ring_minus_interior")
    take(1,["hfp_matched","earthenv_cropland_pct",GEN],definition=DIST["pre"],ring=RINGS[1],
         units="raw",term="ring_minus_interior")
    take(1,[TREE],definition=DIST["pre_or_unk"],ring="Interior",term="ring",units="raw")
    pairs = [f"z({a}) - z({b})" for a,b in PAIRS]
    take(2,pairs,definition=DIST["pre"],ring=RINGS[1],term="ring")
    take(3,[TREE,ND,CSI,SPEC,LC],analysis="edge_land_use",ring=["Edge: Secondary Veg","Edge: Plantation Forest"],**main)
    take(3,[TREE,ND,CSI,GEN,LC],analysis="edge_land_use",definition=DIST["pre"],
         term="ring_minus_interior",ring=["Edge: Secondary Veg","Edge: Plantation Forest"])
    take(3,[TREE,CSI,LC],analysis="pressure_interaction",definition=DIST["pre"],term="interaction",ring=RINGS[1])
    take(4,["jaccard_similarity","bray_curtis_similarity","specialist_jaccard_similarity",
            "generalist_jaccard_similarity","bsim","bsne","jaccard_dissimilarity","bray_curtis_dissimilarity"],
         ring=RINGS[1],**main)
    take(4,["jaccard_similarity","specialist_jaccard_similarity","jaccard_dissimilarity"],
         definition=DIST["pre"],ring=RINGS[1],term="ring",stratum=["low_HFP","high_HFP"])
    take(4,["specialist_jaccard_similarity","jaccard_dissimilarity"],
         definition=DIST["pre_or_unk"],ring=RINGS[1],term="ring",stratum="all")
    take(5,[TREE,CSI,LC],analysis=["active","future_placebo"],term="ring")
    take(5,[TREE,CSI,LC],analysis="biome_mahalanobis_ATT",definition=DIST["pre"],ring=RINGS[1])
    take(5,[AB,"log_abundance_raw"],analysis=["outlier_retained","whole_biovolume_study_excluded","block_fe_effort"],
         definition=DIST["pre"],ring=RINGS[1])
    take(5,[TREE,CSI],analysis=["IUCN_strict","IUCN_multi","taxon_group","biome_group"],
         definition=[DIST["pre"],"dist_pa_strict_pre_km","dist_pa_multi_pre_km"],ring=RINGS[1])
    take(6,[TREE,ND,"log_plant_richness",RSR,LC,"SLA_CWM","SLA_CWV","PlantHeight_CWV"],analysis="replication",
         timing=["observed","observed_and_query_covers_25km"],controls="log_releve_area+SoilClim_PC1+SoilClim_PC2+Elevation",
         ring=RINGS[:2],**main)
    fields = ["table","analysis","definition","timing","controls","moderator","stratum","outcome","ring",
              "reference","term","units","status","n","n_clusters",*INFER]
    return pd.concat(groups,ignore_index=True)[fields]


def headline_text(h):
    """Generate a short readable report from named contrasts, without p-value filters."""
    def result(table, outcome, ring, **opts):
        criteria = dict(table=table,outcome=outcome,ring=ring,stratum="all",timing="observed",
                        definition=DIST["pre"],term="ring")
        criteria.update(opts)
        d = h
        for col, val in criteria.items():
            d = d[d[col] == val]
        check(len(d)==1, f"Ambiguous headline {criteria}")
        row = d.iloc[0]
        if row.status != "estimated":
            return row.status
        return f"{row.estimate:+.4g} (95% CI {row.ci_low:+.4g} to {row.ci_high:+.4g}, p={row.p_value:.4g})"
    e, z = RINGS[1], "Interior"
    def main(y,r,term="ring"):
        return result(1,y,r,analysis="main",term=term)
    def pair(y,group="all"):
        return result(4,y,e,stratum=group,analysis="retention")
    return [
        f"PREDICTS interior minus >25 km. Tree cover in percentage points {main(TREE,z)}, "
        f"2006 NDVI {main(ND,z)}, log richness {main(RICH,z)}, affinity {main(CSI,z)}, LCBD {main(LC,z)}.",
        f"0-2 km edge minus interior. Tree cover {main(TREE,e,'ring_minus_interior')}, "
        f"affinity {main(CSI,e,'ring_minus_interior')}, generalist abundance share {main(GEN,e,'ring_minus_interior')}, "
        f"human footprint {main('hfp_matched',e,'ring_minus_interior')}.",
        f"Paired 0-2 km minus >25 km difference in standardized canopy minus affinity "
        f"{result(2,'z('+TREE+') - z('+CSI+')',e)}. Continuous edge-by-HFP interaction for affinity "
        f"{result(3,CSI,e,analysis='pressure_interaction',term='interaction',moderator='hfp_matched')}.",
        f"Plantation edges 0-5 km. NDVI versus far control "
        f"{result(3,ND,'Edge: Plantation Forest',analysis='edge_land_use')}. Affinity versus primary interior "
        f"{result(3,CSI,'Edge: Plantation Forest',analysis='edge_land_use',term='ring_minus_interior')}; "
        f"LCBD versus primary interior {result(3,LC,'Edge: Plantation Forest',analysis='edge_land_use',term='ring_minus_interior')}.",
        f"Distance-adjusted retention, 0-2 km minus >25 km. Specialist Jaccard similarity {pair('specialist_jaccard_similarity')}. "
        f"All-taxon Jaccard similarity at high HFP {pair('jaccard_similarity','high_HFP')}, "
        f"at low HFP {pair('jaccard_similarity','low_HFP')}.",
        f"Within-ring Jaccard dissimilarity, 0-2 km minus >25 km at equal modeled separation "
        f"{result(4,'jaccard_dissimilarity',e,analysis='within_ring')}.",
        f"Canopy in percentage points, <=5 km minus >25 km. Active PAs "
        f"{result(5,TREE,'<=5 km',analysis='active')}, uncontaminated future-designation placebo "
        f"{result(5,TREE,'<=5 km',analysis='future_placebo',definition='dist_pa_future_placebo_km')}. "
        f"Biome-matched 0-2 km canopy ATT {result(5,TREE,e,analysis='biome_mahalanobis_ATT',term='matched_ATT')}.",
        f"Reported-year sPlotOpen, covariate adjusted. Interior canopy minus far {result(6,TREE,z,analysis='replication')}. "
        f"0-2 km minus far for plant richness (log) {result(6,'log_plant_richness',e,analysis='replication')}, "
        f"range rarity {result(6,RSR,e,analysis='replication')}, LCBD {result(6,LC,e,analysis='replication')}, "
        f"plant-height variance {result(6,'PlantHeight_CWV',e,analysis='replication')}.",
    ]


def write_verified(panels,tables,summary,start):
    h = headline(tables)
    summary["headline_contrasts"] = records(h)
    summary["headline_findings"] = headline_text(h)
    summary["script_sha256"] = sha(Path(__file__))
    # Stage in the output directory so a partial write cannot corrupt a file.
    # Publish the checksum manifest last so an interrupted run can be detected.
    with TemporaryDirectory(dir=OUT,prefix=".step4-") as temp:
        stage = Path(temp)
        paths = []
        for name, d in panels.items():
            path = stage/(name+"_merged_analysis_panel.parquet")
            d.to_parquet(path,index=False,compression="zstd")
            reopened = pd.read_parquet(path)
            pd.testing.assert_frame_equal(d.reset_index(drop=True),reopened,check_categorical=False)
            check(not np.isinf(reopened.select_dtypes("number").to_numpy(float)).any(),"Panel infinity")
            summary["cohorts"][name]["output_sha256"] = sha(path)
            paths.append(path)
        for label,df in zip(FILES,tables):
            path = stage/(label+".csv")
            df.to_csv(path,index=False,encoding="utf-8",float_format="%.17g")
            restored = pd.read_csv(path,float_precision="round_trip")
            check_table(restored)
            np.testing.assert_allclose(restored[INFER],df[INFER],equal_nan=True,atol=0,rtol=0)
            summary["tables"][label]["sha256"] = sha(path)
            paths.append(path)
        check(all(sha(Path(k))==v for k,v in summary["input_sha256"].items()), "Input changed")
        summary["runtime_seconds"] = time.monotonic()-start
        output = stage/"STEP4_BENCHMARK_SUMMARY.json"
        output.write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False,
                                     default=lambda v: v.item()),encoding="utf-8")
        check(len(json.loads(output.read_text(encoding="utf-8"))["tables"])==6,"Summary readback")
        for path in [*paths,output]:
            path.replace(OUT/path.name)


def main():
    start = time.monotonic()
    OUT.mkdir(exist_ok=True)
    sources = [DATA/(n+".parquet") for n in ("predicts_sites_env_biodiv","predicts_wdpa_distances",
                                            "predicts_species_site_sparse","splotopen_validation_panel")]
    rasters = ndvi_files()
    hashes = {str(f):sha(f) for f in sources+rasters}
    p,w,sp,s = [pd.read_parquet(f) for f in sources]
    p,s = prepare(p,w,s)
    panels = {"predicts":p,"splotopen":s}
    summary = dict(input_sha256=hashes, ndvi_source="https://zenodo.org/records/4305975",
                   ndvi=attach_ndvi(panels,rasters), cohorts={}, pair_sampling={}, tables={})
    summary["methods"] = {
        "rings":"Right-closed intervals. Null distances from the upstream 36-km search enter >25 km. Exact zero is Interior.",
        "CR1":"Demeaned OLS. G/(G-1)*(N-1)/(N-nFE-within_rank). Two-sided t(G-1) and pointwise 95% CIs. All p-values nominal. Singleton and single-ring studies retained. n_direct_fe counts FE with both categories. n_identifying_clusters counts nonnegligible cluster design loadings for each contrast.",
        "support":"Blank inference fields have explicit status. Reference rows are normalized coefficients with observed means in source units. Low cluster counts remain visible.",
        "units":"Global SD = sample SD on the exact model sample, ddof=1. Descriptive means always in original model outcome units. Paired outcomes share all nine pairs' complete cases and are z-scored within each stratum.",
        "pressure":"Cohort-wide HFP cuts ignore missing pressure; median ties high, bottom <= Q1/3 and top >= Q2/3. Continuous moderators centered and scaled in each model sample. Binary HFP change uncentered. Main ring term in a continuous interaction is evaluated at mean pressure.",
        "NDVI":"Int16 physical conversion DN * 0.0001 with zero offset inferred from native integer distribution and NDVI encoding. Archive has no embedded scale/offset. Fixed Jan/Apr/Jul/Oct monthly p90 levels; all four required. No extrapolation or nodata substitution.",
        "B3":"Frozen PA-blind global 1-degree occupancy proxies include the focal occurrence; not independent geographic range estimates. Affinity columns use upstream leave-one-study-out training. No PA labels enter guild definitions.",
        "splot":"Dated primary, full-panel upstream 2005 fallback, and dated/25-km-query-envelope sensitivity. In frozen panels ring_pre and ring_pre_or_unk require known plot year; *_source_2005 labels use upstream distances even without a year. Full-panel HFP threshold in all. Original sPlotOpen EarthEnv class sums can reach 101 from per-class rounding. TRY metrics retain supplied analysis scale.",
        "pairs":"All eligible same-study pairs before a 50000 cap per study x definition x part. Uniform seeded sampling without replacement. Interior-retention HFP at exterior endpoint; within-ring strata require both endpoints in same HFP half. Full sample includes mixed/missing-pressure pairs. Spherical great-circle km. Presence from positive Taxon_key; sum repeated effort-corrected measures. Bray-Curtis restricted to abundance studies. Empty unions and undefined Simpson ratios missing. bsne = Sorensen dissimilarity minus Simpson turnover. Guild OR definitions can overlap.",
        "matching":"Outcome-specific 1:1 nearest neighbour with replacement within exact biome. Local pooled covariance of lat/lon/year, Moore-Penrose inverse, lexical SSBS tie-break. ATT cluster sandwich conditional on matches aggregates reused-control weights in their own SS. Match distances in whitened units. No caliper.",
        "sensitivity":"Active <=5 vs >25. Future placebo both arms >25 from known or unknown-year PAs; joint model has clean controls. IUCN supplied distances actually include unknown PA years. Additional dated subsets restricted to nearest known-year PA of class or provably far. No adjustment for overlapping class buffers in supplied splits.",
        "outlier":"Primary log abundance excludes only the named study's >1e12 record. Raw and whole-study-exclusion sensitivities in Table 5.",
        "heterogeneity":"Reviewed Study_common_taxon mapping. Terrestrial Chordata included with Vertebrates; Animalia-only, blank and fungi excluded from taxon split. Grasslands includes flooded and montane classes; xeric shrublands excluded.",
        "interpretation":"Cross-sectional FE and matched associations. Geographically overlapping caches in the independent vegetation cohort. Fixed 2006 NDVI is not contemporaneous at every site. Table 4 controls a log-linear geographic distance term, not exact distance matching.",
    }
    summary["fe_verification"] = verify_fe(p)
    summary["loso_verification"] = verify_affinity(p,sp)
    for name, d in panels.items():
        field = "hfp_matched" if name=="predicts" else "hfp_2010"
        info = dict(n=len(d), studies=d["SS" if name=="predicts" else "GIVD_ID"].nunique(),
                    hfp_quantiles=d[field].quantile([1/3,.5,2/3]).to_dict(),
                    ndvi_complete=int(d[ND].count()), ndvi_quarters=d.modis_ndvi_2006_n_quarters.value_counts().to_dict(),
                    ndvi_level_mean_range=[d[ND].min(),d[ND].max()],
                    rings={key:d["ring_"+key].value_counts(sort=False).to_dict() for key in DIST})
        if name=="splotopen":
            info.update(missing_year=int(d.Sample_year.isna().sum()),
                        known_year_query_covered=int((d.pa_year_observed & d.wdpa_query_covers_25km).sum()),
                        source_tree_above_100=int((d[TREE]>100).sum()), source_nat_veg_above_100=int((d[VEG]>100).sum()),
                        source_fallback_rings={key:d["ring_"+key+"_source_2005"].value_counts(sort=False).to_dict()
                                               for key in DIST})
        else:
            info.update(abundance_outliers=d.loc[d.abundance_outlier,"SSBS"].astype(str).tolist(),
                        taxa=d.taxon_group.value_counts().to_dict(), biomes=d.biome_group.value_counts().to_dict())
        summary["cohorts"][name] = info
    tables = []
    for label, f in zip(FILES,[lambda:table1(p),lambda:table2(p),lambda:table3(p),
                               lambda:table4(p,sp,summary["pair_sampling"]),lambda:table5(p),lambda:table6(s)]):
        print(f"Fitting {label}",flush=True)
        df = pd.DataFrame(f())
        check_table(df)
        tables.append(df)
        summary["tables"][label] = dict(rows=len(df), status=df.status.value_counts().to_dict())
    write_verified(panels,tables,summary,start)
    for line in summary["headline_findings"]:
        print(line)
    print(f"Verified {sum(map(len,tables)):,} rows, both frozen panels and all input hashes.",flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
