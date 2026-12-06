"""Phase 2A Pillar 3C. Run from the supplied panel and compact species records."""
import hashlib
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import pyarrow.parquet as pq
import numpy as np
import pandas as pd
from pyproj import Geod
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_processed"
RESULTS = ROOT / "results"
PANEL = DATA / "splotopen95k_global_panel.parquet"
SPECIES = DATA / "splotopen95k_species_compact.parquet"
MAIN = "pillar3_splotopen95k_main_and_biomes.csv"
DETAIL = "pillar3_splotopen95k_alien_and_traits.csv"
SENS = "pillar3_splotopen95k_placebo_and_iucn.csv"
SUMMARY = "pillar3_summary.json"
PID = "PlotObservationID"
FAR, INSIDE = ">25km", "Interior"
RINGS = (INSIDE, "0-2km", "2-5km", "5-10km", "10-25km", FAR)
BIOMES = {
    "Tropical_Rainforest": ["Tropics with year-round rain"],
    "Tropical_Seasonal_Subtropical": ["Tropics with summer rain", "Subtropics with year-round rain", "Subtropics with winter rain"],
    "Dryland_Savanna_Steppe": ["Dry tropics and subtropics", "Dry midlatitudes"],
    "Temperate_Midlatitude": ["Temperate midlatitudes"],
    "Boreal_Polar": ["Boreal zone", "Polar and subpolar zone"],
    "Alpine": ["Alpine"],
}
TRAITS = ["SLA_CWM", "LDMC_CWM", "PlantHeight_CWM", "SeedMass_CWM", "SeedMass_CWV", "StemDens_CWM"]
CORE = ["tree_cover_earthenv", "modis_ndvi_2006", "Cover_tree_layer", "log_plant_richness",
        "log_native_richness", "alien_sp_share", "alien_cover_share", "has_any_alien",
        "native_narrow_sp_share", "native_narrow_cover_share", "native_mean_log_rsr",
        *[name + "_z" for name in TRAITS[:5]]]
RAW_BIOME = [name for name in CORE if name not in
             {"Cover_tree_layer", "log_native_richness", "has_any_alien", "native_narrow_cover_share"}]
PAIR_METRICS = ["jaccard_all", "jaccard_native", "bray_curtis_native", "baselga_beta_sim_native",
                "baselga_beta_sne_native", "jaccard_alien_dilution"]
CORRECTED = ["alien_sp_share", "log_native_richness", "native_narrow_sp_share",
             "native_mean_log_rsr", "native_narrow_cover_share"]
COV = ["log1p_area", "area_missing", "Elevation_imputed", "elev_missing",
       "SoilClim_PC1", "SoilClim_PC2", "Plot_year_imputed", "year_missing"]
PAIR_COV = ["log1p_geo_dist_km", "abs_delta_elev"]
PRESSURES = {"HFP_z": "hfp_matched", "delta_hfp_z": "delta_hfp_00_20"}


def frequencies(s):
    return {str(k): int(v) for k, v in s.value_counts().sort_index().items()}


def sample_info(d):
    matched = int(d.country_in_glonaf.sum())
    return dict(n=len(d), givd=d.GIVD_ID.nunique(), countries=d.Country.nunique(),
                iso3=d.iso3.nunique(), glonaf_matched=matched, glonaf_fraction=matched / len(d),
                hfp_observed=int(d.hfp_matched.count()), hfp_median=d.hfp_matched.median(),
                dated=int(d.Plot_year.count()), forest=frequencies(d.forest_stratum),
                ring=frequencies(d.ring_preunk))


def cluster_ids(d, ring, pa):
    grid = ("GRID_" + np.floor(d.Longitude * 2).astype(int).astype(str) + "_" +
            np.floor(d.Latitude * 2).astype(int).astype(str))
    near = d[ring].ne(FAR) & d[pa].notna()
    assert d.loc[near, pa].mod(1).eq(0).all()
    grid.loc[near] = "PA_" + d.loc[near, pa].astype("int64").astype(str)
    return grid


def rings(distance):
    assert distance.dropna().ge(0).all()
    return np.select([distance.eq(0), distance.le(2), distance.le(5), distance.le(10),
                      distance.le(25)], RINGS[:-1], default=FAR)


def unique_flora(p, raw, audit):
    keys = [PID, "sp_code"]
    duplicates = raw.duplicated(keys, keep=False)
    assert raw.loc[duplicates].groupby(keys).is_alien_glonaf.nunique().eq(1).all()
    assert raw.rel_cover.ge(0).all() and raw.is_alien_glonaf.isin([0, 1]).all()
    raw["rel_cover"] = raw.rel_cover.astype(float)
    compact = raw.groupby(keys, sort=True, as_index=False).agg(
        rel_cover=("rel_cover", "sum"), is_alien_glonaf=("is_alien_glonaf", "first"))
    index = p.set_index(PID)
    cells = compact[PID].map(index.cell_id)
    assert cells.notna().all()
    g = compact.groupby("sp_code")
    occurrences = g[PID].transform("size")
    n_cells = cells.groupby(compact.sp_code).transform("nunique")
    native = compact.is_alien_glonaf.eq(0)
    plot = compact[PID]
    rich = compact.groupby(PID).size()
    assert index.index.difference(rich.index).empty and rich.index.difference(index.index).empty
    assert index.plant_richness.eq(rich.reindex(index.index)).all()
    corrected = {
        "alien_sp_share": compact.groupby(PID).is_alien_glonaf.sum() / rich,
        "log_native_richness": np.log1p(native.groupby(plot).sum()),
        "native_narrow_sp_share": (native & n_cells.le(5)).groupby(plot).sum() / rich,
        "native_mean_log_rsr": (-np.log(occurrences)).where(native).groupby(plot).mean(),
        "native_narrow_cover_share": index.native_narrow_cover_share,
    }
    differences = {}
    for name, values in corrected.items():
        revised = p[PID].map(values).where(p.country_in_glonaf)
        p[name + "__unique"] = revised
        dif = p[name] - revised
        differences[name] = dict(changed_on_common_support=int(dif.abs().gt(1e-12).sum()),
                                 max_abs_change=dif.abs().max(),
                                 newly_missing=int((revised.isna() & p[name].notna()).sum()))
    audit["species_integrity"] = dict(records=len(raw), distinct_plot_species=len(compact),
        repeated_records=len(raw) - len(compact), affected_plots=raw.loc[duplicates, PID].nunique(),
        supplied_out_of_bounds={k: int(p[k].gt(1 + 1e-12).sum()) for k in ("alien_sp_share", "native_narrow_sp_share")},
        corrections=differences)
    return compact


def prepare(audit):
    p = pq.read_table(PANEL).to_pandas().sort_values(PID).reset_index(drop=True)
    assert p[PID].is_unique and p[[PID, "GIVD_ID", "Latitude", "Longitude"]].notna().all().all()
    p["major_biome"] = p.Biome.map({raw: major for major, group in BIOMES.items() for raw in group})
    assert p.major_biome.notna().all()
    p["forest_stratum"] = p.is_forest.map({True: "Forest", False: "Non_Forest"}).fillna("Unknown")
    fine = p.wdpa_cell_cached & (p.Location_uncertainty.isna() | p.Location_uncertainty.le(1000))
    compact = unique_flora(p, pq.read_table(SPECIES).to_pandas(), audit)
    scales = {}
    for name, source in [*((a + "_z", a) for a in TRAITS), *PRESSURES.items()]:
        v = p.loc[fine, source]
        scales[name] = dict(source=source, n=int(v.count()), mean=v.mean(), sd=v.std(ddof=1),
                            min=v.min(), median=v.median(), max=v.max(), skew=v.skew())
        p[name] = (p[source] - v.mean()) / v.std(ddof=1)
    p["log1p_area"] = np.log1p(p.Releve_area)
    p["Elevation_imputed"] = p.Elevation
    p["Plot_year_imputed"] = p.Plot_year
    fills = {}
    for name, indicator in [(COV[0], COV[1]), (COV[2], COV[3]), (COV[6], COV[7])]:
        fills[name] = p.loc[fine, name].median()
        p[indicator] = p[name].isna().astype(float)
        p[name] = p[name].fillna(fills[name])
    for ring, dist in [("ring_preunk", "dist_pa_preunk_km"), ("ring_pre_strict_dated", "dist_pa_pre_km"),
                       ("ring_strict_iucn", "dist_pa_strict_pre_km"), ("ring_multi_iucn", "dist_pa_multi_pre_km")]:
        assert np.array_equal(rings(p[dist]), p[ring])
    p["cluster_id"] = cluster_ids(p, "ring_preunk", "nearest_preunk_wdpaid")
    p["cluster_strict_dated"] = cluster_ids(p, "ring_pre_strict_dated", "nearest_pre_wdpaid")
    median = p.loc[fine, "hfp_matched"].median()
    p["high_hfp_med"] = p.hfp_matched.ge(median).astype("boolean").where(p.hfp_matched.notna())
    f = p.loc[fine].reset_index(drop=True)
    audit.update(scales=scales, covariate_fills=fills, global_hfp_median=median,
                 all_plots=sample_info(p), fine_plots=sample_info(f),
                 fine_missing_uncertainty=int(f.Location_uncertainty.isna().sum()),
                 wdpa_cached_plots=int(p.wdpa_cell_cached.sum()),
                 major_biomes={k: sample_info(g) for k, g in f.groupby("major_biome")},
                 raw_biomes={k: sample_info(g) for k, g in f.groupby("Biome")})
    return p, f, compact


def expanded(outcomes):
    return [*outcomes, *[x + "__unique" for x in CORRECTED if x in outcomes]]


def demean(matrix, codes, first, counts):
    # Subtract a group member first so exactly constant columns remain exactly zero.
    v = matrix - matrix[first][codes]
    sums = np.column_stack([np.bincount(codes, weights=col, minlength=len(counts)) for col in v.T])
    return v - (sums / counts[:, None])[codes]


def regress(d, outcomes, x, contrasts, labels, context, pair=False, cluster="cluster_id"):
    """One absorbed factor. Fit outcomes sharing complete cases together.

    The requested contrasts act on the original design. A null-space test protects
    against absent rings, disjoint FE support and absorbed pressure interactions.
    CR1 uses full dummy-equivalent model rank, including the fixed effects.
    """
    fixed, cov = ("focal_pa", PAIR_COV) if pair else ("GIVD_ID", COV)
    if pair:
        cluster = fixed
    matrix = np.column_stack([x, d[cov].to_numpy(float)])
    ys = d[outcomes].to_numpy(float)
    complete = np.isfinite(matrix).all(axis=1) & d[[fixed, cluster]].notna().all(axis=1).to_numpy()
    groups = {}
    for j in range(len(outcomes)):
        mask = complete & np.isfinite(ys[:, j])
        groups.setdefault(mask.tobytes(), []).append(j)
    rows = []
    for key, js in groups.items():
        m = np.frombuffer(key, dtype=bool)
        n = int(m.sum())
        fe, fe_names = pd.factorize(d.loc[m, fixed])
        cl, cl_names = pd.factorize(d.loc[m, cluster])
        nf, nc = len(fe_names), len(cl_names)
        counts = np.bincount(fe)
        obs_counts = frequencies(pd.Series(labels[m]))
        cluster_counts = (pd.DataFrame({"label": labels[m], "cluster": cl})
                          .groupby("label").cluster.nunique().to_dict())
        if n:
            first = np.unique(fe, return_index=True)[1]
            design = demean(matrix[m], fe, first, counts)
            y = demean(ys[m][:, js], fe, first, counts)
            scales = np.linalg.norm(design, axis=0)
            scales[scales == 0] = 1
            design /= scales
            u, s, vt = np.linalg.svd(design, full_matrices=False)
            keep = s > (max(design.shape) * np.finfo(float).eps * s[0])
            basis = vt[keep]
            rank = int(keep.sum())
            inverse = (basis.T / s[keep]) @ u[:, keep].T
            coef = inverse @ y
            resid = y - design @ coef
        else:
            rank = 0
        df = n - nf - rank
        for term, ref, level, weights in contrasts:
            status = "ok"
            b = se = None
            if not obs_counts.get(level) or not obs_counts.get(ref):
                status = "absent_level_or_reference"
            else:
                v = np.pad(weights, (0, len(cov))) / scales
                if np.linalg.norm(v - (v @ basis.T) @ basis) > 1e-8 * np.linalg.norm(v):
                    status = "not_estimable"
                else:
                    b = v @ coef
                    if nc < 2 or df <= 0:
                        status = "insufficient_degrees_of_freedom"
                    else:
                        influence = v @ inverse
                        scores = np.column_stack([np.bincount(cl, weights=influence * r) for r in resid.T])
                        se = np.linalg.norm(scores, axis=0) * np.sqrt(nc / (nc - 1) * (n - 1) / df)
            for k, j in enumerate(js):
                beta = None if b is None else float(b[k])
                error = None if se is None else float(se[k])
                result_status = status
                prob = lo = hi = None
                if error is not None:
                    # Avoid reporting roundoff-only uncertainty for exact fits or zero cluster scores.
                    numerical_floor = (64 * np.finfo(float).eps * max(1.0, np.linalg.norm(y[:, k]))
                                       * np.linalg.norm(influence))
                    if error <= numerical_floor:
                        result_status, error = "zero_cluster_variance", None
                    else:
                        prob = float(2 * t.sf(abs(beta / error), nc - 1))
                        width = float(t.ppf(.975, nc - 1) * error)
                        lo, hi = beta - width, beta + width
                name = outcomes[j]
                rows.append(dict(**context, outcome=name.removesuffix("__unique"),
                    outcome_version=("unique_country_matched" if name.endswith("__unique") else
                                     "unique_pair" if pair else "supplied_panel"),
                    term=term, reference=ref, level=level, estimate=beta, se=error, p_value=prob,
                    ci_low=lo, ci_high=hi, n_obs=n, n_clusters=nc, n_fe=nf, within_rank=rank,
                    residual_df=df, inference_df=max(nc-1, 0), n_level=obs_counts.get(level, 0),
                    n_reference=obs_counts.get(ref, 0), clusters_level=cluster_counts.get(level, 0),
                    clusters_reference=cluster_counts.get(ref, 0), fixed_effect=fixed, cluster=cluster,
                    status=result_status))
    return rows


def ring_model(d, outcomes, sample, row_type, ring="ring_preunk", levels=RINGS,
               refs=(FAR, INSIDE), pair=False, cluster="cluster_id"):
    labels = d[ring].to_numpy()
    assert set(labels).issubset(levels)
    x = (labels[:, None] == np.array(levels)).astype(float)
    eye = np.eye(len(levels))
    contrasts = [(level, ref, level, eye[j] - eye[levels.index(ref)]) for ref in refs
                 for j, level in enumerate(levels) if level != ref]
    context = dict(row_type=row_type, sample=sample, model="ring", ring_definition=ring,
                   pressure="none", near_definition="individual_rings")
    return regress(d, outcomes, x, contrasts, labels, context, pair, cluster)


def interactions(d, outcomes, sample, row_type, pair=False):
    rows = []
    comparisons = [(FAR, False)] if pair else [(FAR, False), (INSIDE, False), (FAR, True)]
    for ref, include_interior in comparisons:
        near = d.ring_preunk.isin(RINGS[:3] if include_interior else RINGS[1:3])
        take = near | d.ring_preunk.eq(ref)
        sub = d.loc[take]
        edge = near[take].to_numpy(float)
        level = "<=5km_including_Interior" if include_interior else "0-5km"
        labels = np.where(edge == 1, level, ref)
        for mod in (["HFP_z"] if pair else PRESSURES):
            pressure = sub[mod].to_numpy(float)
            x = np.column_stack([edge, pressure, edge * pressure])
            terms = [(level, ref, level, np.array([1., 0., 0.])),
                     (mod, ref, ref, np.array([0., 1., 0.])),
                     (level + ":" + mod, ref, level, np.array([0., 0., 1.]))]
            context = dict(row_type=row_type, sample=sample, model="continuous_interaction",
                           ring_definition="ring_preunk", pressure=mod, near_definition=level)
            rows.extend(regress(sub, outcomes, x, terms, labels, context, pair))
    return rows


def pooled_strata(d, forest=True):
    yield "Global_All", d
    if forest:
        for name in ("Forest", "Non_Forest"):
            yield name + "_All", d[d.forest_stratum.eq(name)]
    for biome in BIOMES:
        yield biome + "_Pooled", d[d.major_biome.eq(biome)]


def pressure_strata(d, stem, suffix=""):
    yield stem + "_Low_HFP" + suffix, d[d.high_hfp_med.eq(False)]
    yield stem + "_High_HFP" + suffix, d[d.high_hfp_med.eq(True)]


def main_models(f, audit):
    rows, sizes = [], {}
    strata = list(pooled_strata(f))
    for name, d in pooled_strata(f):
        stem = name.rsplit("_", 1)[0]
        is_biome = stem in BIOMES
        strata.extend(pressure_strata(d, stem, "_GlobalMedian" if is_biome else ""))
        if is_biome:
            median = d.hfp_matched.median()
            strata += [(stem + "_Low_HFP_WithinBiomeMedian", d[d.hfp_matched.lt(median)]),
                       (stem + "_High_HFP_WithinBiomeMedian", d[d.hfp_matched.ge(median)])]
    strata += [("Global_High_DeltaHFP", f[f.delta_hfp_00_20.gt(0)]),
               ("Global_Stable_DeltaHFP", f[f.delta_hfp_00_20.le(0)]),
               ("Global_High_Zabel_CropExp", f[f.zabel_exp_pressure.gt(0)]),
               ("Global_Zero_Zabel", f[f.zabel_exp_pressure.eq(0)])]
    outcomes = expanded(CORE)
    for name, d in strata:
        sizes[name] = len(d)
        rows.extend(ring_model(d, outcomes, name, "main_ring"))
    for name, d in pooled_strata(f):
        rows.extend(interactions(d, outcomes, name, "pressure_interaction"))
    audit["main_stratum_n"] = sizes
    return pd.DataFrame(rows)


def xyz_surface(longitude, latitude, geod):
    # WGS84 Earth-centred coordinates in metres at zero ellipsoidal height.
    lon, lat = np.radians(longitude), np.radians(latitude)
    e2 = geod.f * (2 - geod.f)
    nu = geod.a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.column_stack((nu * np.cos(lat) * np.cos(lon), nu * np.cos(lat) * np.sin(lon),
                            nu * (1 - e2) * np.sin(lat)))


def make_pairs(f, audit):
    geod = Geod(ellps="WGS84")
    lon, lat = f.Longitude.to_numpy(), f.Latitude.to_numpy()
    xyz = xyz_surface(lon, lat, geod)
    outside = f[f.ring_preunk.ne(INSIDE)]
    trees = {}
    for dataset, g in outside.groupby("GIVD_ID", sort=True):
        idx = g.index.to_numpy()
        trees[dataset] = (cKDTree(xyz[idx]), idx)
    rng = np.random.default_rng(42)
    cap = 250
    chunks, eligible, capped = [], 0, 0
    interior = f[f.ring_preunk.eq(INSIDE)]
    assert interior.nearest_preunk_wdpaid.notna().all()
    for pa, group in interior.groupby("nearest_preunk_wdpaid", sort=True):
        retained = np.empty((0, 4), dtype=float)
        available = 0
        for dataset, g in group.groupby("GIVD_ID", sort=True):
            if dataset not in trees:
                continue
            tree, ext = trees[dataset]
            indices = g.index.to_numpy()
            for start in range(0, len(indices), 64):
                ii = indices[start:start+64]
                # Straight chord <= arc length, so this prefilter loses no eligible pair.
                hits = tree.query_ball_point(xyz[ii], 100000.0001, return_sorted=True)
                sizes = [len(a) for a in hits]
                if not sum(sizes):
                    continue
                a = np.repeat(ii, sizes)
                b = ext[np.concatenate(hits).astype(int)]
                metres = geod.inv(lon[a], lat[a], lon[b], lat[b])[2]
                ok = metres <= 100000
                n = int(ok.sum())
                available += n
                # Keep the 250 smallest iid random keys over all eligible pairs for this PA,
                # including all of its datasets. This is simple random sampling without replacement.
                candidates = np.column_stack((rng.random(n), a[ok], b[ok], metres[ok] / 1000))
                retained = np.vstack([retained, candidates])
                if len(retained) > cap:
                    retained = retained[np.argpartition(retained[:, 0], cap-1)[:cap]]
        eligible += available
        capped += available > cap
        if len(retained):
            assert len(retained) == min(cap, available)
            chunks.append(retained[:, 1:])
    values = np.vstack(chunks)
    a, b = values[:, 0].astype(int), values[:, 1].astype(int)
    pairs = pd.DataFrame(dict(i=a, o=b, geo_dist_km=values[:, 2]))
    pairs["focal_pa"] = f.nearest_preunk_wdpaid.to_numpy()[a].astype("int64")
    for col in ("GIVD_ID", "ring_preunk", "hfp_matched", "high_hfp_med", "HFP_z", "major_biome"):
        pairs[col] = f[col].iloc[b].reset_index(drop=True)
    pairs["abs_delta_elev"] = np.abs(f.Elevation.to_numpy()[a] - f.Elevation.to_numpy()[b])
    pairs["log1p_geo_dist_km"] = np.log1p(pairs.geo_dist_km)
    assert np.array_equal(pairs.GIVD_ID, f.GIVD_ID.to_numpy()[a])
    assert f.ring_preunk.iloc[a].eq(INSIDE).all() and pairs.ring_preunk.ne(INSIDE).all()
    assert not pairs.duplicated(["i", "o"]).any() and pairs.geo_dist_km.le(100).all()
    by_pa = pairs.groupby("focal_pa").size()
    assert by_pa.max() <= cap
    audit["pairing"] = dict(eligible_pairs=eligible, sampled_pairs=len(pairs),
        focal_pas=len(by_pa), candidate_interior_pas=interior.nearest_preunk_wdpaid.nunique(),
        cap_per_pa=cap, seed=42, pas_exceeding_cap=capped, max_pairs_per_pa=int(by_pa.max()),
        max_distance_km=pairs.geo_dist_km.max(), distinct_interiors=len(np.unique(a)),
        distinct_exteriors=len(np.unique(b)), givd=pairs.GIVD_ID.nunique(),
        missing_abs_delta_elev=int(pairs.abs_delta_elev.isna().sum()),
        cross_biome_pairs=int((pairs.major_biome != f.major_biome.to_numpy()[a]).sum()),
        by_exterior_ring=frequencies(pairs.ring_preunk))
    return pairs


def ratio(num, den):
    return np.divide(num, den, out=np.full(len(den), np.nan), where=den > 0)


def composition(f, compact, pairs, audit):
    i = pd.Index(f[PID]).get_indexer(compact[PID])
    valid = i >= 0
    i, j = i[valid], compact.sp_code.to_numpy()[valid]
    native = compact.is_alien_glonaf.to_numpy()[valid] == 0
    cover = compact.rel_cover.to_numpy()[valid]
    shape = (len(f), int(j.max()) + 1)
    inc = csr_matrix((np.ones(len(i)), (i, j)), shape=shape)
    nat = csr_matrix((np.ones(native.sum()), (i[native], j[native])), shape=shape)
    abund = csr_matrix((cover[native], (i[native], j[native])), shape=shape)
    counts = np.diff(inc.indptr)
    assert np.array_equal(counts, f.plant_richness)
    n_native = np.diff(nat.indptr)
    total = np.asarray(abund.sum(axis=1)).ravel()
    abund = abund.multiply(np.divide(1, total, out=np.zeros(len(f)), where=total > 0)[:, None]).tocsr()
    matched = f.country_in_glonaf.to_numpy()
    blocks = []
    for start in range(0, len(pairs), 5000):
        batch = pairs.iloc[start:start+5000]
        a, b = batch.i.to_numpy(), batch.o.to_numpy()
        shared_all = np.asarray(inc[a].multiply(inc[b]).sum(axis=1)).ravel()
        shared = np.asarray(nat[a].multiply(nat[b]).sum(axis=1)).ravel()
        jac_all = ratio(shared_all, counts[a] + counts[b] - shared_all)
        native_sum, smaller = n_native[a] + n_native[b], np.minimum(n_native[a], n_native[b])
        jac_native = ratio(shared, native_sum - shared)
        sim = ratio(smaller - shared, smaller)
        sne = ratio(native_sum - 2 * shared, native_sum) - sim
        bc = np.asarray(abs(abund[a] - abund[b]).sum(axis=1)).ravel() / 2
        bc[(total[a] == 0) | (total[b] == 0)] = np.nan
        block = np.column_stack([jac_all, jac_native, bc, sim, sne, jac_all-jac_native])
        block[~(matched[a] & matched[b]), 1:] = np.nan
        blocks.append(block)
    measures = np.vstack(blocks)
    assert np.nanmin(measures[:, :5]) >= -1e-12 and np.nanmax(measures[:, :5]) <= 1+1e-12
    assert np.allclose(measures[:, 0]-measures[:, 1], measures[:, 5], equal_nan=True)
    pairs[PAIR_METRICS] = measures
    audit["pairing"]["metric_nonmissing"] = pairs[PAIR_METRICS].count().to_dict()
    audit["pairing"]["both_countries_matched"] = int((matched[pairs.i] & matched[pairs.o]).sum())
    audit["pairing"]["means_by_exterior_ring"] = pairs.groupby("ring_preunk")[PAIR_METRICS].mean().to_dict("index")


def detail_models(f, compact, audit):
    rows = []
    for biome, d in f.groupby("Biome"):
        rows.extend(ring_model(d, expanded(RAW_BIOME), biome, "biome10_ring"))
    pairs = make_pairs(f, audit)
    composition(f, compact, pairs, audit)
    strata = [*pooled_strata(pairs, forest=False), *pressure_strata(pairs, "Global")]
    for name, d in strata:
        rows.extend(ring_model(d, PAIR_METRICS, name, "pairwise_composition",
                               levels=RINGS[1:], refs=(FAR,), pair=True))
        rows.extend(interactions(d, PAIR_METRICS, name, "pairwise_composition", pair=True))
    return pd.DataFrame(rows)


def sensitivity_models(p, f, audit):
    rows = []
    outcomes = expanded(CORE)
    for ring in ("ring_strict_iucn", "ring_multi_iucn"):
        for name, d in [("Global_All", f), *pressure_strata(f, "Global")]:
            rows.extend(ring_model(d, outcomes, name, "iucn", ring))
    dated = f[f.Plot_year.notna()].copy()
    assigned = dated.dist_pa_pre_km.notna()
    valid_year = dated.nearest_pre_status_yr.gt(0) & dated.nearest_pre_status_yr.le(dated.Plot_year)
    assert (assigned == valid_year).all()
    assert dated.loc[dated.ring_pre_strict_dated.ne(FAR), "nearest_pre_wdpaid"].notna().all()
    audit["strict_dated"] = dict(n=len(dated), with_dated_polygon_in_search=int(assigned.sum()),
        invalid_status_years=int((assigned & ~valid_year).sum()), missing_plot_years=int(dated.Plot_year.isna().sum()),
        ring_counts=frequencies(dated.ring_pre_strict_dated),
        changed_cluster_under_dated_rule=int(dated.cluster_id.ne(dated.cluster_strict_dated).sum()))
    for cl in ("cluster_strict_dated", "cluster_id"):
        rows.extend(ring_model(dated, outcomes, "Global_All", "strict_dated", "ring_pre_strict_dated", cluster=cl))
    future = dated[dated.dist_pa_preunk_km.isna() | dated.dist_pa_preunk_km.gt(25)].copy()
    dist = future.dist_pa_future_placebo_km
    future["future_ring"] = np.select([dist.eq(0), dist.gt(0) & dist.le(5), dist.isna() | dist.gt(25)],
                                      ["future_Interior", "future_0_5km", FAR], default="excluded_5_25km")
    audit["future_placebo"] = dict(eligible_before_ring_filter=len(future),
        counts=frequencies(future.future_ring), missing_future_distance=int(dist.isna().sum()),
        observed_far_future_distance=int(dist.gt(25).sum()))
    future = future[future.future_ring.ne("excluded_5_25km")]
    assert future.cluster_id.str.startswith("GRID_").all()
    for name, d in pooled_strata(future):
        rows.extend(ring_model(d, outcomes, name, "future_placebo", "future_ring",
                               ("future_Interior", "future_0_5km", FAR), (FAR,)))
    rows.extend(ring_model(p[p.wdpa_cell_cached], outcomes, "Global_All", "all_95k"))
    return pd.DataFrame(rows)


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate(table):
    key = ["row_type", "sample", "model", "ring_definition", "near_definition", "pressure",
           "outcome", "outcome_version", "term", "reference", "cluster"]
    assert not table.duplicated(key).any()
    valid = table[table.status.eq("ok")]
    assert len(valid) and np.isfinite(valid[["estimate", "se", "p_value", "ci_low", "ci_high"]]).all().all()
    assert valid.p_value.between(0, 1).all() and valid.se.gt(0).all()
    assert (valid.n_clusters >= 2).all() and (valid.n_obs >= valid.n_clusters).all()
    assert np.allclose(valid.ci_low, valid.estimate - t.ppf(.975, valid.inference_df) * valid.se)
    assert np.allclose(valid.ci_high, valid.estimate + t.ppf(.975, valid.inference_df) * valid.se)
    assert np.allclose(valid.p_value, 2 * t.sf(abs(valid.estimate / valid.se), valid.inference_df), atol=0)
    r = valid[valid.model.eq("ring")]
    key = [x for x in key if x not in ("term", "reference")]
    fwd = r[r.term.eq(INSIDE) & r.reference.eq(FAR)]
    rev = r[r.term.eq(FAR) & r.reference.eq(INSIDE)]
    both = fwd.merge(rev, on=key, validate="one_to_one")
    assert len(fwd) == len(rev) == len(both)
    assert np.allclose(both.estimate_x, -both.estimate_y) and np.allclose(both.se_x, both.se_y)
    return dict(rows=len(table), status=frequencies(table.status), families=frequencies(table.row_type))


def headlines(table):
    # Fixed selections, independent of magnitude, significance and direction.
    selected = (table.term.isin(["0-2km", "future_Interior", "future_0_5km"]) |
                table.term.isin(["0-5km:HFP_z", "0-5km:delta_hfp_z"]))
    metrics = ["tree_cover_earthenv", "alien_sp_share", "native_narrow_sp_share",
               "SLA_CWM_z", *PAIR_METRICS]
    cols = ["row_type", "sample", "ring_definition", "cluster", "outcome", "outcome_version",
            "term", "reference", "estimate", "se", "p_value", "ci_low", "ci_high",
            "n_obs", "n_clusters", "n_fe", "status"]
    h = table.loc[selected & table.outcome.isin(metrics), cols]
    return h.astype(object).where(h.notna(), None).to_dict("records")


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n").encode("utf-8")


def main():
    RESULTS.mkdir(exist_ok=True)
    audit = dict(
        input_sha256={file.name: hash_file(file) for file in (PANEL, SPECIES)},
        script_sha256=hash_file(Path(__file__)), major_biome_mapping=BIOMES, core_outcomes=CORE,
        methods=dict(
            fine_sample="Cached WDPA cell and location uncertainty missing or at most 1000 m. Unknown forest status contributes to global and biome samples only.",
            pressure="Matched HFP at or above the indicated median is high. Missing HFP is excluded from pressure splits. Pressure z-scores use observed values in the global fine sample, including for exterior endpoints and all-resolution sensitivity.",
            traits="Published CWM and CWV values standardized directly using the fine-sample mean and sample SD (ddof=1). Species traits were log-transformed before the published community aggregation.",
            trait_source="https://doi.org/10.1111/geb.13346",
            models="Unweighted OLS. Absorb GIVD_ID on the outcome-specific complete cases. Three median-filled covariates with missingness indicators, and both soil-climate PCs. One-way CR1 uses full model rank including absorbed groups. Two-sided nominal t inference with G-1 df and 95% intervals. Algebraically unidentified contrasts or undefined inference explicitly flagged. Few-cluster inference should be interpreted cautiously.",
            covariates=COV, pair_covariates=PAIR_COV,
            clusters="Nearest pre-existing or undated PA for non-far plots with an ID, otherwise floor(longitude*2) and floor(latitude*2). Strict-dated sensitivity also uses a wholly dated PA assignment for clusters. All future-placebo plots use grid clusters.",
            interactions="Exterior 0 < distance <= 5 vs far and vs Interior. A separately labeled inclusive distance <= 5 vs far also includes interiors. Each binary regression contains near, standardized continuous pressure, and their product. The pressure coefficient is the reference slope.",
            flora="Supplied panel outcomes are retained verbatim. unique_country_matched uses one occurrence per plot and species, sums repeated cover, and excludes countries without a GloNAF checklist. Narrow is occupancy in at most five 1-degree cells over the full panel. Native narrow species share has all plot species as denominator. Native mean log RSR is the mean of minus log global plot occupancy over native species. Native denotes absence from the matched alien list.",
            pair_sampling="All same-GIVD interior/exterior pairs within 100 km WGS84 geodesic distance qualify. The interior determines focal PA; the exterior determines distance ring (to its nearest PA), HFP and biome. An exterior can be nearest another PA. Sample without replacement across all datasets for each PA, at most 250. Pair models use focal-PA fixed effects and clusters, log1p distance in km and observed absolute elevation difference.",
            pair_metrics="Jaccard is similarity. Native Bray-Curtis is dissimilarity of cover renormalized within native flora at each endpoint. Baselga beta_sim is Simpson turnover; beta_sne is Sorensen dissimilarity minus turnover. Zero denominators are missing. Dilution is all-species minus native Jaccard. All native pair metrics require country coverage at both endpoints.",
            placebo="Use dated plots without any pre-existing or undated PA within 25 km. Omit positive future distances in (5,25]. In cached cells, missing future distance denotes no eligible polygon inside the 36 km search and enters the far reference.",
            strict_dated="Dated plots only. Positive designation year <= plot year is required for every identified eligible polygon. No eligible dated polygon inside the search contributes to the far reference. cluster_strict_dated uses only dated exposure and dated polygons even for inference; cluster_id is provided as a separate common-clustering comparison.",
            headlines="Preselected exterior 0-2 km contrasts, future-placebo contrasts, and exterior 0-5 km continuous-pressure interaction coefficients. All coefficients and statistics appear in the three tables.",
            hash_convention="CSV digests use exact file bytes. The summary digest in output_sha256 hashes the serialized summary with its own 64-character digest replaced by 64 ASCII zeros. The exact final file digest is printed after writing.",
        ))
    p, f, compact = prepare(audit)
    print(f"Fine sample {len(f):,} / {len(p):,}; HFP median {audit['global_hfp_median']:.17g}", flush=True)
    audit["model_tables"], audit["headlines"], audit["output_sha256"] = {}, {}, {}
    print("Fitting global and major-biome models", flush=True)
    main_table = main_models(f, audit)
    print("Fitting ten-biome models and building within-dataset geodesic pairs", flush=True)
    detail = detail_models(f, compact, audit)
    print(f"Pairs {audit['pairing']['sampled_pairs']:,} / {audit['pairing']['eligible_pairs']:,} eligible", flush=True)
    print("Fitting IUCN, future-placebo, strict-dated and all-resolution sensitivities", flush=True)
    sensitivity = sensitivity_models(p, f, audit)
    for name, table in [(MAIN, main_table), (DETAIL, detail), (SENS, sensitivity)]:
        audit["model_tables"][name] = validate(table)
        audit["headlines"][name] = headlines(table)
        path = RESULTS / name
        table.to_csv(path, index=False, lineterminator="\n")
        audit["output_sha256"][name] = hash_file(path)
    audit["output_sha256"][SUMMARY] = "0" * 64
    audit["output_sha256"][SUMMARY] = hashlib.sha256(json_bytes(audit)).hexdigest()
    path = RESULTS / SUMMARY
    with path.open("wb") as stream:
        stream.write(json_bytes(audit))
    exact = hash_file(path)
    print("\nExterior 0-2 km versus >25 km, global fine sample")
    show = main_table[main_table["sample"].eq("Global_All") & main_table.row_type.eq("main_ring") &
                      main_table.term.eq("0-2km") & main_table.reference.eq(FAR) &
                      main_table.outcome.isin(["tree_cover_earthenv", "modis_ndvi_2006", "alien_sp_share",
                                               "native_narrow_sp_share", "SLA_CWM_z", "SeedMass_CWM_z"])]
    print(show[["outcome","outcome_version","estimate","se","p_value","ci_low","ci_high","n_obs","n_clusters"]]
          .to_string(index=False, float_format=lambda x: f"{x:.8g}"))
    print(f"Exact SHA-256 {SUMMARY} {exact}", flush=True)


if __name__ == "__main__":
    main()
