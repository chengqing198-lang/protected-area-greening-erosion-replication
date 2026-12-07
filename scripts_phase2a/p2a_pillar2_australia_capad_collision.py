import os, sys
from pathlib import Path
import pyarrow.parquet as _pq  # MUST precede osgeo.gdal
if os.name == "nt" and (Path(sys.prefix) / "Library/bin/gdal.dll").exists():
    _lib = Path(sys.prefix) / "Library"
    os.environ["PATH"] = str(_lib / "bin") + os.pathsep + os.environ["PATH"]
    _dll_dir = os.add_dll_directory(str(_lib / "bin"))
    os.environ["PROJ_DATA"] = str(_lib / "share/proj")
    os.environ["GDAL_DATA"] = str(_lib / "share/gdal")
    from osgeo import gdal
    gdal.UseExceptions()

import hashlib
import json
import re
import unicodedata
import zipfile
from functools import lru_cache

import numpy as np
import pandas as pd
import shapely
from osgeo import ogr
from pyproj import Geod, Transformer
from scipy import linalg, stats
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache")
CAP = CACHE / "phase2a/cumming_capad/unpacked"
ALIEN = CACHE / "phase2a/alien_flora"
SP = CACHE / "splotopen/unpacked"
RES = ROOT / "results"
DATA = ROOT / "data_processed"
PID = "PlotObservationID"
RINGS = ["Interior", "0-2km", "2-5km", "5-10km", "10-25km", ">25km"]
TRAITS = ["SLA_CWM", "LDMC_CWM", "PlantHeight_CWM", "SeedMass_CWM", "SeedMass_CWV"]
OUTCOMES = ["tree_cover_earthenv", "modis_ndvi_2006", "log_richness", "log_native_richness",
            "alien_sp_share", "alien_cover_share", "invasive_sp_share", "invasive_cover_share",
            "native_narrow_sp_share", "native_narrow_cover_share", "native_mean_log_rsr",
            *[t + "_z" for t in TRAITS]]
COMPOSITION = ["jaccard_all", "jaccard_native", "bray_curtis_native", "baselga_beta_sim_native",
               "baselga_beta_sne_native", "jaccard_alien_dilution"]
FE = ["GIVD_ID", "STATE", "Biome"]
COV = ["log_area", "area_missing", "Elevation", "SoilClim_PC1", "SoilClim_PC2", "plot_year"]
PANEL = DATA / "australia_capad_collision_panel.parquet"
REPLICATION = RES / "pillar2_cumming_capad_replication.csv"
MODELS = RES / "pillar2_australia_splotopen_capad_collision.csv"
PAIRS = RES / "pillar2_australia_pairwise_composition.csv"
CROSS = RES / "pillar2_australia_cross_taxon_predicts_biotime.csv"
SUMMARY = RES / "pillar2_summary.json"
AUDIT = {}
gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")
gdal.SetCacheMax(128 * 1024**2)
os.environ["PROJ_NETWORK"] = "OFF"


def progress(msg):
    print(msg, flush=True)


def pct(n, d):
    return 100 * n / d if d else None


def replication():
    yearly, reports = {}, {}
    # Published Table 1, Contrast 2, classes X27-X36, positive/negative/none counts.
    published = np.array([[738,1690,1267], [1699,1439,617], [1129,1362,1264],
                          [240,150,3321], [67,90,3473], [250,2,487], [1467,1307,976],
                          [1803,1640,325], [1151,1828,789], [407,1422,1933]])
    published_g1 = [[609,482,498],[1495,655,561],[1462,459,888],[146,103,656],[64,29,379],
                    [60,88,577],[626,920,890],[1330,949,641],[667,797,972],[293,232,914]]
    published_g3 = [[2157,1942,2633],[4103,1720,964],[3249,1394,2152],[663,328,5765],
                    [227,241,6202],[134,157,6311],[1715,2628,2442],[3096,2829,882],
                    [2346,2796,1665],[941,1672,4181]]
    published_g2_pct = [[19.97,45.74,34.29],[45.25,38.32,16.43],[30.07,36.27,33.66],[6.47,4.04,89.49],
                        [1.85,2.48,95.67],[33.83,.27,65.90],[39.12,34.85,26.03],[47.85,43.52,8.63],
                        [30.55,48.51,20.94],[10.82,37.80,51.38]]
    for year in (1988, 2020):
        cols = ["PA_ID","Group","thresh.d","covtype","Estimate","stat.result1","pval"]
        raw = pd.read_csv(CAP / f"SPIL4results_allveg_{year}itsy", usecols=cols,
                          float_precision="round_trip")
        a = raw[raw["thresh.d"].eq(5000)].drop_duplicates(["PA_ID","covtype","Group"]).copy()
        a["veg"] = a["covtype"] + 13
        w = a.pivot(index=["PA_ID","veg"], columns="Group", values=["Estimate","stat.result1","pval"])
        e, st = w.Estimate, w["stat.result1"].eq(1)
        similar = e[1].abs().lt(.1) & e[1].ne(0) & st[1]
        pos, neg = e[2].ge(.1) & st[2], e[2].le(-.1) & st[2]
        flags = pd.DataFrame(dict(tested_g1=st[1], tested_g2=st[2], tested_g3=st[3],
                                  both_groups_same_veg=st[1]&st[2], has_pos_g2=pos, has_neg_g2=neg,
                                  has_pos_2crit=similar&pos, has_neg_2crit=similar&neg,
                                  has_sig_pos_g2=e[2].gt(0)&w.pval[2].lt(.05)&st[2]))
        pa = flags.groupby(level=0).any()
        pa["n_pos_veg"] = pos.groupby(level=0).sum()
        measured = e[2].where(st[2]).groupby(level=0)
        pa["max_g2"], pa["mean_g2"] = measured.max(), measured.mean()
        pa.index.name = "OBJECTI"
        yearly[year] = pa
        both_signs = pa.has_pos_2crit | pa.has_neg_2crit
        n1, n2 = pa.tested_g1.sum(), pa.tested_g2.sum()
        veg = flags.groupby(level="veg").sum()
        for group in [1,2,3]:
            for label, sel in [("pos",e[group].ge(.1)), ("neg",e[group].le(-.1)),
                               ("none",e[group].abs().le(.1)&e[group].ne(0))]:
                count = (sel & st[group]).groupby(level="veg").sum()
                veg[f"g{group}_{label}"] = count
                veg[f"g{group}_{label}_pct"] = count * 100 / veg[f"tested_g{group}"]
        benchmark = (published if year == 2020 else
                     pd.read_csv(CAP / "spill_table_for_paper1998.csv").iloc[::2,4:7].to_numpy())
        counts = veg[["g2_pos","g2_neg","g2_none"]].to_numpy()
        ref_table = pd.read_csv(CAP / "spill_table_for_paper1998.csv")
        benchmark_all = (np.column_stack([published_g1,published,published_g3]) if year==2020
                         else ref_table.iloc[::2,1:10].to_numpy())
        full_counts = veg[[f"g{i}_{k}" for i in (1,2,3) for k in ("pos","neg","none")]].to_numpy()
        ref_pct = np.array(published_g2_pct) if year==2020 else ref_table.iloc[1::2,4:7].to_numpy()
        actual_pct = veg[["g2_pos_pct","g2_neg_pct","g2_none_pct"]].round(2).to_numpy()
        decay = []
        for distance, band in raw[raw.Group.eq(2)].groupby("thresh.d"):
            b = band.drop_duplicates(["PA_ID","covtype"])
            b = b[b["stat.result1"].eq(1)]
            positives = b[b.Estimate.ge(.1)].PA_ID.nunique()
            decay.append(dict(outer_m=distance, tested_pas=b.PA_ID.nunique(), positive_pas=positives,
                              positive_pct=pct(positives,b.PA_ID.nunique()),
                              negative_pas=b[b.Estimate.le(-.1)].PA_ID.nunique(),
                              tested_pa_vegetation=len(b), mean_g2=b.Estimate.mean()))
        report = dict(source_rows=len(raw), candidate_pas=len(pa), tested_g1=n1, tested_g2=n2,
                      tested_g3=pa.tested_g3.sum(), tested_any=pa.iloc[:,:3].any(axis=1).sum(),
                      tested_g1_and_g2=(pa.tested_g1 & pa.tested_g2).sum(),
                      tested_both_same_veg=pa.both_groups_same_veg.sum(),
                      g2_positive=pa.has_pos_g2.sum(), g2_positive_pct=pct(pa.has_pos_g2.sum(),n2),
                      positive_2crit=pa.has_pos_2crit.sum(), positive_2crit_pct_of_g1=pct(pa.has_pos_2crit.sum(),n1),
                      negative_2crit=pa.has_neg_2crit.sum(), either_2crit=both_signs.sum(),
                      either_2crit_pct_of_g1=pct(both_signs.sum(),n1),
                      significant_positive=pa.has_sig_pos_g2.sum(), per_vegetation=veg.reset_index().to_dict("records"),
                      contrast2_table_count_matches=int((counts == benchmark).sum()),
                      contrast2_table_count_comparisons=int(counts.size),
                      contrast2_table_count_differences=(counts-benchmark).tolist(),
                      all_contrasts_table_count_matches=(full_counts==benchmark_all).sum(),
                      all_contrasts_table_count_comparisons=full_counts.size,
                      all_contrasts_count_differences=(full_counts-benchmark_all).tolist(),
                      contrast2_table_pct_matches=(actual_pct==ref_pct).sum(),
                      contrast2_table_pct_differences=np.round(actual_pct-ref_pct,2).tolist(),
                      distance_decay=decay)
        if year == 2020:
            report["published_comparison"] = dict(candidate=12513,g1=3063,g2=3768,g3_as_printed=6068,
                                                   any_contrast=7152,either_sign_2crit=2189,
                                                   source="https://doi.org/10.1038/s41586-025-09837-8")
        reports[str(year)] = report
        progress(f"{year}: {n1} G1, {n2} G2, {pa.has_pos_2crit.sum()} positive and {both_signs.sum()} either-sign two-criterion")
        del raw, a, w
    out = pd.concat([p.add_prefix("cumming_").add_suffix(f"_{yr}") for yr,p in yearly.items()],axis=1)
    out["cumming_delta_max_g2_88_20"] = out.cumming_max_g2_2020-out.cumming_max_g2_1988
    reports["paired_change"] = dict(n=out.cumming_delta_max_g2_88_20.count(),
                                    mean_delta_max_g2=out.cumming_delta_max_g2_88_20.mean(),
                                    median_delta_max_g2=out.cumming_delta_max_g2_88_20.median(),
                                    change_either_sign_pas=reports["2020"]["either_2crit"]-reports["1988"]["either_2crit"],
                                    change_positive_only_pas=reports["2020"]["positive_2crit"]-reports["1988"]["positive_2crit"])
    AUDIT["cumming"] = reports
    return out


@lru_cache(maxsize=None)
def normalize_binomial(s):
    if not isinstance(s,str):
        return None
    s = unicodedata.normalize("NFKD",s.replace("×"," ")).encode("ascii","ignore").decode()
    s = re.sub(r"\b(?:cf|aff|nr)\.?\s+", "", s.strip(), flags=re.I)
    words = [w for w in s.split() if w.lower() != "x"]
    if len(words) < 2:
        return None
    genus, epithet = words[:2]
    if not re.fullmatch(r"[A-Za-z][A-Za-z-]+",genus) or not re.fullmatch(r"[a-zA-Z][a-zA-Z-]+",epithet):
        return None
    stop = {"spp","sp","subsp","ssp","subspecies","var","forma","nov","indet","sect","group",
            "agg","aggregate","species","unknown","hybrid","subgen","sensu"}
    if genus.lower() in stop or epithet.lower() in stop or (epithet[0].isupper() and not epithet.isupper()):
        return None
    return genus.lower()+" "+epithet.lower()


def name_set(frame, cols):
    return {n for c in cols for s in frame[c].dropna().unique() if (n := normalize_binomial(s))}


def registries():
    reg = pd.read_csv(ALIEN/"glonaf_region.csv")
    selected = reg[reg.code.str.startswith("AUS") | reg.name.str.contains(
        "Australia|Tasmania|Northern Territory|Queensland|Victoria|New South Wales|Western Australia|South Australia|Capital Territory", case=False,na=False)]
    flora = pd.read_csv(ALIEN/"glonaf_flora2.csv", usecols=["region_id","taxon_wcvp_id","status"])
    au = flora[flora.region_id.isin(selected.id)]
    taxa = pd.read_csv(ALIEN/"glonaf_taxon_wcvp.csv",usecols=["id","taxa_accepted","taxon_corrected","taxon_orig"],low_memory=False)
    matched = taxa[taxa.id.isin(au.taxon_wcvp_id)]
    glo = name_set(matched,["taxa_accepted","taxon_corrected","taxon_orig"])
    with zipfile.ZipFile(ALIEN/"griis_australia_dwca.zip") as z:
        tax, dist, profile = [pd.read_csv(z.open(n+".txt"),sep="\t") for n in ("taxon","distribution","speciesprofile")]
    plants = tax[tax.kingdom.eq("Plantae")].merge(profile,on="id",validate="one_to_one").merge(dist,on="id",validate="one_to_one")
    assert plants.countryCode.eq("AU").all()
    cols = ["scientificName","acceptedNameUsage"]
    gri = name_set(plants,cols)
    inv = name_set(plants[plants.isInvasive.str.lower().isin(["true","invasive","yes","1"])],cols)
    AUDIT["registries"] = dict(glonaf_regions_total=len(reg),selected_regions=selected[["id","code","name"]].to_dict("records"),
        flora_rows=len(flora),au_flora_rows=len(au),au_status=au.status.value_counts(dropna=False).to_dict(),
        taxon_rows=len(taxa),au_taxon_ids=au.taxon_wcvp_id.nunique(),matched_taxon_ids=matched.id.nunique(),
        glonaf_binomials=len(glo),griis_taxa=len(tax),griis_distribution_rows=len(dist),griis_profile_rows=len(profile),
        griis_plantae=len(plants),griis_establishment_means=plants.establishmentMeans.value_counts(dropna=False).to_dict(),
        griis_all_introduced_binomials=len(name_set(plants[plants.establishmentMeans.str.contains("introduced",na=False)],cols)),
        griis_profile_values=plants.isInvasive.fillna("missing").value_counts().to_dict(),
        griis_binomials=len(gri), invasive_binomials=len(inv),union_binomials=len(glo|gri))
    return glo,gri,inv


def vegetation():
    glo,gri,inv = registries()
    hc = [PID,"Country","GIVD_ID","Biome","Date_of_recording","Longitude","Latitude","Location_uncertainty",
          "Releve_area","Elevation","SoilClim_PC1","SoilClim_PC2"]
    header = pd.read_csv(SP/"sPlotOpen_header(3).txt", sep="\t",usecols=hc,encoding="latin1")
    h = header[header.Country.eq("Australia")].copy().set_index(PID)
    assert h.index.is_unique
    h["plot_year"] = pd.to_numeric(h.Date_of_recording.str[:4],errors="coerce")
    dt = pd.read_csv(SP/"sPlotOpen_DT(2).txt",sep="\t",encoding="latin1",usecols=[PID,"Species","Relative_cover"])
    names = {s:normalize_binomial(s) for s in dt.Species.dropna().unique()}
    dt["sp"] = dt.Species.map(names)
    dt_au = dt[dt[PID].isin(h.index)].copy()
    resolved = dt.dropna(subset=["sp"])
    global_counts = resolved.groupby("sp")[PID].nunique()
    records = dt_au.dropna(subset=["sp"]).groupby([PID,"sp"],as_index=False).Relative_cover.sum(min_count=1)
    local = records.groupby("sp")[PID].nunique()
    species = pd.DataFrame({"n_plots_au":local,"n_plots_global":global_counts.reindex(local.index)})
    species["rsr_global"] = 1/species.n_plots_global
    species["rsr_au"] = 1/species.n_plots_au
    species["alien"] = species.index.isin(glo|gri)
    species["native"] = ~species.alien
    species["invasive"] = species.index.isin(inv)
    thresholds = {}
    for suffix in ["au","global"]:
        freq = species["n_plots_"+suffix]
        population = local if suffix == "au" else global_counts
        eligible = species.native & freq.ge(2)
        cut = population[population.ge(2)].quantile(.25)
        thresholds[suffix] = cut
        species["is_narrow_native_"+suffix+"_q25"] = eligible & freq.le(cut)
    records = records.join(species,on="sp")
    cover = records.Relative_cover
    assert not cover.lt(0).any()
    byplot = records.groupby(PID)
    m = byplot.size().to_frame("richness")
    m["resolved_rel_cover"] = byplot.Relative_cover.sum(min_count=1)
    missing_cover = byplot.Relative_cover.count().ne(m.richness)
    m.loc[missing_cover,"resolved_rel_cover"] = np.nan
    all_records = dt_au.groupby(PID)
    h["reported_taxon_richness"] = all_records.Species.nunique()
    h["total_rel_cover"] = all_records.Relative_cover.sum(min_count=1).where(
        all_records.Relative_cover.count().eq(all_records.size()))
    h["resolved_cover_fraction"] = m.resolved_rel_cover.reindex(h.index,fill_value=0)/h.total_rel_cover.where(h.total_rel_cover.gt(0))
    for label,flag in [("alien","alien"),("invasive","invasive"),("native","native"),
                       ("native_narrow","is_narrow_native_au_q25"),("native_narrow_global","is_narrow_native_global_q25")]:
        m[label+"_richness"] = byplot[flag].sum()
        m[label+"_sp_share"] = m[label+"_richness"]/m.richness
        m[label+"_rel_cover"] = cover.where(records[flag],0).groupby(records[PID]).sum(min_count=1)
        m[label+"_cover_share"] = m[label+"_rel_cover"]/h.total_rel_cover.where(h.total_rel_cover.gt(0))
    for scope in ["au","global"]:
        rarity = np.log(records["rsr_"+scope]).where(records.native)
        col = "native_mean_log_rsr" + ("" if scope=="au" else "_global")
        m[col] = rarity.groupby(records[PID]).mean()
        m[col+"_cover_weighted"] = (rarity*cover).groupby(records[PID]).sum(min_count=1)/m.native_rel_cover.where(m.native_rel_cover.gt(0))
        m.loc[missing_cover,col+"_cover_weighted"] = np.nan
    m["log_richness"] = np.log1p(m.richness)
    m["log_native_richness"] = np.log1p(m.native_richness)
    m["has_any_alien"] = m.alien_richness.gt(0)
    h = h.join(m)
    traits = pd.read_csv(SP/"sPlotOpen_CWM_CWV(2).txt",sep="\t",usecols=[PID,*TRAITS]).set_index(PID)
    assert traits.index.is_unique
    h = h.join(traits)
    for t in TRAITS:
        h[t+"_z"] = (h[t]-h[t].mean())/h[t].std()
    match = {}
    for label,sets in [("glonaf",glo),("griis",gri),("invasive",inv),("union",glo|gri)]:
        n = local.index.isin(sets).sum()
        occurrences = records.sp.isin(sets).sum()
        match[label] = dict(taxa=n, pct_of_resolved_au_taxa=pct(n,len(local)), occurrences=occurrences,
                            pct_of_resolved_plot_taxa=pct(occurrences,len(records)),pct_of_registry_names=pct(n,len(sets)))
    AUDIT["splotopen"] = dict(global_header=len(header),australian_header=len(h),global_dt_rows=len(dt),
         au_dt_rows=len(dt_au),global_dt_plots=dt[PID].nunique(),au_dt_plots=dt_au[PID].nunique(),
         global_resolved_species=len(global_counts),au_resolved_species=len(local),
         au_unresolved_rows=dt_au.sp.isna().sum(),au_total_raw_names=dt_au.Species.nunique(),
         au_resolved_plot_taxa=len(records),plots_with_resolved_taxa=len(m),traits_global_rows=len(traits),
         traits_nonmissing=h[TRAITS].count().to_dict(),native_frequency_q25=thresholds,
         registry_matches=match,uncertainty_m=h.Location_uncertainty.value_counts(dropna=False).to_dict(),
         missing_plot_year=h.plot_year.isna().sum(),incomplete_cover_plots=missing_cover.sum())
    return h.reset_index(), records[[PID,"sp","native","Relative_cover"]]


def read_capad(rep):
    ds = ogr.Open(str(next(CAP.glob("*.shp"))),0)
    layer = ds.GetLayer()
    crs = layer.GetSpatialRef()
    assert crs.GetAuthorityCode(None) == "3577", crs.ExportToWkt()
    fields = ["OBJECTI","PA_ID_x","PA_PID","NAME","TYPE","IUCN","STATE","GIS_ARE","GAZ_DAT","GOVERNA","MGT_PLA"]
    layer.SetIgnoredFields([f.name for f in layer.schema if f.name not in fields])
    rows, wkbs = [], []
    for f in layer:
        rows.append([f.GetField(c) for c in fields])
        wkbs.append(bytes(f.GetGeometryRef().ExportToWkb()))
    pa = pd.DataFrame(rows,columns=fields)
    pa["OBJECTI"] = pa.OBJECTI.astype(int)
    pa = pa.set_index("OBJECTI")
    assert pa.index.is_unique
    geoms = shapely.from_wkb(wkbs)
    del wkbs
    raw_year = pa.GAZ_DAT.astype("string").str.extract(r"^((?:18|19|20)\d{2})",expand=False)
    pa["gaz_year"] = pd.to_numeric(raw_year,errors="coerce").astype(float)
    assert pa.gaz_year.dropna().between(1800,2020).all()
    pa["strict_iucn"] = pa.IUCN.str.upper().map(dict(IA=True,IB=True,II=True,III=False,IV=False,V=False,VI=False))
    matched = pa.index.intersection(rep.index)
    assert not len(rep.index.difference(pa.index))
    AUDIT["capad"] = dict(features=len(pa),matching_candidate_ids=len(matched),unmatched_polygons=len(pa)-len(matched),
                           missing_gaz_year=pa.gaz_year.isna().sum(),gaz_year_min=pa.gaz_year.min(),
                           gaz_year_max=pa.gaz_year.max(),iucn=pa.IUCN.value_counts(dropna=False).to_dict())
    rep = rep.reindex(pa.index)
    for col in rep:
        if any(k in col for k in ("_has_","_tested_","_both_groups_")):
            rep[col] = rep[col].eq(True)
        elif "_n_pos_veg" in col:
            rep[col] = rep[col].fillna(0).astype(int)
    rep["cumming_pos_any_2020"] = rep.cumming_has_pos_g2_2020
    rep["cumming_pos_2crit_2020"] = rep.cumming_has_pos_2crit_2020
    rep["cumming_spill_class"] = np.select([rep.cumming_pos_2crit_2020,rep.cumming_pos_any_2020,
        rep.cumming_has_neg_g2_2020,rep.cumming_tested_g2_2020],
        ["Positive_2Crit","Positive_G2Only","Negative_Only","Null_NoSpill"],default="Untested")
    rep["cumming_candidate"] = rep.index.isin(matched)
    rep.to_csv(REPLICATION)
    pa = pa.join(rep)
    return pa,geoms


class CapadIndex:
    """Exact polygon covers and exact minimum distance to all exterior and hole segments."""
    def __init__(self, pa, geoms):
        self.pa = pa
        self.geoms = geoms
        self.parts, self.parents = shapely.get_parts(geoms,return_index=True)
        if not (shapely.get_type_id(self.parts)==3).all():
            raise ValueError("Expected polygon parts")
        self.part_tree = shapely.STRtree(self.parts)
        shapely.prepare(self.parts)
        rings, owners = shapely.get_rings(self.parts,return_index=True)
        lines, owners_out = [], []
        # Adjacent chunks share endpoints. They preserve every original segment.
        for ring, owner in zip(rings,self.parents[owners]):
            coords = shapely.get_coordinates(ring)
            ends = len(coords)-1
            nfull = ends//96
            if nfull:
                ix = 96*np.arange(nfull)[:,None]+np.arange(97)
                lines.extend(shapely.linestrings(coords[ix]))
                owners_out.extend([owner]*nfull)
            if ends%96:
                lines.append(shapely.LineString(coords[96*nfull:]))
                owners_out.append(owner)
        self.lines = np.asarray(lines,dtype=object)
        self.owners = np.asarray(owners_out)
        self.all_lines = shapely.STRtree(self.lines)
        self.years = pa.gaz_year.to_numpy()
        self.ids = pa.index.to_numpy()

    def nearest(self, points, allowed=None):
        n = len(points)
        picked = np.full(n,-1,dtype=int)
        distances = np.zeros(n)
        q,p = self.part_tree.query(points)
        if allowed is not None:
            ok = allowed[self.parents[p]]
            q,p = q[ok],p[ok]
        ok = shapely.covers(self.parts[p],points[q])
        q,par = q[ok],self.parents[p[ok]]
        order = np.lexsort((self.ids[par],q))
        uq, first = np.unique(q[order],return_index=True)
        picked[uq] = par[order[first]]
        missing = np.flatnonzero(picked < 0)
        if len(missing):
            if allowed is None:
                owners,tree = self.owners,self.all_lines
            else:
                mask = allowed[self.owners]
                owners,tree = self.owners[mask],shapely.STRtree(self.lines[mask])
            (q,l),d = tree.query_nearest(points[missing],return_distance=True,all_matches=True)
            par = owners[l]
            order = np.lexsort((self.ids[par],d,q))
            uq, first = np.unique(q[order],return_index=True)
            picked[missing[uq]],distances[missing[uq]] = par[order[first]],d[order[first]]
        assert (picked>=0).all()
        return picked,distances

    def join(self, data, check=False):
        data = data.reset_index(drop=True).copy()
        lon,lat = data.Longitude.to_numpy(float),data.Latitude.to_numpy(float)
        x,y = Transformer.from_crs(4326,3577,always_xy=True).transform(lon,lat)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        points = shapely.points(x,y)
        all_id,all_dist = self.nearest(points)
        py = data.plot_year.to_numpy(float,na_value=np.nan)
        valid_id,valid_dist = all_id.copy(),all_dist.copy()
        lookup = np.isfinite(py) & (self.years[all_id]>py)
        for year in np.unique(py[lookup]):
            idx = np.flatnonzero(lookup & (py==year))
            allowed = (self.years<=year) | np.isnan(self.years)
            valid_id[idx],valid_dist[idx] = self.nearest(points[idx],allowed)
        assert (valid_dist+1e-6>=all_dist).all()
        if check:
            # Compare acceleration and tie breaking against direct full-polygon distances.
            for i in np.unique(np.r_[np.linspace(0,len(points)-1,8,dtype=int),np.flatnonzero(lookup)[:4]]):
                for k,dist,mask in [(all_id,all_dist,np.ones(len(self.pa),bool)),
                    (valid_id,valid_dist,(self.years<=py[i])|np.isnan(self.years)|np.isnan(py[i]))]:
                    brute = shapely.distance(self.geoms[mask],points[i])
                    assert np.isclose(brute.min(),dist[i],atol=1e-6,rtol=0)
                    assert self.ids[k[i]]==self.ids[mask][brute==brute.min()].min()
        data["temporal_valid_flag"] = np.select([np.isnan(py),np.isnan(self.years[valid_id])],
                ["fallback_missing_plot_year","fallback_missing_gaz_year"],default="confirmed_preexisting")
        grid = pd.Series(np.floor(lon*4).astype(int)).astype(str)+"_"+pd.Series(np.floor(lat*4).astype(int)).astype(str)
        for suffix,idx,dist in [("all",all_id,all_dist),("valid",valid_id,valid_dist)]:
            data["dist_capad_"+suffix+"_m"] = dist
            data["nearest_objecti_"+suffix] = self.ids[idx]
            data["inside_capad_"+suffix] = dist==0
            ring_name = "ring_valid" if suffix=="valid" else "ring_all_capad2020"
            data[ring_name] = pd.cut(dist,[-np.inf,0,2000,5000,10000,25000,np.inf],labels=RINGS).astype(str)
            data["cluster_"+suffix] = np.where(dist>25000,"grid_"+grid, "pa_"+data["nearest_objecti_"+suffix].astype(str))
            attrs = self.pa.iloc[idx].reset_index(drop=True)
            if suffix=="all":
                attrs = attrs.add_suffix("_all")
            data = pd.concat([data,attrs],axis=1)
        data["future_pa_placebo"] = (valid_dist>25000)&(all_dist<=5000)&(self.years[all_id]>py)
        data["future_pa_placebo_zone"] = np.select([data.future_pa_placebo & (all_dist==0),
            data.future_pa_placebo, (all_dist>25000)&np.isfinite(py)],["Interior","0-5km",">25km"],default=None)
        return data


def sample_raster(path, frame, limits=None, source_crs=None):
    ds = gdal.Open(str(path),gdal.GA_ReadOnly)
    band = ds.GetRasterBand(1)
    tr = Transformer.from_crs(4326,source_crs or ds.GetProjection(),always_xy=True)
    xs,ys = tr.transform(frame.Longitude.to_numpy(float),frame.Latitude.to_numpy(float))
    inv = gdal.InvGeoTransform(ds.GetGeoTransform())
    rc = np.array([gdal.ApplyGeoTransform(inv,x,y) for x,y in zip(xs,ys)])
    col,row = np.floor(rc).astype(int).T
    out = np.full(len(row),np.nan)
    ok = np.flatnonzero((col>=0)&(col<ds.RasterXSize)&(row>=0)&(row<ds.RasterYSize))
    bx,by = band.GetBlockSize()
    group = (row[ok]//by)*((ds.RasterXSize+bx-1)//bx)+col[ok]//bx
    order = np.argsort(group,kind="stable")
    for idx in np.split(ok[order],np.flatnonzero(np.diff(group[order]))+1):
        if not len(idx):
            continue
        x0,x1 = col[idx].min(),col[idx].max()
        y0,y1 = row[idx].min(),row[idx].max()
        arr = band.ReadAsArray(int(x0),int(y0),int(x1-x0+1),int(y1-y0+1))
        out[idx] = arr[row[idx]-y0,col[idx]-x0]
    nodata = band.GetNoDataValue()
    if nodata is not None:
        out[out==nodata] = np.nan
    if limits:
        out[(out<limits[0])|(out>limits[1])] = np.nan
    return out


def environment(d, full=True):
    d = d.copy()
    tree = [sample_raster(CACHE/f"earthenv/consensus_full_class_{k}.tif",d,(0,100)) for k in range(1,5)]
    d["tree_cover_earthenv"] = np.sum(tree,axis=0)
    # Per-class integer rounding can produce sums just above 100. Retain the measured sum.
    quarters = []
    for month in ["01","04","07","10"]:
        path, = (CACHE/"modis_ndvi_level").glob(f"veg_ndvi_avhrr.mod09ga_p90*2006{month}01*.tif")
        quarters.append(sample_raster(path,d,(-10000,10000))*.0001)
    d["ndvi_quarters_available"] = np.isfinite(quarters).sum(axis=0)
    d["modis_ndvi_2006"] = np.mean(quarters,axis=0)
    years = np.array([2000,2005,2010,2015,2020])
    py = d.plot_year.to_numpy(float,na_value=np.nan)
    iy = abs(py[:,None]-years).argmin(axis=1)
    d["pressure_match_year"] = np.where(np.isfinite(py),years[iy],np.nan)
    for prefix in (["hfp","ntl"] if full else ["hfp"]):
        vals = []
        for yr in years:
            if prefix=="hfp":
                vals.append(sample_raster(CACHE/f"hfp/unpacked/hfp{yr}.tif",d,(0,50),"ESRI:54009"))
            else:
                p, = (CACHE/"ntl").glob(f"Harmonized_DN_NTL_{yr}_*.tif")
                vals.append(sample_raster(p,d,(0,63)))
        d[prefix+"_matched"] = np.where(np.isfinite(py),np.asarray(vals)[iy,np.arange(len(d))],np.nan)
        if prefix=="hfp":
            d["hfp_2020"] = vals[-1]
            d["delta_hfp_00_20"] = vals[-1]-vals[0]
    if full:
        d["modis_ndvi_trend"] = sample_raster(CACHE/"modis_ndvi/unpacked/NDVI_MODIS/CHARTER_MODIS_MaxNDVI_Trend.tif",d)
    return d


def fe_model(d, outcomes, terms, contrasts, fixed, cov, cluster, meta, group_col=None):
    """OLS via within transformation for one FE or explicit dummies for crossed FE.
    Test only contrasts estimable after nuisance projection (including rank deficiencies).
    """
    rows = []
    required = list(dict.fromkeys([*terms,*fixed,*cov,cluster]))
    first = d.dropna(subset=required)
    for outcome in outcomes:
        s = first.loc[first[outcome].notna()]
        n = len(s)
        ids = pd.factorize(s[cluster])[0]
        ng = len(np.unique(ids))
        panels = s[group_col].value_counts().to_dict() if group_col else {}
        clusters_by_level = s.groupby(group_col)[cluster].nunique().to_dict() if group_col else {}
        focal_key = "nearest_objecti_all" if cluster in ("cluster_all","future_cluster") else "nearest_objecti_valid"
        base = dict(**meta,outcome=outcome,n_obs=n,n_clusters=ng,
                    n_focal_pas=(s[focal_key].nunique() if focal_key in s else None),
                    cluster_rule=cluster,fixed_effects="+".join(fixed),covariates="+".join(cov))
        def result(name,ref,status,estimate=None,se=None,p=None):
            qt = stats.t.ppf(.975,ng-1) if se is not None else None
            level = "0-5km" if group_col=="interaction_zone" and name.startswith("ring_0_5km") else name
            rows.append(dict(**base,term=name,reference=ref,status=status,estimate=estimate,se=se,p_value=p,
                ci_low=estimate-qt*se if se is not None else None,ci_high=estimate+qt*se if se is not None else None,
                n_reference=panels.get(ref,0) if group_col else None,
                n_reference_clusters=clusters_by_level.get(ref,0) if group_col else None,
                n_level=panels.get(level,0) if group_col and (level in panels or level in RINGS or level=="0-5km") else None,
                n_level_clusters=clusters_by_level.get(level,0) if group_col and (level in panels or level in RINGS or level=="0-5km") else None))
        if not n:
            for name,ref,_ in contrasts:
                result(name,ref,"no_complete_observations")
            continue
        x = s[terms].to_numpy(float)
        y = s[[outcome]].to_numpy(float)
        nuisance = s[cov].to_numpy(float) if cov else np.empty((n,0))
        # Centering/scaling continuous nuisance covariates preserves their linear span.
        if nuisance.shape[1]:
            nuisance = nuisance-nuisance.mean(axis=0)
            scale = nuisance.std(axis=0)
            nuisance /= np.where(scale>0,scale,1)
        if len(fixed)==1:
            group = pd.factorize(s[fixed[0]])[0]
            group_n = np.bincount(group)
            joined = np.column_stack((x,y,nuisance))
            totals = np.zeros((len(group_n),joined.shape[1]))
            np.add.at(totals,group,joined)
            joined -= (totals/group_n[:,None])[group]
            x,y,nuisance = joined[:,:len(terms)],joined[:,len(terms):len(terms)+1],joined[:,len(terms)+1:]
            absorbed = len(group_n)
        else:
            dummy = [pd.get_dummies(s[f],drop_first=True,dtype=float).to_numpy() for f in fixed]
            nuisance = np.column_stack([np.ones(n),nuisance,*dummy])
            absorbed = 0
        if nuisance.shape[1]:
            q,r,_ = linalg.qr(nuisance,mode="economic",pivoting=True,check_finite=False)
            diag = abs(np.diag(r))
            nr = int((diag>max(nuisance.shape)*np.finfo(float).eps*max(diag.max(initial=0),1)).sum())
            q=q[:,:nr]
            x=x-q@(q.T@x)
            y=y-q@(q.T@y)
        else:
            nr=0
        u,sing,vt = linalg.svd(x,full_matrices=False,check_finite=False)
        rank = int((sing>max(n,x.shape[1])*np.finfo(float).eps*max(sing.max(initial=0),1)*10).sum())
        v=vt[:rank].T
        inv = (v/sing[:rank])@u[:,:rank].T
        beta = (inv@y).ravel()
        df_resid = n-absorbed-nr-rank
        if ng>=2 and df_resid>0:
            influence = inv.T*(y.ravel()-x@beta)[:,None]
            scores = np.zeros((ng,len(beta)))
            np.add.at(scores,ids,influence)
            covariance = scores.T@scores*(ng/(ng-1))*((n-1)/df_resid)
        for name,ref,contrast in contrasts:
            c=np.asarray(contrast,float)
            if group_col and (ref not in panels or (name in RINGS and name not in panels)):
                result(name,ref,"absent_ring")
            elif not np.allclose(c,v@(v.T@c),atol=1e-8,rtol=0):
                result(name,ref,"not_identified_after_fixed_effects")
            else:
                b = float(c@beta)
                if ng<30 or df_resid<=0:
                    result(name,ref,"fewer_than_30_clusters" if ng<30 else "no_residual_df",b)
                else:
                    se=float(np.sqrt(max(0,c@covariance@c)))
                    if se<1e-14:
                        result(name,ref,"zero_cluster_variance",b)
                    else:
                        result(name,ref,"ok",b,se,float(2*stats.t.sf(abs(b/se),ng-1)))
    return rows


def ring_models(d,outcomes,sample,ring="ring_valid",levels=RINGS,refs=(">25km","Interior"),
                fixed=FE,cov=COV,cluster="cluster_valid",dataset="sPlotOpen"):
    d = d[d[ring].isin(levels)].copy()
    # Use a represented base for numerical identification when the planned base is absent.
    observed = set(d[ring])
    base = next((r for r in reversed(levels) if r in observed),levels[-1])
    others = [r for r in levels if r!=base]
    terms = ["ring_"+str(i) for i in range(len(others))]
    vectors = {base:np.zeros(len(terms)),**dict(zip(others,np.eye(len(terms))))}
    for t,r in zip(terms,others):
        d[t]=d[ring].eq(r).astype(float)
    contrasts=[(r,ref,vectors[r]-vectors[ref]) for ref in refs for r in levels if r!=ref]
    return fe_model(d,outcomes,terms,contrasts,fixed,cov,cluster,
                    dict(dataset=dataset,sample=sample,model="ring",geometry=ring),ring)


def interaction_models(d,outcomes,sample,modifiers,fixed=FE,cov=COV,cluster="cluster_valid",
                       dataset="sPlotOpen",refs=(">25km","Interior")):
    rows=[]
    for ref in refs:
        s=d[d.ring_valid.isin(["0-2km","2-5km",ref])].copy()
        s["ring_0_5km"] = s.ring_valid.ne(ref).astype(float)
        s["interaction_zone"] = np.where(s["ring_0_5km"].eq(1),"0-5km",ref)
        factors=["ring_0_5km",*modifiers]
        terms=list(factors)
        from itertools import combinations
        for order in range(2,len(factors)+1):
            for subset in combinations(factors,order):
                name=":".join(subset)
                s[name]=s[list(subset)].prod(axis=1,skipna=False)
                terms.append(name)
        contrasts=[(t,ref,c) for t,c in zip(terms,np.eye(len(terms)))]
        rows.extend(fe_model(s,outcomes,terms,contrasts,fixed,cov,cluster,
            dict(dataset=dataset,sample=sample,model="interaction_"+"_".join(modifiers),geometry="ring_valid"),
            "interaction_zone"))
    return rows


def prep_hfp(d):
    reference = d.loc[d.dist_capad_valid_m.le(50000),"hfp_matched"].dropna()
    median,mean,sd = reference.median(),reference.mean(),reference.std()
    d["HFP_z"] = (d.hfp_matched-mean)/sd
    d["hfp_group"] = np.select([d.hfp_matched.le(median),d.hfp_matched.gt(median)],["Low","High"],default=None)
    return dict(n=len(reference),median=median,mean=mean,sd=sd)


def plot_models(d):
    rows = ring_models(d,OUTCOMES,"all_valid_plots")
    allt = d.copy()
    allt["STATE"] = allt.STATE_all
    rows += ring_models(allt,OUTCOMES,"all_capad2020_sensitivity",ring="ring_all_capad2020",cluster="cluster_all")
    pos = d[d.cumming_pos_any_2020]
    samples = dict(cumming_pos_any_2020=pos, cumming_pos_2crit_2020=d[d.cumming_pos_2crit_2020],
                   cumming_null_or_neg_2020=d[d.cumming_tested_g2_2020 & ~d.cumming_pos_any_2020],
                   positive_low_hfp=pos[pos.hfp_group.eq("Low")],positive_high_hfp=pos[pos.hfp_group.eq("High")],
                   positive_strict_iucn=pos[pos.strict_iucn.eq(True)],positive_multiple_use=pos[pos.strict_iucn.eq(False)])
    for name,s in samples.items():
        rows+=ring_models(s,OUTCOMES,name)
    for name,mask in [("cumming_pos_any_2020",allt.cumming_pos_any_2020_all),
                      ("cumming_pos_2crit_2020",allt.cumming_pos_2crit_2020_all),
                      ("cumming_null_or_neg_2020",allt.cumming_tested_g2_2020_all & ~allt.cumming_pos_any_2020_all)]:
        rows+=ring_models(allt[mask],OUTCOMES,name+"_all_capad2020",ring="ring_all_capad2020",cluster="cluster_all")
    sensitivity=["native_narrow_global_sp_share","native_narrow_global_cover_share","native_mean_log_rsr_cover_weighted"]
    rows+=ring_models(d,sensitivity,"all_valid_plots")
    rows+=ring_models(pos,sensitivity,"cumming_pos_any_2020")
    for mods in [["HFP_z"],["cumming_max_g2_2020"],["cumming_max_g2_2020","HFP_z"]]:
        rows+=interaction_models(pos,OUTCOMES,"cumming_pos_any_2020",mods)
    future=d.dropna(subset=["future_pa_placebo_zone"]).copy()
    future["STATE"]=future.STATE_all
    future["future_cluster"]=future.cluster_all
    rows+=ring_models(future,["tree_cover_earthenv","alien_sp_share","native_narrow_sp_share","SLA_CWM_z","LDMC_CWM_z"],
             "future_pa_placebo",ring="future_pa_placebo_zone",levels=["Interior","0-5km",">25km"],cluster="future_cluster")
    return pd.DataFrame(rows)


def make_pairs(d,records):
    geod = Geod(ellps="WGS84")
    chunks=[]
    # An outside site must have the same focal nearest polygon as the interior site.
    # This avoids borrowing edge plots from adjacent reserves with different verdicts.
    for (_,pid),g in d.groupby(["GIVD_ID","nearest_objecti_valid"],sort=True):
        i=g.index[g.inside_capad_valid].to_numpy()
        o=g.index[~g.inside_capad_valid].to_numpy()
        if not len(i) or not len(o):
            continue
        for start in range(0,len(i),max(1,50000//len(o))):
            ii,oo=np.meshgrid(i[start:start+max(1,50000//len(o))],o,indexing="ij")
            ii,oo=ii.ravel(),oo.ravel()
            _,_,metres=geod.inv(d.Longitude.to_numpy()[ii],d.Latitude.to_numpy()[ii],
                                 d.Longitude.to_numpy()[oo],d.Latitude.to_numpy()[oo])
            k=metres<=100000
            if k.any():
                chunks.append(pd.DataFrame(dict(i=ii[k],o=oo[k],geo_dist_km=metres[k]/1000)))
    p=pd.concat(chunks,ignore_index=True)
    p["ring_valid"]=d.ring_valid.to_numpy()[p.o]
    p["hfp_group"]=d.hfp_group.to_numpy()[p.o]
    before=len(p)
    if before>500000:
        strata=list(p.groupby(["ring_valid","hfp_group"],dropna=False).groups.values())
        allocations=np.zeros(len(strata),int)
        sizes=np.array([len(g) for g in strata])
        while allocations.sum()<500000:
            active=np.flatnonzero(allocations<sizes)
            remaining=500000-allocations.sum()
            if remaining<len(active):
                allocations[active[:remaining]]+=1
            else:
                allocations[active]+=np.minimum(sizes[active]-allocations[active],remaining//len(active))
        rng=np.random.default_rng(42)
        p=p.loc[np.sort(np.concatenate([rng.choice(idx,n,replace=False) for idx,n in zip(strata,allocations)]))].reset_index(drop=True)
    a,b=p.i.to_numpy(),p.o.to_numpy()
    for col in ["nearest_objecti_valid","GIVD_ID","cumming_pos_any_2020","cumming_pos_2crit_2020"]:
        p[col]=d[col].to_numpy()[a]
    p["interior_plot_id"],p["outside_plot_id"]=d[PID].to_numpy()[a],d[PID].to_numpy()[b]
    p["interior_plot_year"],p["outside_plot_year"]=d.plot_year.to_numpy()[a],d.plot_year.to_numpy()[b]
    p["abs_delta_year"]=abs(p.interior_plot_year-p.outside_plot_year)
    p["abs_delta_elev"]=abs(d.Elevation.to_numpy()[a]-d.Elevation.to_numpy()[b])
    p["log1p_geo_dist_km"]=np.log1p(p.geo_dist_km)
    i=d.set_index(PID).index.get_indexer(records[PID])
    j,labels=pd.factorize(records.sp,sort=True)
    native=records.native.to_numpy(bool)
    shape=(len(d),len(labels))
    # Incidence and cover share the same distinct plot-species support.
    inc=csr_matrix((np.ones(len(i)),(i,j)),shape=shape)
    nat=csr_matrix((np.ones(native.sum()),(i[native],j[native])),shape=shape)
    cover=csr_matrix((records.Relative_cover.to_numpy(float)[native],(i[native],j[native])),shape=shape)
    counts=np.asarray(inc.sum(axis=1)).ravel()
    ncounts=np.asarray(nat.sum(axis=1)).ravel()
    csum=np.asarray(cover.sum(axis=1)).ravel()
    cover=cover.multiply(np.divide(1.,csum,out=np.zeros_like(csum),where=csum>0)[:,None]).tocsr()
    def divide(num,den):
        return np.divide(num,den,out=np.full(len(den),np.nan),where=den>0)
    measures=[]
    for start in range(0,len(p),5000):
        x,y=a[start:start+5000],b[start:start+5000]
        common=np.asarray(inc[x].multiply(inc[y]).sum(axis=1)).ravel()
        shared=np.asarray(nat[x].multiply(nat[y]).sum(axis=1)).ravel()
        jac=divide(common,counts[x]+counts[y]-common)
        jnat=divide(shared,ncounts[x]+ncounts[y]-shared)
        minimum=np.minimum(ncounts[x],ncounts[y])
        sim=divide(minimum-shared,minimum)
        sor=divide(ncounts[x]+ncounts[y]-2*shared,ncounts[x]+ncounts[y])
        bc=np.asarray(abs(cover[x]-cover[y]).sum(axis=1)).ravel()/2
        bc[~((csum[x]>0)&(csum[y]>0))]=np.nan
        unknown = (counts[x]==0)|(counts[y]==0)
        jac[unknown]=np.nan
        jnat[unknown]=np.nan
        measures.append(np.column_stack((jac,jnat,bc,sim,sor-sim,jac-jnat)))
    p[COMPOSITION]=np.vstack(measures)
    p=p.drop(columns=["i","o"])
    AUDIT["pairing"]=dict(eligible_pairs=before,sampled_pairs=len(p),cap=500000,seed=42,
          focal_pas=p.nearest_objecti_valid.nunique(),by_ring=p.ring_valid.value_counts().to_dict(),
          positive_pairs=int(p.cumming_pos_any_2020.sum()),positive_pas=p.loc[p.cumming_pos_any_2020,"nearest_objecti_valid"].nunique(),
          max_pair_km=p.geo_dist_km.max())
    return p


def pair_analysis(d,records):
    p=make_pairs(d,records)
    controls=["log1p_geo_dist_km","abs_delta_elev","abs_delta_year"]
    opts=dict(fixed=["nearest_objecti_valid"],cov=controls,cluster="nearest_objecti_valid",dataset="sPlotOpen pairs")
    rows=[]
    desc=[]
    for sample,b in [("all_same_polygon",p),("cumming_pos_any_2020",p[p.cumming_pos_any_2020]),
                     ("cumming_pos_2crit_2020",p[p.cumming_pos_2crit_2020])]:
        for label,s in [("all_hfp",b),("low_hfp",b[b.hfp_group.eq("Low")]),("high_hfp",b[b.hfp_group.eq("High")])]:
            sub=sample+"_"+label
            rows+=ring_models(s,COMPOSITION,sub,levels=RINGS[1:],refs=(">25km","0-2km"),**opts)
            for zone,v in s.groupby("ring_valid"):
                means=v[COMPOSITION].mean().to_dict()
                desc.append(dict(row_type="ring_mean",sample=sub,ring_valid=zone,n_obs=len(v),
                                 n_clusters=v.nearest_objecti_valid.nunique(),**means))
        subset=b[b.hfp_group.notna()].copy()
        subset["High_HFP"]=subset.hfp_group.eq("High").astype(float)
        rows+=interaction_models(subset,COMPOSITION,sample,["High_HFP"],refs=(">25km",),**opts)
    models=pd.DataFrame(rows)
    # One file holds auditable empirical pairs, descriptive means and fitted contrasts.
    pd.concat([p.assign(row_type="pair"),pd.DataFrame(desc),models.assign(row_type="regression")],
              ignore_index=True,sort=False).to_csv(PAIRS,index=False)
    return models


def biotime(index):
    path=CACHE/"phase2a/biotime2_terrestrial.parquet"
    f=pd.read_parquet(path,filters=[("LONGITUDE",">=",112),("LONGITUDE","<=",155),("LATITUDE",">=",-45),("LATITUDE","<=",-9)])
    g=f.groupby(["STUDY_ID","plot_id","YEAR"],observed=True)
    annual=g.agg(Latitude=("LATITUDE","first"),Longitude=("LONGITUDE","first"),
                 richness=("valid_name","nunique")).join(g.ABUNDANCE.sum(min_count=1).rename("abundance")).reset_index()
    # A series with partial abundance coverage cannot supply an assemblage total.
    miss=(g.ABUNDANCE.count()!=g.size()).rename("missing_abundance").reset_index()
    annual.loc[miss.missing_abundance,"abundance"]=np.nan
    annual=annual.rename(columns={"YEAR":"plot_year"})
    annual["log_richness"]=np.log1p(annual.richness)
    annual["log_abundance"]=np.log1p(annual.abundance)
    assert (g.LATITUDE.nunique().max()==1) and (g.LONGITUDE.nunique().max()==1)
    d=index.join(annual)
    rows=[]
    designs=[("capad2020_fixed","all","cumming_pos_any_2020_all"),("contemporaneous","valid","cumming_pos_any_2020")]
    metrics=["richness","log_richness","log_abundance"]
    for design,suffix,flag in designs:
        s=d[d[flag]].copy()
        dist=s["dist_capad_"+suffix+"_m"]
        s["zone"]=np.select([dist.eq(0),dist.le(5000),dist.gt(25000)],["Interior","0-5km",">25km"],default=None)
        key=["STUDY_ID","plot_id","nearest_objecti_"+suffix,"zone","cluster_"+suffix]
        for outcome in metrics:
            slopes=[]
            for (study,plot,pa,zone,cl),v in s.dropna(subset=["zone",outcome]).groupby(key,observed=True):
                if v.plot_year.nunique()<3:
                    continue
                slope=stats.linregress(v.plot_year,v[outcome]).slope
                slopes.append(dict(study=study,plot=plot,pa=pa,zone=zone,cluster=cl,slope=slope,n=len(v)))
            slopes=pd.DataFrame(slopes,columns=["study","plot","pa","zone","cluster","slope","n"])
            for zone in ["Interior","0-5km",">25km"]:
                z=slopes[slopes.zone.eq(zone)]
                n,ng=len(z),z.cluster.nunique()
                mean=z.slope.mean()
                se=pv=lo=hi=None
                status="no_eligible_series" if not n else "fewer_than_30_clusters"
                if ng>=30:
                    scores=(z.slope-mean).groupby(z.cluster).sum()
                    se=np.sqrt(ng/(ng-1)*scores.pow(2).sum())/n
                    if se>0:
                        pv=2*stats.t.sf(abs(mean/se),ng-1)
                        half=stats.t.ppf(.975,ng-1)*se
                        lo,hi=mean-half,mean+half
                        status="ok"
                    else:
                        status="zero_cluster_variance"
                rows.append(dict(dataset="BioTIME",sample="cumming_pos_any_2020",model="mean_plot_annual_slope",
                        geometry=design,outcome=outcome,term=zone,reference="per_year",n_obs=n,n_plot_years=z.n.sum(),
                        n_clusters=ng,n_studies=z.study.nunique(),n_focal_pas=z.pa.nunique(),estimate=mean,
                        se=se,p_value=pv,ci_low=lo,ci_high=hi,status=status))
    AUDIT["biotime"]=dict(global_records=_pq.ParquetFile(path).metadata.num_rows,bbox_records=len(f),
             studies=f.STUDY_ID.nunique(),plots=f.plot_id.nunique(),plot_years=len(d),
             plots_ge3yr=int((annual.groupby("plot_id").plot_year.nunique()>=3).sum()),
             positive_fixed_plots=d.loc[d.cumming_pos_any_2020_all,"plot_id"].nunique(),
             positive_valid_plots=d.loc[d.cumming_pos_any_2020,"plot_id"].nunique())
    return rows


def cross_taxon(index):
    path=ROOT.parent/"data_processed/predicts_sites_env_biodiv.parquet"
    s=pd.read_parquet(path,filters=[("Country","==","Australia")])
    s=s.rename(columns={"Sample_year":"plot_year","spec_sp_share_loso":"specialist_share_loso"})
    d=environment(index.join(s),full=False)
    hfp=prep_hfp(d)
    d=d.rename(columns={"tree_cover_earthenv":"tree_cover","modis_ndvi_2006":"modis_ndvi"})
    outcomes=["tree_cover","modis_ndvi","log_richness","specialist_share_loso","log_abundance"]
    pos=d[d.cumming_pos_any_2020]
    rows=[]
    # The Australian PREDICTS file has study identifiers and sampling years but no plot area/elevation PCs.
    opts=dict(fixed=["SS"],cov=["plot_year"],dataset="PREDICTS")
    for name,v in [("cumming_pos_any_2020",pos),("positive_high_hfp",pos[pos.hfp_group.eq("High")]),
                   ("positive_low_hfp",pos[pos.hfp_group.eq("Low")])]:
        rows+=ring_models(v,outcomes,name,**opts)
    rows+=interaction_models(pos,outcomes,"cumming_pos_any_2020",["HFP_z"],**opts)
    # Static 2020 assignments give an exact geographic sensitivity with fixed study effects.
    static=d[d.cumming_pos_any_2020_all]
    rows+=ring_models(static,outcomes,"cumming_pos_any_2020_all_capad",ring="ring_all_capad2020",cluster="cluster_all",**opts)
    AUDIT["predicts"]=dict(global_sites=_pq.ParquetFile(path).metadata.num_rows,australian_sites=len(d),
           studies=d.SS.nunique(),positive_sites=len(pos),positive_pas=pos.nearest_objecti_valid.nunique(),
           studies_positive=pos.SS.nunique(),static_positive_sites=len(static),hfp_calibration=hfp,
           positive_outcome_support=pos[outcomes].count().to_dict(),ring_valid=d.ring_valid.value_counts().to_dict())
    rows+=biotime(index)
    return pd.DataFrame(rows)


def filehash(p):
    digest=hashlib.sha256()
    with p.open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def plain(x):
    if isinstance(x,dict):
        return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):
        return [plain(v) for v in x]
    if isinstance(x,np.generic):
        x=x.item()
    if x is pd.NA or (isinstance(x,float) and not np.isfinite(x)):
        return None
    return x


def main():
    RES.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    progress("Reading the 1988 and 2020 effect-size records")
    rep=replication()
    pa,polygons=read_capad(rep)
    progress("Computing PA-blind species frequencies, registry matches and plot metrics")
    h,records=vegetation()
    progress("Indexing original CAPAD geometry and assigning dated and cross-sectional exposure")
    index=CapadIndex(pa,polygons)
    d=index.join(h,check=True)
    progress("Sampling EarthEnv, NDVI, human footprint and nighttime lights")
    d=environment(d)
    AUDIT["hfp_calibration_splotopen"]=prep_hfp(d)
    area=d.Releve_area.where(d.Releve_area.ge(0))
    d["area_missing"]=area.isna().astype(int)
    d["log_area"]=np.log1p(area.fillna(area.median()))
    assert d[PID].is_unique and len(d)==len(h)
    assert (d.cumming_pos_2crit_2020<=d.cumming_pos_any_2020).all()
    d.to_parquet(PANEL,index=False)
    check=_pq.ParquetFile(PANEL)
    assert check.metadata.num_rows==len(d) and len(check.schema_arrow.names)==len(d.columns)
    AUDIT["splotopen"].update(rings_valid=d.ring_valid.value_counts().to_dict(),
        rings_all=d.ring_all_capad2020.value_counts().to_dict(),temporal_flags=d.temporal_valid_flag.value_counts().to_dict(),
        changed_polygon=d.nearest_objecti_valid.ne(d.nearest_objecti_all).sum(),
        changed_ring=d.ring_valid.ne(d.ring_all_capad2020).sum(),future_placebo_plots=d.future_pa_placebo.sum(),
        future_placebo_zone=d.future_pa_placebo_zone.value_counts().to_dict(),median_area=area.median(),
        missing_area=d.area_missing.sum(),missing_elevation=d.Elevation.isna().sum(),
        env_nonmissing=d[["tree_cover_earthenv","modis_ndvi_2006","modis_ndvi_trend","hfp_matched","hfp_2020","delta_hfp_00_20","ntl_matched"]].count().to_dict(),
        primary_positive_plots=d.cumming_pos_any_2020.sum(),primary_positive_pas=d.loc[d.cumming_pos_any_2020,"nearest_objecti_valid"].nunique(),
        primary_2crit_plots=d.cumming_pos_2crit_2020.sum(),primary_2crit_pas=d.loc[d.cumming_pos_2crit_2020,"nearest_objecti_valid"].nunique())
    progress("Estimating plant ring contrasts, interactions and future-designation placebos")
    models=plot_models(d)
    models.to_csv(MODELS,index=False)
    progress("Pairing interior and exterior communities by protected area and survey dataset")
    pairs=pair_analysis(d,records)
    progress("Estimating Australian PREDICTS gradients and BioTIME longitudinal slopes")
    cross=cross_taxon(index)
    cross.to_csv(CROSS,index=False)
    focus=models[models["sample"].isin(["all_valid_plots","cumming_pos_any_2020","cumming_pos_2crit_2020","cumming_null_or_neg_2020","future_pa_placebo"])
                 & models.model.eq("ring") & models.term.isin(["0-2km","2-5km","0-5km"])]
    pair_focus=pairs[pairs["sample"].eq("cumming_pos_any_2020_all_hfp") & pairs.model.eq("ring") & pairs.reference.eq(">25km") & pairs.term.isin(["0-2km","2-5km"])]
    cross_focus=cross[cross.dataset.eq("BioTIME") | (cross["sample"].eq("cumming_pos_any_2020")&
                    cross.model.eq("ring")&cross.reference.eq(">25km")&cross.term.isin(["0-2km","2-5km"]))]
    fields=["dataset","sample","model","geometry","outcome","term","reference","n_obs","n_clusters","status","estimate","se","p_value","ci_low","ci_high"]
    AUDIT["headline_effects"]=pd.concat([focus,pair_focus,cross_focus])[fields].to_dict("records")
    for name,table in [("splotopen_models",models),("pairwise_models",pairs),("cross_taxon_models",cross)]:
        AUDIT[name]=dict(contrasts=len(table),status_counts=table.status.value_counts().to_dict(),
                         min_clusters=table.n_clusters.min(),max_clusters=table.n_clusters.max())
        fitted=table[table.status.eq("ok")]
        assert fitted.n_clusters.ge(30).all() and fitted[["estimate","se","p_value"]].notna().all().all()
        assert fitted.p_value.between(0,1).all()
    AUDIT["methods"]=dict(
        replication="One row per CAPAD OBJECTI. Distinct PA/vegetation/group at 5 km, first source row. Tested maxima and means use only stat.result1=1. Unmeasured effect sizes are missing. Positive status takes precedence when signs coexist.",
        headline="The archived R summary adds both signs before counting distinct protected areas. The abstract calls this positive. Use the separate positive-only count for positive two-criterion strata.",
        registries="Union of all selected GloNAF statuses and all Australian GRIIS Plantae names, including aliases. Invasive requires a positive profile. Unlisted resolved species are treated as putatively native; national listing can include within-country introductions.",
        incidence="Count a normalized binomial once per plot and sum cover across its records. Species shares use resolved binomials. Cover shares use total recorded cover including genus-only and unresolved records. Unresolved-only plots retain total cover and reported taxon richness, with missing binomial community metrics. Rarity uses plot occurrence independent of protection.",
        rarity="Narrow requires a putatively native binomial with frequency >=2 and <= the lower quartile of all binomials observed on >=2 distinct plots in the respective Australian or global inventory. All species-share and cover-share denominators include native and alien plants. Native mean log RSR equals mean minus log frequency; weighted version divides by native cover.",
        geometry="EPSG:3577 planar distance to original polygons, boundaries included. Lowest OBJECTI breaks exact ties. Missing plot years use 2020 geography. Undated PAs remain eligible with flagged fallback. Future placebo requires known later gazettal and distance >25 km to every earlier or undated polygon. Controls are dated and >25 km from every 2020 PA.",
        state="STATE is the focal polygon attribute for each distance assignment, including far plots. Ring upper bounds inclusive. All-CAPAD sensitivity uses its own feature attributes and clusters.",
        environment="Tree cover sums four 1-km classes, including rounding above 100. NDVI averages four valid 2006 quarterly observations scaled by 0.0001. Trend is 2000-2019 maximum NDVI in native slope units. Match pressure to nearest five-year epoch (earlier on tie, endpoint beyond range). Undated observations lack matched pressure.",
        models="Additive fixed effects and linear covariates. Area uses Australian median imputation with missingness indicator. Remaining model inputs use outcome-specific complete cases. CR1 covariance, t reference with clusters minus one degrees of freedom. Point estimates retained below 30 clusters; inferential fields withheld. Non-estimable contrasts are marked. Nominal two-sided P values.",
        interactions="Positive stratum; combined 0-5 km versus the named reference only. Continuous moderators use raw maximum G2 and matched HFP standardized in sites <=50 km. Models include all lower-order terms. Low HFP includes the median. PREDICTS calibration uses its own Australian sites.",
        pairs="Pair sites sharing GIVD_ID and the identical temporally eligible focal OBJECTI within 100 km WGS84 geodesic distance. HFP belongs to the exterior plot. Jaccard is similarity (intersection/union). Dilution is all-species minus native Jaccard similarity. Bray-Curtis is dissimilarity on relative cover renormalized within native flora. Baselga Simpson replacement and Sorensen nestedness are dissimilarities; undefined ratios are missing. Pair regressions include focal PA fixed effects and focal PA clusters.",
        cross_taxon="PREDICTS uses SS fixed effects and sample year, and independently sampled 2006 NDVI, tree cover, and HFP. BioTIME richness counts distinct observed valid names per plot-year; abundance totals require complete abundance. Mean slopes weight each distinct plot-series equally. Static cohorts fix the polygon and zone across time. Contemporaneous cohorts require >=3 distinct years with the same focal polygon and zone.",
        integrity="File hashes cover final bytes. The JSON self-content digest hashes canonical UTF-8 JSON (sorted keys, compact separators, ensure_ascii=False) before adding summary_content_sha256. The literal final JSON file hash is printed to stdout.")
    paths=[REPLICATION,PANEL,MODELS,PAIRS,CROSS,Path(__file__).resolve()]
    AUDIT["sha256"]={p.relative_to(ROOT).as_posix():filehash(p) for p in paths}
    payload=plain(AUDIT)
    canonical=json.dumps(payload,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode("utf-8")
    payload["summary_content_sha256"]=hashlib.sha256(canonical).hexdigest()
    with SUMMARY.open("w",encoding="utf-8",newline="\n") as stream:
        json.dump(payload,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write("\n")
    assert json.loads(SUMMARY.read_text(encoding="utf-8"))["sha256"]==AUDIT["sha256"]
    print("\n2020 replication                             count       percent")
    c=AUDIT["cumming"]["2020"]
    for name,n,den in [("G2 positive / G2 tested",c["g2_positive"],c["tested_g2"]),
                       ("Two-criterion positive / G1 tested",c["positive_2crit"],c["tested_g1"]),
                       ("Two-criterion either sign / G1 tested",c["either_2crit"],c["tested_g1"])]:
        print(f"{name:42s}{n:5d}/{den:<5d} {100*n/den:8.3f}")
    display=focus[focus["sample"].eq("cumming_pos_any_2020") & focus.reference.eq(">25km") &
                  focus.outcome.isin(["tree_cover_earthenv","alien_sp_share","native_narrow_sp_share","log_native_richness"])]
    print("\nAustralian plots assigned to G2-positive polygons, relative to >25 km")
    print(display[["outcome","term","n_obs","n_clusters","estimate","se","p_value"]].to_string(index=False))
    print(f"Plots {len(d):,} | pairs {AUDIT['pairing']['sampled_pairs']:,} | PREDICTS sites {AUDIT['predicts']['australian_sites']:,} | BioTIME plots {AUDIT['biotime']['plots']:,}")
    print("Final JSON SHA-256",filehash(SUMMARY),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

