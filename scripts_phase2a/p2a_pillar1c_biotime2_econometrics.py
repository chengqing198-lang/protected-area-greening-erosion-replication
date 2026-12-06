"""BioTIME longitudinal designation, secular trends, and spatial beta-diversity.

Run with the ecosystem-services-scenarios interpreter and -B. All paths are
relative to this project's root. The five analytical files are written directly.
"""
from pathlib import Path
import hashlib
import json
import os
import sys

import pyarrow.parquet as pq
import numpy as np
import pandas as pd
from scipy import linalg, sparse, stats
from threadpoolctl import threadpool_limits

if os.name == "nt":
    lib = Path(sys.prefix) / "Library"
    os.environ["PROJ_DATA"] = str(lib / "share/proj")
    dll_handle = os.add_dll_directory(str(lib / "bin"))
from pyproj import Geod

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data_processed", ROOT / "results"
PANEL = DATA / "biotime2_longitudinal_panel.parquet"
BACI = RESULTS / "pillar1_biotime2_baci_event_study.csv"
SEC = RESULTS / "pillar1_biotime2_secular_trajectories.csv"
HOM = RESULTS / "pillar1_biotime2_temporal_homogenization.csv"
SUMMARY = RESULTS / "pillar1_summary.json"
OUT = ["log_richness", "log_abundance", "narrow_q25_sp_share", "narrow_q25_abund_share",
       "generalist_q75_sp_share", "mean_log_rsr", "dominant_sp_share", "pielou_J",
       "jaccard_sim_t0", "baselga_beta_sim_t0", "narrow_retention_t0",
       "generalist_retention_t0", "narrow_minus_gen_retention"]
SEC_OUT = [v for v in OUT if v != "pielou_J"]
BETA = ["jaccard_dissim_ij", "sorensen_dissim_ij", "baselga_beta_sim_ij",
        "baselga_beta_sne_ij", "bc_dissim_ij"]
FINE = ["Interior", "0-2km", "2-5km", "5-10km", "10-25km", ">25km"]
COARSE = ["Interior", "Edge_0_5km", "Outer_5_25km", "Far_gt25km"]
STRICT, MULTI = ["Ia", "Ib", "II"], ["III", "IV", "V", "VI"]
EXPERIMENTS = [
    ("Interior_Designation_BACI", "baci_interior_switcher", "first_interior"),
    ("Edge_0_5km_Clean_BACI", "baci_edge_0_5km_clean_switcher", "first_edge_0_5km"),
    ("Edge_0_5km_Any_BACI", "baci_edge_0_5km_any_switcher", "first_edge_0_5km")]
LABELS = ["-6-", "-5", "-4", "-3", "-2", "-1", "0", "+1", "+2", "+3", "+4", "+5", "+6_10", "+11+"]
FE = ["Plot+StudyYear", "Plot+TaxonYear"]
SAMPLES = {"n_years_ge3": (3, 0), "span_ge5": (1, 5), "span_ge10": (1, 10)}


def counts(d, unit="plot_id"):
    return dict(n_obs=len(d), n_units=d[unit].nunique(), n_studies=d.STUDY_ID.nunique())


def build_panel():
    m = pq.read_table(DATA / "biotime2_plot_meta_env_wdpa.parquet").to_pandas()
    y = pq.read_table(DATA / "biotime2_plot_year_metrics.parquet").to_pandas()
    assert m.plot_id.is_unique and m.wdpa_cell_cached.all()
    assert not y.duplicated(["plot_id", "YEAR", "taxon"]).any()
    m = m.sort_values("plot_id").reset_index(drop=True)
    m["unit"] = np.arange(len(m))
    meta = m.set_index("plot_id")
    for col in ["STUDY_ID", "start_year"]:
        assert y[col].eq(y.plot_id.map(meta[col])).all()
    h = m.loc[m.n_years.ge(2), "hfp_2020"].dropna()
    med = float(h.median())
    m["hfp_plot_mean"] = m.hfp_2020
    m["high_hfp_med"] = m.hfp_2020.ge(med).where(m.hfp_2020.notna()).astype("Int8")
    dist = m.dist_pa_preunk_start_km.fillna(np.inf)
    assert dist.ge(0).all()
    m["ring_start"] = pd.cut(dist, [-1, 0, 2, 5, 10, 25, np.inf], labels=FINE)
    m["ring4_start"] = m.ring_start.map(dict(zip(FINE, [COARSE[0], COARSE[1], COARSE[1], COARSE[2], COARSE[2], COARSE[3]]))).astype("category")
    m["plot_taxon"] = m.taxon
    d = y.merge(m.drop(columns=["taxon","STUDY_ID","start_year"]), on="plot_id", validate="many_to_one")
    d["narrow_minus_gen_retention"] = d.narrow_retention_t0 - d.generalist_retention_t0
    d["decade_from_start"] = d.years_since_start / 10
    knots = np.arange(2000, 2021, 5)
    values = d[[f"hfp_{t}" for t in knots]].to_numpy()
    pos = np.clip((d.YEAR.to_numpy()-2000)/5, 0, 4)
    ii = np.arange(len(d))
    lo, hi = pos.astype(int), np.ceil(pos).astype(int)
    d["hfp_matched"] = values[ii,lo] + (pos-lo)*(values[ii,hi]-values[ii,lo])

    # Alpha quantities use the upstream (taxon, named species) identity.
    # For a mixture of taxonomic samples, H = sum(w_s H_s - w_s log w_s).
    # Baseline turnover and retention in the source already use the whole plot.
    keys = ["unit", "YEAR"]
    d["source_taxa_in_year"] = d.groupby(keys).taxon.transform("size")
    a = d.drop_duplicates(keys).copy().set_index(keys)
    multi = d[d.source_taxa_in_year.gt(1)].copy()
    g = multi.groupby(keys, sort=False)
    for v in OUT[8:]:
        assert g[v].nunique(dropna=False).le(1).all()
    richness, quantity = g.richness.sum(), g.total_qty.sum()
    w = multi.total_qty / g.total_qty.transform("sum")
    multi["h_part"] = w * (multi.shannon_H - np.log(w))
    multi["rarity_sum"] = multi.mean_log_rsr * multi.richness
    multi["narrow_quantity"] = multi.narrow_q25_abund_share * multi.total_qty
    alpha = {"log_richness": np.log1p(richness), "log_abundance": np.log1p(quantity),
             "narrow_q25_sp_share": g.narrow_q25_richness.sum()/richness,
             "generalist_q75_sp_share": g.generalist_q75_richness.sum()/richness,
             "narrow_q25_abund_share": g.narrow_quantity.sum()/quantity,
             "mean_log_rsr": g.rarity_sum.sum()/richness, "dominant_sp_share": g.max_qty.max()/quantity,
             "pielou_J": g.h_part.sum()/np.log(richness)}
    # Store canonical plot-year columns at the same grain used in estimation.
    # Keep individual component rows embedded for multi-taxon observations so
    # a reader can also reconstruct the exact original taxon-level merge.
    pooled = dict(alpha,richness=richness,total_qty=quantity,max_qty=g.max_qty.max(),
                  has_abund=g.has_abund.any(),shannon_H=g.h_part.sum())
    for col in ["narrow_q25_richness","narrow_le5_richness","generalist_q75_richness","single_study_sp_richness"]:
        pooled[col] = g[col].sum()
    pooled["narrow_le5_sp_share"] = pooled["narrow_le5_richness"]/richness
    for col in ["narrow_le5_abund_share","generalist_q75_abund_share","abund_weighted_log_rsr"]:
        multi["_weighted_"+col] = multi[col]*multi.total_qty
        pooled[col] = g["_weighted_"+col].sum()/quantity
    for col, val in pooled.items():
        a.loc[val.index, col] = val
    original_cols = ["taxon",*y.columns[y.columns.get_loc("richness"):y.columns.get_loc("start_year")]]
    component_rows = multi[original_cols].to_dict("records")
    parts = [None]*len(a)
    for key,indices in g.indices.items():
        parts[a.index.get_loc(key)] = [component_rows[j] for j in indices]
    a["taxon_components"] = parts
    a["observed_taxon"] = a.taxon.where(a.source_taxa_in_year.eq(1))
    a["taxon"] = a.plot_taxon
    a = a.reset_index().sort_values(keys).reset_index(drop=True)
    assert len(a) == m.n_years.sum() and not a.duplicated(keys).any()
    assert a.source_taxa_in_year.sum()==len(y)
    a.drop(columns="plot_taxon").to_parquet(PANEL, index=False)
    a = a.drop(columns=["taxon_components","observed_taxon"])
    summary = dict(source_metric_rows=len(y), distinct_plot_years=len(a), plots=len(m),
                   studies=m.STUDY_ID.nunique(), multi_taxon_plot_years=len(richness),
                   cached_without_pre_or_undated_candidate=int(m.dist_pa_preunk_start_km.isna().sum()),
                   hfp_2020_median=med, hfp_median_valid_plots=len(h),
                   hfp_median_eligible_plots=int(m.n_years.ge(2).sum()),
                   primary_secular=counts(a[a.n_years.ge(3)]),
                   secular_samples={label:counts(a[a.n_years.ge(n)&a.span_years.ge(sp)])
                                    for label,(n,sp) in SAMPLES.items()},
                   abundance_fallback_only_source_rows=int((~y.has_abund).sum()))
    print(f"Panel: {len(d):,} source rows, {len(a):,} distinct plot-years, HFP median {med!r}", flush=True)
    return m, a, summary


def codes(s):
    return pd.factorize(s, sort=False)[0]


def aggregate(x, group, n=None):
    n = (int(group.max())+1 if len(group) else 0) if n is None else n
    return np.column_stack([np.bincount(group, weights=v, minlength=n) for v in x.T])


def demean(x, group):
    return x - (aggregate(x, group)/np.bincount(group)[:,None])[group]


def absorb(z, d, fe):
    """Exact FWL via the year-effect Schur complement after unit demeaning.

    The pseudoinverse automatically supplies one normalization per connected
    component. This solves the same projection as converged alternating means.
    """
    if fe == "None":
        return z.copy()
    if fe == "Study":
        return demean(z, codes(d.STUDY_ID)) if len(d) else z.copy()
    strata = "plot_taxon" if fe == "Plot+TaxonYear" else "STUDY_ID"
    result = np.zeros_like(z)
    for ix in d.groupby(strata, sort=False, observed=True).indices.values():
        part = d.iloc[ix]
        u, t = codes(part.unit), codes(part.YEAR)
        nu, nt = np.bincount(u), np.bincount(t)
        if len(t) <= len(nu) or len(nt) == 1:
            continue
        v = demean(z[ix], u)
        incidence = sparse.csr_matrix((np.ones(len(u)), (u,t)), shape=(len(nu),len(nt)))
        gram = np.diag(nt) - (incidence.T @ incidence.multiply((1/nu)[:,None])).toarray()
        eig, vec = linalg.eigh(gram)
        keep = eig > max(1., nt.max())*1e-12
        if keep.any():
            basis = vec[:,keep]
            year_eff = basis @ ((basis.T @ aggregate(v,t))/eig[keep,None])
            v -= demean(year_eff[t],u)
        result[ix] = v
    return result


def complete_groups(d, outcomes):
    groups = {}
    for y in outcomes:
        valid = np.isfinite(d[y].to_numpy(dtype=float))
        key = np.packbits(valid).tobytes()
        if key not in groups:
            groups[key] = (np.flatnonzero(valid), [])
        groups[key][1].append(y)
    return groups.values()


class Fit:
    """OLS on jointly residualized outcomes and design, including rank diagnostics."""
    def __init__(self, d, x, ys, fe):
        self.d, self.ys = d, ys
        z = absorb(np.column_stack([x, d[ys].to_numpy(dtype=float)]), d, fe)
        self.x, y = z[:,:x.shape[1]], z[:,x.shape[1]:]
        # A relative cutoff on the *original* design also removes absorbed noise.
        _, s, vh = linalg.svd(self.x, full_matrices=False, check_finite=False)
        cutoff = max(1., np.linalg.norm(x, ord="fro"))*1e-10
        v = vh[s>cutoff].T
        self.P = v @ v.T
        self.bread = (v/(s[s>cutoff]**2)) @ v.T
        self.b = self.bread @ (self.x.T @ y)
        self.e = y - self.x @ self.b
        self.rank = len(s[s>cutoff])
        self.study = codes(d.STUDY_ID)
        self.unit = codes(d.unit)
        self.n_study = d.STUDY_ID.nunique()

    def estimable(self,c):
        return np.linalg.norm(c-self.P@c) < 1e-7

    def influence(self,c):
        loading = self.x @ (self.bread@c)
        threshold = np.max(np.abs(loading),initial=0.)*1e-8
        active = np.abs(loading)>threshold
        return loading[:,None]*self.e, active

    def contrast(self,c,plot_se=False):
        base = dict(n_obs=len(self.d), n_units=self.d.unit.nunique(), n_studies=self.n_study,
                    design_rank=self.rank, n_identifying_studies=0, n_identifying_units=0,
                    n_identifying_obs=0)
        if not self.estimable(c):
            return [dict(base,status="unidentified") for _ in self.ys], np.zeros(len(self.d),bool)
        psi,active = self.influence(c)
        gs,gu = np.unique(self.study[active]).size,np.unique(self.unit[active]).size
        base.update(n_identifying_studies=gs,n_identifying_units=gu,n_identifying_obs=int(active.sum()))
        b = c@self.b
        se = cluster_se(psi, self.study, gs)
        seplot = cluster_se(psi, self.unit, gu) if plot_se else np.full(len(b),np.nan)
        return [dict(base, **inference(v,s,gs), se_plot=sp) for v,s,sp in zip(b,se,seplot)],active


def cluster_se(psi, ids, n_active):
    if n_active < 2:
        return np.full(psi.shape[1],np.nan)
    return np.sqrt(np.square(aggregate(psi, ids)).sum(axis=0)*n_active/(n_active-1))


def inference(b, se, groups):
    ans = dict(estimate=b, se=se, p_value=np.nan, ci_low=np.nan, ci_high=np.nan)
    if not np.isfinite(se) or groups<2:
        return dict(ans,status="insufficient_clusters")
    if se <= 1e-14*max(1,abs(b)):
        return dict(ans,status="degenerate_variance")
    q = stats.t.ppf(.975,groups-1)
    ans.update(p_value=2*stats.t.sf(abs(b/se),groups-1),ci_low=b-q*se,ci_high=b+q*se,status="ok")
    return ans


def wald(fit, indices):
    cons = np.eye(len(fit.b))[indices]
    out = [dict(pretrend_F=np.nan,pretrend_p=np.nan,pretrend_df1=len(indices),
                pretrend_df2=np.nan,pretrend_status="unidentified") for _ in fit.ys]
    if not all(fit.estimable(c) for c in cons):
        return out
    influence,active = zip(*(fit.influence(c) for c in cons))
    g = np.unique(fit.study[np.logical_or.reduce(active)]).size
    for j, row in enumerate(out):
        row.update(pretrend_df2=g-1,pretrend_status="singular_covariance")
        if g <= len(indices):
            continue
        score = aggregate(np.column_stack([p[:,j] for p in influence]),fit.study)
        cov = (score.T @ score)*(g/(g-1))
        if np.linalg.matrix_rank(cov,tol=max(1e-27,np.linalg.norm(cov)*1e-10)) != len(indices):
            continue
        b = fit.b[indices,j]
        f = float(b@linalg.solve(cov,b,assume_a="pos")/len(indices))
        row.update(pretrend_F=f,pretrend_p=stats.f.sf(f,len(indices),g-1),pretrend_status="ok")
    return out


def splits(d, median, mode, iucn=None):
    yield "All", np.ones(len(d),bool)
    h, delta, ndvi = d.hfp_2020, d.delta_hfp_00_20, d.modis_maxndvi_trend
    yield "Low_HFP", h.lt(median).to_numpy()
    yield "High_HFP", h.ge(median).to_numpy()
    if mode in ["secular","pair"]:
        yield "High_DeltaHFP", delta.gt(0).to_numpy()
        yield "Stable_HFP", delta.le(0).to_numpy()
    if mode in ["baci","slope","pair"]:
        yield "MODIS_Greening", ndvi.gt(0).to_numpy()
        yield "Non_Greening", ndvi.le(0).to_numpy()
    if mode in ["secular","slope"]:
        yield "MODIS_Greening_HighHFP", (ndvi.gt(0)&h.ge(median)).to_numpy()
    if iucn is not None:
        controls = d.baci_never_treated_far if mode=="baci" else False
        yield "Strict_IUCN", (d[iucn].isin(STRICT)|controls).to_numpy()
        yield ("MultipleUse_IUCN" if mode=="baci" else "Multi_IUCN"), (d[iucn].isin(MULTI)|controls).to_numpy()


def treated_counts(d,mask):
    s = d.loc[mask]
    return dict(n_treated_obs=len(s),n_treated_plots=s.unit.nunique(),
                n_treated_studies=s.STUDY_ID.nunique())


def twfe(d, fe, header, dynamic, rows):
    labels = [l for l in LABELS if l!="-1"]
    for ix, ys in complete_groups(d,OUT):
        f = d.iloc[ix]
        tr = f.g.notna().to_numpy()
        tau = (f.YEAR-f.g).to_numpy()
        event = np.digitize(tau,[-5,-4,-3,-2,-1,0,1,2,3,4,5,6,11])
        common = dict(header,fe_spec=fe,n_sample_treated_plots=f.loc[tr,"unit"].nunique(),
                      n_never_far_plots=f.loc[f.baci_never_treated_far,"unit"].nunique(),
                      n_local_donor_plots=f.loc[~tr & ~f.baci_never_treated_far,"unit"].nunique())
        post = tr & (tau>=0)
        fit = Fit(f,post[:,None].astype(float),ys,fe)
        estimates,act = fit.contrast(np.ones(1),True)
        info = dict(common,estimator="TWFE_post",term="Post",reference="Pre",
                    **treated_counts(f,post),n_identifying_treated_plots=f.loc[act & tr,"unit"].nunique(),
                    n_identifying_never_far_plots=f.loc[act & f.baci_never_treated_far,"unit"].nunique())
        for y,r in zip(ys,estimates):
            rows.append(dict(info,outcome=y,**r))
        if not dynamic:
            continue
        x = np.column_stack([tr & (event==LABELS.index(l)) for l in labels]).astype(float)
        fit = Fit(f,x,ys,fe)
        tests = wald(fit,[labels.index(l) for l in ["-5","-4","-3","-2"]])
        for l in LABELS:
            obs = tr & (event==LABELS.index(l))
            info = dict(common,estimator="TWFE_event",term=l,reference="-1",**treated_counts(f,obs))
            if l=="-1":
                estimates = [dict(**counts(f,"unit"),estimate=0.,status="reference") for _ in ys]
            else:
                estimates,act = fit.contrast(np.eye(len(labels))[labels.index(l)],True)
                info["n_identifying_treated_plots"] = f.loc[act & tr,"unit"].nunique()
                info["n_identifying_never_far_plots"] = f.loc[act & f.baci_never_treated_far,"unit"].nunique()
            for y,r,test in zip(ys,estimates,tests):
                rows.append(dict(info,outcome=y,**r,**test))


def overlap(d, cohort, fe):
    """Require monitored pre/post units and concurrent never-treated comparisons."""
    s = d.loc[d.g.eq(cohort)|d.baci_never_treated_far].copy()
    s["treated"] = s.g.notna()
    s["post"] = s.YEAR.ge(cohort)
    cell = "STUDY_ID" if fe==FE[0] else "plot_taxon"
    while len(s):
        cells = s.groupby([cell,"YEAR"],sort=False).treated
        units = s.groupby("unit",sort=False).post
        keep = (cells.transform("min")!=cells.transform("max")) & (units.transform("min")!=units.transform("max"))
        if keep.all():
            break
        s = s.loc[keep]
    return s


def iw(d, fe, header, rows):
    # Independent cohort-by-post interactions with cohort-specific nuisance FEs.
    # Controls reused across stacked cohorts keep their original cluster IDs.
    for ix,ys in complete_groups(d,OUT):
        f = d.iloc[ix]
        raw = f.dropna(subset=["g"]).groupby("g").unit.nunique()
        common = dict(header,fe_spec=fe,term="Post",reference="Pre")
        cells, used = [], []
        for g,n in raw.items():
            info = dict(common,estimator="IW_cohort_post",cohort=int(g),raw_cohort_plots=n)
            s = overlap(f,g,fe) if n>=3 else f.iloc[0:0]
            tr = s.g.eq(g).to_numpy()
            post = tr & s.YEAR.ge(g).to_numpy()
            info.update(**treated_counts(s,post),n_never_far_plots=s.loc[~tr,"unit"].nunique())
            if s.loc[tr,"unit"].nunique()<3:
                status = "cohort_below_three" if n<3 else "insufficient_common_support"
                for y in ys:
                    rows.append(dict(info,outcome=y,status=status,weight=0.,**counts(s,"unit")))
                continue
            fit = Fit(s,post[:,None].astype(float),ys,fe)
            c = np.ones(1)
            assert fit.estimable(c)
            estimates, active = fit.contrast(c,True)
            psi,_ = fit.influence(c)
            # Cluster influence of both the regression estimate and empirical shares.
            by = {}
            for key in ["STUDY_ID","unit"]:
                sk = pd.Index(s[key].unique())
                code = sk.get_indexer(s[key])
                by[key] = (sk,aggregate(psi,code),np.bincount(code,weights=post),
                           np.bincount(code,weights=active)>0)
            record = []
            for y,r in zip(ys,estimates):
                row = dict(info,outcome=y,**r)
                rows.append(row)
                record.append(row)
            cells.append((int(post.sum()),fit.b[0],by,record))
            used.append(s)
        total = sum(e[0] for e in cells)
        if not total:
            for y in ys:
                rows.append(dict(common,estimator="SunAbraham_IW_post",outcome=y,status="no_supported_cohorts",
                                 n_obs=0,n_units=0,n_studies=0,n_cohorts=0,n_treated_obs=0,n_treated_plots=0))
            continue
        b = sum(n*beta for n,beta,_,_ in cells)/total
        union = pd.concat(used).drop_duplicates(["unit","YEAR"])
        gs = {}
        for key in ["STUDY_ID","unit"]:
            keys = pd.Index(union[key].unique())
            score = np.zeros((len(keys),len(ys)))
            fixed = np.zeros_like(score)
            active = np.zeros(len(keys),bool)
            for n,beta,by,record in cells:
                sk,psi,postcounts,identified = by[key]
                j = keys.get_indexer(sk)
                fixed[j] += n/total*psi
                score[j] += postcounts[:,None]/total*(beta-b)
                active[j] |= identified | (postcounts>0)
                for row in record:
                    row["weight"] = n/total
            g = int(active.sum())
            gs[key] = (cluster_se(score+fixed,np.arange(len(keys)),g),
                       cluster_se(fixed,np.arange(len(keys)),g),g)
        se,fixed_se,g = gs["STUDY_ID"]
        info = dict(common,estimator="SunAbraham_IW_post",**counts(union,"unit"),
                    **treated_counts(union,union.g.notna() & union.YEAR.ge(union.g)),
                    n_never_far_plots=union.loc[union.baci_never_treated_far,"unit"].nunique(),
                    n_stacked_obs=sum(map(len,used)),n_cohorts=len(cells),
                    n_identifying_studies=g,n_identifying_units=gs["unit"][2])
        assert info["n_treated_obs"]==total
        for j,y in enumerate(ys):
            rows.append(dict(info,outcome=y,**inference(b[j],se[j],g),se_plot=gs["unit"][0][j],
                             se_fixed_shares=fixed_se[j]))


def run_baci(a, m, median):
    rows, audits = [], {}
    far = m.baci_never_treated_far
    for name,flag,prefix in EXPERIMENTS:
        gy,ic = prefix+"_desig_yr",prefix+"_iucn"
        t = m.loc[m[flag]]
        ids = t.STUDY_ID.unique()
        both = np.intersect1d(ids,m.loc[far,"STUDY_ID"].unique())
        multi = t.groupby("STUDY_ID")[gy].nunique()
        cohorts = t.groupby(gy).size()
        audits[name] = dict(treated_plots=len(t),treated_studies=len(ids),far_plots=int(far.sum()),
            far_studies=m.loc[far,"STUDY_ID"].nunique(),studies_with_both=len(both),
            switchers_in_studies_with_far=int(t.STUDY_ID.isin(both).sum()),
            far_in_studies_with_switchers=int((far & m.STUDY_ID.isin(both)).sum()),
            studies_with_multiple_cohorts=int(multi.gt(1).sum()),
            studies_with_far_or_multiple_cohorts=len(set(both)|set(multi[multi.gt(1)].index)),
            entire_candidate_frame_plots=int((m.STUDY_ID.isin(ids)|far).sum()),
            annual_cohort_counts={str(int(k)):int(v) for k,v in cohorts.items()},
            annual_cohorts_ge3=int(cohorts.ge(3).sum()))
        print(f"{name}: {len(t)} switchers, {len(cohorts)} annual cohorts, {len(both)} studies with far controls",flush=True)
        core = a.loc[a[flag]|a.baci_never_treated_far].copy()
        core["g"] = core[gy].where(core[flag])
        assert not (core[flag]&core.baci_never_treated_far).any()
        for stratum,mask in splits(core,median,"baci",ic):
            s = core.loc[mask]
            for fe in FE:
                header = dict(experiment=name,stratum=stratum,sample="switchers_and_global_far")
                twfe(s,fe,header,stratum=="All",rows)
                iw(s,fe,header,rows)
        # Use every eligible untreated observation in the full switcher-study
        # frame as a separate sensitivity. A missing date is eligible only when
        # baseline distance also rules out a pre-existing/undated local PA.
        future = (a.STUDY_ID.isin(ids)&~a[flag]&~a.baci_never_treated_far
                  &(a[gy].isna()|a.YEAR.lt(a[gy])))
        dist = a.dist_pa_preunk_start_km.fillna(np.inf)
        if prefix=="first_interior":
            future &= dist.gt(0)
        else:
            future &= (a.first_interior_desig_yr.isna()|a.YEAR.lt(a.first_interior_desig_yr))&dist.gt(5)
        extra = a.loc[future].copy()
        extra["g"] = np.nan
        audits[name]["additional_local_untreated_donor_plots"] = extra.unit.nunique()
        audits[name]["additional_local_untreated_donor_plot_years"] = len(extra)
        audits[name]["additional_known_future_donor_plots"] = extra.loc[extra[gy].notna(),"unit"].nunique()
        extended = pd.concat([core, extra],ignore_index=True)
        for fe in FE:
            twfe(extended,fe,dict(experiment=name,stratum="All",sample="eligible_full_switcher_studies_plus_far"),True,rows)
    result = pd.DataFrame(rows)
    result.to_csv(BACI,index=False)
    return result,audits


def ring_fit(d, outcomes, ring, levels, refs, fe, header, rows, *, trend=False,
             covars=(), baseline=False, means=False):
    """Fit a full ring basis once, then evaluate both reference parameterizations."""
    if covars:
        d = d.dropna(subset=list(covars))
    for ix, chunk in complete_groups(d,outcomes):
        batches = [[y] for y in chunk] if baseline else [chunk]
        for ys in batches:
            f = d.iloc[ix]
            extras = list(covars)
            if baseline:
                extras += ["baseline_"+ys[0]]
                f = f.dropna(subset=extras)
            ringcode = pd.Categorical(f[ring],categories=levels).codes
            assert (ringcode>=0).all()
            x = np.eye(len(levels))[ringcode]
            if trend:
                x *= f.decade_from_start.to_numpy()[:,None]
            if extras:
                x = np.column_stack([x,f[extras].to_numpy(dtype=float)])
            fit = Fit(f,x,ys,fe)
            info = dict(header,fe_spec=fe,ring_scheme=ring)
            for k,level in enumerate(levels):
                group = f.iloc[np.flatnonzero(ringcode==k)]
                sizes = dict(n_obs_ring=len(group),n_units_ring=group.unit.nunique(),
                             n_studies_ring=group.STUDY_ID.nunique())
                for ref in ([None] if means else refs):
                    if level==ref:
                        continue
                    c = np.zeros(x.shape[1])
                    c[k] = 1.
                    if ref is not None:
                        c[levels.index(ref)] = -1.
                    estimates,_ = fit.contrast(c)
                    for y,r in zip(ys,estimates):
                        if means:
                            r.update(n_obs=len(group),n_units=group.unit.nunique(),n_studies=group.STUDY_ID.nunique())
                        rows.append(dict(info,outcome=y,ring=level,reference=ref if ref else "zero",
                                         **sizes,**r))


def slope_table(d, outcomes, min_n, min_span):
    """Exact per-unit OLS, with actual observation years and outcome-specific support."""
    sort = d.sort_values(["unit","YEAR"])
    base = sort.drop_duplicates("unit").set_index("unit")
    result = base.drop(columns=outcomes).copy()
    for ix,ys in complete_groups(sort,outcomes):
        f = sort.iloc[ix]
        group = f.groupby("unit",sort=False)
        dt = (f.YEAR-group.YEAR.transform("mean")).to_numpy()/10
        u = codes(f.unit)
        idx = pd.Index(f.unit.unique(),name="unit")
        span = group.YEAR.max()-group.YEAR.min()
        valid = (group.size()>=min_n)&(span>=min_span)
        denom = np.bincount(u,weights=dt*dt)
        y = f[ys].to_numpy(dtype=float)
        slope = np.divide(aggregate(dt[:,None]*demean(y,u),u),denom[:,None],
                          out=np.full((len(idx),len(ys)),np.nan),where=denom[:,None]>0)
        for j,col in enumerate(ys):
            result[col] = pd.Series(slope[:,j],index=idx).where(valid)
            result["baseline_"+col] = base[col]
    return result.reset_index()


def secular(a,m,median):
    rows = []
    cols = ["YEAR","unit","STUDY_ID","n_years","span_years","hfp_2020","delta_hfp_00_20",
            "modis_maxndvi_trend","ring_start","nearest_preunk_iucn","decade_from_start"]
    d = a[cols+SEC_OUT]
    for label,(n,span) in SAMPLES.items():
        sample = d.loc[(d.n_years>=n)&(d.span_years>=span)]
        print(f"Secular {label}: {len(sample):,} plot-years, {sample.STUDY_ID.nunique()} studies",flush=True)
        for name,mask in splits(sample,median,"secular","nearest_preunk_iucn"):
            ring_fit(sample.loc[mask],SEC_OUT,"ring_start",FINE,[">25km","Interior"],FE[0],
                     dict(model="2A_differential_decadal_slope",sample=label,stratum=name),rows,trend=True)
        eligible = sample.loc[sample.n_years.ge(3)&sample.span_years.ge(3)]
        slopes = slope_table(eligible,SEC_OUT,3,max(3,span))
        for name,mask in splits(slopes,median,"slope"):
            ring_fit(slopes.loc[mask],SEC_OUT,"ring_start",FINE,[">25km","Interior"],"Study",
                     dict(model="2B_plot_OLS_slope_baseline_adjusted",sample=label,stratum=name),
                     rows,baseline=True)
        context = m.loc[(m.n_years>=n)&(m.span_years>=span)]
        ring_fit(context,["modis_maxndvi_trend","delta_hfp_00_20"],"ring_start",FINE,
                 [">25km","Interior"],"Study",dict(model="cross_sectional_context",
                 sample=label,stratum="All"),rows)
    result = pd.DataFrame(rows)
    result.to_csv(SEC,index=False)
    return result


def draw_pair_blocks(units, schedules, rng):
    """Sample uniformly over all eligible unordered pairs, without enumeration
    of individual pairs. Group identical visit schedules to count exact support.
    Couple the two span thresholds to retain all qualifying primary pairs.
    """
    by_schedule = {}
    for u in units:
        by_schedule.setdefault(schedules[u],[]).append(int(u))
    groups = list(by_schedule.values())
    masks = list(by_schedule)
    a_idx,b_idx,n_pairs,spans = [],[],[],[]
    for i,ma in enumerate(masks):
        for j in range(i,len(masks)):
            shared = ma & masks[j]
            span = shared.bit_length() - (shared & -shared).bit_length()
            if span<3:
                continue
            n = len(groups[i])*len(groups[j]) if i!=j else len(groups[i])*(len(groups[i])-1)//2
            if n:
                a_idx.append(i)
                b_idx.append(j)
                n_pairs.append(n)
                spans.append(span)
    weight = np.array(n_pairs,dtype=np.int64)
    spans = np.array(spans)
    cumulative = np.cumsum(weight)
    def decode(ranks):
        answer = []
        for rank in ranks:
            k = np.searchsorted(cumulative,rank,side="right")
            z = int(rank-(cumulative[k-1] if k else 0))
            i,j = a_idx[k],b_idx[k]
            if i==j:
                # Triangular rank, listing pairs by their second ordinal.
                q = int((1+np.sqrt(1+8*z))//2)
                u,v = groups[i][z-q*(q-1)//2],groups[i][q]
            else:
                p,q = divmod(z,len(groups[j]))
                u,v = groups[i][p],groups[j][q]
            answer.append((min(u,v),max(u,v)))
        return answer
    total = int(weight.sum())
    primary = np.sort(rng.choice(total,size=min(total,400),replace=False))
    block = np.searchsorted(cumulative,primary,side="right")
    kept = primary[spans[block]>=5]
    good = np.flatnonzero(spans>=5)
    cum5 = np.cumsum(weight[good])
    total5 = int(weight[good].sum())
    needed = min(400,total5)-len(kept)
    if needed:
        # Map primary ranks into the eligible-five coordinate system, sample
        # compressed ranks from their complement, then undo both transformations.
        prefix = cumulative-weight
        off5 = cum5-weight[good]
        kb = np.searchsorted(cumulative,kept,side="right")
        skip = np.sort(kept-prefix[kb]+off5[np.searchsorted(good,kb)])
        z = rng.choice(total5-len(skip),size=needed,replace=False)
        z += np.searchsorted(skip-np.arange(len(skip)),z,side="right")
        b = np.searchsorted(cum5,z,side="right")
        kept = np.concatenate([kept,z-off5[b]+prefix[good[b]]])
    return decode(primary),decode(np.sort(kept)),total,total5


def pair_data(a,m):
    s = pq.read_table(DATA/"biotime2_plot_year_species_compact.parquet",
                      columns=["plot_id","YEAR","sp_code","qty"]).to_pandas()
    assert np.isfinite(s.qty).all() and s.qty.gt(0).all()
    s["unit"] = s.plot_id.map(m.set_index("plot_id").unit)
    assert s.unit.notna().all()
    n_source = len(s)
    s = s.groupby(["unit","YEAR","sp_code"],sort=True,as_index=False).qty.sum()
    duplicates = n_source-len(s)
    code, qty = s.sp_code.to_numpy(),s.qty.to_numpy()
    unit,yr = s.unit.to_numpy(),s.YEAR.to_numpy()
    boundaries = np.flatnonzero(np.r_[True,(unit[1:]!=unit[:-1])|(yr[1:]!=yr[:-1]),True])
    assert len(boundaries)-1==len(a)
    # Keep compact contiguous slices until a sampled pair actually needs a community.
    ranges = {}
    schedules = {}
    origin = int(yr.min())
    for left,right in zip(boundaries[:-1],boundaries[1:]):
        u,t = int(unit[left]),int(yr[left])
        ranges.setdefault(u,{})[t] = (left,right)
        schedules[u] = schedules.get(u,0) | (1 << (t-origin))
    from functools import lru_cache
    @lru_cache(maxsize=48000)
    def community(u,t):
        l,r = ranges[u][t]
        q = dict(zip(code[l:r].tolist(),qty[l:r].tolist()))
        return q,float(qty[l:r].sum())
    rng = np.random.default_rng(42)
    geod = Geod(ellps="WGS84")
    meta = m.set_index("unit").sort_index()
    pairs,observations,support = [],[],[]
    def pair_mean(col,i,j):
        return (meta.at[i,col]+meta.at[j,col])/2
    for scheme in ["ring4_start","ring_start"]:
        valid = meta[meta.span_years.ge(3)]
        for (study,ring),grp in valid.groupby(["STUDY_ID",scheme],observed=True,sort=True):
            p3,p5,n3,n5 = draw_pair_blocks(grp.index,schedules,rng)
            support.append(dict(ring_scheme=scheme,study=int(study),ring=ring,
                eligible_span3=n3,eligible_span5=n5,sampled_span3=len(p3),sampled_span5=len(p5)))
            p3,p5 = set(p3),set(p5)
            for i,j in sorted(p3|p5):
                shared = sorted(ranges[i].keys() & ranges[j].keys())
                assert shared[-1]-shared[0]>=3 and ((i,j) not in p5 or shared[-1]-shared[0]>=5)
                pid = len(pairs)
                _,_,meters = geod.inv(meta.at[i,"LONGITUDE"],meta.at[i,"LATITUDE"],
                                      meta.at[j,"LONGITUDE"],meta.at[j,"LATITUDE"])
                info = dict(unit=pid,plot_i=meta.at[i,"plot_id"],plot_j=meta.at[j,"plot_id"],
                            STUDY_ID=study,ring=ring,ring_scheme=scheme,geo_dist_km=meters/1000,
                            log_distance=np.log1p(meters/1000),span3=(i,j) in p3,span5=(i,j) in p5,
                            first_shared_year=shared[0],last_shared_year=shared[-1],n_shared_years=len(shared))
                for col in ["hfp_2020","delta_hfp_00_20","modis_maxndvi_trend"]:
                    info[col] = pair_mean(col,i,j)
                pairs.append(info)
                for t in shared:
                    qa,ta = community(i,t)
                    qb,tb = community(j,t)
                    common = qa.keys() & qb.keys()
                    a_shared = len(common)
                    na,nb = len(qa),len(qb)
                    jac = 1-a_shared/(na+nb-a_shared)
                    sor = (na+nb-2*a_shared)/(na+nb)
                    turn = 1-a_shared/min(na,nb)
                    bc = 1-2*sum(min(qa[k],qb[k]) for k in common)/(ta+tb)
                    observations.append((pid,t,jac,sor,turn,sor-turn,bc))
        print(f"Pair selection {scheme} complete; cumulative {len(pairs):,} pair records",flush=True)
    pairs = pd.DataFrame(pairs)
    obs = pd.DataFrame(observations,columns=["unit","YEAR",*BETA])
    assert not obs.duplicated(["unit","YEAR"]).any()
    assert (obs[BETA].min()>=-1e-12).all() and (obs[BETA].max()<=1+1e-12).all()
    obs = obs.merge(pairs,on="unit",validate="many_to_one")
    obs["decade_from_start"] = (obs.YEAR-obs.first_shared_year)/10
    return obs,support,dict(source_species_rows=n_source,duplicate_species_keys_combined=duplicates)


def homogenization(a,m,median):
    obs,support,info = pair_data(a,m)
    pair = slope_table(obs,BETA,2,3)
    rows = []
    for scheme,levels in [("ring4_start",COARSE),("ring_start",FINE)]:
        refs = [levels[0],levels[-1]]
        for span in [3,5]:
            selected = "span"+str(span)
            p = pair.loc[pair.ring_scheme.eq(scheme)&pair[selected]].copy()
            py = obs.loc[obs.ring_scheme.eq(scheme)&obs[selected]].copy()
            p[scheme],py[scheme] = p.ring,py.ring
            print(f"Homogenization {scheme} span {span}: {len(p):,} pairs, {len(py):,} pair-years",flush=True)
            for name,mask in splits(p,median,"pair"):
                f = p.loc[mask]
                h = dict(record_type="estimate",stratum=name,min_shared_span=span)
                ring_fit(f,BETA,scheme,levels,refs,"None",dict(h,model="mean_pair_slope"),rows,means=True)
                ring_fit(f,BETA,scheme,levels,refs,"Study",dict(h,model="adjusted_pair_slope"),rows,
                         covars=["log_distance"],baseline=True)
            for name,mask in splits(py,median,"pair"):
                ring_fit(py.loc[mask],BETA,scheme,levels,refs,"Pair+StudyYear",
                         dict(record_type="estimate",stratum=name,min_shared_span=span,
                              model="pair_year_differential_decadal_slope"),rows,trend=True)
    result = pd.DataFrame(rows)
    # Store distances, annual support and individual slopes in the requested table.
    details = pair.drop(columns=["YEAR","decade_from_start","log_distance"]).rename(
        columns={"unit":"pair_id",**{k:"slope_"+k for k in BETA}})
    details["record_type"] = "sampled_pair"
    yearly = obs[["unit","YEAR",*BETA]].rename(columns={"unit":"pair_id"})
    yearly["record_type"] = "pair_year"
    pd.concat([result,details,yearly],ignore_index=True).to_csv(HOM,index=False,chunksize=10000)
    info["by_study_ring"] = support
    info["sampling_totals"] = pd.DataFrame(support).groupby("ring_scheme")[
        ["eligible_span3","eligible_span5","sampled_span3","sampled_span5"]].sum().reset_index().to_dict("records")
    info["distinct_geographic_pairs_union"] = len(details.drop_duplicates(["plot_i","plot_j"]))
    return result,info


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else digest_stream(f)


def digest_stream(f):
    h = hashlib.sha256()
    for block in iter(lambda:f.read(1<<20),b""):
        h.update(block)
    return h.hexdigest()


def records(d,cols):
    return d[[c for c in cols if c in d]].astype(object).where(lambda x:x.notna(),None).to_dict("records")


def verify_results(b,s,h):
    for f in [b,s,h]:
        ok = f.loc[f.status.eq("ok")]
        assert len(ok)>0 and ok.p_value.between(0,1).all()
        assert ok.se.gt(0).all() and (ok.ci_low<=ok.estimate).all() and (ok.ci_high>=ok.estimate).all()
        assert (ok.n_identifying_studies>=2).all()
    key = ["experiment","stratum","fe_spec","outcome"]
    weights = b.loc[b.estimator.eq("IW_cohort_post")&b.weight.gt(0)].copy()
    weights["weighted"] = weights.weight*weights.estimate
    w = weights.groupby(key).agg(weight=("weight","sum"),weighted=("weighted","sum"))
    agg = b.loc[b.estimator.eq("SunAbraham_IW_post")&b.estimate.notna()].set_index(key)
    assert np.allclose(w.weight,1) and np.allclose(w.weighted,agg.estimate.reindex(w.index))
    ev = b.loc[b.estimator.eq("TWFE_event")].groupby(key+["sample"]).term.nunique()
    assert ev.eq(len(LABELS)).all()
    for table,keys in [(s,["model","sample","stratum","outcome"]),
                       (h[h.model.ne("mean_pair_slope")],["model","ring_scheme","min_shared_span","stratum","outcome"])]:
        good = table.loc[table.estimate.notna(),keys+["ring","reference","estimate","se"]]
        rev = good.rename(columns={"ring":"reference","reference":"ring","estimate":"rev_b","se":"rev_se"})
        twins = good.merge(rev,on=keys+["ring","reference"],validate="one_to_one")
        assert len(twins) and np.allclose(twins.estimate,-twins.rev_b)
        assert np.allclose(twins.se,twins.rev_se,equal_nan=True)


def summary_file(panel,cohorts,pi,b,s,h):
    common = ["estimate","se","p_value","ci_low","ci_high","status","n_obs","n_units","n_studies","n_identifying_studies"]
    core = b[b.stratum.eq("All")&b["sample"].eq("switchers_and_global_far")]
    post = core[core.estimator.isin(["TWFE_post","SunAbraham_IW_post"])]
    pre = b[b.estimator.eq("TWFE_event")&b.term.eq("-1")]
    primary = s[s["sample"].eq("n_years_ge3")&s.stratum.eq("All")&s.reference.eq(">25km")]
    means = h[h.model.eq("mean_pair_slope")&h.stratum.eq("All")]
    summary = dict(panel=panel,designation_support=cohorts,pair_support=pi,
        methods=dict(
            observational_unit="The saved panel and regressions use one row per physical plot and year. Alpha quantities pool taxon-qualified species, quantities and entropy across taxon records. For multi-taxon plot-years taxon_components holds every original taxon-specific alpha record. For single-taxon years observed_taxon preserves the original label. The taxon column and taxon time effect use the fixed plot-metadata taxon. Source whole-plot retention and baseline turnover are used once.",
            hfp_split="Common threshold is the unweighted median over distinct plots with at least two years and observed HFP 2020. High includes equality. Missing pressure or vegetation is excluded from the respective split. Pair means require both endpoints.",
            rings="Interior is zero distance. Distance bands are open left and closed right. A cached cell with no pre-existing or undated candidate is far under the source WDPA join. Ring IUCN uses nearest_preunk_iucn. Unknown categories are excluded from category splits.",
            twfe="Primary pool comprises all designated switchers and all global far controls. Other cohorts contribute before designation and conventional TWFE can also compare already-treated plots. Studies with one cohort and no controls do not identify a within-study pooled post effect. The full-frame sensitivity screens every plot in switcher studies plus global far controls, adding untreated local donor years after excluding baseline interior (edge analyses also exclude pre-existing or undated PAs within 5 km).",
            exposure="Events use first known designation in the supplied WDPA snapshot. Earliest recorded status year, undated sites, nonrandom designation and monitoring effort limit causal interpretation. IUCN strata retain all far donors; other strata apply to both arms.",
            iw="Annual-cohort post interaction-weighted ATT, the pooled-post variant. Each stack uses one cohort and never-treated far controls, cohort-specific plot and time effects, concurrent comparison cells, and pre/post observations for every retained unit. Iterate the two overlap restrictions to closure. Require at least three retained treated plots. Aggregate by observed post-treatment plot-years. Shared-control cluster scores are summed across all stacks. Main variance includes estimated-share influence; se_fixed_shares conditions on realized weights.",
            estimator_source="https://doi.org/10.1016/j.jeconom.2020.09.006",
            inference="Fixed effects are removed jointly by exact Schur-complement projection with a pseudoinverse on each connected time graph. Contrasts outside the design row space are unidentified. Standard errors use cluster score sums with G/(G-1) correction; G counts clusters with nonzero identifying loadings. Intervals and two-sided tests use t(G-1). The four-lead Wald F uses the joint identifying cluster count. Reference coefficients are fixed normalizations. Blank inference fields indicate an unestimable test, a degenerate variance or insufficient clusters, as labeled.",
            secular="2A reports differences in decadal slopes, as study-by-year fixed effects absorb common time trends. Sensitivity samples independently select a minimum 5- or 10-year span. 2B additionally requires three distinct nonmissing years, a minimum 3-year span and the actual baseline value. OLS fits all available years. Study fixed effects absorb a constant baseline covariate where appropriate.",
            pairs="Uniform sampling without replacement from all pairs satisfying each threshold, seed 42, at most 400 per study and ring in each ring scheme. Primary pairs satisfying five years are retained in the five-year sample, then supplemented uniformly. Geographic distance is the WGS84 ellipsoidal inverse distance in km. Pair means weight pairs equally. Relative slopes use the same two reference rings for each ring scheme. Pair IDs link exact annual values, baselines, slopes, endpoints and threshold membership in the CSV.",
            quantity="The source quantity uses positive abundance where available, then positive biomass, then unit presence. Log abundance and quantity-weighted Bray-Curtis inherit this convention.",
            provenance="Analyses use the three supplied locally stored BioTIME 2.0 and WDPA-derived files. All estimates are observational. P-values are nominal without multiplicity adjustment."
        ),
        headline_baci=records(post,["experiment","fe_spec","estimator","outcome",*common,"se_plot",
            "n_cohorts","n_treated_obs","n_treated_plots","n_identifying_treated_plots","n_never_far_plots"]),
        pretrend_tests=records(pre,["experiment","sample","fe_spec","outcome","pretrend_F","pretrend_p",
            "pretrend_df1","pretrend_df2","pretrend_status","n_obs","n_units","n_studies"]),
        primary_secular=records(primary,["model","outcome","ring","reference",*common]),
        pair_mean_decadal_changes=records(means,["ring_scheme","min_shared_span","outcome","ring",*common]),
        output_rows=dict(baci=len(b),secular=len(s),homogenization_estimates=len(h)),
        input_sha256={p.name:sha(p) for p in (DATA/"biotime2_plot_year_metrics.parquet",
            DATA/"biotime2_plot_meta_env_wdpa.parquet",DATA/"biotime2_plot_year_species_compact.parquet")},
        sha256={p.relative_to(ROOT).as_posix():sha(p) for p in [Path(__file__).resolve(),PANEL,BACI,SEC,HOM]},
        summary_hash_convention="summary_payload_sha256 covers compact sorted UTF-8 JSON excluding that field. The physical file digest including the field is printed after the final write.")
    def native(x):
        if isinstance(x,np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    canonical = json.dumps(summary,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False,default=native)
    summary["summary_payload_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    with SUMMARY.open("w",encoding="utf-8",newline="\n") as stream:
        json.dump(summary,stream,indent=2,ensure_ascii=False,allow_nan=False,default=native)
        stream.write("\n")
    print("\nPooled log-richness designation estimates",flush=True)
    print(post.loc[post.outcome.eq("log_richness"),["experiment","fe_spec","estimator","estimate","se","p_value","n_identifying_studies"]].to_string(index=False))
    print("\nPrimary secular log-richness differential per decade versus >25 km",flush=True)
    print(primary.loc[primary.outcome.eq("log_richness")&primary.model.eq("2A_differential_decadal_slope"),
                      ["ring","estimate","se","p_value","n_identifying_studies"]].to_string(index=False))
    print("\nSpatial Jaccard mean change per decade, minimum shared span 3",flush=True)
    print(means.loc[means.outcome.eq(BETA[0])&means.min_shared_span.eq(3)&means.ring_scheme.eq("ring4_start"),
          ["ring","estimate","se","p_value","n_units","n_studies"]].to_string(index=False))
    print(f"Summary file SHA-256 {sha(SUMMARY)}",flush=True)


def main():
    with threadpool_limits(limits=1):
        m,a,panel = build_panel()
        median = panel["hfp_2020_median"]
        b,cohorts = run_baci(a,m,median)
        s = secular(a,m,median)
        h,pi = homogenization(a,m,median)
        verify_results(b,s,h)
        summary_file(panel,cohorts,pi,b,s,h)


if __name__=="__main__":
    main()
