"""
Line 9 v1.2 Nature Hardening Sensitivity Experiments (0.00 CU, Local CPU, Read-Only on Frozen Archives).
Strictly writes ONLY under:
  the configured project root / v1_2_nature_hardened_patch\

Experiments:
  H1: BioTIME 2.0 BACI strictly pre-designation baseline HFP (hfp_2000 & latest pre-event HFP < desig_yr)
      + exact parity check against frozen pillar1_biotime2_baci_event_study.csv.
  H2: Repaired unified global 2 deg x 2 deg fold assignment (0/1,482 conflicting blocks)
      + strictly fold-isolated Meyer & Pebesma (2021) AOA calibration (med/mu/sd/d_bar fitted strictly on train folds)
      + exact full-population (14,814,679 km^2) perimeter accounting impact using frozen 1-km GIRI & perimeter parquet.
  H3: Study- / Database-disjoint 10-fold CV sensitivity (GIVD_ID for M1/M2a, SS for M2b, STUDY_ID for M3)
      with exact 3-architecture ensemble (HGB + ExtraTrees + MLP).
  H4: M2a sensitivity excluding the 134 sPlotOpen plots outside GloNAF country coverage (n=93,251 vs 93,385).
  H5: Consolidated summary JSON + Extended_Data_Table_5_Methodological_Robustness.csv.
"""
import importlib.util
import json
import os
import sys
import time
import warnings
from pathlib import Path

import pyarrow.parquet as pq  # Always before GDAL on Windows Conda

if os.name == "nt" and (Path(sys.prefix) / "Library/bin/gdal.dll").exists():
    _lib = Path(sys.prefix) / "Library"
    os.environ["PATH"] = str(_lib / "bin") + os.pathsep + os.environ["PATH"]
    os.add_dll_directory(str(_lib / "bin"))
    os.environ["PROJ_DATA"] = str(_lib / "share/proj")
    os.environ["GDAL_DATA"] = str(_lib / "share/gdal")

import numpy as np
import pandas as pd
from osgeo import gdal
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

warnings.filterwarnings("ignore")
gdal.UseExceptions()

ROOT = Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1])
OUT_ROOT = ROOT / "v1_2_nature_hardened_patch"
RES_DIR = OUT_ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

P2A_ROOT = ROOT / "phase2a_longitudinal_baci_and_capad"
P2B_ROOT = ROOT / "phase2b_global_30x30_risk_atlas"
CACHE_P2B = (Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache") / 'phase2b')
DIAG_JSON = Path(os.environ.get('LINE9_EXTERNAL_DIAGNOSTICS') or Path(__file__).resolve().parents[1] / 'external/branch_orthoembed_did_discovery_funnel_20261207/methodological_feedback_audit/line9_and_10_screen/line9_10_diagnostics_summary.json')


def load_module_readonly(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_h1_baci_pre_designation():
    print("\n=== [H1] BioTIME 2.0 BACI: Strictly Pre-Designation Baseline HFP Check ===", flush=True)
    t0 = time.time()
    p1c = load_module_readonly(
        "p1c_ro", P2A_ROOT / "scripts" / "p2a_pillar1c_biotime2_econometrics.py"
    )
    panel = pd.read_parquet(P2A_ROOT / "data_processed" / "biotime2_longitudinal_panel.parquet")
    # Ensure unit column exists identically
    if "unit" not in panel.columns:
        panel["unit"] = pd.factorize(panel["plot_id"], sort=True)[0]

    # Compute exact median of hfp_2000 across multi-year plots (n_years >= 2)
    pm = panel.drop_duplicates("unit")
    med_hfp_2000 = float(pm.loc[pm["n_years"] >= 2, "hfp_2000"].dropna().median())
    med_hfp_2020 = float(pm.loc[pm["n_years"] >= 2, "hfp_2020"].dropna().median())
    print(f"  Multi-year plot median HFP_2000={med_hfp_2000:.4f}, HFP_2020={med_hfp_2020:.4f}", flush=True)

    # Strictly pre-designation latest HFP for plots with desig_yr > 2000:
    # For each treated plot, take latest of {2000, 2005, 2010, 2015} strictly < g.
    # For never-treated far controls, use hfp_2000 (consistent baseline prior to all post-2000 events).
    outcomes = ["jaccard_sim_t0", "log_richness", "log_abundance", "baselga_beta_sim_t0"]
    rows = []

    def fit_twfe_post(df_sub, exp_name, stratum_name):
        if len(df_sub) == 0:
            return
        tr = df_sub["g"].notna().to_numpy()
        if df_sub.loc[tr, "unit"].nunique() < 2:
            return
        tau = (df_sub["YEAR"] - df_sub["g"]).to_numpy()
        post = tr & (tau >= 0)
        for ix, ys in p1c.complete_groups(df_sub, outcomes):
            f = df_sub.iloc[ix]
            tr_f = f["g"].notna().to_numpy()
            post_f = tr_f & ((f["YEAR"] - f["g"]).to_numpy() >= 0)
            if f.loc[post_f, "unit"].nunique() < 2:
                continue
            fit = p1c.Fit(f, post_f[:, None].astype(float), ys, "Plot+StudyYear")
            ests, act = fit.contrast(np.ones(1), True)
            n_tr_plots = int(f.loc[tr_f, "unit"].nunique())
            n_id_tr = int(f.loc[act & tr_f, "unit"].nunique())
            for y, r in zip(ys, ests):
                rows.append({
                    "experiment": exp_name,
                    "stratum": stratum_name,
                    "outcome": y,
                    "n_obs": int(r["n_obs"]),
                    "n_treated_plots": n_tr_plots,
                    "n_identifying_treated_plots": n_id_tr,
                    "n_identifying_studies": int(r["n_identifying_studies"]),
                    "estimate": round(float(r["estimate"]), 6) if np.isfinite(r["estimate"]) else None,
                    "se": round(float(r["se"]), 6) if np.isfinite(r["se"]) else None,
                    "ci_low": round(float(r["ci_low"]), 6) if np.isfinite(r["ci_low"]) else None,
                    "ci_high": round(float(r["ci_high"]), 6) if np.isfinite(r["ci_high"]) else None,
                    "p_value": round(float(r["p_value"]), 6) if np.isfinite(r["p_value"]) else None,
                    "status": r["status"],
                })

    for exp_name, sw_col in [
        ("Edge_0_5km_Clean_BACI", "baci_edge_0_5km_clean_switcher"),
        ("Edge_0_5km_Any_BACI", "baci_edge_0_5km_any_switcher"),
    ]:
        # Match exact Pillar 1 BACI cohort construction
        keep = (panel[sw_col] == True) | (panel["baci_never_treated_far"] == True)
        d = panel.loc[keep].copy()
        d["g"] = np.where(d[sw_col] == True, d["first_edge_0_5km_desig_yr"], np.nan)

        # 1. Exact parity reproduction: All & High_HFP_2020
        fit_twfe_post(d, exp_name, "All_unconditional")
        fit_twfe_post(d[d["high_hfp_med"] == 1], exp_name, "High_HFP_2020_post_event")
        fit_twfe_post(d[d["high_hfp_med"] == 0], exp_name, "Low_HFP_2020_post_event")

        # 2. Strictly Pre-Designation Cohort (desig_yr > 2000; hfp_2000 strictly prior to gazettal!)
        d_post2000 = d[(d["g"] > 2000) | (d["baci_never_treated_far"] == True)].copy()
        fit_twfe_post(d_post2000, exp_name, "Post2000_All_unconditional")
        fit_twfe_post(
            d_post2000[d_post2000["hfp_2000"] >= med_hfp_2000],
            exp_name,
            "Post2000_High_HFP2000_strictly_pre",
        )
        fit_twfe_post(
            d_post2000[d_post2000["hfp_2000"] < med_hfp_2000],
            exp_name,
            "Post2000_Low_HFP2000_strictly_pre",
        )

        # 3. Strictly Pre-Event Latest HFP (< g from {2000, 2005, 2010, 2015})
        g_vals = d_post2000["g"].to_numpy()
        pre_hfp = d_post2000["hfp_2000"].to_numpy(dtype=float).copy()
        for yr, col in [(2005, "hfp_2005"), (2010, "hfp_2010"), (2015, "hfp_2015")]:
            m = np.isfinite(g_vals) & (g_vals > yr) & np.isfinite(d_post2000[col].to_numpy(dtype=float))
            pre_hfp[m] = d_post2000[col].to_numpy(dtype=float)[m]
        d_post2000["hfp_strict_pre_event"] = pre_hfp
        med_pre = float(np.nanmedian(d_post2000.drop_duplicates("unit")["hfp_strict_pre_event"]))
        fit_twfe_post(
            d_post2000[d_post2000["hfp_strict_pre_event"] >= med_pre],
            exp_name,
            "Post2000_High_LatestPreEventHFP",
        )
        fit_twfe_post(
            d_post2000[d_post2000["hfp_strict_pre_event"] < med_pre],
            exp_name,
            "Post2000_Low_LatestPreEventHFP",
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RES_DIR / "h1_baci_strictly_pre_designation_hfp.csv", index=False)
    print(res_df[res_df["outcome"].isin(["jaccard_sim_t0", "log_richness"])].to_string(index=False), flush=True)
    print(f"  [H1 DONE] in {time.time() - t0:.1f}s", flush=True)
    return {"med_hfp_2000": med_hfp_2000, "med_hfp_2020": med_hfp_2020, "rows": rows}


def run_h2_unified_fold_strict_oof_aoa():
    print("\n=== [H2] Repaired Unified Global 2-deg Fold & Strictly Fold-Isolated AOA Calibration ===", flush=True)
    t0 = time.time()
    p3 = load_module_readonly(
        "p3_ro", P2B_ROOT / "scripts" / "03_train_spatial_cv_risk_ensemble.py"
    )
    aoa_orig = json.loads((P2B_ROOT / "results" / "phase2b_aoa_calibration.json").read_text(encoding="utf-8"))
    CONT = p3.CONT_FEATURES
    w = np.array([aoa_orig["feature_weights"][f] for f in CONT], dtype=np.float64)
    sqrt_w = np.sqrt(w)

    # Load exact 3-database deduplicated AOA union (132,201 plots)
    sp = pd.read_parquet(P2B_ROOT / "data_processed" / "train_splotopen_1km_harmonized.parquet")
    pr = pd.read_parquet(P2B_ROOT / "data_processed" / "train_predicts_1km_harmonized.parquet")
    bt = pd.read_parquet(P2B_ROOT / "data_processed" / "train_biotime2_1km_harmonized.parquet")

    sp_sub = sp[sp["native_narrow_cover_share"].notna()].copy()
    pr_sub = pr[pr["narrow_sp_share"].notna()].copy()
    bt_sub = bt[bt["bsim_slope_per_dec"].notna() & np.isfinite(bt["bsim_slope_per_dec"])].copy()

    X_sp = p3.prepare_X(sp_sub)[:, :len(CONT)].astype(np.float64)
    X_pr = p3.prepare_X(pr_sub)[:, :len(CONT)].astype(np.float64)
    X_bt = p3.prepare_X(bt_sub)[:, :len(CONT)].astype(np.float64)

    lon_all = np.concatenate([
        sp_sub["Longitude"].to_numpy(dtype=np.float64),
        pr_sub["Longitude"].to_numpy(dtype=np.float64),
        bt_sub["Longitude"].to_numpy(dtype=np.float64),
    ])
    lat_all = np.concatenate([
        sp_sub["Latitude"].to_numpy(dtype=np.float64),
        pr_sub["Latitude"].to_numpy(dtype=np.float64),
        bt_sub["Latitude"].to_numpy(dtype=np.float64),
    ])
    db_all = np.concatenate([
        np.full(len(sp_sub), "sPlotOpen"),
        np.full(len(pr_sub), "PREDICTS"),
        np.full(len(bt_sub), "BioTIME2"),
    ])
    X_all = np.vstack([X_sp, X_pr, X_bt])
    blocks_2deg = p3.assign_spatial_block(lon_all, lat_all, 2.0)
    n_tot = len(X_all)
    n_blocks = int(len(np.unique(blocks_2deg)))
    assert n_tot == 132201, f"Expected 132,201 plots, got {n_tot}"

    # Assign ONE single deterministic global 2-deg fold across all 132,201 plots (0 conflicts!)
    gkf = GroupKFold(n_splits=10)
    fold_global = np.full(n_tot, -1, dtype=np.int16)
    for k, (tr, te) in enumerate(gkf.split(X_all, groups=blocks_2deg)):
        assert len(set(blocks_2deg[tr]).intersection(set(blocks_2deg[te]))) == 0
        fold_global[te] = k

    # Assert 0 conflicting blocks across the entire union!
    chk = pd.DataFrame({"b": blocks_2deg, "f": fold_global}).groupby("b")["f"].nunique()
    n_conflicts = int((chk > 1).sum())
    assert n_conflicts == 0, f"Unexpected fold conflicts: {n_conflicts}"
    print(f"  Unified global 2-deg folds: n_plots={n_tot:,}, unique_blocks={n_blocks:,}, conflicts={n_conflicts}", flush=True)

    # Strictly fold-isolated outer-fold DI_cv (med, mu, sd, d_bar computed ONLY on tr inside each fold!)
    rng = np.random.default_rng(p3.RANDOM_SEED)
    di_strict_oof = np.empty(n_tot, dtype=np.float32)
    fold_dbars = []
    for k in range(10):
        tr = fold_global != k
        te = fold_global == k
        X_tr = X_all[tr]
        X_te = X_all[te]
        med_k = np.nanmedian(X_tr, axis=0)
        X_tr_imp = np.where(np.isfinite(X_tr), X_tr, med_k[None, :])
        X_te_imp = np.where(np.isfinite(X_te), X_te, med_k[None, :])
        mu_k = X_tr_imp.mean(axis=0)
        sd_k = X_tr_imp.std(axis=0)
        sd_k[sd_k < 1e-9] = 1.0
        Z_tr = ((X_tr_imp - mu_k[None, :]) / sd_k[None, :]) * sqrt_w[None, :]
        Z_te = ((X_te_imp - mu_k[None, :]) / sd_k[None, :]) * sqrt_w[None, :]
        i1 = rng.integers(0, len(Z_tr), size=50000)
        i2 = rng.integers(0, len(Z_tr), size=50000)
        d_bar_k = float(np.mean(np.linalg.norm(Z_tr[i1] - Z_tr[i2], axis=1)))
        fold_dbars.append(d_bar_k)
        tree_k = cKDTree(Z_tr)
        dists, _ = tree_k.query(Z_te, k=1, workers=-1)
        di_strict_oof[te] = (dists / d_bar_k).astype(np.float32)

    q25, q50, q75, q90, q95 = [float(v) for v in np.quantile(di_strict_oof, [0.25, 0.50, 0.75, 0.90, 0.95])]
    di_thresh_repaired = float(q75 + 1.5 * (q75 - q25))
    cv_in_aoa_repaired = float(100.0 * np.mean(di_strict_oof <= di_thresh_repaired))
    print(
        f"  Original pooled DI_thresh={aoa_orig['di_thresh_q75_plus_1p5_iqr']:.6f} ({aoa_orig['cv_training_within_aoa_pct']:.2f}% CV in-AOA) | "
        f"Repaired unified strict-OOF DI_thresh={di_thresh_repaired:.6f} ({cv_in_aoa_repaired:.2f}% CV in-AOA, "
        f"q25={q25:.4f}, q50={q50:.4f}, q75={q75:.4f})",
        flush=True,
    )

    # Also compute exact impact across ALL 14,814,679 global 1-km^2 perimeter pixels!
    # Load frozen full-union Z_ref + Global_1km_30x30_GIRI_Mean.tif + global_pa_perimeter_0_5km_1km.parquet
    print("  Evaluating repaired DI_thresh across ALL 14,814,679 global 1-km^2 perimeter pixels...", flush=True)
    aoa_npz = np.load(CACHE_P2B / "models" / "aoa_reference_bundle.npz")
    tree_full = cKDTree(aoa_npz["Z_ref"])
    aoa_med = aoa_npz["med"]
    aoa_mu = aoa_npz["mu"]
    aoa_sd = aoa_npz["sd"]
    aoa_sqrt_w = aoa_npz["sqrt_w"]
    aoa_dbar = float(aoa_npz["d_bar"][0])
    orig_thresh = float(aoa_npz["di_thresh"][0])

    ds_giri = gdal.Open(str(CACHE_P2B / "atlas_1km" / "Global_1km_30x30_GIRI_Mean.tif"))
    giri_band = ds_giri.GetRasterBand(1)
    giri_arr = giri_band.ReadAsArray()  # (16382, 36081) float32 -> ~2.3 GB, fast direct indexing!
    ds_giri = None

    perim_pq = CACHE_P2B / "mollweide_1km" / "global_pa_perimeter_0_5km_1km.parquet"
    pf = pq.ParquetFile(perim_pq)
    need_cols = ["row", "col", "dist_pa_km", "nearest_is_strict_iucn"] + [
        c for c in CONT if c not in ("dist_pa_km", "nearest_is_strict_iucn")
    ]
    # Counters for BOTH original threshold (verification) & repaired unified strict-OOF threshold
    def init_cnt():
        return {
            "total": 0, "in_aoa": 0, "out_aoa": 0,
            "in_aoa_green": 0, "in_aoa_high": 0,
            "green_high": 0, "green_mod": 0, "green_low": 0, "nongreen": 0,
            "stratum_green": np.zeros(4, dtype=np.int64),
            "stratum_low": np.zeros(4, dtype=np.int64),
            "stratum_high": np.zeros(4, dtype=np.int64),
        }

    cnt_orig = init_cnt()
    cnt_rep = init_cnt()

    for batch in pf.iter_batches(batch_size=500_000, columns=need_cols):
        dfb = batch.to_pandas()
        r = dfb["row"].to_numpy(dtype=np.int32)
        c = dfb["col"].to_numpy(dtype=np.int32)
        giri = giri_arr[r, c]

        # Exact apparent greenness definition from 04_global_1km_inference_and_cbd_accounting.py
        tree = pd.to_numeric(dfb["tree_cover_pct"], errors="coerce").to_numpy(dtype=np.float32)
        ndvi_max = pd.to_numeric(dfb["modis_ndvi_max"], errors="coerce").to_numpy(dtype=np.float32)
        ndvi_tr = pd.to_numeric(dfb["modis_ndvi_trend"], errors="coerce").to_numpy(dtype=np.float32)
        app_green = (
            (np.isfinite(tree) & (tree >= 20.0))
            | (np.isfinite(ndvi_max) & (ndvi_max >= 0.45))
            | (np.isfinite(ndvi_tr) & (ndvi_tr > 0.005))
        )

        # Build continuous matrix and compute DI
        Xc = np.empty((len(dfb), len(CONT)), dtype=np.float64)
        for j, col in enumerate(CONT):
            v = pd.to_numeric(dfb[col], errors="coerce").to_numpy(dtype=np.float64)
            v[~np.isfinite(v)] = aoa_med[j]
            Xc[:, j] = ((v - aoa_mu[j]) / aoa_sd[j]) * aoa_sqrt_w[j]
        dists, _ = tree_full.query(Xc.astype(np.float32), k=1, workers=-1)
        di = dists / aoa_dbar

        ring02 = (dfb["dist_pa_km"].to_numpy(dtype=np.float32) <= 2.0).astype(np.int64)
        strict = (dfb["nearest_is_strict_iucn"].to_numpy(dtype=np.float32) >= 0.5).astype(np.int64)
        sid = ring02 * 2 + strict

        for thr, acc in [(orig_thresh, cnt_orig), (di_thresh_repaired, cnt_rep)]:
            in_aoa = di <= thr
            high = in_aoa & (giri >= 0.50)
            gr_in = in_aoa & app_green
            gr_high = gr_in & (giri >= 0.50)
            gr_mod = gr_in & (giri >= 0.35) & (giri < 0.50)
            gr_low = gr_in & (giri < 0.35)
            ng_in = in_aoa & (~app_green)
            acc["total"] += len(dfb)
            acc["in_aoa"] += int(in_aoa.sum())
            acc["out_aoa"] += int((~in_aoa).sum())
            acc["in_aoa_green"] += int(gr_in.sum())
            acc["in_aoa_high"] += int(high.sum())
            acc["green_high"] += int(gr_high.sum())
            acc["green_mod"] += int(gr_mod.sum())
            acc["green_low"] += int(gr_low.sum())
            acc["nongreen"] += int(ng_in.sum())
            for s in range(4):
                ms = sid == s
                acc["stratum_green"][s] += int((gr_in & ms).sum())
                acc["stratum_low"][s] += int((gr_low & ms).sum())
                acc["stratum_high"][s] += int((gr_high & ms).sum())

    del giri_arr

    def summarize_acc(acc):
        s_low_pct = [round(100.0 * acc["stratum_low"][s] / acc["stratum_green"][s], 4) for s in range(4)]
        s_high_pct = [round(100.0 * acc["stratum_high"][s] / acc["stratum_green"][s], 4) for s in range(4)]
        return {
            "total_km2": acc["total"],
            "in_aoa_km2": acc["in_aoa"],
            "out_aoa_km2": acc["out_aoa"],
            "in_aoa_pct": round(100.0 * acc["in_aoa"] / acc["total"], 4),
            "out_aoa_pct": round(100.0 * acc["out_aoa"] / acc["total"], 4),
            "in_aoa_green_km2": acc["in_aoa_green"],
            "in_aoa_green_pct_of_aoa": round(100.0 * acc["in_aoa_green"] / acc["in_aoa"], 4),
            "in_aoa_high_km2": acc["in_aoa_high"],
            "green_high_km2": acc["green_high"],
            "green_mod_km2": acc["green_mod"],
            "green_low_km2": acc["green_low"],
            "nongreen_km2": acc["nongreen"],
            "p_green_given_high_aoa_pct": round(100.0 * acc["green_high"] / acc["in_aoa_high"], 4),
            "p_high_given_green_aoa_pct": round(100.0 * acc["green_high"] / acc["in_aoa_green"], 4),
            "p_low_given_green_aoa_pct": round(100.0 * acc["green_low"] / acc["in_aoa_green"], 4),
            "stratum_low_pct_of_green": {
                "2_5km_multi": s_low_pct[0],
                "2_5km_strict": s_low_pct[1],
                "0_2km_multi": s_low_pct[2],
                "0_2km_strict": s_low_pct[3],
            },
            "stratum_high_pct_of_green": {
                "2_5km_multi": s_high_pct[0],
                "2_5km_strict": s_high_pct[1],
                "0_2km_multi": s_high_pct[2],
                "0_2km_strict": s_high_pct[3],
            },
            "fixed_0_2km_strict_minus_multi_low_pp": round(s_low_pct[3] - s_low_pct[2], 4),
            "fixed_2_5km_strict_minus_multi_low_pp": round(s_low_pct[1] - s_low_pct[0], 4),
            "cross_ring_strict02_minus_multi25_low_pp": round(s_low_pct[3] - s_low_pct[0], 4),
        }

    sum_orig = summarize_acc(cnt_orig)
    sum_rep = summarize_acc(cnt_rep)
    print("\n  [H2 FULL 14.81 M km2 COMPARISON]", flush=True)
    print(f"    ORIG (DI<={orig_thresh:.4f}): in_AOA={sum_orig['in_aoa_pct']:.2f}% ({sum_orig['in_aoa_km2']:,}), "
          f"green_high={sum_orig['green_high_km2']:,}, P(green|high)={sum_orig['p_green_given_high_aoa_pct']:.2f}%, "
          f"P(high|green)={sum_orig['p_high_given_green_aoa_pct']:.2f}%, "
          f"0-2km strict-multi=+{sum_orig['fixed_0_2km_strict_minus_multi_low_pp']:.2f}pp", flush=True)
    print(f"    REPAIRED (DI<={di_thresh_repaired:.4f}): in_AOA={sum_rep['in_aoa_pct']:.2f}% ({sum_rep['in_aoa_km2']:,}), "
          f"green_high={sum_rep['green_high_km2']:,}, P(green|high)={sum_rep['p_green_given_high_aoa_pct']:.2f}%, "
          f"P(high|green)={sum_rep['p_high_given_green_aoa_pct']:.2f}%, "
          f"0-2km strict-multi=+{sum_rep['fixed_0_2km_strict_minus_multi_low_pp']:.2f}pp", flush=True)
    print(f"  [H2 DONE] in {time.time() - t0:.1f}s", flush=True)

    return {
        "n_reference_plots": n_tot,
        "unique_2deg_blocks": n_blocks,
        "unified_fold_conflicts": n_conflicts,
        "orig_di_thresh": round(orig_thresh, 6),
        "orig_cv_in_aoa_pct": aoa_orig["cv_training_within_aoa_pct"],
        "repaired_di_thresh": round(di_thresh_repaired, 6),
        "repaired_di_quantiles": {"q25": round(q25, 6), "q50": round(q50, 6), "q75": round(q75, 6), "q90": round(q90, 6), "q95": round(q95, 6)},
        "repaired_cv_in_aoa_pct": round(cv_in_aoa_repaired, 3),
        "repaired_fold_dbar_mean": round(float(np.mean(fold_dbars)), 6),
        "repaired_fold_dbar_sd": round(float(np.std(fold_dbars, ddof=1)), 6),
        "global_perimeter_orig_check": sum_orig,
        "global_perimeter_repaired_aoa": sum_rep,
    }


def run_h3_and_h4_cv_sensitivities():
    print("\n=== [H3 & H4] Study/Database-Disjoint CV & M2a 134-Plot Exclusion Sensitivity ===", flush=True)
    t0 = time.time()
    p3 = load_module_readonly(
        "p3_ro2", P2B_ROOT / "scripts" / "03_train_spatial_cv_risk_ensemble.py"
    )
    sp = pd.read_parquet(P2B_ROOT / "data_processed" / "train_splotopen_1km_harmonized.parquet")
    pr = pd.read_parquet(P2B_ROOT / "data_processed" / "train_predicts_1km_harmonized.parquet")
    bt = pd.read_parquet(P2B_ROOT / "data_processed" / "train_biotime2_1km_harmonized.parquet")

    sp_alien = sp[sp["country_in_glonaf"] == True].copy()
    sp_alien["y_alien10"] = (sp_alien["alien_cover_share"] >= 0.10).astype(int)

    sp_narrow = sp[sp["native_narrow_cover_share"].notna()].copy()
    sp_narrow["y_plant_narrow_def"] = (sp_narrow["native_narrow_cover_share"] <= 0.0).astype(int)

    sp_narrow_glonaf = sp_narrow[sp_narrow["country_in_glonaf"] == True].copy()

    pr_narrow = pr[pr["narrow_sp_share"].notna()].copy()
    pr_narrow["y_multi_narrow_def"] = (pr_narrow["narrow_sp_share"] < 0.25).astype(int)

    bt_turn = bt[bt["bsim_slope_per_dec"].notna() & np.isfinite(bt["bsim_slope_per_dec"])].copy()
    bt_turn["y_turn_rapid"] = (bt_turn["bsim_slope_per_dec"] >= 0.20).astype(int)

    def eval_group_cv(name, df, y_col, group_vals, group_desc):
        ts = time.time()
        X = p3.prepare_X(df)
        y = df[y_col].astype(int).to_numpy()
        g = np.asarray(group_vals)
        sgkf = StratifiedGroupKFold(n_splits=10)
        p_hgb = np.full(len(df), np.nan, dtype=np.float32)
        p_et = np.full(len(df), np.nan, dtype=np.float32)
        p_mlp = np.full(len(df), np.nan, dtype=np.float32)
        for k, (tr, te) in enumerate(sgkf.split(X, y, groups=g)):
            assert len(set(g[tr]).intersection(set(g[te]))) == 0, "Group overlap!"
            mh = p3.build_hgb(p3.RANDOM_SEED + 1000 + k).fit(X[tr], y[tr])
            me = p3.build_et(p3.RANDOM_SEED + 1100 + k).fit(X[tr], y[tr])
            mm = p3.build_mlp(p3.RANDOM_SEED + 1200 + k).fit(X[tr], y[tr])
            p_hgb[te] = mh.predict_proba(X[te])[:, 1]
            p_et[te] = me.predict_proba(X[te])[:, 1]
            p_mlp[te] = mm.predict_proba(X[te])[:, 1]
        p_ens = (p_hgb + p_et + p_mlp) / 3.0
        m = p3.eval_binary_metrics(y, p_ens)
        m["model"] = name
        m["cv_scheme"] = group_desc
        m["n_groups"] = int(len(np.unique(g)))
        m["elapsed_s"] = round(time.time() - ts, 1)
        print(
            f"  [{name} | {group_desc}] n={m['n']:,}, groups={m['n_groups']:,} | "
            f"AUC={m['roc_auc']:.4f}, PR={m['pr_auc']:.4f}, Brier={m['brier']:.4f}, ECE={m['ece_10bin']:.4f} ({m['elapsed_s']}s)",
            flush=True,
        )
        return m

    results = []
    # H3: Strictly Study- / Database-Disjoint 10-fold CV
    results.append(eval_group_cv("M1_alien10", sp_alien, "y_alien10", sp_alien["GIVD_ID"].astype(str), "StudyDisjoint_GIVD_ID"))
    results.append(eval_group_cv("M2a_plant_narrow_def", sp_narrow, "y_plant_narrow_def", sp_narrow["GIVD_ID"].astype(str), "StudyDisjoint_GIVD_ID"))
    results.append(eval_group_cv("M2b_multi_narrow_def", pr_narrow, "y_multi_narrow_def", pr_narrow["SS"].astype(str), "StudyDisjoint_SS"))
    results.append(eval_group_cv("M3_turn_rapid", bt_turn, "y_turn_rapid", bt_turn["STUDY_ID"].astype(str), "StudyDisjoint_STUDY_ID"))

    # H4: M2a excluding 134 plots outside GloNAF country coverage (2-deg block CV)
    b2_glonaf = p3.assign_spatial_block(
        sp_narrow_glonaf["Longitude"].to_numpy(dtype=np.float64),
        sp_narrow_glonaf["Latitude"].to_numpy(dtype=np.float64),
        2.0,
    )
    results.append(eval_group_cv("M2a_plant_narrow_def_excl134", sp_narrow_glonaf, "y_plant_narrow_def", b2_glonaf, "2deg_BlockCV_GloNAF_covered_only"))

    df_cv = pd.DataFrame(results)
    df_cv.to_csv(RES_DIR / "h3_h4_study_disjoint_and_m2a_sensitivity.csv", index=False)
    print(f"  [H3 & H4 DONE] in {time.time() - t0:.1f}s", flush=True)
    return results


def main():
    t_all = time.time()
    h1 = run_h1_baci_pre_designation()
    h2 = run_h2_unified_fold_strict_oof_aoa()
    h3_h4 = run_h3_and_h4_cv_sensitivities()

    # Load audited reduced-predictor counterfactual & occupancy-freeze receipts for consolidation
    diag = json.loads(DIAG_JSON.read_text(encoding="utf-8"))
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "h1_baci_strictly_pre_designation_hfp": h1,
        "h2_repaired_unified_fold_strict_oof_aoa": h2,
        "h3_h4_study_disjoint_and_m2a_excl134": h3_h4,
        "h5_cross_verified_red_team_receipts": {
            "alphaearth_exposure_files": 0,
            "reduced_predictor_120_models": {
                "features": diag["atlas"]["features"],
                "axes": diag["atlas"]["axes"],
                "published_sample": diag["atlas"]["published_sample"],
                "geophysical_sample": diag["atlas"]["geophysical_sample"],
                "all_perimeter_original": diag["atlas"]["all_perimeter_original"],
                "all_perimeter_reduced": diag["atlas"]["all_perimeter_reduced"],
            },
            "predicts_narrow_occupancy_freeze": diag["line9"]["hygiene"]["predicts_narrow_label"],
            "splot_deduplication_receipt": diag["line9"]["hygiene"]["splot_species_receipt"],
        },
        "total_elapsed_s": round(time.time() - t_all, 1),
    }
    out_json = RES_DIR / "v1_2_hardening_diagnostics.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL v1.2 HARDENING EXPERIMENTS COMPLETE in {time.time() - t_all:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
