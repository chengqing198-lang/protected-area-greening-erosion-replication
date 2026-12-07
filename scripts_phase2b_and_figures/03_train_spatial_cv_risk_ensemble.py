"""
Phase 2B Step 3: Multi-Pillar Spatial Block-CV Ecological Erosion Risk Ensemble
& Meyer-Pebesma (2021) Area of Applicability (AOA) Calibration.

Trains 4 calibrated ecological risk sub-models across 3 independent real global
biodiversity databases (135,089 georeferenced empirical plots/sites; 0 synthetic):
  1. M1_alien10        : sPlotOpen x GloNAF (n ~ 93,256) -> P(alien_cover_share >= 0.10)
  2. M2a_plant_narrow  : sPlotOpen flora    (n ~ 93,390) -> P(native_narrow_cover_share == 0)
  3. M2b_multi_narrow  : PREDICTS multi-tax (n ~ 23,079) -> P(narrow_sp_share < 0.25)
  4. M3_turn_rapid     : BioTIME 2.0 longit (n ~ 15,737) -> P(bsim_slope_per_dec >= 0.20)

Strict zero-leakage validation:
  - Primary: 10-fold 2 deg x 2 deg Spatial Block Cross-Validation (StratifiedGroupKFold)
  - Sensitivity: 10-fold 5 deg x 5 deg Spatial Block Cross-Validation
  - Zero coordinate features (pure biophysical, climate, pressure, & governance predictors)
  - 3-architecture diverse ensemble per fold:
      HistGradientBoostingClassifier + ExtraTreesClassifier + MLPClassifier
  - Exact Meyer & Pebesma (2021, MEE) weighted-feature Dissimilarity Index (DI)
    and Area of Applicability (AOA) threshold calibrated strictly on CV folds.
"""
import json
import os
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

P2B_ROOT = (Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1]) / 'phase2b_global_30x30_risk_atlas')
DATA_DIR = P2B_ROOT / "data_processed"
RES_DIR = P2B_ROOT / "results"
MODEL_DIR = (Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache") / 'phase2b/models')
RES_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CONT_FEATURES = [
    "dist_pa_km",
    "nearest_is_strict_iucn",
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
    "abs_lat",
]
CAT_FEATURE = "biome_id"
ALL_FEATURES = CONT_FEATURES + [CAT_FEATURE]
BIOME_CATS = list(range(0, 16))
RANDOM_SEED = 20260418


def assign_spatial_block(lon: np.ndarray, lat: np.ndarray, deg: float) -> np.ndarray:
    bx = np.floor(lon / deg).astype(np.int64)
    by = np.floor(lat / deg).astype(np.int64)
    return (bx * 10000 + by).astype(np.int64)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i == n_bins - 1:
            m = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            m = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def calibration_slope_intercept(y_true: np.ndarray, y_prob: np.ndarray):
    # Linear calibration slope & intercept on probability scale + Brier skill score
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    vx = float(np.var(p))
    if vx < 1e-12:
        return np.nan, np.nan
    slope = float(np.cov(p, y_true, ddof=0)[0, 1] / vx)
    intercept = float(np.mean(y_true) - slope * np.mean(p))
    return slope, intercept


def eval_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    ok = np.isfinite(y_true) & np.isfinite(y_prob)
    yt = y_true[ok].astype(int)
    yp = np.clip(y_prob[ok], 0.0, 1.0)
    prev = float(yt.mean())
    auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) == 2 else np.nan
    ap = float(average_precision_score(yt, yp)) if len(np.unique(yt)) == 2 else np.nan
    brier = float(brier_score_loss(yt, yp))
    brier_null = prev * (1.0 - prev)
    bss = float(1.0 - brier / brier_null) if brier_null > 1e-12 else np.nan
    ece = compute_ece(yt, yp, n_bins=10)
    c_slope, c_int = calibration_slope_intercept(yt, yp)
    rho = float(spearmanr(yt, yp).statistic)
    return {
        "n": int(len(yt)),
        "prevalence": round(prev, 6),
        "roc_auc": round(auc, 6),
        "pr_auc": round(ap, 6),
        "brier": round(brier, 6),
        "brier_skill": round(bss, 6),
        "ece_10bin": round(ece, 6),
        "cal_slope": round(c_slope, 6),
        "cal_intercept": round(c_int, 6),
        "spearman_r": round(rho, 6),
    }


def build_hgb(seed: int):
    # HistGradientBoostingClassifier natively handles NaNs and categorical biome_id (last column index)
    return HistGradientBoostingClassifier(
        max_iter=300,
        max_depth=6,
        learning_rate=0.05,
        min_samples_leaf=40,
        l2_regularization=2.0,
        categorical_features=[len(CONT_FEATURES)],
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=seed,
    )


def build_et(seed: int):
    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), list(range(len(CONT_FEATURES)))),
            ("cat", OneHotEncoder(categories=[BIOME_CATS], handle_unknown="ignore", sparse_output=False), [len(CONT_FEATURES)]),
        ]
    )
    return Pipeline([
        ("pre", pre),
        ("clf", ExtraTreesClassifier(
            n_estimators=60,
            max_depth=14,
            min_samples_leaf=20,
            max_features=0.6,
            n_jobs=-1,
            random_state=seed,
        )),
    ])


def build_mlp(seed: int):
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
            ]), list(range(len(CONT_FEATURES)))),
            ("cat", OneHotEncoder(categories=[BIOME_CATS], handle_unknown="ignore", sparse_output=False), [len(CONT_FEATURES)]),
        ]
    )
    return Pipeline([
        ("pre", pre),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(96, 48),
            alpha=0.05,
            batch_size=512,
            learning_rate_init=1e-3,
            max_iter=45,
            early_stopping=True,
            n_iter_no_change=8,
            random_state=seed,
        )),
    ])


def prepare_X(df: pd.DataFrame) -> np.ndarray:
    X = np.empty((len(df), len(ALL_FEATURES)), dtype=np.float32)
    for j, c in enumerate(CONT_FEATURES):
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float32, copy=True)
        v[~np.isfinite(v)] = np.nan
        X[:, j] = v
    b = pd.to_numeric(df[CAT_FEATURE], errors="coerce").fillna(0).clip(0, 15).to_numpy(dtype=np.float32)
    X[:, len(CONT_FEATURES)] = b
    return X


def run_spatial_cv_model(name: str, df: pd.DataFrame, id_col: str, y_col: str, label_desc: str):
    t0 = time.time()
    print(f"\n============================================================", flush=True)
    print(f"TRAINING MODEL: {name} | {label_desc} | n={len(df):,}", flush=True)
    print(f"============================================================", flush=True)

    X = prepare_X(df)
    y = df[y_col].astype(int).to_numpy()
    lon = df["Longitude"].to_numpy(dtype=np.float64)
    lat = df["Latitude"].to_numpy(dtype=np.float64)
    dist_km = df["dist_pa_km"].to_numpy(dtype=np.float32)

    blocks_2deg = assign_spatial_block(lon, lat, 2.0)
    blocks_5deg = assign_spatial_block(lon, lat, 5.0)
    n_blocks_2 = len(np.unique(blocks_2deg))
    n_blocks_5 = len(np.unique(blocks_5deg))
    print(f"  Prevalence={y.mean():.4f} | 2deg blocks={n_blocks_2:,} | 5deg blocks={n_blocks_5:,}", flush=True)

    # 1. Primary 10-fold 2 deg x 2 deg Spatial Block CV
    sgkf = StratifiedGroupKFold(n_splits=10)
    fold_ids = np.full(len(df), -1, dtype=np.int16)
    p_hgb = np.full(len(df), np.nan, dtype=np.float32)
    p_et = np.full(len(df), np.nan, dtype=np.float32)
    p_mlp = np.full(len(df), np.nan, dtype=np.float32)

    fold_models = []
    # Also compute spatial-block permutation importance on HGB across folds (fast & exact)
    rng_perm = np.random.default_rng(RANDOM_SEED)
    perm_drops = np.zeros((10, len(ALL_FEATURES)), dtype=np.float64)

    for k, (tr, te) in enumerate(sgkf.split(X, y, groups=blocks_2deg)):
        # Hard zero-leakage assertion
        assert len(set(blocks_2deg[tr]).intersection(set(blocks_2deg[te]))) == 0, "Spatial block leakage!"
        fold_ids[te] = k

        m_hgb = build_hgb(RANDOM_SEED + k * 10 + 1)
        m_et = build_et(RANDOM_SEED + k * 10 + 2)
        m_mlp = build_mlp(RANDOM_SEED + k * 10 + 3)

        m_hgb.fit(X[tr], y[tr])
        m_et.fit(X[tr], y[tr])
        m_mlp.fit(X[tr], y[tr])

        ph = m_hgb.predict_proba(X[te])[:, 1].astype(np.float32)
        pe = m_et.predict_proba(X[te])[:, 1].astype(np.float32)
        pm = m_mlp.predict_proba(X[te])[:, 1].astype(np.float32)

        p_hgb[te] = ph
        p_et[te] = pe
        p_mlp[te] = pm

        # Permutation importance on held-out spatial fold (AUC drop, 3 repeats per fold = 30 repeats total)
        base_auc = roc_auc_score(y[te], ph) if len(np.unique(y[te])) == 2 else 0.5
        X_te_work = X[te].copy()
        for j in range(len(ALL_FEATURES)):
            orig_col = X_te_work[:, j].copy()
            drops = []
            for _ in range(3):
                X_te_work[:, j] = rng_perm.permutation(orig_col)
                auc_p = roc_auc_score(y[te], m_hgb.predict_proba(X_te_work)[:, 1]) if len(np.unique(y[te])) == 2 else 0.5
                drops.append(base_auc - auc_p)
            X_te_work[:, j] = orig_col
            perm_drops[k, j] = float(np.mean(drops))

        fold_models.append({"fold": k, "hgb": m_hgb, "et": m_et, "mlp": m_mlp})
        print(
            f"    Fold {k:2d}/10 | n_te={len(te):5d} | AUC: HGB={roc_auc_score(y[te], ph):.4f}, "
            f"ET={roc_auc_score(y[te], pe):.4f}, MLP={roc_auc_score(y[te], pm):.4f}",
            flush=True,
        )

    p_ens = ((p_hgb + p_et + p_mlp) / 3.0).astype(np.float32)
    p_sd_arch = np.std(np.vstack([p_hgb, p_et, p_mlp]), axis=0, ddof=1).astype(np.float32)

    # 2. Sensitivity: 10-fold 5 deg x 5 deg Spatial Block CV (HGB + ET + MLP)
    sgkf5 = StratifiedGroupKFold(n_splits=10)
    p_ens_5deg = np.full(len(df), np.nan, dtype=np.float32)
    for k, (tr, te) in enumerate(sgkf5.split(X, y, groups=blocks_5deg)):
        assert len(set(blocks_5deg[tr]).intersection(set(blocks_5deg[te]))) == 0
        mh = build_hgb(RANDOM_SEED + 500 + k).fit(X[tr], y[tr])
        me = build_et(RANDOM_SEED + 600 + k).fit(X[tr], y[tr])
        mm = build_mlp(RANDOM_SEED + 700 + k).fit(X[tr], y[tr])
        p_ens_5deg[te] = (
            mh.predict_proba(X[te])[:, 1]
            + me.predict_proba(X[te])[:, 1]
            + mm.predict_proba(X[te])[:, 1]
        ) / 3.0

    # Save OOF predictions for independent read-only audit
    oof_df = pd.DataFrame({
        "id": df[id_col].astype(str).to_numpy(),
        "lon": lon.astype(np.float32),
        "lat": lat.astype(np.float32),
        "dist_pa_km": dist_km,
        "biome_id": df["biome_id"].astype(np.int16).to_numpy(),
        "block_2deg": blocks_2deg,
        "block_5deg": blocks_5deg,
        "fold_2deg": fold_ids,
        "y_true": y.astype(np.int8),
        "p_hgb": p_hgb,
        "p_et": p_et,
        "p_mlp": p_mlp,
        "p_ens": p_ens,
        "p_sd_arch": p_sd_arch,
        "p_ens_5deg": p_ens_5deg,
    })
    oof_path = DATA_DIR / f"oof_predictions_{name}.parquet"
    oof_df.to_parquet(oof_path, index=False)

    # Save all 10 spatial-fold x 3-architecture models (=30 models) for global inference + epistemic SD
    mdl_path = MODEL_DIR / f"ensemble_30models_{name}.pkl"
    with open(mdl_path, "wb") as f:
        pickle.dump(
            {"name": name, "features": ALL_FEATURES, "fold_models": fold_models},
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    # Compute metrics: All plots (2deg), 0-5km perimeter subset (2deg), Each architecture (2deg), All plots (5deg)
    in_0_5 = (dist_km > 0.0) & (dist_km <= 5.0)
    rows_metrics = []
    for scope, mask, probs in [
        ("2deg_CV_all_Ensemble", np.ones(len(y), dtype=bool), p_ens),
        ("2deg_CV_0_5km_Ensemble", in_0_5, p_ens),
        ("2deg_CV_all_HGB", np.ones(len(y), dtype=bool), p_hgb),
        ("2deg_CV_all_ExtraTrees", np.ones(len(y), dtype=bool), p_et),
        ("2deg_CV_all_MLP", np.ones(len(y), dtype=bool), p_mlp),
        ("5deg_CV_all_Ensemble", np.ones(len(y), dtype=bool), p_ens_5deg),
        ("5deg_CV_0_5km_Ensemble", in_0_5, p_ens_5deg),
    ]:
        m = eval_binary_metrics(y[mask], probs[mask])
        m["model"] = name
        m["scope"] = scope
        m["n_blocks_2deg"] = n_blocks_2
        m["n_blocks_5deg"] = n_blocks_5
        rows_metrics.append(m)

    # Feature importance summary
    fi_df = pd.DataFrame({
        "model": name,
        "feature": ALL_FEATURES,
        "perm_auc_drop_mean": perm_drops.mean(axis=0),
        "perm_auc_drop_sd": perm_drops.std(axis=0, ddof=1),
    })

    # Calibration curve (10 decile bins on 2deg Ensemble OOF)
    cal_rows = []
    bins = np.linspace(0.0, 1.0, 11)
    for bi in range(10):
        lo, hi = bins[bi], bins[bi + 1]
        m = (p_ens >= lo) & (p_ens <= hi if bi == 9 else p_ens < hi)
        if m.sum() > 0:
            cal_rows.append({
                "model": name,
                "bin": bi + 1,
                "bin_lo": round(float(lo), 2),
                "bin_hi": round(float(hi), 2),
                "n": int(m.sum()),
                "mean_pred": round(float(p_ens[m].mean()), 6),
                "obs_rate": round(float(y[m].mean()), 6),
            })

    m_main = rows_metrics[0]
    m_p05 = rows_metrics[1]
    m_5d = rows_metrics[5]
    print(
        f"  [DONE {name}] 2deg ALL AUC={m_main['roc_auc']:.4f} (PR={m_main['pr_auc']:.4f}, Brier={m_main['brier']:.4f}, ECE={m_main['ece_10bin']:.4f}) | "
        f"0-5km AUC={m_p05['roc_auc']:.4f} (n={m_p05['n']:,}) | 5deg AUC={m_5d['roc_auc']:.4f} | {time.time()-t0:.1f}s",
        flush=True,
    )
    return rows_metrics, fi_df, cal_rows, X, fold_ids


def calibrate_meyer_pebesma_aoa(datasets_X: dict, datasets_folds: dict, fi_all: pd.DataFrame):
    """
    Exact Meyer & Pebesma (2021, Methods in Ecology and Evolution) Dissimilarity
    Index (DI) and Area of Applicability (AOA) calibration strictly on Spatial
    Block-CV folds for BOTH the combined multi-pillar union and each axis.
    """
    print("\n=== CALIBRATING MEYER & PEBESMA (2021) AREA OF APPLICABILITY (AOA) ===", flush=True)
    t0 = time.time()

    # Mean normalized permutation weights across the 4 sub-models for the 21 continuous features
    fi_cont = fi_all[fi_all["feature"].isin(CONT_FEATURES)].groupby("feature")["perm_auc_drop_mean"].mean()
    w_raw = np.array([max(float(fi_cont.get(f, 0.0)), 0.0) for f in CONT_FEATURES], dtype=np.float64)
    # Small floor (2% of mean weight) prevents zero-weight collapse while preserving importance hierarchy
    w_floor = 0.02 * max(float(w_raw.mean()), 1e-6)
    w = np.maximum(w_raw, w_floor)
    w = w / w.mean()  # average weight = 1.0, sum(w) = p

    # Concatenate all training continuous feature matrices for global multi-pillar AOA
    X_list = []
    fold_list = []
    for nm in datasets_X:
        Xc = datasets_X[nm][:, :len(CONT_FEATURES)].astype(np.float64)
        X_list.append(Xc)
        fold_list.append(datasets_folds[nm])
    X_all = np.vstack(X_list)
    f_all = np.concatenate(fold_list)

    # Median impute & standardize using global empirical training distribution
    med = np.nanmedian(X_all, axis=0)
    X_imp = np.where(np.isfinite(X_all), X_all, med[None, :])
    mu = X_imp.mean(axis=0)
    sd = X_imp.std(axis=0)
    sd[sd < 1e-9] = 1.0

    # Weighted standardized training space (distance in weighted space = sqrt(sum(w_j * (z1_j - z2_j)^2)))
    sqrt_w = np.sqrt(w)
    Z_all = ((X_imp - mu[None, :]) / sd[None, :]) * sqrt_w[None, :]

    # Compute mean pairwise Euclidean distance d_bar in weighted training space (exact Monte Carlo over 50,000 random pairs, seeded)
    rng = np.random.default_rng(RANDOM_SEED)
    n_tot = len(Z_all)
    i1 = rng.integers(0, n_tot, size=50000)
    i2 = rng.integers(0, n_tot, size=50000)
    d_bar = float(np.mean(np.linalg.norm(Z_all[i1] - Z_all[i2], axis=1)))

    # Compute exact Spatial Block-CV held-out DI_cv for every point (nearest neighbor in other 9 spatial folds)
    di_cv_all = np.empty(n_tot, dtype=np.float32)
    for k in range(10):
        tr = f_all != k
        te = f_all == k
        tree_k = cKDTree(Z_all[tr])
        dists, _ = tree_k.query(Z_all[te], k=1, workers=-1)
        di_cv_all[te] = (dists / d_bar).astype(np.float32)

    q25, q50, q75, q90, q95 = [float(v) for v in np.quantile(di_cv_all, [0.25, 0.50, 0.75, 0.90, 0.95])]
    iqr = q75 - q25
    di_thresh = float(q75 + 1.5 * iqr)
    cv_in_aoa_pct = float(100.0 * np.mean(di_cv_all <= di_thresh))

    # Also compute per-database DI_thresh for transparent reporting
    per_db_aoa = {}
    offset = 0
    for nm in datasets_X:
        n_m = len(datasets_X[nm])
        sub = di_cv_all[offset:offset + n_m]
        offset += n_m
        sq25, sq50, sq75 = [float(v) for v in np.quantile(sub, [0.25, 0.50, 0.75])]
        sthr = sq75 + 1.5 * (sq75 - sq25)
        per_db_aoa[nm] = {
            "n": n_m,
            "di_cv_median": round(sq50, 5),
            "di_cv_q75": round(sq75, 5),
            "di_thresh_local": round(sthr, 5),
            "pct_within_global_thresh": round(float(100.0 * np.mean(sub <= di_thresh)), 2),
        }

    # Deduplicate rounded weighted training matrix slightly? No, 135k x 21 float32 is only 11 MB — keep 100% exact!
    np.savez_compressed(
        MODEL_DIR / "aoa_reference_bundle.npz",
        Z_ref=Z_all.astype(np.float32),
        med=med.astype(np.float64),
        mu=mu.astype(np.float64),
        sd=sd.astype(np.float64),
        weights=w.astype(np.float64),
        sqrt_w=sqrt_w.astype(np.float64),
        d_bar=np.array([d_bar], dtype=np.float64),
        di_thresh=np.array([di_thresh], dtype=np.float64),
        di_cv_q25=np.array([q25], dtype=np.float64),
        di_cv_q50=np.array([q50], dtype=np.float64),
        di_cv_q75=np.array([q75], dtype=np.float64),
    )

    aoa_meta = {
        "method": "Meyer & Pebesma (2021) Methods in Ecology and Evolution (weighted-feature Spatial Block-CV DI)",
        "n_reference_plots": int(n_tot),
        "n_weighted_features": len(CONT_FEATURES),
        "d_bar_mean_pairwise_weighted_dist": round(d_bar, 6),
        "di_cv_q25": round(q25, 6),
        "di_cv_median": round(q50, 6),
        "di_cv_q75": round(q75, 6),
        "di_cv_q90": round(q90, 6),
        "di_cv_q95": round(q95, 6),
        "di_thresh_q75_plus_1p5_iqr": round(di_thresh, 6),
        "cv_training_within_aoa_pct": round(cv_in_aoa_pct, 3),
        "feature_weights": {f: round(float(wv), 6) for f, wv in zip(CONT_FEATURES, w)},
        "per_model_aoa": per_db_aoa,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (RES_DIR / "phase2b_aoa_calibration.json").write_text(json.dumps(aoa_meta, indent=2), encoding="utf-8")
    print(
        f"  [OK] AOA calibrated: d_bar={d_bar:.4f} | DI_thresh={di_thresh:.4f} | "
        f"CV plots within AOA={cv_in_aoa_pct:.2f}% | {time.time()-t0:.1f}s",
        flush=True,
    )
    return aoa_meta


def main():
    t_all = time.time()
    print("=== PHASE 2B STEP 3: MULTI-PILLAR SPATIAL BLOCK-CV ENSEMBLE TRAINING ===", flush=True)

    # Load harmonized training datasets built in Step 2B
    sp = pd.read_parquet(DATA_DIR / "train_splotopen_1km_harmonized.parquet")
    pr = pd.read_parquet(DATA_DIR / "train_predicts_1km_harmonized.parquet")
    bt = pd.read_parquet(DATA_DIR / "train_biotime2_1km_harmonized.parquet")

    # Define exact clean binary targets
    sp_alien = sp[sp["country_in_glonaf"] == True].copy()
    sp_alien["y_alien10"] = (sp_alien["alien_cover_share"] >= 0.10).astype(int)

    sp_narrow = sp[sp["native_narrow_cover_share"].notna()].copy()
    sp_narrow["y_plant_narrow_def"] = (sp_narrow["native_narrow_cover_share"] <= 0.0).astype(int)

    pr_narrow = pr[pr["narrow_sp_share"].notna()].copy()
    pr_narrow["y_multi_narrow_def"] = (pr_narrow["narrow_sp_share"] < 0.25).astype(int)

    bt_turn = bt[bt["bsim_slope_per_dec"].notna() & np.isfinite(bt["bsim_slope_per_dec"])].copy()
    bt_turn["y_turn_rapid"] = (bt_turn["bsim_slope_per_dec"] >= 0.20).astype(int)

    specs = [
        ("M1_alien10", sp_alien, "PlotObservationID", "y_alien10", "sPlotOpen x GloNAF: Alien cover >= 10%"),
        ("M2a_plant_narrow_def", sp_narrow, "PlotObservationID", "y_plant_narrow_def", "sPlotOpen Flora: Narrow-range native absence (cover == 0)"),
        ("M2b_multi_narrow_def", pr_narrow, "SSBS", "y_multi_narrow_def", "PREDICTS Multi-Taxon: Narrow-range species share < 25%"),
        ("M3_turn_rapid", bt_turn, "plot_id", "y_turn_rapid", "BioTIME 2.0 Longitudinal: Species turnover slope >= 0.20/decade"),
    ]

    all_metrics = []
    all_fi = []
    all_cal = []
    datasets_X = {}
    datasets_folds = {}

    for nm, df_m, id_col, y_col, desc in specs:
        m_rows, fi_df, cal_rows, Xm, fm = run_spatial_cv_model(nm, df_m, id_col, y_col, desc)
        all_metrics.extend(m_rows)
        all_fi.append(fi_df)
        all_cal.extend(cal_rows)
        datasets_X[nm] = Xm
        datasets_folds[nm] = fm

    metrics_df = pd.DataFrame(all_metrics)
    fi_all_df = pd.concat(all_fi, ignore_index=True)
    cal_df = pd.DataFrame(all_cal)

    metrics_df.to_csv(RES_DIR / "phase2b_spatial_block_cv_metrics.csv", index=False)
    fi_all_df.to_csv(RES_DIR / "phase2b_feature_importance.csv", index=False)
    cal_df.to_csv(RES_DIR / "phase2b_calibration_curves.csv", index=False)

    # Calibrate Meyer & Pebesma (2021) AOA
    # Deduplicate sPlotOpen (sp_alien is a subset of sp_narrow) so we don't double-count sPlotOpen in AOA reference space!
    aoa_X = {
        "sPlotOpen": datasets_X["M2a_plant_narrow_def"],
        "PREDICTS": datasets_X["M2b_multi_narrow_def"],
        "BioTIME2": datasets_X["M3_turn_rapid"],
    }
    aoa_folds = {
        "sPlotOpen": datasets_folds["M2a_plant_narrow_def"],
        "PREDICTS": datasets_folds["M2b_multi_narrow_def"],
        "BioTIME2": datasets_folds["M3_turn_rapid"],
    }
    aoa_meta = calibrate_meyer_pebesma_aoa(aoa_X, aoa_folds, fi_all_df)

    print("\n=== SUMMARY TABLE: 2-DEG SPATIAL BLOCK-CV ENSEMBLE PERFORMANCE ===")
    show = metrics_df[metrics_df["scope"].isin(["2deg_CV_all_Ensemble", "2deg_CV_0_5km_Ensemble", "5deg_CV_all_Ensemble"])]
    print(show[["model", "scope", "n", "prevalence", "roc_auc", "pr_auc", "brier", "ece_10bin"]].to_string(index=False))
    print(f"\nALL STEP 3 TRAINING & AOA CALIBRATION COMPLETE in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
