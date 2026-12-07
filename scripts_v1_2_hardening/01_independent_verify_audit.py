import os
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1])
OUT_DIR = ROOT / "v1_2_nature_hardened_patch" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DIAG_PATH = Path(os.environ.get('LINE9_EXTERNAL_DIAGNOSTICS') or Path(__file__).resolve().parents[1] / 'external/branch_orthoembed_did_discovery_funnel_20261207/methodological_feedback_audit/line9_and_10_screen/line9_10_diagnostics_summary.json')
AUDIT_SCRIPT_PATH = Path(os.environ.get('LINE9_EXTERNAL_AUDIT_SCRIPT') or Path(__file__).resolve().parents[1] / 'external/branch_orthoembed_did_discovery_funnel_20261207/methodological_feedback_audit/line9_and_10_screen/run_line9_10_diagnostics.py')

diag = json.loads(DIAG_PATH.read_text(encoding="utf-8"))
l9 = diag["line9"]

print("=== [0] Red-Team Summary Keys under line9 ===")
print("Top keys:", list(l9.keys()))
print("Regressions keys:", list(l9["regressions"].keys()))
print("Hygiene keys:", list(l9["hygiene"].keys()))
for k, v in l9.items():
    if k not in ("regressions", "hygiene"):
        print(f"Extra key {k}:", json.dumps(v, indent=2)[:800])

report = {"verification_checks": {}}

# ------------------------------------------------------------------
# 1. P0-1: BioTIME 2.0 BACI table & switcher designation dates
# ------------------------------------------------------------------
print("\n=== [1] P0-1: BioTIME 2.0 BACI Verification ===")
baci_path = ROOT / "phase2a_longitudinal_baci_and_capad" / "results" / "pillar1_biotime2_baci_event_study.csv"
baci = pd.read_csv(baci_path)
print("BACI columns:", list(baci.columns))
print(baci.to_string(index=False))

panel_path = ROOT / "phase2a_longitudinal_baci_and_capad" / "data_processed" / "biotime2_longitudinal_panel.parquet"
panel = pd.read_parquet(panel_path)
print("BioTIME panel shape:", panel.shape)
print("BioTIME panel columns:", list(panel.columns))
year_col = "YEAR" if "YEAR" in panel.columns else [c for c in panel.columns if "year" in c.lower()][0]
plot_col = "plot_key" if "plot_key" in panel.columns else [c for c in panel.columns if "plot" in c.lower()][0]
hfp_cols = [c for c in panel.columns if "hfp" in c.lower()]
desig_cols = [c for c in panel.columns if "desig" in c.lower() or "edge" in c.lower() or "switch" in c.lower() or "treat" in c.lower()]
print("HFP cols in BioTIME panel:", hfp_cols)
print("Desig/edge/switch cols:", desig_cols)

# Inspect switcher cohorts directly
plot_meta = panel.drop_duplicates(subset=[plot_col]).copy()
for col in desig_cols:
    if plot_meta[col].dtype == object or plot_meta[col].nunique() <= 10:
        print(f"  {col} value_counts:", plot_meta[col].value_counts(dropna=False).to_dict())
    else:
        s = plot_meta[col].dropna()
        if len(s) > 0:
            print(f"  {col}: n_nonnull={len(s)}, min={s.min()}, median={s.median()}, max={s.max()}, <2020={(s < 2020).sum()}, >2000={(s > 2000).sum()}")

report["verification_checks"]["p0_1_baci_rows"] = baci.to_dict(orient="records")

# ------------------------------------------------------------------
# 2. P0-2: Phase 2B Global 30x30 Atlas Denominators & Fixed-Distance Contrasts
# ------------------------------------------------------------------
print("\n=== [2] P0-2: Global 30x30 Atlas Accounting Verification ===")
atlas_json_path = ROOT / "phase2b_global_30x30_risk_atlas" / "results" / "phase2b_atlas_summary.json"
atlas_sum = json.loads(atlas_json_path.read_text(encoding="utf-8"))
iucn_csv_path = ROOT / "phase2b_global_30x30_risk_atlas" / "results" / "phase2b_cbd_target3_iucn_ring_accounting.csv"
iucn_df = pd.read_csv(iucn_csv_path)
print("IUCN x Ring CSV:")
print(iucn_df.to_string(index=False))

# Extract exact dual denominators and fixed-distance contrasts
aoa_total = atlas_sum.get("aoa_in_km2") or atlas_sum.get("global_aoa_in_km2")
print("Atlas summary top keys:", list(atlas_sum.keys()))
for k, v in atlas_sum.items():
    if isinstance(v, (int, float, str)):
        print(f"  {k}: {v}")
    elif isinstance(v, dict) and len(v) <= 20:
        print(f"  {k}: {json.dumps(v)}")

# Fixed distance governance contrasts from iucn_df
iucn_dict = {}
for _, r in iucn_df.iterrows():
    key = f"{r.iloc[0]}|{r.iloc[1]}"
    iucn_dict[key] = r.to_dict()
report["verification_checks"]["p0_2_iucn_ring"] = iucn_df.to_dict(orient="records")

# ------------------------------------------------------------------
# 3. P0-3: Pooled AOA 2-deg Fold Conflict & sPlotOpen 134 Uncovered Plots & Deduplication
# ------------------------------------------------------------------
print("\n=== [3] P0-3: Pooled 2-deg Fold Conflict & sPlotOpen Hygiene ===")
tr_dir = ROOT / "phase2b_global_30x30_risk_atlas" / "data_processed"
dfs = {}
for name in ["splotopen", "predicts", "biotime2"]:
    p = tr_dir / f"train_{name}_1km_harmonized.parquet"
    df = pd.read_parquet(p)
    dfs[name] = df
    print(f"train_{name}: shape={df.shape}, cols={[c for c in df.columns if 'fold' in c.lower() or 'lon' in c.lower() or 'lat' in c.lower() or 'block' in c.lower() or 'study' in c.lower() or 'givd' in c.lower() or 'ss' == c.lower()]}")

# Check OOF files for fold assignments
oof_files = sorted(tr_dir.glob("oof_predictions_*.parquet"))
print("OOF files:", [f.name for f in oof_files])
block_folds = []
for f in oof_files:
    od = pd.read_parquet(f)
    print(f"  {f.name}: shape={od.shape}, cols={list(od.columns)}")
    lon_c = [c for c in od.columns if c.lower() in ("lon", "longitude")]
    lat_c = [c for c in od.columns if c.lower() in ("lat", "latitude")]
    fold_c = [c for c in od.columns if "fold" in c.lower()]
    if lon_c and lat_c and fold_c:
        b2 = (
            np.floor(od[lon_c[0]] / 2.0).astype(int).astype(str)
            + "_"
            + np.floor(od[lat_c[0]] / 2.0).astype(int).astype(str)
        )
        tmp = pd.DataFrame({"model": f.stem, "block_2deg": b2, "fold": od[fold_c[0]].values})
        block_folds.append(tmp.drop_duplicates())
    elif "block_2deg" in od.columns and fold_c:
        tmp = pd.DataFrame({"model": f.stem, "block_2deg": od["block_2deg"].astype(str), "fold": od[fold_c[0]].values})
        block_folds.append(tmp.drop_duplicates())

if block_folds:
    bf = pd.concat(block_folds, ignore_index=True)
    n_unique_blocks = bf["block_2deg"].nunique()
    folds_per_block = bf.groupby("block_2deg")["fold"].nunique()
    n_conflict = int((folds_per_block > 1).sum())
    print(f"  VERIFIED OOF 2-deg blocks: {n_unique_blocks} unique, {n_conflict} conflicting fold IDs across models!")
    report["verification_checks"]["p0_3_aoa_fold_conflict"] = {
        "n_unique_2deg_blocks": int(n_unique_blocks),
        "n_conflicting_blocks": n_conflict,
        "conflict_rate_pct": round(100.0 * n_conflict / n_unique_blocks, 2),
    }

# Check sPlotOpen 134 uncovered plots in train_splotopen
sp = dfs["splotopen"]
print("sPlotOpen target/outcome cols:", [c for c in sp.columns if any(k in c.lower() for k in ("alien", "narrow", "glonaf", "risk", "y_", "fold", "country", "givd"))])
for c in [c for c in sp.columns if any(k in c.lower() for k in ("alien", "narrow", "glonaf", "risk", "y_"))]:
    print(f"  {c}: n_nonnull={sp[c].notna().sum()}, n_null={sp[c].isna().sum()}")

# Check Phase 2A sPlotOpen deduplication receipt
p2a_splot_res = list((ROOT / "phase2a_longitudinal_baci_and_capad" / "results").glob("*splot*"))
print("Phase 2A sPlotOpen result files:", [p.name for p in p2a_splot_res])
for p in p2a_splot_res:
    if p.suffix == ".csv":
        df_r = pd.read_csv(p)
        if "outcome_version" in df_r.columns:
            print(f"  {p.name}: outcome_version counts = {df_r['outcome_version'].value_counts(dropna=False).to_dict()}")
        else:
            print(f"  {p.name}: cols = {list(df_r.columns)[:12]}")

# ------------------------------------------------------------------
# 4. MODERATE: PREDICTS Date-Provable vs Class-Specific Strict IUCN & Unstratified Pairwise
# ------------------------------------------------------------------
print("\n=== [4] MODERATE: PREDICTS Table 4 & Table 5 Verification ===")
t4 = pd.read_csv(ROOT / "results_verified" / "table4_pairwise_beta_and_homogenization.csv")
t5 = pd.read_csv(ROOT / "results_verified" / "table5_causal_robustness_and_heterogeneity.csv")
print("Table 4 cols:", list(t4.columns))
print(t4.head(25).to_string(index=False))
print("\nTable 5 cols:", list(t5.columns))
print(t5[t5.apply(lambda r: "strict" in str(r).lower() or "iucn" in str(r).lower() or "date" in str(r).lower(), axis=1)].to_string(index=False))

# Check red-team reduced-predictor counterfactual results if stored anywhere in line9_10_diagnostics_summary or separate file
audit_dir = DIAG_PATH.parent
print("\n=== [5] Audit directory files ===")
for p in sorted(audit_dir.iterdir()):
    print(f"  {p.name} ({p.stat().st_size} bytes)")

out_json = OUT_DIR / "01_independent_audit_verification.json"
out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
print(f"\nSaved verification receipt to {out_json}")
