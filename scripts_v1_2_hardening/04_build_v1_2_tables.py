"""Build v1.2 Hardened Extended Data Tables 1–5 strictly under v1_2_nature_hardened_patch/tables/."""
import os
import json
from pathlib import Path
import pandas as pd

P9 = Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1])
P3_TAB = P9 / "phase3_nature_manuscript" / "tables"
V12_ROOT = P9 / "v1_2_nature_hardened_patch"
RES_DIR = V12_ROOT / "results"
TAB_DIR = V12_ROOT / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)

diag = json.loads((RES_DIR / "v1_2_hardening_diagnostics.json").read_text(encoding="utf-8"))

# 1. Extended Data Table 1: Empirical Ledger (updated with exact unstratified PREDICTS + unconditional & pre-2000 BACI rows)
ed1 = pd.read_csv(P3_TAB / "Extended_Data_Table_1_Empirical_Ledger.csv")
extra_ed1 = pd.DataFrame([
    {
        "Cohort / Analysis": "PREDICTS Pairs (Unstratified)",
        "Outcome": "Specialist / Bray–Curtis sim.",
        "Contrast": "0–2 km vs >25 km",
        "Estimate": "-0.0438 / -0.0157",
        "SE": "0.0197 / 0.0229",
        "P-value": "0.0271 / 0.493",
        "N (Clusters)": "192,201 / 175,929",
    },
    {
        "Cohort / Analysis": "BioTIME 2.0 BACI (Any-Edge All)",
        "Outcome": "Jaccard / Log richness",
        "Contrast": "Post vs Pre (TWFE)",
        "Estimate": "-0.0333 / +0.0391",
        "SE": "0.0150 / 0.0163",
        "P-value": "0.0416 / 0.0292",
        "N (Clusters)": "1,013 tr. (17 id.)",
    },
    {
        "Cohort / Analysis": "BioTIME 2.0 BACI (Pre-2000 High HFP)",
        "Outcome": "Jaccard / Log richness (Any)",
        "Contrast": "Post vs Pre (desig>2000)",
        "Estimate": "-0.0411 / +0.0448",
        "SE": "0.0096 / 0.0065",
        "P-value": "0.0037 / 2.39e-4",
        "N (Clusters)": "481 tr. (8 id.)",
    },
    {
        "Cohort / Analysis": "BioTIME 2.0 BACI (Clean-Edge All)",
        "Outcome": "Jaccard / Log richness",
        "Contrast": "Post vs Pre (TWFE)",
        "Estimate": "-0.0141 / +0.0582",
        "SE": "0.0130 / 0.0248",
        "P-value": "0.296 / 0.0344",
        "N (Clusters)": "540 tr. (15 id.)",
    },
])
# Insert PREDICTS Unstratified right after row 6 (index 6) and BioTIME BACI right after row 10 (sPlotOpen Pilot)
ed1_v12 = pd.concat(
    [ed1.iloc[:7], extra_ed1.iloc[:1], ed1.iloc[7:10], extra_ed1.iloc[1:], ed1.iloc[10:]],
    ignore_index=True,
)
ed1_v12.to_csv(TAB_DIR / "Extended_Data_Table_1_Empirical_Ledger_v1_2.csv", index=False)

# 2. Extended Data Table 2: Spatial Block-CV + Study/DB-Disjoint CV + M2a GloNAF-covered sensitivity
ed2 = pd.read_csv(P3_TAB / "Extended_Data_Table_2_Spatial_Block_CV.csv")
cv_h = pd.read_csv(RES_DIR / "h3_h4_study_disjoint_and_m2a_sensitivity.csv")
blk_lookup = ed2.drop_duplicates("model").set_index("model")[["n_blocks_2deg", "n_blocks_5deg"]].to_dict("index")

new_ed2_rows = []
for _, r in cv_h.iterrows():
    m_base = "M2a_plant_narrow_def" if r["model"] == "M2a_plant_narrow_def_excl134" else r["model"]
    sc = (
        "2deg_CV_GloNAF_covered"
        if r["model"] == "M2a_plant_narrow_def_excl134"
        else f"StudyDisjoint_CV ({int(r['n_groups'])} grps)"
    )
    new_ed2_rows.append({
        "model": m_base,
        "scope": sc,
        "n": int(r["n"]),
        "prevalence": round(float(r["prevalence"]), 6),
        "roc_auc": round(float(r["roc_auc"]), 6),
        "pr_auc": round(float(r["pr_auc"]), 6),
        "brier": round(float(r["brier"]), 6),
        "ece_10bin": round(float(r["ece_10bin"]), 6),
        "n_blocks_2deg": int(blk_lookup[m_base]["n_blocks_2deg"]),
        "n_blocks_5deg": int(blk_lookup[m_base]["n_blocks_5deg"]),
    })

# Interleave cleanly by model order
order_m = ["M1_alien10", "M2a_plant_narrow_def", "M2b_multi_narrow_def", "M3_turn_rapid"]
ed2_all = pd.concat([ed2, pd.DataFrame(new_ed2_rows)], ignore_index=True)
ed2_all["_mord"] = ed2_all["model"].map({m: i for i, m in enumerate(order_m)})
ed2_all = ed2_all.sort_values("_mord", kind="mergesort").drop(columns="_mord").reset_index(drop=True)
ed2_all.to_csv(TAB_DIR / "Extended_Data_Table_2_Spatial_Block_CV_v1_2.csv", index=False)

# 3. Extended Data Table 3 & 4: Exact km^2 conserved; rename verified_positive_spillover_km2 -> low_risk_green_km2
ed3 = pd.read_csv(P3_TAB / "Extended_Data_Table_3_Biome_Target3_Accounting.csv").rename(
    columns={"verified_positive_spillover_km2": "low_risk_green_km2"}
)
ed3.to_csv(TAB_DIR / "Extended_Data_Table_3_Biome_Target3_Accounting_v1_2.csv", index=False)

ed4 = pd.read_csv(P3_TAB / "Extended_Data_Table_4_Top20_Nations_Target3.csv").rename(
    columns={"verified_positive_spillover_km2": "low_risk_green_km2"}
)
ed4.to_csv(TAB_DIR / "Extended_Data_Table_4_Top20_Nations_Target3_v1_2.csv", index=False)

# 4. Extended Data Table 5: Methodological Hardening, Counterfactual Ablation & Sensitivity Ledger
h2 = diag["h2_repaired_unified_fold_strict_oof_aoa"]
rep = h2["global_perimeter_repaired_aoa"]
orig = h2["global_perimeter_orig_check"]
red = diag["h5_cross_verified_red_team_receipts"]["reduced_predictor_120_models"]
occ = diag["h5_cross_verified_red_team_receipts"]["predicts_narrow_occupancy_freeze"]

ed5_rows = [
    {
        "Diagnostic Domain": "Remote-sensing provenance",
        "Sensitivity Test": "Audit of all satellite and environmental predictor layers",
        "Primary Estimate": "Standard MODIS, EarthEnv, HFP & NTL layers",
        "Sensitivity / Counterfactual Result": "Zero learned satellite-embedding predictors used",
        "Implication": "Unaffected by post-2021 embedding sensor shifts",
    },
    {
        "Diagnostic Domain": "PREDICTS strict IUCN",
        "Sensitivity Test": "Date-provable vs class-specific strict IUCN (2–5 km)",
        "Primary Estimate": "Spec. −3.39 pp (P = 0.012); NDVI +0.043",
        "Sensitivity / Counterfactual Result": "Spec. −3.81 pp [−7.76, +0.15]; NDVI +0.008",
        "Implication": "Specialist deficit stable; NDVI partly undated",
    },
    {
        "Diagnostic Domain": "PREDICTS pair retention",
        "Sensitivity Test": "Unstratified 0–2 km pairs (all HFP pooled)",
        "Primary Estimate": "High HFP Spec. −0.0767 (P = 4.6e−8)",
        "Sensitivity / Counterfactual Result": "Unstratified Spec. −0.0438 (P = 0.027); BC −0.0157",
        "Implication": "Specialist loss holds before HFP split",
    },
    {
        "Diagnostic Domain": "BioTIME 2.0 BACI timing",
        "Sensitivity Test": "Unconditional & pre-2000 baseline HFP (desig. > 2000)",
        "Primary Estimate": "Any High 2020 HFP: −0.0399 (P = 0.042)",
        "Sensitivity / Counterfactual Result": "Any All −0.0333 (P = 0.042); Pre-2000 High −0.0411 (P = 0.0037)",
        "Implication": "Survives zero post-treatment conditioning",
    },
    {
        "Diagnostic Domain": "sPlotOpen flora hygiene",
        "Sensitivity Test": "Deduplication check & M2a excluding 134 uncovered plots",
        "Primary Estimate": "M2a 2° AUC = 0.8608 (n = 93,385)",
        "Sensitivity / Counterfactual Result": "4,187 plots deduped; M2a excl. 134 AUC = 0.8590",
        "Implication": "Species shares clean; M2a invariant (−0.0018)",
    },
    {
        "Diagnostic Domain": "Atlas dual denominators",
        "Sensitivity Test": "Both conditional shares inside validated AOA (12.43 M km²)",
        "Primary Estimate": "95.96% of high-risk edges appear green",
        "Sensitivity / Counterfactual Result": "18.91% of green AOA high-risk (95.00% bg. green)",
        "Implication": "Dual denominators separate masking from prevalence",
    },
    {
        "Diagnostic Domain": "Fixed-distance governance",
        "Sensitivity Test": "Strict Ia–II vs Multiple-Use within identical ring",
        "Primary Estimate": "Cross-ring 0–2 Strict vs 2–5 Multi: +9.93 pp",
        "Sensitivity / Counterfactual Result": "0–2 km: +6.82 pp (48.77 vs 41.95%); 2–5 km: +5.69 pp",
        "Implication": "Governance advantage holds at fixed distance",
    },
    {
        "Diagnostic Domain": "Reduced-predictor atlas",
        "Sensitivity Test": "120 models removing HFP, NTL, MODIS, land cover & crops",
        "Primary Estimate": "95.96% green|high; +9.93 pp strict-near",
        "Sensitivity / Counterfactual Result": "95.96% (+0.002 pp); +8.94 pp (−0.99 pp); AUC 0.70–0.88",
        "Implication": "Atlas robust to removing contemporary layers",
    },
    {
        "Diagnostic Domain": "Unified-fold strict AOA",
        "Sensitivity Test": "0/1,482 fold conflicts; fold-isolated scaling & mean dist.",
        "Primary Estimate": "DI ≤ 0.2351 (83.93% AOA; 2.23 M km²)",
        "Sensitivity / Counterfactual Result": f"DI ≤ {h2['repaired_di_thresh']:.4f} ({rep['in_aoa_pct']:.2f}% AOA; {rep['green_high_km2']/1e6:.2f} M; 95.93%)",
        "Implication": "Published cutoff conservative; shares shift ≤ 0.3 pp",
    },
    {
        "Diagnostic Domain": "Occupancy catalogue & CV",
        "Sensitivity Test": "Train-fold occupancy freeze & study/DB-disjoint CV",
        "Primary Estimate": "2° CV AUC: 0.881 / 0.861 / 0.770 / 0.699",
        "Sensitivity / Counterfactual Result": "25.75% freeze flip; Study CV: 0.651 / 0.731 / 0.776 / 0.428",
        "Implication": "M3 protocol-bound; 2-axis flora+multi = 4.49 M km²",
    },
]
ed5 = pd.DataFrame(ed5_rows)
ed5.to_csv(TAB_DIR / "Extended_Data_Table_5_Methodological_Robustness_v1_2.csv", index=False)

print("Built all 5 v1.2 Extended Data Tables:")
for p in sorted(TAB_DIR.glob("*.csv")):
    df = pd.read_csv(p)
    print(f"  {p.name}: {df.shape[0]} rows x {df.shape[1]} cols")
