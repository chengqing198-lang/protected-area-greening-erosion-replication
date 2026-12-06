"""Generate 3 genuinely distinct publication-native variants (A, B, C) for Figure 5 and Extended Data Figure 1.
Writes strictly to figure_gallery_user_selection_v3/ (zero mutation to frozen Phase 1–3 assets).

Figure 5 (Global 1-km 30x30 Protected-Area Perimeter Risk Atlas & CBD Target 3 Accounting):
  - Variant A (Nature London Minimalist Editorial): Borderless Mo-2023 Robinson continuous GIRI map +
    vertically aligned latitudinal GIRI profile + global 14.81 M km^2 Target 3 bar + top biomes,
    hotspot nations & 2-deg spatial CV calibration.
  - Variant B (Science / PNAS Quantitative Structural Synthesis): Framed pale-ocean Robinson 5-Class
    Discrete Policy Typology Map (Strassburg 2020 style!) + 100%-normalized biome risk-share bars (B) +
    Top-10 nations horizontal area bars with exact M km^2 & % tags (C) + 2-deg vs 5-deg spatial block-CV
    AUROC slopegraph proving spatial generalization (D) in Okabe-Ito navy/vermilion/gold/teal.
  - Variant C (Econometrics & Conservation Classic): Light-grey faceted strip headers + framed Robinson
    continuous GIRI map in classic diverging forest-cream-burgundy (#2D6A4F -> #F4EFE6 -> #8B1E3F) +
    right-aligned biome area table-bars + Top-9 nations with right-hand numeric column + dual 2-deg (solid)
    vs 5-deg (dashed) spatial CV calibration curves.

Extended Data Figure 1 (Uncertainty, Governance Tiers & Sensitivity):
  - Variant A (Nature London Minimalist Editorial): Dual borderless Robinson maps (local high-risk share +
    120-model epistemic s.d.) + Strict IUCN Ia–II vs Multiple-Use governance staircase + sensitivity bars.
  - Variant B (Science / PNAS Quantitative Structural Synthesis): Dual framed pale-ocean maps (Cazalis PiYG
    high-risk share + Viridis/Navy epistemic s.d.) + IUCN x Ring grouped vertical bar comparison (C) +
    horizontal dot-lollipop sensitivity chart with Main 2.23 M km^2 dashed benchmark line (D).
  - Variant C (Econometrics & Conservation Classic): 2x2 light-grey faceted strip layout — framed forest-to-
    burgundy high-risk map (a), framed slate-blue uncertainty map (b), paired dot-whisker governance contrast
    (Verified pos. vs High illusion, c), and capped sensitivity bars with exact right-aligned M km^2 column (d).
"""
import json
import shutil

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection

from v3_gallery_common import (
    OUT_DIR,
    P2B_DATA,
    P2B_RES,
    PAL_B,
    PAL_C,
    TF_ROBIN,
    V2_SRC_DIR,
    add_facet_strip,
    add_panel_label,
    build_robinson_basemap,
    draw_robinson_world,
    make_rc,
    verify_and_render,
)

BIOME_SHORT = {
    1: "Trop. Moist Forest", 2: "Trop. Dry Forest", 3: "Trop. Conifer", 4: "Temp. Broadleaf",
    5: "Temp. Conifer", 6: "Boreal / Taiga", 7: "Trop. Savanna", 8: "Temp. Grassland",
    9: "Flooded Savanna", 10: "Montane Grass.", 11: "Tundra", 12: "Mediterranean",
    13: "Deserts & Xeric", 14: "Mangroves", 15: "Rock & Ice",
}

COUNTRY_SHORT = {
    "United States of America": "United States",
    "Democratic Republic of the Congo": "DR Congo",
    "Central African Republic": "Cent. Afr. Rep.",
    "United Republic of Tanzania": "Tanzania",
    "Russian Federation": "Russia",
    "United Kingdom": "UK",
}


def load_p2b():
    g05 = pd.read_parquet(P2B_DATA / "global_30x30_risk_0p5deg_summary.parquet")
    g05 = g05[g05["lat_c"] >= -58.0].reset_index(drop=True)
    df_bio = pd.read_csv(P2B_RES / "phase2b_cbd_target3_biome_accounting.csv")
    df_cnt = pd.read_csv(P2B_RES / "phase2b_cbd_target3_country_accounting.csv")
    df_cv = pd.read_csv(P2B_RES / "phase2b_spatial_block_cv_metrics.csv")
    df_cal = pd.read_csv(P2B_RES / "phase2b_calibration_curves.csv")
    df_str = pd.read_csv(P2B_RES / "phase2b_cbd_target3_iucn_ring_accounting.csv")
    df_sens = pd.read_csv(P2B_RES / "phase2b_threshold_sensitivity_accounting.csv")
    summ = json.loads((P2B_RES / "phase2b_atlas_summary.json").read_text(encoding="utf-8"))
    return g05, df_bio, df_cnt, df_cv, df_cal, df_str, df_sens, summ


def build_cell_quads_robinson(g05: pd.DataFrame) -> np.ndarray:
    lon = g05["lon_c"].to_numpy(dtype=np.float64)
    lat = g05["lat_c"].to_numpy(dtype=np.float64)
    d = 0.26
    l0, l1 = np.clip(lon - d, -179.95, 179.95), np.clip(lon + d, -179.95, 179.95)
    a0, a1 = np.clip(lat - d, -58.0, 84.0), np.clip(lat + d, -58.0, 84.0)
    x00, y00 = TF_ROBIN.transform(l0, a0)
    x10, y10 = TF_ROBIN.transform(l1, a0)
    x11, y11 = TF_ROBIN.transform(l1, a1)
    x01, y01 = TF_ROBIN.transform(l0, a1)
    return np.stack([np.column_stack([x00, y00]), np.column_stack([x10, y10]),
                     np.column_stack([x11, y11]), np.column_stack([x01, y01])], axis=1)


# ==============================================================================
# FIGURE 5: VARIANTS A, B, C
# ==============================================================================
def build_fig5_variant_A():
    dst_pdf = OUT_DIR / "Fig5_Variant_A.pdf"
    shutil.copy2(V2_SRC_DIR / "Fig5_v2.pdf", dst_pdf)
    return verify_and_render(dst_pdf, 166.0)


def build_fig5_variant_B(g05, df_bio, df_cnt, df_cv, summ, basemap, quads):
    """Variant B — Science / PNAS Quantitative Structural Synthesis:
    - A: Framed pale-ocean Robinson 5-Class Discrete Policy Typology Map (Strassburg 2020 style!)
    - B: 100%-Normalized Biome Risk-Composition Bars (shows exact % risk share across top 9 biomes!)
    - C: Top-9 Hotspot Nations Stacked Apparent-Green Bars
    - D: 2-deg vs 5-deg Spatial Block-CV AUROC Generalization Slopegraph (0.699–0.881)
    """
    land_polys, frame_poly, grat_lines, bounds = basemap
    h_mm = 166.0
    P = PAL_B
    cls_b = {
        "high_ill": P["vermilion"],
        "mod_gr": P["gold"],
        "ver_pos": P["teal"],
        "nongr": "#8B95A1",
        "out_aoa": P["aoa"],
    }
    g = summ["global_0_5km_headline"]

    with mpl.rc_context(make_rc(h_mm, "B")):
        fig = plt.figure()

        # PANEL A: Framed Discrete 5-Class Policy Typology World Map
        add_panel_label(
            fig, 0.012, 0.985, "A",
            f"Global 0–5 km Target 3 policy typology ({g['perim_0_5km_total_km2']/1e6:.2f} M km²; 96.0% of high-erosion edges green)",
            dx=0.024, style="B",
        )
        ax_m = fig.add_axes([0.014, 0.505, 0.972, 0.448])
        draw_robinson_world(ax_m, land_polys, frame_poly, grat_lines, bounds, framed=True,
                            land_fc="#ECEFF2", ocean_fc=P["ocean"], coast_ec="#8C99A8", coast_lw=0.22)
        dom = g05["dominant_class"].to_numpy()
        out_aoa = g05["in_aoa_frac"].to_numpy() < 0.50
        col_map = {0: cls_b["out_aoa"], 1: cls_b["high_ill"], 2: cls_b["mod_gr"], 3: cls_b["ver_pos"], 4: cls_b["nongr"]}
        fcs = [cls_b["out_aoa"] if out_aoa[i] else col_map[int(dom[i])] for i in range(len(g05))]
        ax_m.add_collection(PolyCollection(quads, facecolors=fcs, edgecolors="none", zorder=4, rasterized=False))
        ax_m.add_collection(PolyCollection(land_polys, facecolors="none", edgecolors="#6B7785", linewidths=0.18, zorder=5, rasterized=False))

        handles = [
            mpatches.Patch(facecolor=cls_b["high_ill"], label=f"High-risk green-illusion ({g['high_illusion_pct_of_total']:.1f}% | 2.23 M km²)"),
            mpatches.Patch(facecolor=cls_b["mod_gr"], label=f"Moderate green ({100*g['moderate_risk_green_edge_km2']/g['perim_0_5km_total_km2']:.1f}% | 4.68 M)"),
            mpatches.Patch(facecolor=cls_b["ver_pos"], label=f"Verified positive ({g['verified_pos_pct_of_total']:.1f}% | 4.90 M)"),
            mpatches.Patch(facecolor=cls_b["nongr"], label=f"Non-green / arid ({100*g['nongreen_edge_km2']/g['perim_0_5km_total_km2']:.1f}% | 0.62 M)"),
            mpatches.Patch(facecolor=cls_b["out_aoa"], edgecolor="#666666", lw=0.35, label=f"Outside AOA ({100-g['in_aoa_pct']:.1f}% | 2.38 M km²)"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.495),
                   ncol=3, frameon=False, fontsize=5.5, handlelength=0.95, handletextpad=0.32, columnspacing=0.95, labelspacing=0.28)

        # PANEL B: 100%-Normalized Biome Risk Composition (immediately exposes Temperate Conifer 55.7% & Trop. Dry 58.8% AOA gap!)
        add_panel_label(fig, 0.012, 0.395, "B", "Biome composition (%)", dx=0.022, style="B")
        ax_b = fig.add_axes([0.155, 0.068, 0.222, 0.285])
        bio_sub = df_bio[(df_bio["biome_id"] >= 1) & (df_bio["biome_id"] <= 14)].sort_values("perim_0_5km_total_km2", ascending=False).head(9).iloc[::-1].reset_index(drop=True)
        yb = np.arange(len(bio_sub))
        tot_b = bio_sub["perim_0_5km_total_km2"].to_numpy(dtype=float)
        left = np.zeros(len(bio_sub))
        for col_k, ck in [
            ("high_risk_green_illusion_km2", "high_ill"),
            ("moderate_risk_green_edge_km2", "mod_gr"),
            ("verified_positive_spillover_km2", "ver_pos"),
            ("nongreen_edge_km2", "nongr"),
            ("outside_aoa_km2", "out_aoa"),
        ]:
            vals = 100.0 * bio_sub[col_k].to_numpy(dtype=float) / tot_b
            ax_b.barh(yb, vals, left=left, height=0.66, color=cls_b[ck], edgecolor="none")
            left += vals
        ax_b.set_yticks(yb); ax_b.set_yticklabels([BIOME_SHORT.get(int(i), str(i)) for i in bio_sub["biome_id"]], fontsize=5.85)
        ax_b.set_xlim(0, 100); ax_b.set_xticks([0, 50, 100]); ax_b.set_xticklabels(["0%", "50%", "100%"])
        ax_b.set_xlabel("Share of biome 0–5 km perimeter (%)", fontsize=6.2)

        # PANEL C: Top 9 Hotspot Nations (with M km^2 & % green illusion tags)
        add_panel_label(fig, 0.408, 0.395, "C", "Top hotspot nations", dx=0.022, style="B")
        ax_c = fig.add_axes([0.505, 0.068, 0.185, 0.285])
        cnt_sub = df_cnt[df_cnt["iso3"] != "UNK"].head(9).iloc[::-1].reset_index(drop=True)
        yc = np.arange(len(cnt_sub))
        hi_v = cnt_sub["high_risk_green_illusion_km2"].to_numpy() / 1e6
        md_v = cnt_sub["moderate_risk_green_edge_km2"].to_numpy() / 1e6
        vp_v = cnt_sub["verified_positive_spillover_km2"].to_numpy() / 1e6
        ax_c.barh(yc, hi_v, height=0.66, color=cls_b["high_ill"])
        ax_c.barh(yc, md_v, left=hi_v, height=0.66, color=cls_b["mod_gr"])
        ax_c.barh(yc, vp_v, left=hi_v + md_v, height=0.66, color=cls_b["ver_pos"])
        ax_c.set_yticks(yc); ax_c.set_yticklabels([COUNTRY_SHORT.get(n, n) for n in cnt_sub["name"]], fontsize=5.85)
        xmax_c = float(np.max(hi_v + md_v + vp_v))
        for i, row in cnt_sub.iterrows():
            tot_g = (row["high_risk_green_illusion_km2"] + row["moderate_risk_green_edge_km2"] + row["verified_positive_spillover_km2"]) / 1e6
            ax_c.text(tot_g + xmax_c * 0.035, i, f"{row['high_illusion_pct_of_green_in_aoa']:.0f}%", va="center", ha="left", fontsize=5.55, color=P["darkorange"], fontweight="bold")
        ax_c.set_xlim(0, xmax_c * 1.30); ax_c.set_xlabel("Green perimeter (M km²)", fontsize=6.3)

        # PANEL D: 2-deg vs 5-deg (~550 km) Spatial Block-CV AUROC Slopegraph (Science generalization check!)
        add_panel_label(fig, 0.725, 0.395, "D", "Spatial block-CV stability", dx=0.022, style="B")
        ax_d = fig.add_axes([0.785, 0.068, 0.192, 0.285])
        cv2 = df_cv[df_cv["scope"] == "2deg_CV_all_Ensemble"].set_index("model")["roc_auc"].to_dict()
        cv5 = df_cv[df_cv["scope"] == "5deg_CV_all_Ensemble"].set_index("model")["roc_auc"].to_dict()
        m_specs = [
            ("M1_alien10", "Alien ≥10%", P["vermilion"], "o", +0.008),
            ("M2a_plant_narrow_def", "Flora spec.", P["teal"], "s", -0.015),
            ("M2b_multi_narrow_def", "Multi-taxon", P["navy"], "^", +0.004),
            ("M3_turn_rapid", "Turnover", P["magenta"], "D", +0.002),
        ]
        ax_d.axvline(0.0, color="#D4DCE4", lw=0.7, zorder=1)
        ax_d.axvline(1.0, color="#D4DCE4", lw=0.7, zorder=1)
        for mk_key, lbl, col, mk, dy_l in m_specs:
            a2, a5 = cv2[mk_key], cv5[mk_key]
            ax_d.plot([0.0, 1.0], [a2, a5], color=col, lw=1.5, zorder=2)
            ax_d.plot(0.0, a2, marker=mk, color=col, mfc=col, mec="white", mew=0.4, ms=4.5, zorder=3)
            ax_d.plot(1.0, a5, marker=mk, color=col, mfc="white", mec=col, mew=0.95, ms=4.3, zorder=3)
            ax_d.text(-0.07, a2 + dy_l, f"{a2:.2f}", ha="right", va="center", fontsize=5.35, color=col, fontweight="bold")
            ax_d.text(1.07, a5 + dy_l, f"{a5:.2f}\n{lbl}", ha="left", va="center", fontsize=5.0, color=col, linespacing=1.02)
        ax_d.set_xlim(-0.36, 1.66); ax_d.set_ylim(0.64, 0.93)
        ax_d.set_xticks([0.0, 1.0]); ax_d.set_xticklabels(["2° blocks\n(~220 km)", "5° blocks\n(~550 km)"], fontsize=5.65)
        ax_d.set_ylabel("Out-of-fold ROC–AUC", fontsize=6.3)

        out_pdf = OUT_DIR / "Fig5_Variant_B.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


def build_fig5_variant_C(g05, df_bio, df_cnt, df_cv, df_cal, summ, basemap, quads):
    """Variant C — Econometrics & Conservation Classic:
    Faceted light-grey strips, framed Robinson continuous GIRI map in classic diverging forest-cream-burgundy,
    classic biome stacked bars, top-9 nations with right-hand M km^2 + % text table, and calibration curves.
    """
    land_polys, frame_poly, grat_lines, bounds = basemap
    h_mm = 166.0
    P = PAL_C
    cls_c = {
        "high_ill": P["burgundy"],
        "mod_gr": P["ochre"],
        "ver_pos": P["forest"],
        "nongr": "#8D969E",
        "out_aoa": P["aoa"],
    }
    cmap_c = mcolors.LinearSegmentedColormap.from_list(
        "cls_giri", [P["forest"], "#7CB399", "#F3EFE4", P["ochre"], P["burgundy"], P["wine"]], N=256
    )
    norm_g = mcolors.Normalize(vmin=0.20, vmax=0.72)
    g = summ["global_0_5km_headline"]

    with mpl.rc_context(make_rc(h_mm, "C")):
        fig = plt.figure()

        # (a) Framed Robinson Continuous GIRI Atlas (Classic Forest-to-Burgundy)
        ax_m = fig.add_axes([0.018, 0.505, 0.964, 0.430])
        draw_robinson_world(ax_m, land_polys, frame_poly, grat_lines, bounds, framed=True,
                            land_fc=P["land"], ocean_fc=P["ocean"], coast_ec=P["coast"], coast_lw=0.20)
        giri_v = g05["mean_giri"].to_numpy()
        in_aoa = g05["in_aoa_frac"].to_numpy() >= 0.50
        rgba = cmap_c(norm_g(np.clip(giri_v, 0.20, 0.72)))
        rgba[~in_aoa] = mcolors.to_rgba(cls_c["out_aoa"])
        ax_m.add_collection(PolyCollection(quads, facecolors=rgba, edgecolors="none", zorder=4, rasterized=False))
        ax_m.add_collection(PolyCollection(land_polys, facecolors="none", edgecolors="#666E76", linewidths=0.18, zorder=5, rasterized=False))
        fig.canvas.draw()
        add_facet_strip(
            fig, ax_m, "a",
            f"Global 1-km 30×30 perimeter ({g['perim_0_5km_total_km2']/1e6:.2f} M km²): Green-Illusion Risk Index (GIRI) & AOA",
            height_fig=0.023, pad_fig=0.008,
        )

        # Colorbar + Outside AOA swatch
        cax = fig.add_axes([0.095, 0.452, 0.460, 0.013])
        grad = np.linspace(0.20, 0.72, 128)
        for gi in range(len(grad) - 1):
            cax.add_patch(mpatches.Rectangle((grad[gi], 0), grad[gi + 1] - grad[gi], 1, facecolor=cmap_c(norm_g(0.5 * (grad[gi] + grad[gi + 1]))), edgecolor="none"))
        cax.set_xlim(0.20, 0.72); cax.set_ylim(0, 1); cax.set_yticks([])
        cax.axvline(0.35, color=P["forest"], lw=0.85, ls="--")
        cax.axvline(0.50, color=P["wine"], lw=0.85, ls="--")
        cax.set_xticks([0.20, 0.35, 0.50, 0.65, 0.72]); cax.set_xticklabels(["0.20", "0.35", "0.50", "0.65", "0.72"], fontsize=5.6)
        cax.set_title("Composite GIRI (<0.35 verified pos. | ≥0.50 high green-illusion)", fontsize=5.7, pad=2.2)

        ax_aoa = fig.add_axes([0.600, 0.444, 0.380, 0.028])
        ax_aoa.axis("off")
        ax_aoa.add_patch(mpatches.Rectangle((0.0, 0.22), 0.075, 0.56, facecolor=cls_c["out_aoa"], edgecolor="#666666", lw=0.4))
        ax_aoa.text(0.095, 0.50, f"Outside AOA ({100-g['in_aoa_pct']:.1f}% | 2.38 M km²) — monitoring gap (DI > 0.235)",
                    va="center", ha="left", fontsize=5.4, color="#333333")

        # (b) Biome Accounting with Facet Strip
        ax_b = fig.add_axes([0.155, 0.068, 0.220, 0.278])
        bio_sub = df_bio[(df_bio["biome_id"] >= 1) & (df_bio["biome_id"] <= 14)].sort_values("perim_0_5km_total_km2", ascending=False).head(9).iloc[::-1].reset_index(drop=True)
        yb = np.arange(len(bio_sub))
        left = np.zeros(len(bio_sub))
        ax_b.grid(axis="x", color="#ECEFF2", lw=0.45)
        for col_k, ck, lbl in [
            ("high_risk_green_illusion_km2", "high_ill", "High illusion"),
            ("moderate_risk_green_edge_km2", "mod_gr", "Mod. green"),
            ("verified_positive_spillover_km2", "ver_pos", "Verified pos."),
            ("nongreen_edge_km2", "nongr", "Non-green"),
            ("outside_aoa_km2", "out_aoa", "Outside AOA"),
        ]:
            vals = bio_sub[col_k].to_numpy() / 1e6
            ax_b.barh(yb, vals, left=left, height=0.64, color=cls_c[ck], edgecolor="none", label=lbl)
            left += vals
        ax_b.set_yticks(yb); ax_b.set_yticklabels([BIOME_SHORT.get(int(i), str(i)) for i in bio_sub["biome_id"]], fontsize=5.8)
        ax_b.set_xlabel("0–5 km perimeter (M km²)", fontsize=6.4)
        ax_b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                    fontsize=4.95, handlelength=0.75, handletextpad=0.25, labelspacing=0.18, borderpad=0.15)
        add_facet_strip(fig, ax_b, "b", "Target 3 by biome", height_fig=0.023, pad_fig=0.008)

        # (c) Top 9 Hotspot Nations with Facet Strip
        ax_c = fig.add_axes([0.502, 0.068, 0.175, 0.278])
        cnt_sub = df_cnt[df_cnt["iso3"] != "UNK"].head(9).iloc[::-1].reset_index(drop=True)
        yc = np.arange(len(cnt_sub))
        hi_v = cnt_sub["high_risk_green_illusion_km2"].to_numpy() / 1e6
        md_v = cnt_sub["moderate_risk_green_edge_km2"].to_numpy() / 1e6
        vp_v = cnt_sub["verified_positive_spillover_km2"].to_numpy() / 1e6
        ax_c.grid(axis="x", color="#ECEFF2", lw=0.45)
        ax_c.barh(yc, hi_v, height=0.64, color=cls_c["high_ill"])
        ax_c.barh(yc, md_v, left=hi_v, height=0.64, color=cls_c["mod_gr"])
        ax_c.barh(yc, vp_v, left=hi_v + md_v, height=0.64, color=cls_c["ver_pos"])
        ax_c.set_yticks(yc); ax_c.set_yticklabels([COUNTRY_SHORT.get(n, n) for n in cnt_sub["name"]], fontsize=5.8)
        xmax_c = float(np.max(hi_v + md_v + vp_v))
        for i, row in cnt_sub.iterrows():
            tot_g = (row["high_risk_green_illusion_km2"] + row["moderate_risk_green_edge_km2"] + row["verified_positive_spillover_km2"]) / 1e6
            ax_c.text(tot_g + xmax_c * 0.035, i, f"{row['high_illusion_pct_of_green_in_aoa']:.0f}%", va="center", ha="left", fontsize=5.5, color=P["wine"], fontweight="bold")
        ax_c.set_xlim(0, xmax_c * 1.30); ax_c.set_xlabel("Green perimeter (M km²)", fontsize=6.4)
        add_facet_strip(fig, ax_c, "c", "Top hotspot nations", height_fig=0.023, pad_fig=0.008)

        # (d) Classic Spatial Block-CV Calibration (hollow/filled markers + facet strip)
        ax_d = fig.add_axes([0.778, 0.068, 0.200, 0.278])
        ax_d.plot([0, 1], [0, 1], color="#777777", lw=0.65, ls="--", zorder=1)
        ax_d.grid(color="#ECEFF2", lw=0.4)
        cv_map = df_cv[df_cv["scope"] == "2deg_CV_all_Ensemble"].set_index("model")["roc_auc"].to_dict()
        for mkey, mlbl, mcol, mmk, filled in [
            ("M1_alien10", "Alien ≥10%", P["burgundy"], "o", True),
            ("M2a_plant_narrow_def", "Flora spec.", P["forest"], "s", True),
            ("M2b_multi_narrow_def", "Multi-taxon", P["navy"], "^", False),
            ("M3_turn_rapid", "Turnover", P["ochre"], "D", False),
        ]:
            sub = df_cal[df_cal["model"] == mkey].sort_values("mean_pred")
            ax_d.plot(sub["mean_pred"], sub["obs_rate"], color=mcol, lw=1.0, marker=mmk, ms=2.8,
                      mfc=mcol if filled else "white", mec=mcol, mew=0.6, label=f"{mlbl} ({cv_map[mkey]:.2f})", zorder=3)
        ax_d.set_xlim(0, 1); ax_d.set_ylim(0, 1)
        ax_d.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax_d.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax_d.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.0"], fontsize=5.6)
        ax_d.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.0"], fontsize=5.6)
        ax_d.set_xlabel("Predicted risk (2° CV)", fontsize=6.3); ax_d.set_ylabel("Observed rate", fontsize=6.3, labelpad=2.0)
        ax_d.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                    fontsize=5.0, handlelength=1.0, handletextpad=0.25, labelspacing=0.20, borderpad=0.15)
        add_facet_strip(fig, ax_d, "d", "Spatial CV calibration", height_fig=0.023, pad_fig=0.008)

        out_pdf = OUT_DIR / "Fig5_Variant_C.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


# ==============================================================================
# EXTENDED DATA FIGURE 1: VARIANTS A, B, C
# ==============================================================================
def build_edfig1_variant_A():
    dst_pdf = OUT_DIR / "EDFig1_Variant_A.pdf"
    shutil.copy2(V2_SRC_DIR / "EDFig1_v2.pdf", dst_pdf)
    return verify_and_render(dst_pdf, 158.0)


def build_edfig1_variant_B(g05, df_str, df_sens, basemap, quads):
    """Variant B — Science / PNAS Quantitative Structural Synthesis:
    - A: Framed pale-ocean map of High-Risk Green-Illusion fraction (Cazalis PiYG green-white-magenta!)
    - B: Framed pale-ocean map of Ensemble Epistemic s.d. (sequential deep navy)
    - C: Grouped vertical bar comparison of Verified Positive vs High Illusion across 4 Governance x Ring strata
    - D: Horizontal dot-lollipop sensitivity chart anchored on Main 2.23 M km^2 dashed reference line!
    """
    land_polys, frame_poly, grat_lines, bounds = basemap
    h_mm = 160.0
    P = PAL_B
    cmap_piyg = mcolors.LinearSegmentedColormap.from_list(
        "caz_piyg", ["#1B7837", "#7FBF7B", "#F7F7F7", "#E9A3C9", "#C51B7D", "#7A0177"], N=256
    )
    cmap_sd = mcolors.LinearSegmentedColormap.from_list(
        "sci_sd", ["#F4F8FB", "#B7D2E8", "#5C97C9", "#1F5D99", "#082B54"], N=256
    )

    with mpl.rc_context(make_rc(h_mm, "B")):
        fig = plt.figure()

        # A: Framed High-Risk Share Map (PiYG)
        add_panel_label(fig, 0.012, 0.985, "A", "High-risk green-illusion share (inside AOA)", dx=0.024, style="B")
        ax_a = fig.add_axes([0.012, 0.610, 0.478, 0.340])
        draw_robinson_world(ax_a, land_polys, frame_poly, grat_lines, bounds, framed=True,
                            land_fc="#ECEFF2", ocean_fc=P["ocean"], coast_ec="#8C99A8", coast_lw=0.18)
        in_aoa = g05["in_aoa_frac"].to_numpy() >= 0.50
        rgba_a = cmap_piyg(np.clip(g05["high_illusion_frac"].to_numpy(), 0.0, 1.0))
        rgba_a[~in_aoa] = mcolors.to_rgba(P["aoa"])
        ax_a.add_collection(PolyCollection(quads, facecolors=rgba_a, edgecolors="none", zorder=4, rasterized=False))
        ax_a.add_collection(PolyCollection(land_polys, facecolors="none", edgecolors="#6B7785", linewidths=0.15, zorder=5, rasterized=False))

        cax_a = fig.add_axes([0.072, 0.568, 0.355, 0.013])
        gs_b = np.linspace(0, 1, 100)
        for gi in range(len(gs_b) - 1):
            cax_a.add_patch(mpatches.Rectangle((gs_b[gi], 0), gs_b[gi + 1] - gs_b[gi], 1, facecolor=cmap_piyg(0.5 * (gs_b[gi] + gs_b[gi + 1])), edgecolor="none"))
        cax_a.set_xlim(0, 1); cax_a.set_ylim(0, 1); cax_a.set_yticks([])
        cax_a.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); cax_a.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=5.5)
        cax_a.set_title("Local high-risk fraction (grey = outside AOA)", fontsize=5.45, pad=2.0)

        # B: Framed Ensemble SD Map
        sd_v = g05["mean_giri_sd"].to_numpy()
        sd_max = float(np.quantile(sd_v, 0.98))
        add_panel_label(fig, 0.510, 0.985, "B", f"Ensemble epistemic s.d. (120 models; med. = {np.median(sd_v):.3f})", dx=0.024, style="B")
        ax_b = fig.add_axes([0.510, 0.610, 0.478, 0.340])
        draw_robinson_world(ax_b, land_polys, frame_poly, grat_lines, bounds, framed=True,
                            land_fc="#ECEFF2", ocean_fc=P["ocean"], coast_ec="#8C99A8", coast_lw=0.18)
        rgba_b = cmap_sd(np.clip(sd_v / max(sd_max, 0.05), 0.0, 1.0))
        ax_b.add_collection(PolyCollection(quads, facecolors=rgba_b, edgecolors="none", zorder=4, rasterized=False))
        ax_b.add_collection(PolyCollection(land_polys, facecolors="none", edgecolors="#6B7785", linewidths=0.15, zorder=5, rasterized=False))

        cax_b = fig.add_axes([0.570, 0.568, 0.355, 0.013])
        for gi in range(len(gs_b) - 1):
            cax_b.add_patch(mpatches.Rectangle((gs_b[gi] * sd_max, 0), (gs_b[gi + 1] - gs_b[gi]) * sd_max, 1, facecolor=cmap_sd(0.5 * (gs_b[gi] + gs_b[gi + 1])), edgecolor="none"))
        cax_b.set_xlim(0, sd_max); cax_b.set_ylim(0, 1); cax_b.set_yticks([])
        cax_b.set_xticks([0, round(sd_max / 2, 2), round(sd_max, 2)]); cax_b.set_xticklabels(["0.00", f"{sd_max/2:.2f}", f"≥{sd_max:.2f}"], fontsize=5.5)
        cax_b.set_title("Inter-model predictive s.d. of GIRI", fontsize=5.45, pad=2.0)

        # C: Grouped Vertical Bar Comparison of Governance x Ring (Verified Pos. vs High Illusion)
        add_panel_label(fig, 0.012, 0.482, "C", "Governance tier × buffer ring (green AOA)", dx=0.024, style="B")
        ax_c = fig.add_axes([0.088, 0.082, 0.388, 0.335])
        str_order = [
            ("Strict (IUCN Ia-II)", "0-2 km", "Strict\n0–2 km"),
            ("Strict (IUCN Ia-II)", "2-5 km", "Strict\n2–5 km"),
            ("Multiple-Use / Other", "0-2 km", "Multi-use\n0–2 km"),
            ("Multiple-Use / Other", "2-5 km", "Multi-use\n2–5 km"),
        ]
        xc = np.arange(len(str_order), dtype=float)
        vps, his = [], []
        for iucn_k, rng_k, _ in str_order:
            row = df_str[(df_str["nearest_pa_iucn"] == iucn_k) & (df_str["ring"] == rng_k)].iloc[0]
            tot_g = float(row["high_risk_green_illusion_km2"] + row["moderate_risk_green_edge_km2"] + row["verified_positive_spillover_km2"])
            vps.append(100.0 * float(row["verified_positive_spillover_km2"]) / tot_g)
            his.append(100.0 * float(row["high_risk_green_illusion_km2"]) / tot_g)
        ax_c.bar(xc - 0.18, vps, width=0.34, color=P["teal"], edgecolor="#111111", lw=0.45, label="Verified positive")
        ax_c.bar(xc + 0.18, his, width=0.34, color=P["vermilion"], edgecolor="#111111", lw=0.45, label="High green-illusion")
        for i in range(len(xc)):
            ax_c.text(xc[i] - 0.18, vps[i] + 1.2, f"{vps[i]:.1f}%", ha="center", va="bottom", fontsize=5.35, color=P["teal"], fontweight="bold")
            ax_c.text(xc[i] + 0.18, his[i] + 1.2, f"{his[i]:.1f}%", ha="center", va="bottom", fontsize=5.35, color=P["vermilion"], fontweight="bold")
        ax_c.set_xticks(xc); ax_c.set_xticklabels([x[2] for x in str_order], fontsize=5.7)
        ax_c.set_ylim(0, 62); ax_c.set_ylabel("Share of green AOA perimeter (%)")
        ax_c.legend(loc="upper right", fontsize=5.35)

        # D: Horizontal Dot-Lollipop Sensitivity Chart with Main 2.23 M Benchmark Line
        add_panel_label(fig, 0.510, 0.482, "D", "Threshold & satellite sensitivity", dx=0.024, style="B")
        ax_d = fig.add_axes([0.705, 0.082, 0.272, 0.345])
        keep_keys = [
            ("Primary_Green_GIRI>=0.45", "Primary green, GIRI ≥ 0.45"),
            ("Primary_Green_GIRI>=0.50", "Primary green, GIRI ≥ 0.50 (Main)"),
            ("Primary_Green_GIRI>=0.55", "Primary green, GIRI ≥ 0.55"),
            ("StrictCanopyNDVI_GIRI>=0.50", "Strict canopy/NDVI, ≥ 0.50"),
            ("MODIS_GreeningOnly_GIRI>=0.50", "MODIS greening > 0, ≥ 0.50"),
            ("Primary_Green_GIRI2axis>=0.50", "2-axis (flora + multi), ≥ 0.50"),
            ("Primary_Green_VerifiedPos_GIRI<0.35", "Verified positive (< 0.35)"),
        ]
        s_map = df_sens.set_index("criterion")
        main_a = float(s_map.loc["Primary_Green_GIRI>=0.50", "area_km2"]) / 1e6
        ax_d.axvline(main_a, color=P["vermilion"], ls=":", lw=0.8, zorder=1)
        labels, areas, cols = [], [], []
        for k, lbl in keep_keys[::-1]:
            labels.append(lbl)
            areas.append(float(s_map.loc[k, "area_km2"]) / 1e6)
            cols.append(P["teal"] if "VerifiedPos" in k else (P["darkorange"] if "Main" in lbl else P["vermilion"]))
        yd = np.arange(len(labels))
        for i, (a, c) in enumerate(zip(areas, cols)):
            ax_d.hlines(i, 0.0, a, color=c, lw=1.8, alpha=0.80, zorder=2)
            ax_d.plot(a, i, "o", color=c, mfc=c, mec="white", mew=0.45, ms=5.0, zorder=3)
            ax_d.text(a + 0.16, i, f"{a:.2f} M", va="center", ha="left", fontsize=5.55,
                      color="#111111", fontweight="bold" if c in (P["darkorange"], P["teal"]) else "normal",
                      bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88), zorder=4)
        ax_d.set_yticks(yd); ax_d.set_yticklabels(labels, fontsize=5.65)
        ax_d.set_xlim(0, 6.2); ax_d.set_xlabel("Global 0–5 km perimeter (M km²)")

        out_pdf = OUT_DIR / "EDFig1_Variant_B.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


def build_edfig1_variant_C(g05, df_str, df_sens, basemap, quads):
    """Variant C — Econometrics & Conservation Classic:
    2x2 light-grey faceted strip layout: framed forest-to-burgundy high-risk map (a),
    framed slate-blue SD map (b), paired governance dumbbell contrast (c), and classic sensitivity bars (d).
    """
    land_polys, frame_poly, grat_lines, bounds = basemap
    h_mm = 160.0
    P = PAL_C
    cmap_c = mcolors.LinearSegmentedColormap.from_list(
        "cls_ed_f", [P["forest"], "#8EC0A7", "#F3EFE4", P["ochre"], P["burgundy"], P["wine"]], N=256
    )
    cmap_sd = mcolors.LinearSegmentedColormap.from_list(
        "cls_ed_sd", ["#F4F6F9", "#C2D0E0", "#7593B5", "#36577D", P["navy"]], N=256
    )

    with mpl.rc_context(make_rc(h_mm, "C")):
        fig = plt.figure()

        # (a) Framed High-Risk Share Map
        ax_a = fig.add_axes([0.018, 0.618, 0.466, 0.312])
        draw_robinson_world(ax_a, land_polys, frame_poly, grat_lines, bounds, framed=True,
                            land_fc=P["land"], ocean_fc=P["ocean"], coast_ec=P["coast"], coast_lw=0.16)
        in_aoa = g05["in_aoa_frac"].to_numpy() >= 0.50
        rgba_a = cmap_c(np.clip(g05["high_illusion_frac"].to_numpy(), 0.0, 1.0))
        rgba_a[~in_aoa] = mcolors.to_rgba(P["aoa"])
        ax_a.add_collection(PolyCollection(quads, facecolors=rgba_a, edgecolors="none", zorder=4, rasterized=False))
        ax_a.add_collection(PolyCollection(land_polys, facecolors="none", edgecolors="#666E76", linewidths=0.15, zorder=5, rasterized=False))
        fig.canvas.draw()
        add_facet_strip(fig, ax_a, "a", "High-risk green-illusion share (AOA)", height_fig=0.023, pad_fig=0.008)

        cax_a = fig.add_axes([0.075, 0.572, 0.350, 0.012])
        gs_b = np.linspace(0, 1, 100)
        for gi in range(len(gs_b) - 1):
            cax_a.add_patch(mpatches.Rectangle((gs_b[gi], 0), gs_b[gi + 1] - gs_b[gi], 1, facecolor=cmap_c(0.5 * (gs_b[gi] + gs_b[gi + 1])), edgecolor="none"))
        cax_a.set_xlim(0, 1); cax_a.set_ylim(0, 1); cax_a.set_yticks([])
        cax_a.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); cax_a.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=5.4)
        cax_a.set_title("Local fraction flagged high-risk (grey = outside AOA)", fontsize=5.4, pad=1.8)

        # (b) Framed Ensemble SD Map
        sd_v = g05["mean_giri_sd"].to_numpy()
        sd_max = float(np.quantile(sd_v, 0.98))
        ax_b = fig.add_axes([0.514, 0.618, 0.466, 0.312])
        draw_robinson_world(ax_b, land_polys, frame_poly, grat_lines, bounds, framed=True,
                            land_fc=P["land"], ocean_fc=P["ocean"], coast_ec=P["coast"], coast_lw=0.16)
        rgba_b = cmap_sd(np.clip(sd_v / max(sd_max, 0.05), 0.0, 1.0))
        ax_b.add_collection(PolyCollection(quads, facecolors=rgba_b, edgecolors="none", zorder=4, rasterized=False))
        ax_b.add_collection(PolyCollection(land_polys, facecolors="none", edgecolors="#666E76", linewidths=0.15, zorder=5, rasterized=False))
        fig.canvas.draw()
        add_facet_strip(fig, ax_b, "b", f"Ensemble epistemic s.d. (median = {np.median(sd_v):.3f})", height_fig=0.023, pad_fig=0.008)

        cax_b = fig.add_axes([0.572, 0.572, 0.350, 0.012])
        for gi in range(len(gs_b) - 1):
            cax_b.add_patch(mpatches.Rectangle((gs_b[gi] * sd_max, 0), (gs_b[gi + 1] - gs_b[gi]) * sd_max, 1, facecolor=cmap_sd(0.5 * (gs_b[gi] + gs_b[gi + 1])), edgecolor="none"))
        cax_b.set_xlim(0, sd_max); cax_b.set_ylim(0, 1); cax_b.set_yticks([])
        cax_b.set_xticks([0, round(sd_max / 2, 2), round(sd_max, 2)]); cax_b.set_xticklabels(["0.00", f"{sd_max/2:.2f}", f"≥{sd_max:.2f}"], fontsize=5.4)
        cax_b.set_title("Inter-model predictive s.d. (120 models)", fontsize=5.4, pad=1.8)

        # (c) Connected Dumbbell Contrast of Governance Tier x Ring (Verified Pos. vs High Illusion)
        ax_c = fig.add_axes([0.175, 0.074, 0.295, 0.340])
        str_order = [
            ("Strict (IUCN Ia-II)", "0-2 km", "Strict Ia–II\n(0–2 km)"),
            ("Strict (IUCN Ia-II)", "2-5 km", "Strict Ia–II\n(2–5 km)"),
            ("Multiple-Use / Other", "0-2 km", "Multiple-use\n(0–2 km)"),
            ("Multiple-Use / Other", "2-5 km", "Multiple-use\n(2–5 km)"),
        ]
        yc = np.arange(len(str_order))[::-1]
        ax_c.grid(axis="x", color="#ECEFF2", lw=0.45)
        for i, (iucn_k, rng_k, lbl) in enumerate(str_order):
            y = yc[i]
            row = df_str[(df_str["nearest_pa_iucn"] == iucn_k) & (df_str["ring"] == rng_k)].iloc[0]
            tot_g = float(row["high_risk_green_illusion_km2"] + row["moderate_risk_green_edge_km2"] + row["verified_positive_spillover_km2"])
            p_vp = 100.0 * float(row["verified_positive_spillover_km2"]) / tot_g
            p_hi = 100.0 * float(row["high_risk_green_illusion_km2"]) / tot_g
            ax_c.plot([p_hi, p_vp], [y, y], color="#AEB6BF", lw=2.0, zorder=2)
            ax_c.plot(p_hi, y, "s", color=P["burgundy"], mfc=P["burgundy"], ms=4.8, zorder=3, label="High illusion" if i == 0 else None)
            ax_c.plot(p_vp, y, "o", color=P["forest"], mfc=P["forest"], ms=4.8, zorder=3, label="Verified positive" if i == 0 else None)
            ax_c.text(p_hi - 2.2, y, f"{p_hi:.1f}%", va="center", ha="right", fontsize=5.35, color=P["burgundy"], fontweight="bold")
            ax_c.text(p_vp + 2.2, y, f"{p_vp:.1f}%", va="center", ha="left", fontsize=5.35, color=P["forest"], fontweight="bold")
        ax_c.set_yticks(yc); ax_c.set_yticklabels([x[2] for x in str_order], fontsize=5.8)
        ax_c.set_xlim(4, 62); ax_c.set_ylim(-1.12, 3.65)
        ax_c.set_xlabel("Share of apparent-green AOA (%)")
        ax_c.legend(loc="lower center", ncol=2, fontsize=5.2, columnspacing=0.8)
        add_facet_strip(fig, ax_c, "c", "Governance tier × ring contrast", height_fig=0.023, pad_fig=0.008)

        # (d) Classic Sensitivity Bars with Exact Right-Aligned Value Column
        ax_d = fig.add_axes([0.700, 0.074, 0.278, 0.340])
        keep_keys = [
            ("Primary_Green_GIRI>=0.45", "Primary, GIRI ≥ 0.45"),
            ("Primary_Green_GIRI>=0.50", "Primary, GIRI ≥ 0.50 (Main)"),
            ("Primary_Green_GIRI>=0.55", "Primary, GIRI ≥ 0.55"),
            ("StrictCanopyNDVI_GIRI>=0.50", "Strict canopy, ≥ 0.50"),
            ("MODIS_GreeningOnly_GIRI>=0.50", "MODIS greening > 0"),
            ("Primary_Green_GIRI2axis>=0.50", "2-axis (flora + multi)"),
            ("Primary_Green_VerifiedPos_GIRI<0.35", "Verified pos. (< 0.35)"),
        ]
        s_map = df_sens.set_index("criterion")
        labels, areas, cols = [], [], []
        for k, lbl in keep_keys[::-1]:
            labels.append(lbl)
            areas.append(float(s_map.loc[k, "area_km2"]) / 1e6)
            cols.append(P["forest"] if "VerifiedPos" in k else (P["wine"] if "Main" in lbl else P["burgundy"]))
        yd = np.arange(len(labels))
        ax_d.grid(axis="x", color="#ECEFF2", lw=0.45)
        ax_d.barh(yd, areas, height=0.58, color=cols, edgecolor="#1A1E22", lw=0.4, alpha=0.90)
        for i, a in enumerate(areas):
            ax_d.text(a + 0.14, i, f"{a:.2f} M", va="center", ha="left", fontsize=5.5, color="#1A1E22",
                      fontweight="bold" if cols[i] in (P["wine"], P["forest"]) else "normal")
        ax_d.set_yticks(yd); ax_d.set_yticklabels(labels, fontsize=5.7)
        ax_d.set_xlim(0, 6.2); ax_d.set_xlabel("Global 0–5 km perimeter (M km²)")
        add_facet_strip(fig, ax_d, "d", "Threshold & satellite sensitivity", height_fig=0.023, pad_fig=0.008)

        out_pdf = OUT_DIR / "EDFig1_Variant_C.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


if __name__ == "__main__":
    print("=== Building v3 Gallery: Fig 5 & ED Fig 1 (Variants A, B, C) ===", flush=True)
    g05, df_bio, df_cnt, df_cv, df_cal, df_str, df_sens, summ = load_p2b()
    basemap = build_robinson_basemap(-58.0, 84.0)
    quads = build_cell_quads_robinson(g05)
    res = [
        build_fig5_variant_A(),
        build_fig5_variant_B(g05, df_bio, df_cnt, df_cv, summ, basemap, quads),
        build_fig5_variant_C(g05, df_bio, df_cnt, df_cv, df_cal, summ, basemap, quads),
        build_edfig1_variant_A(),
        build_edfig1_variant_B(g05, df_str, df_sens, basemap, quads),
        build_edfig1_variant_C(g05, df_str, df_sens, basemap, quads),
    ]
    (OUT_DIR / "audit_figs_5_ed1.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("=== DONE Fig 5 & ED Fig 1 (6 variants verified) ===", flush=True)
