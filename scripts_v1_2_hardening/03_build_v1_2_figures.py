"""Build Line 9 v1.2 Hardened 6-Figure Suite under v1_2_nature_hardened_patch/figures/.

Preserves 100% of the user's locked figure suite (Fig1: B, Fig2: A, Fig3: A, Fig4: A, Fig5: A, ED1: C)
and high-contrast ocean/land cartography (#DCE8F2 sea-blue, #F4F2EC warm-ivory land, crisp charcoal coastlines,
indigo-violet epistemic SD scale), while implementing the P0-2 methodological hardening labels on Fig5 & EDFig1:
  - Replace causal 'Verified positive' / 'Verified pos.' labels with 'Low-risk green' / 'low erosion' (GIRI < 0.35)
  - Display BOTH conditional denominators on Fig5 middle partition bar:
      96.0% of high-risk AOA edges appear green AND 18.9% of apparent-green AOA edges carry high predicted erosion risk
  - Strictly read-only on all frozen Phase 1/2A/2B/3 v1.0.0 and v3_Locked v1.1.0 files!
"""
import os
import json
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection

P9 = Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1])
GAL = P9 / "figure_gallery_user_selection_v3"
LOCK_DIR = GAL / "final_locked_v3"
OUT_DIR = P9 / "v1_2_nature_hardened_patch" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(GAL))
from v3_gallery_common import (
    PAL_A,
    PAL_C,
    TF_ROBIN,
    add_facet_strip,
    add_panel_label,
    build_robinson_basemap,
    make_rc,
    verify_and_render,
)
from build_v3_figs_5_ed1 import BIOME_SHORT, COUNTRY_SHORT, build_cell_quads_robinson, load_p2b
from build_locked_v3_cartography import (
    AOA_SLATE,
    compute_latitudinal_profile,
    draw_crisp_robinson_base,
    overlay_crisp_coastlines,
)


def build_fig5_v1_2(g05, df_bio, df_cnt, df_cv, df_cal, summ, basemap, quads):
    land_polys, frame_poly, grat_lines, bounds = basemap
    h_mm = 166.0
    P = PAL_A
    COL_CLS = {
        "high_ill": "#B83B2E",
        "mod_gr": "#E0A458",
        "low_gr": "#1B786E",
        "nongr": "#8E9AA6",
        "out_aoa": AOA_SLATE,
    }
    cmap_giri = mcolors.LinearSegmentedColormap.from_list(
        "nature_giri", ["#14665E", "#5CA99C", "#EFE6CE", "#E39552", "#B83B2E", "#731722"], N=256
    )
    norm_giri = mcolors.Normalize(vmin=0.20, vmax=0.72)
    lat_prof = compute_latitudinal_profile(g05)
    g = summ["global_0_5km_headline"]

    with mpl.rc_context(make_rc(h_mm, "A")):
        fig = plt.figure()

        # Panel a: Framed Sea-Blue Robinson World Atlas with Warm-Ivory Land & Sharp Coastlines ON TOP
        add_panel_label(
            fig, 0.012, 0.985, "a",
            f"Global 1-km 30×30 perimeter (0–5 km; {g['perim_0_5km_total_km2']/1e6:.2f} M km²): Green-Illusion Risk Index (GIRI)",
            dx=0.022, style="A",
        )
        ax_map = fig.add_axes([0.008, 0.545, 0.734, 0.397])
        draw_crisp_robinson_base(ax_map, land_polys, frame_poly, grat_lines, bounds, coast_lw=0.40)

        giri_vals = g05["mean_giri"].to_numpy()
        in_aoa_m = g05["in_aoa_frac"].to_numpy() >= 0.50
        rgba = cmap_giri(norm_giri(np.clip(giri_vals, 0.20, 0.72)))
        rgba[~in_aoa_m] = mcolors.to_rgba(AOA_SLATE)
        ax_map.add_collection(PolyCollection(quads, facecolors=rgba, edgecolors="none", zorder=4, rasterized=False))
        overlay_crisp_coastlines(ax_map, land_polys, frame_poly, coast_lw=0.40)

        fig.canvas.draw()
        map_pos = ax_map.get_position()

        # Panel b: Vertically Locked Latitudinal GIRI Profile
        add_panel_label(fig, 0.768, 0.985, "b", "Latitudinal profile", dx=0.022, style="A")
        ax_lat = fig.add_axes([0.798, map_pos.y0, 0.180, map_pos.height])
        ax_lat.axvline(0.35, color=P["teal"], ls="--", lw=0.65, zorder=1)
        ax_lat.axvline(0.50, color=P["darkred"], ls="--", lw=0.65, zorder=1)
        ax_lat.axvspan(0.50, 0.68, color="#FDF3F2", zorder=0)
        ax_lat.axvspan(0.08, 0.35, color="#EFF6F5", zorder=0)
        ax_lat.fill_betweenx(lat_prof["y_rob"], lat_prof["q25"], lat_prof["q75"], color=P["crimson"], alpha=0.18, lw=0, zorder=2)
        ax_lat.plot(lat_prof["mean"], lat_prof["y_rob"], color=P["darkred"], lw=1.25, zorder=3)

        ymin_m, ymax_m = ax_map.get_ylim()
        ax_lat.set_ylim(ymin_m, ymax_m)
        tick_lats = [-40, -20, 0, 20, 40, 60]
        _, tick_ys = TF_ROBIN.transform(np.zeros(len(tick_lats)), np.array(tick_lats, dtype=float))
        ax_lat.set_yticks(tick_ys)
        ax_lat.set_yticklabels(["40°S", "20°S", "0°", "20°N", "40°N", "60°N"], fontsize=5.6)
        ax_lat.set_xlim(0.08, 0.68)
        ax_lat.set_xticks([0.15, 0.35, 0.50, 0.65])
        ax_lat.set_xticklabels(["0.15", "0.35", "0.50", "0.65"], fontsize=5.6)
        ax_lat.set_xlabel("GIRI (mean, IQR)", fontsize=6.2, labelpad=2.0)
        _, y_eq = TF_ROBIN.transform(0.0, 0.0)
        ax_lat.axhline(y_eq, color="#BBBBBB", ls=":", lw=0.45, zorder=1)
        ax_lat.text(0.515, TF_ROBIN.transform(0.0, 56.0)[1], "Temperate\npeak", fontsize=5.0, color=P["darkred"], ha="left", va="center", style="italic", linespacing=1.05)
        ax_lat.annotate(
            "Tropical\ntrough",
            xy=(0.14, TF_ROBIN.transform(0.0, 0.0)[1]),
            xytext=(0.37, TF_ROBIN.transform(0.0, 2.0)[1]),
            fontsize=5.0, color=P["teal"], ha="left", va="center", style="italic", linespacing=1.05,
            arrowprops=dict(arrowstyle="->", color=P["teal"], lw=0.55),
        )

        # Middle Band: Hardened Non-Causal Colorbar + Dual-Denominator Target 3 Partition Bar
        cax = fig.add_axes([0.025, 0.458, 0.330, 0.013])
        grad = np.linspace(0.20, 0.72, 128)
        for gi in range(len(grad) - 1):
            cax.add_patch(mpatches.Rectangle(
                (grad[gi], 0.0), grad[gi + 1] - grad[gi], 1.0,
                facecolor=cmap_giri(norm_giri(0.5 * (grad[gi] + grad[gi + 1]))), edgecolor="none"
            ))
        cax.set_xlim(0.20, 0.72); cax.set_ylim(0.0, 1.0); cax.set_yticks([])
        cax.axvline(0.35, color="#14665E", lw=0.85, ls="--")
        cax.axvline(0.50, color="#731722", lw=0.85, ls="--")
        cax.set_xticks([0.20, 0.35, 0.50, 0.65, 0.72])
        cax.set_xticklabels(["0.20", "0.35", "0.50", "0.65", "0.72"], fontsize=5.7)
        cax.tick_params(length=2.0, width=0.45, pad=1.3)
        for sp in cax.spines.values():
            sp.set_linewidth(0.45); sp.set_color("#444444")
        cax.set_title("Composite GIRI (<0.35 low erosion | ≥0.50 high risk)", fontsize=5.75, pad=2.5, color="#222222")

        ax_bar = fig.add_axes([0.415, 0.458, 0.563, 0.016])
        tot = float(g["perim_0_5km_total_km2"])
        segs = [
            (g["high_risk_green_illusion_km2"] / tot, COL_CLS["high_ill"]),
            (g["moderate_risk_green_edge_km2"] / tot, COL_CLS["mod_gr"]),
            (g["verified_positive_spillover_km2"] / tot, COL_CLS["low_gr"]),
            (g["nongreen_edge_km2"] / tot, COL_CLS["nongr"]),
            (g["outside_aoa_km2"] / tot, COL_CLS["out_aoa"]),
        ]
        xcur = 0.0
        for frac, col in segs:
            ax_bar.add_patch(mpatches.Rectangle((xcur, 0.0), frac, 1.0, facecolor=col, edgecolor="white", lw=0.5))
            if frac >= 0.14:
                tc = "white" if col in (COL_CLS["high_ill"], COL_CLS["low_gr"]) else "#222222"
                ax_bar.text(xcur + 0.5 * frac, 0.5, f"{100*frac:.1f}%", ha="center", va="center", fontsize=5.2, fontweight="bold", color=tc)
            xcur += frac
        ax_bar.set_xlim(0.0, 1.0); ax_bar.set_ylim(0.0, 1.0); ax_bar.axis("off")
        ax_bar.set_title(
            "Target 3 (14.81 M km²): 96.0% of high-risk AOA green | 18.9% of green high-risk",
            fontsize=5.35, pad=2.5, loc="left", color="#222222",
        )

        key_items = [
            (COL_CLS["high_ill"], "High-risk green (2.23 M)"),
            (COL_CLS["mod_gr"], "Mod. green (4.68 M)"),
            (COL_CLS["low_gr"], "Low-risk green (4.90 M)"),
            (COL_CLS["nongr"], "Non-green (0.62 M)"),
            (COL_CLS["out_aoa"], "Outside AOA (2.38 M km²)"),
        ]
        fig.legend(
            handles=[mpatches.Patch(facecolor=c, edgecolor="none", label=l) for c, l in key_items],
            loc="upper left", bbox_to_anchor=(0.408, 0.453), ncol=3, frameon=False,
            fontsize=5.05, handlelength=0.85, handletextpad=0.25, columnspacing=0.55, labelspacing=0.18,
        )

        # Bottom Row: Panels c, d, e
        add_panel_label(fig, 0.012, 0.376, "c", "Target 3 by biome", dx=0.022, style="A")
        ax_c = fig.add_axes([0.155, 0.068, 0.222, 0.275])
        bio_sub = df_bio[(df_bio["biome_id"] >= 1) & (df_bio["biome_id"] <= 14)].sort_values("perim_0_5km_total_km2", ascending=False).head(9).iloc[::-1].reset_index(drop=True)
        yc_b = np.arange(len(bio_sub)); left = np.zeros(len(bio_sub))
        for col_k, ck in [
            ("high_risk_green_illusion_km2", "high_ill"),
            ("moderate_risk_green_edge_km2", "mod_gr"),
            ("verified_positive_spillover_km2", "low_gr"),
            ("nongreen_edge_km2", "nongr"),
            ("outside_aoa_km2", "out_aoa"),
        ]:
            vals = bio_sub[col_k].to_numpy() / 1e6
            ax_c.barh(yc_b, vals, left=left, height=0.66, color=COL_CLS[ck], edgecolor="none")
            left += vals
        ax_c.set_yticks(yc_b); ax_c.set_yticklabels([BIOME_SHORT.get(int(i), str(i)) for i in bio_sub["biome_id"]], fontsize=5.95)
        ax_c.set_xlabel("0–5 km perimeter (M km²)", fontsize=6.6); ax_c.set_xticks([0, 1, 2, 3])

        add_panel_label(fig, 0.408, 0.376, "d", "Top hotspot nations", dx=0.022, style="A")
        ax_d = fig.add_axes([0.502, 0.068, 0.175, 0.275])
        cnt_sub = df_cnt[df_cnt["iso3"] != "UNK"].head(9).iloc[::-1].reset_index(drop=True)
        yd_c = np.arange(len(cnt_sub))
        hi_v = cnt_sub["high_risk_green_illusion_km2"].to_numpy() / 1e6
        md_v = cnt_sub["moderate_risk_green_edge_km2"].to_numpy() / 1e6
        lw_v = cnt_sub["verified_positive_spillover_km2"].to_numpy() / 1e6
        ax_d.barh(yd_c, hi_v, height=0.66, color=COL_CLS["high_ill"])
        ax_d.barh(yd_c, md_v, left=hi_v, height=0.66, color=COL_CLS["mod_gr"])
        ax_d.barh(yd_c, lw_v, left=hi_v + md_v, height=0.66, color=COL_CLS["low_gr"])
        ax_d.set_yticks(yd_c); ax_d.set_yticklabels([COUNTRY_SHORT.get(n, n) for n in cnt_sub["name"]], fontsize=5.95)
        ax_d.set_xlabel("Green perimeter (M km²)", fontsize=6.6)
        xmax_d = float(np.max(hi_v + md_v + lw_v))
        for i, row in cnt_sub.iterrows():
            tot_g = (row["high_risk_green_illusion_km2"] + row["moderate_risk_green_edge_km2"] + row["verified_positive_spillover_km2"]) / 1e6
            ax_d.text(tot_g + xmax_d * 0.035, i, f"{row['high_illusion_pct_of_green_in_aoa']:.0f}%", va="center", ha="left", fontsize=5.6, color=P["darkred"], fontweight="bold")
        ax_d.set_xlim(0, xmax_d * 1.30)

        add_panel_label(fig, 0.720, 0.376, "e", "Spatial CV calibration", dx=0.022, style="A")
        ax_e = fig.add_axes([0.780, 0.068, 0.198, 0.275])
        ax_e.plot([0, 1], [0, 1], color="#888888", lw=0.65, ls="--", zorder=1)
        cv_map = df_cv[df_cv["scope"] == "2deg_CV_all_Ensemble"].set_index("model")["roc_auc"].to_dict()
        for mkey, mlbl, mcol, mmk in [
            ("M1_alien10", "Alien ≥10%", P["crimson"], "o"),
            ("M2a_plant_narrow_def", "Flora spec.", P["teal"], "s"),
            ("M2b_multi_narrow_def", "Multi-taxon", P["blue"], "^"),
            ("M3_turn_rapid", "Turnover", P["plum"], "D"),
        ]:
            sub = df_cal[df_cal["model"] == mkey].sort_values("mean_pred")
            ax_e.plot(sub["mean_pred"], sub["obs_rate"], color=mcol, lw=1.05, marker=mmk, ms=2.6, mew=0.35, mec="white",
                      label=f"{mlbl} ({cv_map[mkey]:.2f})", zorder=3)
        ax_e.set_xlim(0.0, 1.0); ax_e.set_ylim(0.0, 1.0)
        ax_e.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax_e.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax_e.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.0"], fontsize=5.8)
        ax_e.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.0"], fontsize=5.8)
        ax_e.set_xlabel("Predicted risk (2° Block-CV)", fontsize=6.5)
        ax_e.set_ylabel("Observed event rate", fontsize=6.5, labelpad=2.0)
        ax_e.legend(
            loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
            fontsize=5.2, handlelength=1.05, handletextpad=0.28, labelspacing=0.22, borderpad=0.18,
            title="Model (AUROC)", title_fontsize=5.35,
        )

        out_pdf = OUT_DIR / "Fig5.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


def build_edfig1_v1_2(g05, df_str, df_sens, basemap, quads):
    land_polys, frame_poly, grat_lines, bounds = basemap
    h_mm = 160.0
    P = PAL_C
    cmap_c = mcolors.LinearSegmentedColormap.from_list(
        "cls_ed_f", [P["forest"], "#8EC0A7", "#F3EFE4", P["ochre"], P["burgundy"], P["wine"]], N=256
    )
    cmap_sd = mcolors.LinearSegmentedColormap.from_list(
        "cls_ed_sd_indigo", ["#F5F2F8", "#CEC2E0", "#8D7AB3", "#4F3D82", "#201748"], N=256
    )

    with mpl.rc_context(make_rc(h_mm, "C")):
        fig = plt.figure()

        # (a) Framed High-Contrast High-Risk Share Map
        ax_a = fig.add_axes([0.018, 0.618, 0.466, 0.312])
        draw_crisp_robinson_base(ax_a, land_polys, frame_poly, grat_lines, bounds, coast_lw=0.38)
        in_aoa = g05["in_aoa_frac"].to_numpy() >= 0.50
        rgba_a = cmap_c(np.clip(g05["high_illusion_frac"].to_numpy(), 0.0, 1.0))
        rgba_a[~in_aoa] = mcolors.to_rgba(AOA_SLATE)
        ax_a.add_collection(PolyCollection(quads, facecolors=rgba_a, edgecolors="none", zorder=4, rasterized=False))
        overlay_crisp_coastlines(ax_a, land_polys, frame_poly, coast_lw=0.38)
        fig.canvas.draw()
        add_facet_strip(fig, ax_a, "a", "High-risk green-illusion share (AOA)", height_fig=0.023, pad_fig=0.008)

        cax_a = fig.add_axes([0.075, 0.572, 0.350, 0.012])
        gs_b = np.linspace(0, 1, 100)
        for gi in range(len(gs_b) - 1):
            cax_a.add_patch(mpatches.Rectangle((gs_b[gi], 0), gs_b[gi + 1] - gs_b[gi], 1, facecolor=cmap_c(0.5 * (gs_b[gi] + gs_b[gi + 1])), edgecolor="none"))
        cax_a.set_xlim(0, 1); cax_a.set_ylim(0, 1); cax_a.set_yticks([])
        cax_a.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); cax_a.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=5.4)
        cax_a.set_title("Local fraction flagged high-risk (grey = outside AOA)", fontsize=5.4, pad=1.8)

        # (b) Framed High-Contrast Ensemble Epistemic s.d. Map
        sd_v = g05["mean_giri_sd"].to_numpy()
        sd_max = float(np.quantile(sd_v, 0.98))
        ax_b = fig.add_axes([0.514, 0.618, 0.466, 0.312])
        draw_crisp_robinson_base(ax_b, land_polys, frame_poly, grat_lines, bounds, coast_lw=0.38)
        rgba_b = cmap_sd(np.clip(sd_v / max(sd_max, 0.05), 0.0, 1.0))
        ax_b.add_collection(PolyCollection(quads, facecolors=rgba_b, edgecolors="none", zorder=4, rasterized=False))
        overlay_crisp_coastlines(ax_b, land_polys, frame_poly, coast_lw=0.38)
        fig.canvas.draw()
        add_facet_strip(fig, ax_b, "b", f"Ensemble epistemic s.d. (median = {np.median(sd_v):.3f})", height_fig=0.023, pad_fig=0.008)

        cax_b = fig.add_axes([0.572, 0.572, 0.350, 0.012])
        for gi in range(len(gs_b) - 1):
            cax_b.add_patch(mpatches.Rectangle((gs_b[gi] * sd_max, 0), (gs_b[gi + 1] - gs_b[gi]) * sd_max, 1, facecolor=cmap_sd(0.5 * (gs_b[gi] + gs_b[gi + 1])), edgecolor="none"))
        cax_b.set_xlim(0, sd_max); cax_b.set_ylim(0, 1); cax_b.set_yticks([])
        cax_b.set_xticks([0, round(sd_max / 2, 2), round(sd_max, 2)]); cax_b.set_xticklabels(["0.00", f"{sd_max/2:.2f}", f"≥{sd_max:.2f}"], fontsize=5.4)
        cax_b.set_title("Inter-model predictive s.d. (120 models)", fontsize=5.4, pad=1.8)

        # (c) Connected Dumbbell Contrast of Governance Tier x Ring (Non-Causal Labels!)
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
            p_low = 100.0 * float(row["verified_positive_spillover_km2"]) / tot_g
            p_hi = 100.0 * float(row["high_risk_green_illusion_km2"]) / tot_g
            ax_c.plot([p_hi, p_low], [y, y], color="#AEB6BF", lw=2.0, zorder=2)
            ax_c.plot(p_hi, y, "s", color=P["burgundy"], mfc=P["burgundy"], ms=4.8, zorder=3, label="High-risk green" if i == 0 else None)
            ax_c.plot(p_low, y, "o", color=P["forest"], mfc=P["forest"], ms=4.8, zorder=3, label="Low-risk green" if i == 0 else None)
            ax_c.text(p_hi - 2.2, y, f"{p_hi:.1f}%", va="center", ha="right", fontsize=5.35, color=P["burgundy"], fontweight="bold")
            ax_c.text(p_low + 2.2, y, f"{p_low:.1f}%", va="center", ha="left", fontsize=5.35, color=P["forest"], fontweight="bold")
        ax_c.set_yticks(yc); ax_c.set_yticklabels([x[2] for x in str_order], fontsize=5.8)
        ax_c.set_xlim(4, 62); ax_c.set_ylim(-1.12, 3.65)
        ax_c.set_xlabel("Share of apparent-green AOA (%)")
        ax_c.legend(loc="lower center", ncol=2, fontsize=5.2, columnspacing=0.8)
        add_facet_strip(fig, ax_c, "c", "Governance tier × ring contrast", height_fig=0.023, pad_fig=0.008)

        # (d) Classic Sensitivity Bars (Non-Causal Labels!)
        ax_d = fig.add_axes([0.700, 0.074, 0.278, 0.340])
        keep_keys = [
            ("Primary_Green_GIRI>=0.45", "Primary, GIRI ≥ 0.45"),
            ("Primary_Green_GIRI>=0.50", "Primary, GIRI ≥ 0.50 (Main)"),
            ("Primary_Green_GIRI>=0.55", "Primary, GIRI ≥ 0.55"),
            ("StrictCanopyNDVI_GIRI>=0.50", "Strict canopy, ≥ 0.50"),
            ("MODIS_GreeningOnly_GIRI>=0.50", "MODIS greening > 0"),
            ("Primary_Green_GIRI2axis>=0.50", "2-axis (flora + multi)"),
            ("Primary_Green_VerifiedPos_GIRI<0.35", "Low-risk green (< 0.35)"),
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

        out_pdf = OUT_DIR / "EDFig1.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


if __name__ == "__main__":
    print("=== Building v1.2 Hardened Figure Suite ===", flush=True)
    # Copy untouched locked Fig1–Fig4 (already 100% verified with high-contrast cartography!)
    for stem in ["Fig1", "Fig2", "Fig3", "Fig4"]:
        shutil.copy2(LOCK_DIR / f"{stem}_Locked_v3.pdf", OUT_DIR / f"{stem}.pdf")
        shutil.copy2(LOCK_DIR / f"{stem}_Locked_v3.png", OUT_DIR / f"{stem}.png")
        print(f"  Copied locked {stem}.pdf/.png", flush=True)

    basemap = build_robinson_basemap(-58.0, 84.0)
    g05, df_bio, df_cnt, df_cv, df_cal, df_str, df_sens, summ = load_p2b()
    quads = build_cell_quads_robinson(g05)

    out = [
        build_fig5_v1_2(g05, df_bio, df_cnt, df_cv, df_cal, summ, basemap, quads),
        build_edfig1_v1_2(g05, df_str, df_sens, basemap, quads),
    ]
    (OUT_DIR / "V1_2_UPDATED_FIGURES_AUDIT.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
