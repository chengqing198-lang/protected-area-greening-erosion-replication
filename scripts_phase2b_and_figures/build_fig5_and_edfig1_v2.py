"""Build Nature Art Department v2 Figure 5 & Extended Data Figure 1 (100% frozen Phase 2B data, Arial, 0 bitmaps).

Figure 5 (159.2 x 166.0 mm): Global 1-km 30x30 Protected-Area Risk Atlas & CBD Target 3 (5 panels a–e)
  - a: Borderless Mo-2023-style Robinson World Map of Composite GIRI + outside-AOA mask (14.81 M km^2)
  - b: Vertically locked Latitudinal GIRI Profile (-58 to +84 deg, weighted mean + IQR ribbon; Mo 2023 Fig. 2 style)
       + integrated single-bar Global Target 3 partition strip highlighting 96.0% cryptic masking
  - c: Top 9 RESOLVE terrestrial biomes CBD Target 3 equal-area accounting
  - d: Top 9 hotspot nations apparent-green perimeter area & % high green-illusion
  - e: 2-deg spatial block-CV calibration & ROC-AUC across all 4 risk models (120 ensemble models)

Extended Data Fig. 1 (159.2 x 162.0 mm): Uncertainty, Governance & Sensitivity (4 panels a–d)
  - a: Borderless Robinson map of local High-Risk Green-Illusion fraction inside AOA
  - b: Borderless Robinson map of 120-model ensemble epistemic uncertainty (predictive s.d.)
  - c: Strict IUCN Ia–II vs Multiple-Use governance & buffer-ring Target 3 accounting (+9.9 pp governance gain)
  - d: Threshold & satellite-criterion sensitivity sweep (1.31–4.49 M km^2)
"""
import json

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection

from nature_art_style import (
    C_AMBER,
    C_AOA,
    C_BLUE,
    C_CHARCOAL,
    C_CRIMSON,
    C_DARKRED,
    C_GREEN,
    C_LAND,
    C_MUTED,
    C_PLUM,
    C_SLATE,
    C_TEAL,
    P2B_DATA,
    P2B_RES,
    TF_ROBIN,
    V2_DIR,
    add_panel_label,
    build_borderless_robinson_land,
    draw_borderless_world,
    nature_rc,
    verify_and_render_png,
)

BIOME_SHORT = {
    1: "Trop. Moist Forest",
    2: "Trop. Dry Forest",
    3: "Trop. Conifer",
    4: "Temp. Broadleaf",
    5: "Temp. Conifer",
    6: "Boreal / Taiga",
    7: "Trop. Savanna",
    8: "Temp. Grassland",
    9: "Flooded Savanna",
    10: "Montane Grass.",
    11: "Tundra",
    12: "Mediterranean",
    13: "Deserts & Xeric",
    14: "Mangroves",
    15: "Rock & Ice",
}

COUNTRY_SHORT = {
    "United States of America": "United States",
    "Democratic Republic of the Congo": "DR Congo",
    "Central African Republic": "Cent. Afr. Rep.",
    "United Republic of Tanzania": "Tanzania",
    "Russian Federation": "Russia",
    "United Kingdom": "UK",
}

COL_CLS = {
    "high_ill": "#B83B2E",
    "mod_gr": "#E0A458",
    "ver_pos": "#1B786E",
    "nongr": "#94A0AD",
    "out_aoa": "#CBD4DE",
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
    l0 = np.clip(lon - d, -179.95, 179.95)
    l1 = np.clip(lon + d, -179.95, 179.95)
    a0 = np.clip(lat - d, -58.0, 84.0)
    a1 = np.clip(lat + d, -58.0, 84.0)
    x00, y00 = TF_ROBIN.transform(l0, a0)
    x10, y10 = TF_ROBIN.transform(l1, a0)
    x11, y11 = TF_ROBIN.transform(l1, a1)
    x01, y01 = TF_ROBIN.transform(l0, a1)
    return np.stack(
        [
            np.column_stack([x00, y00]),
            np.column_stack([x10, y10]),
            np.column_stack([x11, y11]),
            np.column_stack([x01, y01]),
        ],
        axis=1,
    )


def compute_latitudinal_profile(g05: pd.DataFrame):
    """Compute equal-area perimeter-weighted latitudinal GIRI mean & IQR inside AOA (2.5-deg bands)."""
    sub = g05[g05["in_aoa_frac"] >= 0.50].copy()
    w_col = "n_px" if "n_px" in sub.columns else ("perim_km2" if "perim_km2" in sub.columns else None)
    sub["w"] = sub[w_col].to_numpy(dtype=float) if w_col else 1.0
    bins = np.arange(-55.0, 77.5, 2.5)
    rows = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        sl = sub[(sub["lat_c"] >= b0) & (sub["lat_c"] < b1)]
        if len(sl) < 6:
            continue
        vals = sl["mean_giri"].to_numpy(dtype=float)
        ws = sl["w"].to_numpy(dtype=float)
        wsum = ws.sum()
        if wsum <= 0:
            continue
        order = np.argsort(vals)
        v_s, w_s = vals[order], np.cumsum(ws[order]) / wsum
        q25 = float(np.interp(0.25, w_s, v_s))
        q50 = float(np.interp(0.50, w_s, v_s))
        q75 = float(np.interp(0.75, w_s, v_s))
        wmean = float(np.sum(vals * ws) / wsum)
        lat_mid = 0.5 * (b0 + b1)
        _, y_rob = TF_ROBIN.transform(0.0, lat_mid)
        rows.append(dict(lat=lat_mid, y_rob=float(y_rob), mean=wmean, q25=q25, q50=q50, q75=q75))
    return pd.DataFrame(rows)


def build_fig5_v2(g05, df_bio, df_cnt, df_cv, df_cal, summ, land_polys, bounds, quads):
    h_mm = 166.0
    cmap_giri = mcolors.LinearSegmentedColormap.from_list(
        "nature_giri",
        ["#14665E", "#5CA99C", "#EFE6CE", "#E39552", "#B83B2E", "#731722"],
        N=256,
    )
    norm_giri = mcolors.Normalize(vmin=0.20, vmax=0.72)
    lat_prof = compute_latitudinal_profile(g05)
    g = summ["global_0_5km_headline"]

    with mpl.rc_context(nature_rc(h_mm)):
        fig = plt.figure()

        # =====================================================================
        # PANEL a: Borderless Mo-2023-style Robinson World Atlas
        # =====================================================================
        add_panel_label(
            fig, 0.012, 0.985, "a",
            f"Global 1-km 30×30 perimeter (0–5 km; {g['perim_0_5km_total_km2']/1e6:.2f} M km²): Green-Illusion Risk Index (GIRI)",
            dx=0.022,
        )
        # Map occupies x in [0.008, 0.742], y in [0.545, 0.942]
        ax_map = fig.add_axes([0.008, 0.545, 0.734, 0.397])
        draw_borderless_world(ax_map, land_polys, bounds, land_fc="#ECEEF0", coast_ec="#A7B0BA", coast_lw=0.18)
        giri_vals = g05["mean_giri"].to_numpy()
        in_aoa_m = g05["in_aoa_frac"].to_numpy() >= 0.50
        rgba = cmap_giri(norm_giri(np.clip(giri_vals, 0.20, 0.72)))
        rgba[~in_aoa_m] = mcolors.to_rgba(C_AOA)
        ax_map.add_collection(PolyCollection(quads, facecolors=rgba, edgecolors="none", zorder=4, rasterized=False))
        ax_map.add_collection(
            PolyCollection(land_polys, facecolors="none", edgecolors="#7A838D", linewidths=0.17, zorder=5, rasterized=False)
        )

        # Force exact map vertical box after aspect='equal' so Panel b aligns 1:1 with Robinson latitude!
        fig.canvas.draw()
        map_pos = ax_map.get_position()

        # =====================================================================
        # PANEL b: Vertically Locked Latitudinal GIRI Profile (Mo 2023 Fig. 2 style!)
        # =====================================================================
        add_panel_label(fig, 0.768, 0.985, "b", "Latitudinal profile", dx=0.022)
        ax_lat = fig.add_axes([0.798, map_pos.y0, 0.180, map_pos.height])
        ax_lat.axvline(0.35, color=C_TEAL, ls="--", lw=0.65, zorder=1)
        ax_lat.axvline(0.50, color=C_DARKRED, ls="--", lw=0.65, zorder=1)
        ax_lat.axvspan(0.50, 0.68, color="#FDF3F2", zorder=0)
        ax_lat.axvspan(0.08, 0.35, color="#EFF6F5", zorder=0)

        ax_lat.fill_betweenx(
            lat_prof["y_rob"], lat_prof["q25"], lat_prof["q75"],
            color=C_CRIMSON, alpha=0.18, lw=0, zorder=2,
        )
        ax_lat.plot(lat_prof["mean"], lat_prof["y_rob"], color=C_DARKRED, lw=1.25, zorder=3)

        # Lock y-axis identically to ax_map's Robinson y-limits and label true degrees Latitude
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
        # Tiny equator dotted hairline
        _, y_eq = TF_ROBIN.transform(0.0, 0.0)
        ax_lat.axhline(y_eq, color="#BBBBBB", ls=":", lw=0.45, zorder=1)
        ax_lat.text(0.515, TF_ROBIN.transform(0.0, 56.0)[1], "Temperate\npeak", fontsize=5.0,
                    color=C_DARKRED, ha="left", va="center", style="italic", linespacing=1.05)
        ax_lat.annotate(
            "Tropical\ntrough",
            xy=(0.14, TF_ROBIN.transform(0.0, 0.0)[1]),
            xytext=(0.37, TF_ROBIN.transform(0.0, 2.0)[1]),
            fontsize=5.0, color=C_TEAL, ha="left", va="center", style="italic", linespacing=1.05,
            arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.55),
        )

        # =====================================================================
        # MIDDLE BAND (y in [0.435, 0.505]): Compact Colorbar + Global 14.81 M km2 Summary Bar
        # =====================================================================
        cax = fig.add_axes([0.025, 0.458, 0.330, 0.013])
        grad = np.linspace(0.20, 0.72, 128)
        for gi in range(len(grad) - 1):
            cax.add_patch(
                mpatches.Rectangle(
                    (grad[gi], 0.0), grad[gi + 1] - grad[gi], 1.0,
                    facecolor=cmap_giri(norm_giri(0.5 * (grad[gi] + grad[gi + 1]))),
                    edgecolor="none", rasterized=False,
                )
            )
        cax.set_xlim(0.20, 0.72); cax.set_ylim(0.0, 1.0); cax.set_yticks([])
        cax.axvline(0.35, color="#14665E", lw=0.85, ls="--")
        cax.axvline(0.50, color="#731722", lw=0.85, ls="--")
        cax.set_xticks([0.20, 0.35, 0.50, 0.65, 0.72])
        cax.set_xticklabels(["0.20", "0.35", "0.50", "0.65", "0.72"], fontsize=5.7)
        cax.tick_params(length=2.0, width=0.45, pad=1.3)
        for sp in cax.spines.values():
            sp.set_linewidth(0.45); sp.set_color("#444444")
        cax.set_title("Composite GIRI (<0.35 verified pos. | ≥0.50 high illusion)", fontsize=5.8, pad=2.5, color="#222222")

        # Global 14.81 M km2 Target 3 horizontal proportion bar right of colorbar!
        ax_bar = fig.add_axes([0.415, 0.458, 0.563, 0.016])
        tot = float(g["perim_0_5km_total_km2"])
        segs = [
            (g["high_risk_green_illusion_km2"] / tot, COL_CLS["high_ill"], "High illusion 15.1%"),
            (g["moderate_risk_green_edge_km2"] / tot, COL_CLS["mod_gr"], "Moderate 31.6%"),
            (g["verified_positive_spillover_km2"] / tot, COL_CLS["ver_pos"], "Verified pos. 33.1%"),
            (g["nongreen_edge_km2"] / tot, COL_CLS["nongr"], "Non-green 4.2%"),
            (g["outside_aoa_km2"] / tot, COL_CLS["out_aoa"], "Outside AOA 16.1%"),
        ]
        xcur = 0.0
        for frac, col, _ in segs:
            ax_bar.add_patch(
                mpatches.Rectangle((xcur, 0.0), frac, 1.0, facecolor=col, edgecolor="white", lw=0.5, rasterized=False)
            )
            if frac >= 0.14:
                txt_col = "white" if col in (COL_CLS["high_ill"], COL_CLS["ver_pos"]) else "#222222"
                ax_bar.text(xcur + 0.5 * frac, 0.5, f"{100*frac:.1f}%", ha="center", va="center",
                            fontsize=5.2, fontweight="bold", color=txt_col)
            xcur += frac
        ax_bar.set_xlim(0.0, 1.0); ax_bar.set_ylim(0.0, 1.0)
        ax_bar.axis("off")
        ax_bar.set_title(
            "Global Target 3 partition (14.81 M km²): 96.0% of high-erosion edges are green",
            fontsize=5.65, pad=2.5, loc="left", color="#222222",
        )

        # Compact inline color key immediately underneath the global partition bar
        key_items = [
            (COL_CLS["high_ill"], "High illusion (2.23 M)"),
            (COL_CLS["mod_gr"], "Mod. green (4.68 M)"),
            (COL_CLS["ver_pos"], "Verified pos. (4.90 M)"),
            (COL_CLS["nongr"], "Non-green (0.62 M)"),
            (COL_CLS["out_aoa"], "Outside AOA (2.38 M km²)"),
        ]
        handles_k = [mpatches.Patch(facecolor=c, edgecolor="none", label=l) for c, l in key_items]
        fig.legend(
            handles=handles_k, loc="upper left", bbox_to_anchor=(0.408, 0.453),
            ncol=3, frameon=False, fontsize=5.15, handlelength=0.85, handletextpad=0.28, columnspacing=0.65, labelspacing=0.18,
        )

        # =====================================================================
        # BOTTOM ROW: Panel c (Biomes), Panel d (Hotspot Nations), Panel e (Spatial Block-CV)
        # =====================================================================
        # Panel c: Biome accounting (zero gridlines!)
        add_panel_label(fig, 0.012, 0.376, "c", "Target 3 by biome", dx=0.022)
        ax_c = fig.add_axes([0.155, 0.068, 0.222, 0.275])
        bio_sub = (
            df_bio[(df_bio["biome_id"] >= 1) & (df_bio["biome_id"] <= 14)]
            .sort_values("perim_0_5km_total_km2", ascending=False)
            .head(9)
            .iloc[::-1]
            .reset_index(drop=True)
        )
        yc_b = np.arange(len(bio_sub))
        left = np.zeros(len(bio_sub))
        for col_k, ck in [
            ("high_risk_green_illusion_km2", "high_ill"),
            ("moderate_risk_green_edge_km2", "mod_gr"),
            ("verified_positive_spillover_km2", "ver_pos"),
            ("nongreen_edge_km2", "nongr"),
            ("outside_aoa_km2", "out_aoa"),
        ]:
            vals = bio_sub[col_k].to_numpy() / 1e6
            ax_c.barh(yc_b, vals, left=left, height=0.66, color=COL_CLS[ck], edgecolor="none")
            left += vals
        ax_c.set_yticks(yc_b)
        ax_c.set_yticklabels([BIOME_SHORT.get(int(i), str(i)) for i in bio_sub["biome_id"]], fontsize=5.95)
        ax_c.set_xlabel("0–5 km perimeter (M km²)", fontsize=6.6)
        ax_c.set_xticks([0, 1, 2, 3])

        # Panel d: Top 9 Hotspot Nations (zero gridlines!)
        add_panel_label(fig, 0.408, 0.376, "d", "Top hotspot nations", dx=0.022)
        ax_d = fig.add_axes([0.502, 0.068, 0.175, 0.275])
        cnt_sub = df_cnt[df_cnt["iso3"] != "UNK"].head(9).iloc[::-1].reset_index(drop=True)
        yd_c = np.arange(len(cnt_sub))
        hi_v = cnt_sub["high_risk_green_illusion_km2"].to_numpy() / 1e6
        md_v = cnt_sub["moderate_risk_green_edge_km2"].to_numpy() / 1e6
        vp_v = cnt_sub["verified_positive_spillover_km2"].to_numpy() / 1e6
        ax_d.barh(yd_c, hi_v, height=0.66, color=COL_CLS["high_ill"])
        ax_d.barh(yd_c, md_v, left=hi_v, height=0.66, color=COL_CLS["mod_gr"])
        ax_d.barh(yd_c, vp_v, left=hi_v + md_v, height=0.66, color=COL_CLS["ver_pos"])
        ax_d.set_yticks(yd_c)
        ax_d.set_yticklabels([COUNTRY_SHORT.get(n, n) for n in cnt_sub["name"]], fontsize=5.95)
        ax_d.set_xlabel("Green perimeter (M km²)", fontsize=6.6)
        xmax_d = float(np.max(hi_v + md_v + vp_v))
        for i, row in cnt_sub.iterrows():
            tot_g = (row["high_risk_green_illusion_km2"] + row["moderate_risk_green_edge_km2"] + row["verified_positive_spillover_km2"]) / 1e6
            ax_d.text(tot_g + xmax_d * 0.035, i, f"{row['high_illusion_pct_of_green_in_aoa']:.0f}%",
                      va="center", ha="left", fontsize=5.6, color=C_DARKRED, fontweight="bold")
        ax_d.set_xlim(0, xmax_d * 1.30)

        # Panel e: Spatial 2-deg Block-CV Calibration & AUROC (zero gridlines!)
        add_panel_label(fig, 0.720, 0.376, "e", "Spatial CV calibration", dx=0.022)
        ax_e = fig.add_axes([0.780, 0.068, 0.198, 0.275])
        ax_e.plot([0, 1], [0, 1], color="#888888", lw=0.65, ls="--", zorder=1)
        m_styles = [
            ("M1_alien10", "Alien ≥10%", C_CRIMSON, "o"),
            ("M2a_plant_narrow_def", "Flora spec.", C_TEAL, "s"),
            ("M2b_multi_narrow_def", "Multi-taxon", C_BLUE, "^"),
            ("M3_turn_rapid", "Turnover", C_PLUM, "D"),
        ]
        cv_map = df_cv[df_cv["scope"] == "2deg_CV_all_Ensemble"].set_index("model")["roc_auc"].to_dict()
        for mkey, mlabel, mcol, mmk in m_styles:
            sub = df_cal[df_cal["model"] == mkey].sort_values("mean_pred")
            auc_v = cv_map.get(mkey, np.nan)
            ax_e.plot(
                sub["mean_pred"], sub["obs_rate"], color=mcol, lw=1.05,
                marker=mmk, ms=2.6, mew=0.35, mec="white",
                label=f"{mlabel} ({auc_v:.2f})", zorder=3,
            )
        ax_e.set_xlim(0.0, 1.0); ax_e.set_ylim(0.0, 1.0)
        ax_e.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax_e.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax_e.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.0"], fontsize=5.8)
        ax_e.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.0"], fontsize=5.8)
        ax_e.set_xlabel("Predicted risk (2° Block-CV)", fontsize=6.5)
        ax_e.set_ylabel("Observed event rate", fontsize=6.5, labelpad=2.0)
        ax_e.legend(
            loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
            fontsize=5.2, handlelength=1.05, handletextpad=0.28, labelspacing=0.22, borderpad=0.18,
            title="Model (AUROC)", title_fontsize=5.35,
        )

        out_pdf = V2_DIR / "Fig5_v2.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render_png(out_pdf, h_mm)


def build_edfig1_v2(g05, df_str, df_sens, land_polys, bounds, quads):
    h_mm = 158.0
    cmap_frac = mcolors.LinearSegmentedColormap.from_list(
        "frac_ill", ["#1B786E", "#7FC3B6", "#F2EAD8", "#E0904B", "#B83B2E", "#731722"], N=256
    )
    cmap_sd = mcolors.LinearSegmentedColormap.from_list(
        "uncert_sd", ["#F3F7FB", "#C3DAEC", "#6EA6D1", "#2B6CB0", "#123C69"], N=256
    )

    with mpl.rc_context(nature_rc(h_mm)):
        fig = plt.figure()

        # =====================================================================
        # PANEL a: Borderless Map of Local High-Risk Green-Illusion Share
        # =====================================================================
        add_panel_label(fig, 0.012, 0.985, "a", "Local High-Risk Green-Illusion share (inside AOA)", dx=0.022)
        ax_a = fig.add_axes([0.008, 0.610, 0.482, 0.340])
        draw_borderless_world(ax_a, land_polys, bounds, land_fc="#ECEEF0", coast_ec="#A7B0BA", coast_lw=0.16)
        in_aoa = g05["in_aoa_frac"].to_numpy() >= 0.50
        hi_f = g05["high_illusion_frac"].to_numpy()
        rgba_a = cmap_frac(np.clip(hi_f, 0.0, 1.0))
        rgba_a[~in_aoa] = mcolors.to_rgba(C_AOA)
        ax_a.add_collection(PolyCollection(quads, facecolors=rgba_a, edgecolors="none", zorder=4, rasterized=False))
        ax_a.add_collection(PolyCollection(land_polys, facecolors="none", edgecolors="#7A838D", linewidths=0.15, zorder=5, rasterized=False))

        cax_a = fig.add_axes([0.070, 0.568, 0.355, 0.014])
        gs_b = np.linspace(0.0, 1.0, 100)
        for gi in range(len(gs_b) - 1):
            cax_a.add_patch(mpatches.Rectangle((gs_b[gi], 0), gs_b[gi + 1] - gs_b[gi], 1, facecolor=cmap_frac(0.5 * (gs_b[gi] + gs_b[gi + 1])), edgecolor="none"))
        cax_a.set_xlim(0, 1); cax_a.set_ylim(0, 1); cax_a.set_yticks([])
        cax_a.set_xticks([0, 0.25, 0.50, 0.75, 1.0])
        cax_a.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=5.6)
        cax_a.tick_params(length=2.0, width=0.45, pad=1.2)
        for sp in cax_a.spines.values():
            sp.set_linewidth(0.45); sp.set_color("#444444")
        cax_a.set_title("Fraction of 0–5 km perimeter flagged high-risk (grey = outside AOA)", fontsize=5.5, pad=2.0)

        # =====================================================================
        # PANEL b: Borderless Map of 120-Model Ensemble Epistemic Uncertainty (s.d.)
        # =====================================================================
        sd_v = g05["mean_giri_sd"].to_numpy()
        sd_max = float(np.quantile(sd_v, 0.98))
        add_panel_label(
            fig, 0.510, 0.985, "b",
            f"Ensemble epistemic uncertainty (120 models; median s.d. = {np.median(sd_v):.3f})", dx=0.022,
        )
        ax_b = fig.add_axes([0.508, 0.610, 0.482, 0.340])
        draw_borderless_world(ax_b, land_polys, bounds, land_fc="#ECEEF0", coast_ec="#A7B0BA", coast_lw=0.16)
        rgba_b = cmap_sd(np.clip(sd_v / max(sd_max, 0.05), 0.0, 1.0))
        ax_b.add_collection(PolyCollection(quads, facecolors=rgba_b, edgecolors="none", zorder=4, rasterized=False))
        ax_b.add_collection(PolyCollection(land_polys, facecolors="none", edgecolors="#7A838D", linewidths=0.15, zorder=5, rasterized=False))

        cax_b = fig.add_axes([0.570, 0.568, 0.355, 0.014])
        for gi in range(len(gs_b) - 1):
            cax_b.add_patch(mpatches.Rectangle((gs_b[gi] * sd_max, 0), (gs_b[gi + 1] - gs_b[gi]) * sd_max, 1, facecolor=cmap_sd(0.5 * (gs_b[gi] + gs_b[gi + 1])), edgecolor="none"))
        cax_b.set_xlim(0, sd_max); cax_b.set_ylim(0, 1); cax_b.set_yticks([])
        cax_b.set_xticks([0, round(sd_max / 2, 2), round(sd_max, 2)])
        cax_b.set_xticklabels(["0.00", f"{sd_max/2:.2f}", f"≥{sd_max:.2f}"], fontsize=5.6)
        cax_b.tick_params(length=2.0, width=0.45, pad=1.2)
        for sp in cax_b.spines.values():
            sp.set_linewidth(0.45); sp.set_color("#444444")
        cax_b.set_title("Inter-model predictive s.d. of GIRI (fold × architecture)", fontsize=5.5, pad=2.0)

        # =====================================================================
        # PANEL c: Strict IUCN Ia–II vs Multiple-Use Governance & Ring Accounting
        # =====================================================================
        add_panel_label(fig, 0.012, 0.482, "c", "Governance tier × buffer ring (green AOA)", dx=0.022)
        ax_c = fig.add_axes([0.175, 0.078, 0.295, 0.320])
        str_order = [
            ("Strict (IUCN Ia-II)", "0-2 km", "Strict Ia–II\n(0–2 km)"),
            ("Strict (IUCN Ia-II)", "2-5 km", "Strict Ia–II\n(2–5 km)"),
            ("Multiple-Use / Other", "0-2 km", "Multiple-use\n(0–2 km)"),
            ("Multiple-Use / Other", "2-5 km", "Multiple-use\n(2–5 km)"),
        ]
        found_rows = []
        for iucn_k, rng_k, lbl in str_order:
            sub = df_str[(df_str["nearest_pa_iucn"] == iucn_k) & (df_str["ring"] == rng_k)]
            assert len(sub) == 1, f"Missing IUCN/ring stratum {iucn_k} {rng_k}"
            found_rows.append((lbl, sub.iloc[0]))

        yc = np.arange(len(found_rows))[::-1]
        for i, (lbl, row) in enumerate(found_rows):
            y = yc[i]
            hi_g = float(row["high_risk_green_illusion_km2"])
            md_g = float(row["moderate_risk_green_edge_km2"])
            vp_g = float(row["verified_positive_spillover_km2"])
            tot_g = hi_g + md_g + vp_g
            p_vp = 100.0 * vp_g / tot_g
            p_md = 100.0 * md_g / tot_g
            p_hi = 100.0 * hi_g / tot_g
            ax_c.barh(y, p_vp, height=0.56, color=COL_CLS["ver_pos"], label="Verified pos." if i == 0 else None)
            ax_c.barh(y, p_md, left=p_vp, height=0.56, color=COL_CLS["mod_gr"], label="Moderate" if i == 0 else None)
            ax_c.barh(y, p_hi, left=p_vp + p_md, height=0.56, color=COL_CLS["high_ill"], label="High illusion" if i == 0 else None)
            ax_c.text(p_vp * 0.5, y, f"{p_vp:.1f}%", ha="center", va="center", fontsize=5.6, color="white", fontweight="bold")
            ax_c.text(p_vp + p_md + p_hi * 0.5, y, f"{p_hi:.1f}%", ha="center", va="center", fontsize=5.4, color="white", fontweight="bold")

        ax_c.set_yticks(yc)
        ax_c.set_yticklabels([x[0] for x in found_rows], fontsize=5.9)
        ax_c.set_xlim(0, 100)
        ax_c.set_xticks([0, 25, 50, 75, 100])
        ax_c.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax_c.set_xlabel("Share of apparent-green AOA perimeter (%)")
        ax_c.legend(
            loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=3, frameon=False,
            fontsize=5.2, handlelength=0.85, handletextpad=0.25, columnspacing=0.65,
        )

        # =====================================================================
        # PANEL d: Threshold & Satellite Sensitivity Sweep (1.31–4.49 M km^2)
        # =====================================================================
        add_panel_label(fig, 0.510, 0.482, "d", "Threshold & satellite sensitivity", dx=0.022)
        ax_d = fig.add_axes([0.705, 0.078, 0.272, 0.352])
        keep_keys = [
            ("Primary_Green_GIRI>=0.45", "Primary green, GIRI ≥ 0.45"),
            ("Primary_Green_GIRI>=0.50", "Primary green, GIRI ≥ 0.50 (Main)"),
            ("Primary_Green_GIRI>=0.55", "Primary green, GIRI ≥ 0.55"),
            ("StrictCanopyNDVI_GIRI>=0.50", "Strict canopy/NDVI, GIRI ≥ 0.50"),
            ("MODIS_GreeningOnly_GIRI>=0.50", "MODIS greening > 0, GIRI ≥ 0.50"),
            ("Primary_Green_GIRI2axis>=0.50", "2-axis (flora + multi), GIRI ≥ 0.50"),
            ("Primary_Green_VerifiedPos_GIRI<0.35", "Verified positive (GIRI < 0.35)"),
        ]
        s_map = df_sens.set_index("criterion")
        labels, areas, cols_bar = [], [], []
        for k, lbl in keep_keys[::-1]:
            if k in s_map.index:
                labels.append(lbl)
                areas.append(float(s_map.loc[k, "area_km2"]) / 1e6)
                if "VerifiedPos" in k:
                    cols_bar.append(C_TEAL)
                elif "Main" in lbl:
                    cols_bar.append(C_DARKRED)
                else:
                    cols_bar.append(C_CRIMSON)
        yd = np.arange(len(labels))
        ax_d.barh(yd, areas, height=0.60, color=cols_bar, edgecolor="none", alpha=0.92)
        ax_d.set_yticks(yd)
        ax_d.set_yticklabels(labels, fontsize=5.75)
        ax_d.set_xlabel("Global 0–5 km perimeter (M km²)")
        for i, a in enumerate(areas):
            ax_d.text(a + max(areas) * 0.03, i, f"{a:.2f} M", va="center", ha="left",
                      fontsize=5.6, color="#222222", fontweight="bold" if cols_bar[i] in (C_DARKRED, C_TEAL) else "normal")
        ax_d.set_xlim(0, max(areas) * 1.28)

        out_pdf = V2_DIR / "EDFig1_v2.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render_png(out_pdf, h_mm)


if __name__ == "__main__":
    print("=== Building Nature Art v2 Figure 5 & Extended Data Figure 1 ===", flush=True)
    g05, df_bio, df_cnt, df_cv, df_cal, df_str, df_sens, summ = load_p2b()
    land_polys, bounds = build_borderless_robinson_land(-58.0, 84.0)
    quads = build_cell_quads_robinson(g05)
    r5 = build_fig5_v2(g05, df_bio, df_cnt, df_cv, df_cal, summ, land_polys, bounds, quads)
    re1 = build_edfig1_v2(g05, df_str, df_sens, land_polys, bounds, quads)
    print(json.dumps([r5, re1], indent=2))
