"""Build the User-Locked Final 6-Figure Suite (v3) with High-Contrast Ocean/Land Cartography.

Locked User Selection:
  - Fig 1: Variant B (Science/PNAS world map + latitudinal density + 90/95% nested intervals + split pressure/traits)
  - Fig 2: Variant A (Nature London Minimalist Editorial)
  - Fig 3: Variant A (Nature London Minimalist Editorial + Australia CAPAD collision map + Wauchope alluvial)
  - Fig 4: Variant A (Nature London Minimalist Editorial)
  - Fig 5: Variant A (Nature London Minimalist Editorial + Robinson 1-km GIRI atlas + latitudinal profile)
  - ED Fig 1: Variant C (Econometrics & Conservation Classic faceted 2x2 + governance dumbbells)

Cartographic Upgrade Applied to ALL 4 Map-Bearing Figures (Fig 1, Fig 3, Fig 5, ED Fig 1):
  - Distinct editorial sea-blue ocean fill (#DCE8F2) inside clean outer map frame (#5A6B7C)
  - Distinct warm ivory-parchment land fill (#F4F2EC) creating immediate cool-sea vs warm-land figure-ground contrast
  - Crisp dark charcoal coastlines (#36424E at 0.42-0.45 pt global; #2B3540 at 0.68 pt Australia) stroked ON TOP of data layers
  - Whisper-soft ocean graticules (#C3D7E8 at 0.28 pt) so global curvature & islands read effortlessly
  - On ED Fig 1 (b), shifted epistemic SD scale to indigo-violet (#F5F2F8 -> #1F1948) so low-SD values never blend with blue ocean
  - Strict isolation: writes ONLY under figure_gallery_user_selection_v3/final_locked_v3/ (0 upstream mutations)
  - Exact 159.20 mm (451.276 pt), 0 bitmaps, genuine embedded Arial TrueType (pdf.fonttype = 42).
"""
import os
import json
import shutil
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyproj
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D

GALLERY_DIR = (Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1]) / 'figure_gallery_user_selection_v3')
sys.path.insert(0, str(GALLERY_DIR))

from v3_gallery_common import (
    CAPAD_SHP,
    NE_COUNTRIES_50M,
    P1_RES,
    P2A_DATA,
    P2A_RES,
    P2B_DATA,
    P2B_RES,
    PAL_A,
    PAL_B,
    PAL_C,
    TF_ROBIN,
    V2_SRC_DIR,
    add_facet_strip,
    add_panel_label,
    build_robinson_basemap,
    draw_bezier_ribbon,
    fmt_p,
    fmt_signed,
    get_row,
    make_rc,
    p_stars,
    verify_and_render,
)
from build_v3_figs_1_2 import load_fig1_data
from build_v3_figs_3_4 import load_fig3_data
from build_v3_figs_5_ed1 import BIOME_SHORT, COUNTRY_SHORT, build_cell_quads_robinson, load_p2b

LOCK_DIR = GALLERY_DIR / "final_locked_v3"
LOCK_DIR.mkdir(parents=True, exist_ok=True)

# High-Contrast Publication Cartography Palette (Sea vs Land immediately unmistakable!)
OCEAN_BLUE = "#DCE8F2"      # Calm editorial cartographic sea-blue
GRAT_BLUE = "#C2D6E6"       # Subtle ocean graticule lines
FRAME_COL = "#556677"       # Crisp outer map frame
LAND_IVORY = "#F4F2EC"      # Warm neutral ivory-parchment land (strong contrast vs cool sea & vs slate AOA!)
COAST_GLOB = "#36424E"      # Crisp dark charcoal coastline for global Robinson maps
COAST_AUS = "#2B3540"       # Bold dark charcoal coastline for regional Australia Albers map
AOA_SLATE = "#B7C1CC"       # Distinct cool-grey outside-AOA mask (clearly different from #F4F2EC land & #DCE8F2 sea!)


def draw_crisp_robinson_base(ax, land_polys, frame_poly, grat_lines, bounds, coast_lw=0.40):
    """Draw high-contrast Robinson basemap (distinct sea-blue ocean, warm ivory land, subtle graticules)."""
    ax.add_patch(
        mpatches.Polygon(frame_poly, closed=True, facecolor=OCEAN_BLUE, edgecolor=FRAME_COL, lw=0.60, zorder=1, rasterized=False)
    )
    ax.add_collection(
        LineCollection(grat_lines, colors=GRAT_BLUE, linewidths=0.28, linestyles="-", zorder=2, rasterized=False)
    )
    ax.add_collection(
        PolyCollection(land_polys, facecolors=LAND_IVORY, edgecolors=COAST_GLOB, linewidths=coast_lw, zorder=3, rasterized=False)
    )
    xmin, xmax, ymin, ymax = bounds
    ax.set_xlim(xmin * 1.008, xmax * 1.008)
    ax.set_ylim(ymin * 1.012, ymax * 1.012)
    ax.set_aspect("equal")
    ax.axis("off")


def overlay_crisp_coastlines(ax, land_polys, frame_poly, coast_lw=0.40):
    """Stroke crisp charcoal coastlines + clean globe outline ON TOP of data layers so land/sea boundary never fades."""
    ax.add_collection(
        PolyCollection(land_polys, facecolors="none", edgecolors=COAST_GLOB, linewidths=coast_lw, zorder=6, rasterized=False)
    )
    ax.add_patch(
        mpatches.Polygon(frame_poly, closed=True, facecolor="none", edgecolor=FRAME_COL, lw=0.60, zorder=7, rasterized=False)
    )


# ==============================================================================
# LOCKED FIG 1 (Variant B + High-Contrast Sea/Land Cartography + Lowercase a–e)
# ==============================================================================
def build_locked_fig1(basemap):
    land_polys, frame_poly, grat_lines, bounds = basemap
    rings_c, pc, rings_d, pd_map, df_e, map_bins, (lat_mids, y_mids, lat_hist) = load_fig1_data()
    h_mm = 190.0
    P = PAL_B

    with mpl.rc_context(make_rc(h_mm, "B")):
        fig = plt.figure()

        # Panel a: Framed High-Contrast Robinson Map + Aligned Latitudinal Sampling Density Strip
        add_panel_label(fig, 0.012, 0.986, "a", "Global empirical coverage (135,089 plots across 3 databases)", dx=0.024, style="A")
        ax_m = fig.add_axes([0.012, 0.676, 0.720, 0.284])
        draw_crisp_robinson_base(ax_m, land_polys, frame_poly, grat_lines, bounds, coast_lw=0.40)

        for key, col, sz, al, zo in [
            ("splotopen", P["teal"], 2.0, 0.56, 4),
            ("predicts", P["navy"], 2.2, 0.70, 5),
            ("biotime2", P["vermilion"], 2.4, 0.78, 5.5),
        ]:
            d = map_bins[key]
            ax_m.scatter(d["x"], d["y"], s=1.0 + sz * np.log1p(d["n"].to_numpy()),
                         c=col, alpha=al, lw=0, zorder=zo, rasterized=False)
        overlay_crisp_coastlines(ax_m, land_polys, frame_poly, coast_lw=0.38)

        fig.canvas.draw()
        mpos = ax_m.get_position()

        # Latitudinal sampling-density strip right of world map
        ax_l = fig.add_axes([0.785, mpos.y0, 0.195, mpos.height])
        ymin_m, ymax_m = ax_m.get_ylim()
        ax_l.set_ylim(ymin_m, ymax_m)
        sp_k = lat_hist["splotopen"] / 1e3
        pr_k = lat_hist["predicts"] / 1e3
        bt_k = lat_hist["biotime2"] / 1e3
        dy_bar = np.median(np.diff(y_mids)) * 0.78
        ax_l.barh(y_mids, sp_k, height=dy_bar, color=P["teal"], alpha=0.88)
        ax_l.barh(y_mids, pr_k, left=sp_k, height=dy_bar, color=P["navy"], alpha=0.90)
        ax_l.barh(y_mids, bt_k, left=sp_k + pr_k, height=dy_bar, color=P["vermilion"], alpha=0.92)
        tick_lats = [-40, 0, 40, 60]
        _, tick_ys = TF_ROBIN.transform(np.zeros(len(tick_lats)), np.array(tick_lats, dtype=float))
        ax_l.set_yticks(tick_ys)
        ax_l.set_yticklabels(["40°S", "0°", "40°N", "60°N"], fontsize=5.6)
        ax_l.set_xlabel("Plots (thousands)", fontsize=6.2)
        ax_l.set_title("Latitudinal density", fontsize=6.3, fontweight="bold", loc="left", pad=3)

        leg_a = [
            mpatches.Patch(facecolor=P["teal"], label=r"sPlotOpen flora ($\it{n}$ = 93,390)"),
            mpatches.Patch(facecolor=P["navy"], label=r"PREDICTS multi-taxon ($\it{n}$ = 25,962)"),
            mpatches.Patch(facecolor=P["vermilion"], label=r"BioTIME 2.0 longitudinal ($\it{n}$ = 15,737)"),
        ]
        fig.legend(handles=leg_a, loc="upper left", bbox_to_anchor=(0.015, mpos.y0 - 0.005),
                   ncol=3, frameon=False, fontsize=5.65, handlelength=0.95, handletextpad=0.30, columnspacing=0.95)

        # Panel b: Strict IUCN Ia–II Gradient (90%/95% nested thick-thin intervals)
        add_panel_label(fig, 0.012, 0.625, "b", "Strict IUCN Ia–II gradient (660 PREDICTS studies)", dx=0.024, style="A")
        ax_b = fig.add_axes([0.088, 0.372, 0.400, 0.222])
        xb = np.arange(len(rings_c), dtype=float)
        ax_b.axhline(0.0, color="#555555", ls="--", lw=0.6, zorder=1)
        ax_b.axvspan(-0.4, 0.48, color="#EDF4FA", zorder=0)
        ax_b.text(0.02, 0.72, "PA\nint.", fontsize=5.6, color=P["navy"], ha="center", va="top", fontweight="bold")
        for col, lbl, clr, mk, dx in [
            ("earthenv_tree_cover_pct", "Tree cover", P["teal"], "o", -0.18),
            ("modis_ndvi_2006_mean", "MODIS NDVI", P["navy"], "s", -0.06),
            ("log_richness", "Total richness", P["grey"], "D", +0.06),
            ("spec_sp_share_loso", "Primary specialists", P["vermilion"], "^", +0.18),
        ]:
            df = pc[col]
            y, se = df["z_est"].to_numpy(), df["z_se"].to_numpy()
            ax_b.plot(xb + dx, y, color=clr, lw=0.75, alpha=0.55, zorder=2)
            ax_b.vlines(xb + dx, y - 1.96 * se, y + 1.96 * se, color=clr, lw=0.80, zorder=3)
            ax_b.vlines(xb + dx, y - 1.645 * se, y + 1.645 * se, color=clr, lw=1.95, alpha=0.85, zorder=4)
            ax_b.plot(xb + dx, y, marker=mk, ls="none", color=clr,
                      mfc="white" if col == "log_richness" else clr, mec=clr, mew=0.8, ms=3.8, label=lbl, zorder=5)
        sp25 = pc["spec_sp_share_loso"].loc["2-5 km"]
        ax_b.annotate(fmt_p(float(sp25["p_value"])), xy=(2.18, float(sp25["z_est"])), xytext=(2.80, -0.255),
                      fontsize=5.7, color=P["vermilion"], fontweight="bold", ha="center",
                      arrowprops=dict(arrowstyle="-", color=P["vermilion"], lw=0.55))
        ax_b.set_xlim(-0.42, 4.42); ax_b.set_ylim(-0.31, 0.77)
        ax_b.set_xticks(xb); ax_b.set_xticklabels(["Int.", "0–2", "2–5", "5–10", "10–25"])
        ax_b.set_xlabel("Distance outside strict PA (km)")
        ax_b.set_ylabel("Effect vs >25 km (s.d.; 90/95% CI)")
        ax_b.legend(loc="upper right", ncol=2, fontsize=5.55, columnspacing=0.55, handletextpad=0.25)

        # Panel c: Pressure-Gated Sign Flip (90%/95% nested thick-thin intervals)
        add_panel_label(fig, 0.515, 0.625, "c", "Pressure-gated sign flip (216,027 pairs)", dx=0.024, style="A")
        ax_c = fig.add_axes([0.592, 0.372, 0.388, 0.222])
        xc = np.arange(len(rings_d), dtype=float)
        ax_c.axhline(0.0, color="#555555", ls="--", lw=0.6, zorder=1)
        ax_c.axvspan(-0.35, 1.45, color="#FFF3EC", zorder=0)
        for key, lbl, clr, mk, dx in [
            ("low_bc", "Low HFP: Bray–Curtis", P["navy"], "o", -0.18),
            ("high_bc", "High HFP: Bray–Curtis", P["magenta"], "s", -0.06),
            ("high_gen", "High HFP: Generalists", P["grey"], "D", +0.06),
            ("high_spec", "High HFP: Specialists", P["vermilion"], "^", +0.18),
        ]:
            df = pd_map[key]
            y = df["estimate"].to_numpy()
            lo95, hi95 = df["ci_low"].to_numpy(), df["ci_high"].to_numpy()
            se = (hi95 - lo95) / (2 * 1.96)
            ax_c.plot(xc + dx, y, color=clr, lw=0.75, alpha=0.55, zorder=2)
            ax_c.vlines(xc + dx, lo95, hi95, color=clr, lw=0.80, zorder=3)
            ax_c.vlines(xc + dx, y - 1.645 * se, y + 1.645 * se, color=clr, lw=1.95, alpha=0.85, zorder=4)
            ax_c.plot(xc + dx, y, marker=mk, ls="none", color=clr,
                      mfc="white" if key == "high_gen" else clr, mec=clr, mew=0.8, ms=3.8, label=lbl, zorder=5)
        sp02 = pd_map["high_spec"].loc["0-2 km"]
        ax_c.annotate(fmt_p(float(sp02["p_value"])), xy=(0.18, float(sp02["estimate"])), xytext=(1.35, -0.108),
                      fontsize=5.7, color=P["vermilion"], fontweight="bold", ha="center",
                      arrowprops=dict(arrowstyle="-", color=P["vermilion"], lw=0.55))
        ax_c.set_xlim(-0.42, 3.42); ax_c.set_ylim(-0.125, 0.145)
        ax_c.set_xticks(xc); ax_c.set_xticklabels(["0–2", "2–5", "5–10", "10–25"])
        ax_c.set_xlabel("Exterior distance ring (km)")
        ax_c.set_ylabel("Retention to PA interior vs >25 km")
        ax_c.legend(loc="upper center", ncol=2, fontsize=5.35, columnspacing=0.55, handletextpad=0.25)

        # Panels d & e: Split Bottom Row
        add_panel_label(fig, 0.012, 0.305, "d", r"Edge pressure & richness (sPlotOpen, $\it{n}$ = 15,141)", dx=0.024, style="A")
        ax_d = fig.add_axes([0.088, 0.072, 0.350, 0.198])
        d_sub = df_e[df_e["group"].isin(["pressure", "count"])].reset_index(drop=True)
        xd_b = np.arange(len(d_sub))
        ax_d.axhline(0.0, color="#555555", ls="--", lw=0.6, zorder=1)
        bcols = [P["navy"], P["sky"], P["gold"], "#B8C0C8"]
        for i, row in d_sub.iterrows():
            ax_d.bar(i, row["z_est"], width=0.52, color=bcols[i], edgecolor="#111111", lw=0.45, alpha=0.88, zorder=2)
            ax_d.vlines(i, row["z_lo"], row["z_hi"], color="#111111", lw=0.95, zorder=3)
            st = p_stars(row["p_value"])
            ty = row["z_hi"] + 0.03 if row["z_est"] >= 0 else row["z_lo"] - 0.03
            ax_d.text(i, ty, f"{fmt_signed(row['z_est'], 2)}{st}", ha="center",
                      va="bottom" if row["z_est"] >= 0 else "top", fontsize=5.55,
                      color="#111111" if st else P["grey"], fontweight="bold" if st else "normal")
        ax_d.set_xticks(xd_b)
        ax_d.set_xticklabels(["20-yr\nΔHFP", "HFP\n(2010)", "Cropland\n(1 km)", "Plant\nrichness"], fontsize=5.8)
        ax_d.set_ylim(-0.28, 0.68)
        ax_d.set_ylabel("0–2 km minus interior (s.d.)")

        add_panel_label(fig, 0.485, 0.305, "e", "Competition–colonization trait ruderalization", dx=0.024, style="A")
        ax_e = fig.add_axes([0.665, 0.072, 0.312, 0.198])
        e_sub = df_e[df_e["group"].isin(["colonizer", "competitor"])].reset_index(drop=True)
        ye = np.arange(len(e_sub))[::-1]
        ax_e.axvspan(-0.45, 0.0, color="#FFF6F0", zorder=0)
        ax_e.axvspan(0.0, 0.40, color="#EFF6FB", zorder=0)
        ax_e.axvline(0.0, color="#555555", ls="--", lw=0.6, zorder=1)
        for i, row in e_sub.iterrows():
            yy = ye[i]
            col = P["sky"] if row["group"] == "colonizer" else P["vermilion"]
            val, se = row["z_est"], row["z_se"]
            ax_e.hlines(yy, row["z_lo"], row["z_hi"], color=col, lw=0.9, zorder=2)
            ax_e.hlines(yy, val - 1.645 * se, val + 1.645 * se, color=col, lw=2.3, alpha=0.88, zorder=3)
            ax_e.plot(val, yy, "o" if val < 0 else "^", color=col, mfc=col, mec="white", mew=0.4, ms=4.3, zorder=4)
            tx = row["z_hi"] + 0.015 if val >= 0 else row["z_lo"] - 0.015
            ax_e.text(tx, yy, f"{fmt_signed(val, 2)}{p_stars(row['p_value'])}", va="center",
                      ha="left" if val >= 0 else "right", fontsize=5.65, color=col, fontweight="bold")
        ax_e.set_yticks(ye)
        ax_e.set_yticklabels(["Specific leaf area", "Leaf dry matter", "Canopy height", "Seed mass", "Seed-mass disp."], fontsize=5.85)
        ax_e.set_xlim(-0.45, 0.40); ax_e.set_ylim(-0.65, 4.75)
        ax_e.set_xlabel("0–2 km minus interior (s.d.; 90/95% CI)")
        ax_e.text(-0.43, 4.48, "← Conservative", fontsize=5.15, color=P["vermilion"], ha="left", style="italic")
        ax_e.text(0.38, 4.48, "Acquisitive →", fontsize=5.15, color=P["navy"], ha="right", style="italic")

        out_pdf = LOCK_DIR / "Fig1_Locked_v3.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


# ==============================================================================
# LOCKED FIG 2 (Variant A — No map, already 30/30 verified)
# ==============================================================================
def build_locked_fig2():
    out_pdf = LOCK_DIR / "Fig2_Locked_v3.pdf"
    shutil.copy2(V2_SRC_DIR / "Fig2_v2.pdf", out_pdf)
    return verify_and_render(out_pdf, 154.0)


# ==============================================================================
# LOCKED FIG 3 (Variant A + High-Contrast Sea-Blue Ocean & Sharp Australia Coastline)
# ==============================================================================
def build_locked_fig3():
    s2, df2, bounds, aus_polys, pa_other, pa_pos, aus_agg, grat_aus = load_fig3_data()
    xmin, xmax, ymin, ymax = bounds
    h_mm = 188.0
    P = PAL_A

    with mpl.rc_context(make_rc(h_mm, "A")):
        fig = plt.figure()

        # Panel a: High-Contrast Sea-Blue Ocean + Warm Ivory Australia + Bold Coastline on Top
        add_panel_label(fig, 0.012, 0.986, "a", r"Australia CAPAD collision ($\it{n}$ = 10,987 plots)", dx=0.024, style="A")
        ax_a = fig.add_axes([0.014, 0.625, 0.482, 0.332])
        ax_a.set_facecolor(OCEAN_BLUE)
        ax_a.add_collection(LineCollection(grat_aus, colors=GRAT_BLUE, linewidths=0.35, zorder=1, rasterized=False))
        ax_a.add_collection(PolyCollection(aus_polys, facecolors=LAND_IVORY, edgecolors=COAST_AUS, linewidths=0.68, zorder=2, rasterized=False))
        ax_a.add_collection(PolyCollection(pa_other, facecolors="#D4E3DA", edgecolors="none", alpha=0.82, zorder=3, rasterized=False))
        ax_a.add_collection(PolyCollection(pa_pos, facecolors="#8EC4AE", edgecolors="#156058", linewidths=0.25, alpha=0.92, zorder=4, rasterized=False))
        # Crisp coastline outline ON TOP of CAPAD polygons so mainland & Tasmania coasts stay razor-sharp!
        ax_a.add_collection(PolyCollection(aus_polys, facecolors="none", edgecolors=COAST_AUS, linewidths=0.68, zorder=4.5, rasterized=False))

        cmap_al = mcolors.LinearSegmentedColormap.from_list(
            "aus_alien", ["#1B786E", "#6BB3A3", "#EFE2BE", "#E0904B", "#B83B2E", "#7A1C24"], N=256
        )
        norm_al = mcolors.Normalize(vmin=0.0, vmax=35.0)
        sizes = 3.2 + 2.7 * np.log1p(aus_agg["n"].to_numpy())
        ax_a.scatter(
            aus_agg["gx"], aus_agg["gy"], s=sizes,
            c=cmap_al(norm_al(np.clip(aus_agg["alien_pct"].to_numpy(), 0.0, 35.0))),
            edgecolors="#222222", linewidths=0.16, alpha=0.92, zorder=5, rasterized=False,
        )

        # Clean 500 km scale bar & North arrow
        sb_x0, sb_y = -2020000.0, -4560000.0
        ax_a.plot([sb_x0, sb_x0 + 500000.0], [sb_y, sb_y], color="#111111", lw=1.25, zorder=6)
        ax_a.plot([sb_x0, sb_x0], [sb_y - 45000, sb_y + 45000], color="#111111", lw=0.75, zorder=6)
        ax_a.plot([sb_x0 + 500000.0, sb_x0 + 500000.0], [sb_y - 45000, sb_y + 45000], color="#111111", lw=0.75, zorder=6)
        ax_a.text(sb_x0 + 250000.0, sb_y + 90000, "500 km", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#111111")

        nx, ny = 2020000.0, -1480000.0
        ax_a.annotate("", xy=(nx, ny + 310000), xytext=(nx, ny),
                      arrowprops=dict(arrowstyle="-|>", color="#111111", lw=0.85, mutation_scale=7), zorder=6)
        ax_a.text(nx, ny + 355000, "N", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#111111")

        # Clean CAPAD legend box over upper-left Indian Ocean
        ax_a.add_patch(mpatches.Rectangle((-2050000, -1500000), 210000, 140000, facecolor="#8EC4AE", edgecolor="#156058", lw=0.35, zorder=6))
        ax_a.text(-1790000, -1430000, "Positive 2-crit PA", va="center", ha="left", fontsize=5.15, color="#111111")
        ax_a.add_patch(mpatches.Rectangle((-2050000, -1730000), 210000, 140000, facecolor="#D4E3DA", edgecolor="#7A8A82", lw=0.25, zorder=6))
        ax_a.text(-1790000, -1660000, "Other CAPAD PAs", va="center", ha="left", fontsize=5.15, color="#222222")

        ax_a.set_xlim(xmin, xmax); ax_a.set_ylim(ymin, ymax); ax_a.set_aspect("equal")
        ax_a.set_xticks([]); ax_a.set_yticks([])
        for sp in ax_a.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.55); sp.set_color(FRAME_COL)

        cax = fig.add_axes([0.085, 0.594, 0.335, 0.012])
        gs_c = np.linspace(0.0, 35.0, 96)
        for gi in range(len(gs_c) - 1):
            cax.add_patch(mpatches.Rectangle((gs_c[gi], 0.0), gs_c[gi + 1] - gs_c[gi], 1.0,
                                             facecolor=cmap_al(norm_al(0.5 * (gs_c[gi] + gs_c[gi + 1]))), edgecolor="none"))
        cax.set_xlim(0.0, 35.0); cax.set_ylim(0.0, 1.0); cax.set_yticks([])
        cax.set_xticks([0, 10, 20, 35]); cax.set_xticklabels(["0%", "10%", "20%", "≥35%"], fontsize=5.5)
        cax.tick_params(length=2.0, width=0.45, pad=1.2)
        for sp in cax.spines.values():
            sp.set_linewidth(0.45); sp.set_color("#444444")
        cax.set_title("Mean naturalized alien plant cover (%)", fontsize=5.65, pad=2.0, color="#222222")

        # Panel b: Wauchope-2022-Style Pure-Vector Alluvial Sign Decomposition (verbatim Variant A)
        add_panel_label(fig, 0.520, 0.986, "b", "Cumming (2025) 2-criterion sign decomposition", dx=0.024, style="A")
        ax_b = fig.add_axes([0.525, 0.608, 0.460, 0.345])
        c20, c88 = s2["cumming"]["2020"], s2["cumming"]["1988"]
        n_tot = int(c20["tested_g1"])
        n_eith = int(c20["either_2crit"])
        n_pos_any = int(c20["positive_2crit"])
        n_neg_any = int(c20["negative_2crit"])
        n_pos_only = n_eith - n_neg_any
        n_dual = n_pos_any + n_neg_any - n_eith
        n_neg_only = n_eith - n_pos_any
        n_none = n_tot - n_eith

        gap = 0.018
        r_none = (0.0, n_none / n_tot)
        r_neg = (r_none[1] + gap, r_none[1] + gap + n_neg_only / n_tot)
        r_dual = (r_neg[1] + gap, r_neg[1] + gap + n_dual / n_tot)
        r_pos = (r_dual[1] + gap, r_dual[1] + gap + n_pos_only / n_tot)
        ymax_s = r_pos[1]
        l_none = (0.0, n_none / n_tot)
        l_eith_lo, l_eith_hi = l_none[1] + gap, ymax_s
        h_eith = l_eith_hi - l_eith_lo
        l_s0 = l_eith_lo
        l_s1 = l_s0 + h_eith * (n_neg_only / n_eith)
        l_s2 = l_s1 + h_eith * (n_dual / n_eith)
        l_s3 = l_eith_hi
        xL0, xL1, xR0, xR1 = 0.08, 0.24, 0.56, 0.72

        draw_bezier_ribbon(ax_b, xL1, l_none[0], l_none[1], xR0, r_none[0], r_none[1], "#CBD4DE", alpha=0.55)
        draw_bezier_ribbon(ax_b, xL1, l_s0, l_s1, xR0, r_neg[0], r_neg[1], P["crimson"], alpha=0.45)
        draw_bezier_ribbon(ax_b, xL1, l_s1, l_s2, xR0, r_dual[0], r_dual[1], P["amber"], alpha=0.52)
        draw_bezier_ribbon(ax_b, xL1, l_s2, l_s3, xR0, r_pos[0], r_pos[1], P["teal"], alpha=0.58)
        for (x0, x1, y0, y1, fc) in [
            (xL0, xL1, l_none[0], l_none[1], "#CBD4DE"),
            (xL0, xL1, l_eith_lo, l_eith_hi, "#3A5F7D"),
            (xR0, xR1, r_none[0], r_none[1], "#CBD4DE"),
            (xR0, xR1, r_neg[0], r_neg[1], P["crimson"]),
            (xR0, xR1, r_dual[0], r_dual[1], P["amber"]),
            (xR0, xR1, r_pos[0], r_pos[1], P["teal"]),
        ]:
            ax_b.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=fc, edgecolor="#111111", lw=0.45, zorder=4))

        ax_b.text(0.5 * (xL0 + xL1), 0.5 * (l_eith_lo + l_eith_hi), "71.5%\n(2,189)", ha="center", va="center", fontsize=5.8, fontweight="bold", color="white", zorder=5)
        ax_b.text(0.5 * (xL0 + xL1), 0.5 * (l_none[0] + l_none[1]), "28.5%\n(874)", ha="center", va="center", fontsize=5.4, color="#333333", zorder=5)
        ax_b.text(0.5 * (xL0 + xL1), ymax_s + 0.04, "Published\neither-sign", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#222222", linespacing=1.08)
        ax_b.text(0.5 * (xR0 + xR1), ymax_s + 0.04, "Exact sign\npartition", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#222222", linespacing=1.08)

        for (y0, y1, txt, col, bold) in [
            (r_pos[0], r_pos[1], f"Positive only\n{100*n_pos_only/n_tot:.1f}% ({n_pos_only})", P["teal"], True),
            (r_dual[0], r_dual[1], f"Dual-sign (+ & −)\n{100*n_dual/n_tot:.1f}% ({n_dual})", "#A85D15", False),
            (r_neg[0], r_neg[1], f"Negative only\n{100*n_neg_only/n_tot:.1f}% ({n_neg_only:,})", P["crimson"], True),
            (r_none[0], r_none[1], f"No 2-crit\n{100*n_none/n_tot:.1f}% ({n_none})", "#555555", False),
        ]:
            ax_b.text(xR1 + 0.03, 0.5 * (y0 + y1), txt, ha="left", va="center", fontsize=5.45, color=col, fontweight="bold" if bold else "normal", linespacing=1.08)

        ax_b.text(
            0.02, -0.08,
            rf"2020 ($\it{{n}}$ = {n_tot:,}): Any pos. = {c20['positive_2crit_pct_of_g1']:.1f}% ({n_pos_any}) | "
            f"Any neg. = {100*n_neg_any/n_tot:.1f}% ({n_neg_any:,})\n"
            rf"1988 ($\it{{n}}$ = {int(c88['tested_g1']):,}): Either = {c88['either_2crit_pct_of_g1']:.1f}% | "
            f"Any pos. = {c88['positive_2crit_pct_of_g1']:.1f}% | G2 = {c88['g2_positive_pct']:.1f}% / {c20['g2_positive_pct']:.1f}%",
            ha="left", va="top", fontsize=5.1, color="#555555", linespacing=1.24,
        )
        ax_b.set_xlim(0.0, 1.18); ax_b.set_ylim(-0.26, ymax_s + 0.16); ax_b.axis("off")

        # Panel c: Same-Polygon Collision Curves (verbatim Variant A)
        add_panel_label(fig, 0.012, 0.556, "c", r"Collision in strictly positive 2-crit PAs ($\it{n}$ = 3,314)", dx=0.024, style="A")
        ax_c = fig.add_axes([0.090, 0.308, 0.390, 0.218])
        rings = ["Interior", "0-2km", "2-5km", "5-10km", "10-25km"]
        rx = np.arange(len(rings), dtype=float)

        def extract_ring(samp, out, ref, scale=1.0):
            es, ss = [], []
            for r in rings:
                if r == ref:
                    es.append(0.0); ss.append(0.0)
                else:
                    row = get_row(df2, sample=samp, model="ring", outcome=out, term=r, reference=ref)
                    es.append(float(row["estimate"]) * scale); ss.append(float(row["se"]) * scale)
            return np.array(es), np.array(ss)

        tc_e, tc_s = extract_ring("cumming_pos_2crit_2020", "tree_cover_earthenv", "Interior", 1.0)
        al_e, al_s = extract_ring("cumming_pos_2crit_2020", "alien_cover_share", "Interior", 100.0)
        iv_e, iv_s = extract_ring("cumming_pos_2crit_2020", "invasive_cover_share", "Interior", 100.0)
        nr_e, nr_s = extract_ring("cumming_pos_2crit_2020", "native_narrow_cover_share", "Interior", 100.0)

        ax_c.axhline(0.0, color="#777777", ls="--", lw=0.55, zorder=1)
        ax_c.axvspan(0.5, 2.5, color="#F2F6FA", zorder=0)
        ax_c.text(1.5, 10.6, "Cumming 0–5 km\npositive-spillover zone", ha="center", va="top", fontsize=5.3, color="#3A5F7D", style="italic")
        for es, ss, col, mk, ls, lbl in [
            (tc_e, tc_s, P["green"], "o", "-", "Tree cover (ns)"),
            (al_e, al_s, P["crimson"], "s", "-", "GloNAF alien cover"),
            (iv_e, iv_s, P["amber"], "^", "--", "GRIIS invasive cover"),
            (nr_e, nr_s, P["plum"], "D", "-", "Narrow native cover"),
        ]:
            ax_c.fill_between(rx, es - 1.96 * ss, es + 1.96 * ss, color=col, alpha=0.13, lw=0, zorder=2)
            ax_c.plot(rx, es, ls=ls, marker=mk, color=col, mfc=col, mec="white", mew=0.35, ms=3.5, lw=1.15, label=lbl, zorder=3)
        ax_c.text(1.06, al_e[1] + 0.85, f"+{al_e[1]:.2f} pp*", fontsize=5.55, color=P["crimson"], fontweight="bold")
        ax_c.annotate(f"−{abs(nr_e[1]):.2f} pp**", xy=(1.0, nr_e[1]), xytext=(2.25, -3.55),
                      fontsize=5.55, color=P["plum"], fontweight="bold", ha="center", va="center",
                      arrowprops=dict(arrowstyle="-", color=P["plum"], lw=0.55))
        ax_c.set_xticks(rx); ax_c.set_xticklabels(["Int.", "0–2", "2–5", "5–10", "10–25"])
        ax_c.set_xlabel("Distance outside PA boundary (km)"); ax_c.set_ylabel("Difference from interior (pp, 95% CI)")
        ax_c.set_ylim(-6.8, 11.2); ax_c.legend(loc="lower left", fontsize=5.15, handlelength=1.35, borderaxespad=0.2)

        # Panel d: Connected Cleveland Dumbbell — High HFP vs Low HFP (verbatim Variant A)
        add_panel_label(fig, 0.520, 0.556, "d", "Pressure amplification in G2-positive PAs", dx=0.024, style="A")
        ax_d = fig.add_axes([0.665, 0.308, 0.312, 0.218])
        items_d = [
            ("alien_cover_share", "Interior", "Alien cover\n(vs interior)", 100.0),
            ("alien_sp_share", "Interior", "Alien sp. share\n(vs interior)", 100.0),
            ("invasive_sp_share", "Interior", "GRIIS invasive\n(vs interior)", 100.0),
            ("native_narrow_sp_share", "Interior", "Narrow native\n(vs interior)", 100.0),
            ("native_narrow_cover_share", ">25km", "Narrow cover\n(vs >25 km)", 100.0),
        ]
        yd = np.arange(len(items_d))[::-1]
        ax_d.axvline(0.0, color="#777777", ls="--", lw=0.55, zorder=1)
        for i, (col, ref, lbl, sc) in enumerate(items_d):
            y = yd[i]
            r_hi = get_row(df2, sample="positive_high_hfp", model="ring", outcome=col, term="0-2km", reference=ref)
            r_lo = get_row(df2, sample="positive_low_hfp", model="ring", outcome=col, term="0-2km", reference=ref)
            v_hi, s_hi = float(r_hi["estimate"]) * sc, float(r_hi["se"]) * sc
            v_lo, s_lo = float(r_lo["estimate"]) * sc, float(r_lo["se"]) * sc
            ax_d.plot([v_lo, v_hi], [y, y], color="#AEB6BF", lw=1.4, zorder=2)
            ax_d.hlines(y + 0.14, v_hi - 1.96 * s_hi, v_hi + 1.96 * s_hi, color=P["crimson"], lw=1.0, zorder=3)
            ax_d.hlines(y - 0.14, v_lo - 1.96 * s_lo, v_lo + 1.96 * s_lo, color=P["blue"], lw=0.9, zorder=3)
            ax_d.plot(v_hi, y + 0.14, "o", color=P["crimson"], mfc=P["crimson"], ms=3.9, zorder=4, label=r"High HFP ($\it{n}$ = 3,333)" if i == 0 else None)
            ax_d.plot(v_lo, y - 0.14, "s", color=P["blue"], mfc="white", mec=P["blue"], mew=0.8, ms=3.5, zorder=4, label=r"Low HFP ($\it{n}$ = 4,316)" if i == 0 else None)
            st = p_stars(float(r_hi["p_value"]))
            if st:
                xp = (v_hi + 1.96 * s_hi) + 0.28 if v_hi >= 0 else (v_hi - 1.96 * s_hi) - 0.28
                ax_d.text(xp, y + 0.14, st, va="center", ha="left" if v_hi >= 0 else "right", fontsize=5.9, color=P["crimson"], fontweight="bold")
        ax_d.set_yticks(yd); ax_d.set_yticklabels([it[2] for it in items_d], fontsize=5.75)
        ax_d.set_xlim(-3.4, 9.8); ax_d.set_ylim(-0.65, 4.65); ax_d.set_xlabel("0–2 km contrast (pp, 95% CI)")
        ax_d.legend(loc="lower right", fontsize=5.35, handlelength=1.1, borderaxespad=0.2)

        # Panel e: Split Mechanism Strip — 3-Way Dose–Response vs Null Placebo (verbatim Variant A)
        add_panel_label(fig, 0.012, 0.246, "e", r"Three-way dose–response (0–5 km × G2 × HFP; $\it{n}$ = 4,000) vs pre-gazettal future-PA placebo ($\it{n}$ = 2,412)", dx=0.024, style="A")
        ax_e1 = fig.add_axes([0.195, 0.056, 0.305, 0.160])
        items_e1 = [("alien_cover_share", "Alien cover", P["crimson"]), ("invasive_sp_share", "GRIIS invasive", P["amber"]), ("native_narrow_cover_share", "Narrow native cover", P["plum"])]
        ye1 = np.arange(len(items_e1))[::-1]
        ax_e1.axvline(0.0, color="#666666", ls="--", lw=0.55, zorder=1); ax_e1.axvspan(-4.4, 7.4, color="#FDF9F8", zorder=0)
        for i, (out, lbl, col) in enumerate(items_e1):
            y = ye1[i]
            row = get_row(df2, sample="cumming_pos_any_2020", model="interaction_cumming_max_g2_2020_HFP_z",
                          outcome=out, term="ring_0_5km:cumming_max_g2_2020:HFP_z", reference=">25km")
            est, se, pv = float(row["estimate"]) * 100.0, float(row["se"]) * 100.0, float(row["p_value"])
            ax_e1.barh(y, est, height=0.36, color=col, alpha=0.20, edgecolor="none", zorder=2)
            ax_e1.hlines(y, est - 1.96 * se, est + 1.96 * se, color=col, lw=1.15, zorder=3)
            ax_e1.plot(est, y, "o", color=col, mfc=col, mec="white", mew=0.35, ms=4.0, zorder=4)
            tag = f"{fmt_signed(est, 2)}{p_stars(pv)}" if pv < 0.05 else rf"{fmt_signed(est, 2)} ($\it{{P}}$ = {pv:.3f})"
            xp = est + 1.96 * se + 0.18 if est >= 0 else est - 1.96 * se - 0.18
            ax_e1.text(xp, y, tag, va="center", ha="left" if est >= 0 else "right", fontsize=5.35, color=col, fontweight="bold" if pv < 0.05 else "normal")
        ax_e1.set_yticks(ye1); ax_e1.set_yticklabels([it[1] for it in items_e1], fontsize=5.85)
        ax_e1.set_ylim(-0.6, 2.65); ax_e1.set_xlim(-4.4, 7.4)
        ax_e1.set_xticks([-4, -2, 0, 2, 4, 6]); ax_e1.set_xticklabels(["−4", "−2", "0", "+2", "+4", "+6"])
        ax_e1.set_xlabel("3-way interaction (pp, 95% CI)")
        ax_e1.text(0.98, 0.94, "Dose–response", transform=ax_e1.transAxes, ha="right", va="top", fontsize=5.5, color=P["darkred"], style="italic")

        ax_e2 = fig.add_axes([0.695, 0.056, 0.282, 0.160])
        items_e2 = [("alien_sp_share", "Future PA: alien share", 100.0), ("native_narrow_sp_share", "Future PA: narrow native", 100.0), ("tree_cover_earthenv", "Future PA: tree cover", 1.0)]
        ye2 = np.arange(len(items_e2))[::-1]
        ax_e2.axvline(0.0, color="#666666", ls="--", lw=0.55, zorder=1); ax_e2.axvspan(-7.4, 12.2, color="#F3F5F8", zorder=0)
        for i, (out, lbl, sc) in enumerate(items_e2):
            y = ye2[i]
            row = get_row(df2, sample="future_pa_placebo", model="ring", outcome=out, term="0-5km", reference=">25km")
            est, se, pv = float(row["estimate"]) * sc, float(row["se"]) * sc, float(row["p_value"])
            ax_e2.hlines(y, est - 1.96 * se, est + 1.96 * se, color=P["slate"], lw=1.1, zorder=3)
            ax_e2.plot(est, y, "s", color=P["slate"], mfc="white", mec=P["slate"], mew=0.85, ms=3.8, zorder=4)
            ax_e2.text(est + 1.96 * se + 0.30, y, f"{fmt_signed(est, 2)} ({fmt_p(pv)})", va="center", ha="left", fontsize=5.15, color="#555555")
        ax_e2.set_yticks(ye2); ax_e2.set_yticklabels([it[1] for it in items_e2], fontsize=5.8)
        ax_e2.set_ylim(-0.6, 2.65); ax_e2.set_xlim(-7.4, 12.2)
        ax_e2.set_xticks([-5, 0, 5, 10]); ax_e2.set_xticklabels(["−5", "0", "+5", "+10"])
        ax_e2.set_xlabel("Pre-gazettal placebo (pp, 95% CI)")
        ax_e2.text(0.98, 0.94, "Null placebo", transform=ax_e2.transAxes, ha="right", va="top", fontsize=5.5, color=P["slate"], style="italic")

        out_pdf = LOCK_DIR / "Fig3_Locked_v3.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


# ==============================================================================
# LOCKED FIG 4 (Variant A — No map, already 30/30 verified)
# ==============================================================================
def build_locked_fig4():
    out_pdf = LOCK_DIR / "Fig4_Locked_v3.pdf"
    shutil.copy2(V2_SRC_DIR / "Fig4_v2.pdf", out_pdf)
    return verify_and_render(out_pdf, 162.0)


# ==============================================================================
# LOCKED FIG 5 (Variant A + High-Contrast Sea-Blue Ocean, Ivory Land & Sharp Coastlines)
# ==============================================================================
def compute_latitudinal_profile(g05: pd.DataFrame):
    sub = g05[g05["in_aoa_frac"] >= 0.50].copy()
    w_col = "n_px" if "n_px" in sub.columns else ("perim_km2" if "perim_km2" in sub.columns else None)
    sub["w"] = sub[w_col].to_numpy(dtype=float) if w_col else 1.0
    bins = np.arange(-55.0, 77.5, 2.5)
    rows = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        sl = sub[(sub["lat_c"] >= b0) & (sub["lat_c"] < b1)]
        if len(sl) < 6:
            continue
        vals, ws = sl["mean_giri"].to_numpy(dtype=float), sl["w"].to_numpy(dtype=float)
        wsum = ws.sum()
        if wsum <= 0:
            continue
        order = np.argsort(vals)
        v_s, w_s = vals[order], np.cumsum(ws[order]) / wsum
        lat_mid = 0.5 * (b0 + b1)
        _, y_rob = TF_ROBIN.transform(0.0, lat_mid)
        rows.append(dict(lat=lat_mid, y_rob=float(y_rob), mean=float(np.sum(vals * ws) / wsum),
                         q25=float(np.interp(0.25, w_s, v_s)), q75=float(np.interp(0.75, w_s, v_s))))
    return pd.DataFrame(rows)


def build_locked_fig5(g05, df_bio, df_cnt, df_cv, df_cal, summ, basemap, quads):
    land_polys, frame_poly, grat_lines, bounds = basemap
    h_mm = 166.0
    P = PAL_A
    COL_CLS = {"high_ill": "#B83B2E", "mod_gr": "#E0A458", "ver_pos": "#1B786E", "nongr": "#8E9AA6", "out_aoa": AOA_SLATE}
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

        # Panel b: Vertically Locked Latitudinal GIRI Profile (verbatim Variant A)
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
        ax_lat.set_yticks(tick_ys); ax_lat.set_yticklabels(["40°S", "20°S", "0°", "20°N", "40°N", "60°N"], fontsize=5.6)
        ax_lat.set_xlim(0.08, 0.68); ax_lat.set_xticks([0.15, 0.35, 0.50, 0.65]); ax_lat.set_xticklabels(["0.15", "0.35", "0.50", "0.65"], fontsize=5.6)
        ax_lat.set_xlabel("GIRI (mean, IQR)", fontsize=6.2, labelpad=2.0)
        _, y_eq = TF_ROBIN.transform(0.0, 0.0)
        ax_lat.axhline(y_eq, color="#BBBBBB", ls=":", lw=0.45, zorder=1)
        ax_lat.text(0.515, TF_ROBIN.transform(0.0, 56.0)[1], "Temperate\npeak", fontsize=5.0, color=P["darkred"], ha="left", va="center", style="italic", linespacing=1.05)
        ax_lat.annotate("Tropical\ntrough", xy=(0.14, TF_ROBIN.transform(0.0, 0.0)[1]), xytext=(0.37, TF_ROBIN.transform(0.0, 2.0)[1]),
                        fontsize=5.0, color=P["teal"], ha="left", va="center", style="italic", linespacing=1.05,
                        arrowprops=dict(arrowstyle="->", color=P["teal"], lw=0.55))

        # Middle Band: Compact Colorbar + Global 14.81 M km^2 Target 3 Bar
        cax = fig.add_axes([0.025, 0.458, 0.330, 0.013])
        grad = np.linspace(0.20, 0.72, 128)
        for gi in range(len(grad) - 1):
            cax.add_patch(mpatches.Rectangle((grad[gi], 0.0), grad[gi + 1] - grad[gi], 1.0,
                                             facecolor=cmap_giri(norm_giri(0.5 * (grad[gi] + grad[gi + 1]))), edgecolor="none"))
        cax.set_xlim(0.20, 0.72); cax.set_ylim(0.0, 1.0); cax.set_yticks([])
        cax.axvline(0.35, color="#14665E", lw=0.85, ls="--"); cax.axvline(0.50, color="#731722", lw=0.85, ls="--")
        cax.set_xticks([0.20, 0.35, 0.50, 0.65, 0.72]); cax.set_xticklabels(["0.20", "0.35", "0.50", "0.65", "0.72"], fontsize=5.7)
        cax.tick_params(length=2.0, width=0.45, pad=1.3)
        for sp in cax.spines.values():
            sp.set_linewidth(0.45); sp.set_color("#444444")
        cax.set_title("Composite GIRI (<0.35 verified pos. | ≥0.50 high illusion)", fontsize=5.8, pad=2.5, color="#222222")

        ax_bar = fig.add_axes([0.415, 0.458, 0.563, 0.016])
        tot = float(g["perim_0_5km_total_km2"])
        segs = [
            (g["high_risk_green_illusion_km2"] / tot, COL_CLS["high_ill"]),
            (g["moderate_risk_green_edge_km2"] / tot, COL_CLS["mod_gr"]),
            (g["verified_positive_spillover_km2"] / tot, COL_CLS["ver_pos"]),
            (g["nongreen_edge_km2"] / tot, COL_CLS["nongr"]),
            (g["outside_aoa_km2"] / tot, COL_CLS["out_aoa"]),
        ]
        xcur = 0.0
        for frac, col in segs:
            ax_bar.add_patch(mpatches.Rectangle((xcur, 0.0), frac, 1.0, facecolor=col, edgecolor="white", lw=0.5))
            if frac >= 0.14:
                tc = "white" if col in (COL_CLS["high_ill"], COL_CLS["ver_pos"]) else "#222222"
                ax_bar.text(xcur + 0.5 * frac, 0.5, f"{100*frac:.1f}%", ha="center", va="center", fontsize=5.2, fontweight="bold", color=tc)
            xcur += frac
        ax_bar.set_xlim(0.0, 1.0); ax_bar.set_ylim(0.0, 1.0); ax_bar.axis("off")
        ax_bar.set_title("Global Target 3 partition (14.81 M km²): 96.0% of high-erosion edges are green",
                         fontsize=5.65, pad=2.5, loc="left", color="#222222")

        key_items = [
            (COL_CLS["high_ill"], "High illusion (2.23 M)"),
            (COL_CLS["mod_gr"], "Mod. green (4.68 M)"),
            (COL_CLS["ver_pos"], "Verified pos. (4.90 M)"),
            (COL_CLS["nongr"], "Non-green (0.62 M)"),
            (COL_CLS["out_aoa"], "Outside AOA (2.38 M km²)"),
        ]
        fig.legend(handles=[mpatches.Patch(facecolor=c, edgecolor="none", label=l) for c, l in key_items],
                   loc="upper left", bbox_to_anchor=(0.408, 0.453), ncol=3, frameon=False,
                   fontsize=5.15, handlelength=0.85, handletextpad=0.28, columnspacing=0.65, labelspacing=0.18)

        # Bottom Row: Panels c, d, e (verbatim Variant A)
        add_panel_label(fig, 0.012, 0.376, "c", "Target 3 by biome", dx=0.022, style="A")
        ax_c = fig.add_axes([0.155, 0.068, 0.222, 0.275])
        bio_sub = df_bio[(df_bio["biome_id"] >= 1) & (df_bio["biome_id"] <= 14)].sort_values("perim_0_5km_total_km2", ascending=False).head(9).iloc[::-1].reset_index(drop=True)
        yc_b = np.arange(len(bio_sub)); left = np.zeros(len(bio_sub))
        for col_k, ck in [("high_risk_green_illusion_km2", "high_ill"), ("moderate_risk_green_edge_km2", "mod_gr"),
                          ("verified_positive_spillover_km2", "ver_pos"), ("nongreen_edge_km2", "nongr"), ("outside_aoa_km2", "out_aoa")]:
            vals = bio_sub[col_k].to_numpy() / 1e6
            ax_c.barh(yc_b, vals, left=left, height=0.66, color=COL_CLS[ck], edgecolor="none")
            left += vals
        ax_c.set_yticks(yc_b); ax_c.set_yticklabels([BIOME_SHORT.get(int(i), str(i)) for i in bio_sub["biome_id"]], fontsize=5.95)
        ax_c.set_xlabel("0–5 km perimeter (M km²)", fontsize=6.6); ax_c.set_xticks([0, 1, 2, 3])

        add_panel_label(fig, 0.408, 0.376, "d", "Top hotspot nations", dx=0.022, style="A")
        ax_d = fig.add_axes([0.502, 0.068, 0.175, 0.275])
        cnt_sub = df_cnt[df_cnt["iso3"] != "UNK"].head(9).iloc[::-1].reset_index(drop=True)
        yd_c = np.arange(len(cnt_sub))
        hi_v, md_v, vp_v = cnt_sub["high_risk_green_illusion_km2"].to_numpy() / 1e6, cnt_sub["moderate_risk_green_edge_km2"].to_numpy() / 1e6, cnt_sub["verified_positive_spillover_km2"].to_numpy() / 1e6
        ax_d.barh(yd_c, hi_v, height=0.66, color=COL_CLS["high_ill"])
        ax_d.barh(yd_c, md_v, left=hi_v, height=0.66, color=COL_CLS["mod_gr"])
        ax_d.barh(yd_c, vp_v, left=hi_v + md_v, height=0.66, color=COL_CLS["ver_pos"])
        ax_d.set_yticks(yd_c); ax_d.set_yticklabels([COUNTRY_SHORT.get(n, n) for n in cnt_sub["name"]], fontsize=5.95)
        ax_d.set_xlabel("Green perimeter (M km²)", fontsize=6.6)
        xmax_d = float(np.max(hi_v + md_v + vp_v))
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
        ax_e.set_xlabel("Predicted risk (2° Block-CV)", fontsize=6.5); ax_e.set_ylabel("Observed event rate", fontsize=6.5, labelpad=2.0)
        ax_e.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none",
                    fontsize=5.2, handlelength=1.05, handletextpad=0.28, labelspacing=0.22, borderpad=0.18,
                    title="Model (AUROC)", title_fontsize=5.35)

        out_pdf = LOCK_DIR / "Fig5_Locked_v3.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


# ==============================================================================
# LOCKED ED FIG 1 (Variant C + High-Contrast Sea-Blue Ocean, Ivory Land, Sharp Coastlines & Indigo SD)
# ==============================================================================
def build_locked_edfig1(g05, df_str, df_sens, basemap, quads):
    land_polys, frame_poly, grat_lines, bounds = basemap
    h_mm = 160.0
    P = PAL_C
    cmap_c = mcolors.LinearSegmentedColormap.from_list(
        "cls_ed_f", [P["forest"], "#8EC0A7", "#F3EFE4", P["ochre"], P["burgundy"], P["wine"]], N=256
    )
    # Indigo-violet SD scale so low-SD values never visually blend with sea-blue ocean!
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

        # (b) Framed High-Contrast Ensemble Epistemic s.d. Map (Indigo-Violet vs Sea-Blue Ocean!)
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

        # (c) Connected Dumbbell Contrast of Governance Tier x Ring (verbatim Variant C)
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

        # (d) Classic Sensitivity Bars (verbatim Variant C)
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

        out_pdf = LOCK_DIR / "EDFig1_Locked_v3.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


if __name__ == "__main__":
    print("=== Building User-Locked v3 Suite (High-Contrast Ocean/Land Cartography) ===", flush=True)
    basemap = build_robinson_basemap(-58.0, 84.0)
    g05, df_bio, df_cnt, df_cv, df_cal, df_str, df_sens, summ = load_p2b()
    quads = build_cell_quads_robinson(g05)

    out = [
        build_locked_fig1(basemap),
        build_locked_fig2(),
        build_locked_fig3(),
        build_locked_fig4(),
        build_locked_fig5(g05, df_bio, df_cnt, df_cv, df_cal, summ, basemap, quads),
        build_locked_edfig1(g05, df_str, df_sens, basemap, quads),
    ]
    (LOCK_DIR / "LOCKED_V3_FIGURES_AUDIT.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("=== ALL 6 LOCKED V3 FIGURES VERIFIED ===", flush=True)
