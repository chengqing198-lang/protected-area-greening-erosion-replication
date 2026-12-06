"""Build Nature Art Department v2 Figures 3 and 4 (100% frozen audited data, genuine Arial, 0 bitmaps).

Figure 3 (159.2 x 186.0 mm): Australia CAPAD 2020 x Cumming (2025) Nature Direct Collision (5 panels a–e)
  - a: Pure-vector Australia Map (EPSG:3577, Cumming exact bbox) showing CAPAD positive-spillover reserves
       and 10,987 Australian sPlotOpen plots colored by naturalized alien cover, 500 km scale bar & North arrow
  - b: Wauchope-2022-style pure-vector Alluvial Flow decomposing Cumming's 2020 71.5% either-sign (2,189/3,063)
       into 16.2% positive-only (497) + 14.7% dual-sign (450) [= 30.9% any positive] vs 40.5% negative-only (1,242)
  - c: Distance-decay cross-fence curves inside Cumming's strictly positive 2-criterion CAPAD polygons (n = 3,314)
  - d: Cleveland connected High-HFP vs Low-HFP dumbbell plot across G2-positive CAPAD reserves
  - e: Split mechanism strip: 3-way dose–response (0–5 km x G2 x HFP) vs shaded null pre-gazettal placebo (n = 2,412)

Figure 4 (159.2 x 162.0 mm): Global 93,390-Plot Biomes, Cropland Frontiers & Trait Spectrum (4 panels a–d)
  - a: Diverging horizontal lollipop plot of global 93,256-plot alien vs narrow-native split + cropland frontier
  - b: Cleveland connected-dot dumbbell chart across 6 global biomes (Alien cover vs Narrow native share wedge)
  - c: 2D Biome Compositional Phase-Space Quadrant Diagram (Delta beta_sim vs Delta Jaccard with 95% CI crosshairs)
  - d: Bidirectional Leaf–Height–Seed Functional Trait Spectrum (Conservative competitor vs Acquisitive colonizer)
"""
import json
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyproj
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath

from nature_art_style import (
    C_AMBER,
    C_AOA,
    C_BLUE,
    C_CHARCOAL,
    C_COAST,
    C_CRIMSON,
    C_DARKRED,
    C_GREEN,
    C_LAND,
    C_MUTED,
    C_PLUM,
    C_SLATE,
    C_TEAL,
    CAPAD_SHP,
    NE_COUNTRIES_50M,
    P2A_DATA,
    P2A_RES,
    V2_DIR,
    add_panel_label,
    fmt_p,
    fmt_signed,
    nature_rc,
    p_stars,
    verify_and_render_png,
)


def get_row(df, **conds):
    m = pd.Series(True, index=df.index)
    for k, v in conds.items():
        m &= df[k] == v
    sub = df[m]
    if len(sub) == 0:
        raise ValueError(f"No row matching {conds}")
    return sub.iloc[0]


def draw_bezier_ribbon(ax, x0, y0_lo, y0_hi, x1, y1_lo, y1_hi, color, alpha=0.58, zorder=2):
    """Draw a smooth Wauchope-2022-style pure-vector cubic Bezier alluvial flow ribbon."""
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_lo),
        (xm, y0_lo), (xm, y1_lo), (x1, y1_lo),
        (x1, y1_hi),
        (xm, y1_hi), (xm, y0_hi), (x0, y0_hi),
        (x0, y0_lo),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    patch = mpatches.PathPatch(
        MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder, rasterized=False
    )
    ax.add_patch(patch)


def build_australia_map_layers():
    """Load Natural Earth Australia outline + CAPAD positive polygons + 10,987 plots in EPSG:3577."""
    # Exact Cumming 2025 Nature mainland Australian Albers bounding box (with subtle Tasmania extension)
    xmin, xmax = -2180000.0, 2320000.0
    ymin, ymax = -4920000.0, -960000.0

    # Natural Earth 50m Australia outline -> EPSG:3577
    countries = gpd.read_file(NE_COUNTRIES_50M)
    aus_gdf = countries[countries["ISO_A3_EH"] == "AUS"].to_crs("EPSG:3577")
    aus_polys = []
    for geom in aus_gdf.geometry:
        geoms = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        for poly in geoms:
            coords = np.asarray(poly.exterior.coords, dtype=np.float64)
            # Exclude distant sub-Antarctic islands outside mainland + Tasmania box
            if coords[:, 0].max() < xmin or coords[:, 0].min() > xmax:
                continue
            if coords[:, 1].max() < ymin or coords[:, 1].min() > ymax:
                continue
            aus_polys.append(coords)

    # Load 10,987 collided Australian sPlotOpen plots and project to EPSG:3577
    aus_df = pd.read_parquet(
        P2A_DATA / "australia_capad_collision_panel.parquet",
        columns=["Longitude", "Latitude", "alien_cover_share", "cumming_has_pos_2crit_2020_all", "nearest_objecti_all"],
    )
    tf_aus = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3577", always_xy=True)
    px, py = tf_aus.transform(aus_df["Longitude"].to_numpy(), aus_df["Latitude"].to_numpy())
    aus_df["x"] = px
    aus_df["y"] = py
    aus_df = aus_df[
        (aus_df["x"] >= xmin) & (aus_df["x"] <= xmax) & (aus_df["y"] >= ymin) & (aus_df["y"] <= ymax)
    ].copy()

    # Load CAPAD 2020 polygons and simplify slightly (10 km tolerance) for crisp ultra-clean vector footprints
    cap = gpd.read_file(CAPAD_SHP, columns=["OBJECTI", "GIS_ARE", "geometry"])
    pos_ids = set(aus_df.loc[aus_df["cumming_has_pos_2crit_2020_all"] == 1, "nearest_objecti_all"].dropna().unique())
    cap_main = cap.cx[xmin:xmax, ymin:ymax]
    # Keep visible reserves >= 150 km2 for clean continental basemap texture + all collided positive reserves
    cap_vis = cap_main[(cap_main["GIS_ARE"] >= 150.0) | (cap_main["OBJECTI"].isin(pos_ids))].copy()
    cap_vis["geom_s"] = cap_vis.geometry.simplify(8000.0, preserve_topology=True)

    pa_other_polys, pa_pos_polys = [], []
    for _, row in cap_vis.iterrows():
        g = row["geom_s"]
        if g is None or g.is_empty:
            continue
        is_pos = row["OBJECTI"] in pos_ids
        geoms = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
        for poly in geoms:
            if poly.geom_type != "Polygon":
                continue
            coords = np.asarray(poly.exterior.coords, dtype=np.float64)
            if len(coords) >= 4:
                (pa_pos_polys if is_pos else pa_other_polys).append(coords)

    # Aggregate 10,987 plots onto clean 38-km hex/grid cells (drop NaN alien_cover_share so zero black NaN dots!)
    aus_valid = aus_df.dropna(subset=["alien_cover_share"]).copy()
    grid_m = 38000.0
    aus_valid["gx"] = np.round(aus_valid["x"] / grid_m) * grid_m
    aus_valid["gy"] = np.round(aus_valid["y"] / grid_m) * grid_m
    agg = (
        aus_valid.groupby(["gx", "gy"], as_index=False)
        .agg(alien_pct=("alien_cover_share", lambda s: 100.0 * float(np.mean(s))), n=("alien_cover_share", "size"))
        .sort_values("alien_pct")
        .reset_index(drop=True)
    )
    print(
        f"  [FIG3 AUS MAP] {len(aus_df):,} plots -> {len(agg):,} 38-km cells | "
        f"{len(pa_pos_polys)} pos-2crit PA polys, {len(pa_other_polys)} other CAPAD polys",
        flush=True,
    )
    return (xmin, xmax, ymin, ymax), aus_polys, pa_other_polys, pa_pos_polys, agg


def build_fig3_v2():
    s2 = json.loads((P2A_RES / "pillar2_summary.json").read_text(encoding="utf-8"))
    df2 = pd.read_csv(P2A_RES / "pillar2_australia_splotopen_capad_collision.csv")
    bounds, aus_polys, pa_other, pa_pos, aus_agg = build_australia_map_layers()
    xmin, xmax, ymin, ymax = bounds

    h_mm = 188.0
    with mpl.rc_context(nature_rc(h_mm)):
        fig = plt.figure()

        # =====================================================================
        # PANEL a: Pure-Vector Australia CAPAD x sPlotOpen Collision Map (EPSG:3577)
        # =====================================================================
        add_panel_label(
            fig, 0.012, 0.986, "a",
            r"Australia CAPAD collision ($\it{n}$ = 10,987 plots)", dx=0.024
        )
        ax_a = fig.add_axes([0.010, 0.618, 0.495, 0.340])
        ax_a.add_collection(
            PolyCollection(aus_polys, facecolors="#ECEEF1", edgecolors="#7A8490", linewidths=0.40, zorder=1, rasterized=False)
        )
        ax_a.add_collection(
            PolyCollection(pa_other, facecolors="#D5E4DC", edgecolors="none", alpha=0.80, zorder=2, rasterized=False)
        )
        ax_a.add_collection(
            PolyCollection(pa_pos, facecolors="#98C9B5", edgecolors="#1B786E", linewidths=0.22, alpha=0.92, zorder=3, rasterized=False)
        )

        cmap_al = mcolors.LinearSegmentedColormap.from_list(
            "aus_alien", ["#1B786E", "#6BB3A3", "#EFE2BE", "#E0904B", "#B83B2E", "#7A1C24"], N=256
        )
        norm_al = mcolors.Normalize(vmin=0.0, vmax=35.0)
        sizes = 3.2 + 2.8 * np.log1p(aus_agg["n"].to_numpy())
        ax_a.scatter(
            aus_agg["gx"], aus_agg["gy"], s=sizes,
            c=cmap_al(norm_al(np.clip(aus_agg["alien_pct"].to_numpy(), 0.0, 35.0))),
            edgecolors="#222222", linewidths=0.14, alpha=0.90, zorder=4, rasterized=False,
        )

        # Clean 500 km scale bar (bottom-left ocean, Brodie 2023 Nature style)
        sb_x0, sb_y = -2050000.0, -4560000.0
        ax_a.plot([sb_x0, sb_x0 + 500000.0], [sb_y, sb_y], color="#111111", lw=1.2, zorder=6)
        ax_a.plot([sb_x0, sb_x0], [sb_y - 45000, sb_y + 45000], color="#111111", lw=0.7, zorder=6)
        ax_a.plot([sb_x0 + 500000.0, sb_x0 + 500000.0], [sb_y - 45000, sb_y + 45000], color="#111111", lw=0.7, zorder=6)
        ax_a.text(sb_x0 + 250000.0, sb_y + 85000, "500 km", ha="center", va="bottom", fontsize=5.3, color="#111111")

        # Minimal North arrow (upper-right Coral Sea)
        nx, ny = 2050000.0, -1480000.0
        ax_a.annotate(
            "", xy=(nx, ny + 320000), xytext=(nx, ny),
            arrowprops=dict(arrowstyle="-|>", color="#111111", lw=0.8, mutation_scale=7), zorder=6,
        )
        ax_a.text(nx, ny + 365000, "N", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#111111")

        # Subtle CAPAD reserve key (upper-left Indian Ocean)
        ax_a.add_patch(mpatches.Rectangle((-2050000, -1500000), 210000, 140000, facecolor="#98C9B5", edgecolor="#1B786E", lw=0.35, zorder=6))
        ax_a.text(-1790000, -1430000, "Positive 2-crit PA", va="center", ha="left", fontsize=5.15, color="#222222")
        ax_a.add_patch(mpatches.Rectangle((-2050000, -1730000), 210000, 140000, facecolor="#D5E4DC", edgecolor="none", zorder=6))
        ax_a.text(-1790000, -1660000, "Other CAPAD PAs", va="center", ha="left", fontsize=5.15, color="#444444")

        ax_a.set_xlim(xmin, xmax)
        ax_a.set_ylim(ymin, ymax)
        ax_a.set_aspect("equal")
        ax_a.axis("off")

        # Pure-vector compact colorbar directly underneath Australia map
        cax = fig.add_axes([0.085, 0.594, 0.335, 0.012])
        gs_c = np.linspace(0.0, 35.0, 96)
        for gi in range(len(gs_c) - 1):
            cax.add_patch(
                mpatches.Rectangle(
                    (gs_c[gi], 0.0), gs_c[gi + 1] - gs_c[gi], 1.0,
                    facecolor=cmap_al(norm_al(0.5 * (gs_c[gi] + gs_c[gi + 1]))),
                    edgecolor="none", rasterized=False,
                )
            )
        cax.set_xlim(0.0, 35.0); cax.set_ylim(0.0, 1.0); cax.set_yticks([])
        cax.set_xticks([0, 10, 20, 35])
        cax.set_xticklabels(["0%", "10%", "20%", "≥35%"], fontsize=5.5)
        cax.tick_params(length=2.0, width=0.45, pad=1.2)
        for sp in cax.spines.values():
            sp.set_linewidth(0.45); sp.set_color("#444444")
        cax.set_title("Mean naturalized alien plant cover (%)", fontsize=5.65, pad=2.0, color="#222222")

        # =====================================================================
        # PANEL b: Wauchope-2022-Style Pure-Vector Alluvial Reclassification Flow
        # =====================================================================
        add_panel_label(
            fig, 0.520, 0.986, "b",
            "Cumming (2025) 2-criterion sign decomposition", dx=0.024
        )
        ax_b = fig.add_axes([0.525, 0.608, 0.460, 0.345])
        c20 = s2["cumming"]["2020"]
        c88 = s2["cumming"]["1988"]
        n_tot = int(c20["tested_g1"])          # 3,063
        n_eith = int(c20["either_2crit"])      # 2,189 (71.5%)
        n_pos_any = int(c20["positive_2crit"]) # 947 (30.9%)
        n_neg_any = int(c20["negative_2crit"]) # 1,692 (55.2%)
        n_pos_only = n_eith - n_neg_any        # 497 (16.2%)
        n_dual = n_pos_any + n_neg_any - n_eith  # 450 (14.7%)
        n_neg_only = n_eith - n_pos_any        # 1,242 (40.5%)
        n_none = n_tot - n_eith                # 874 (28.5%)
        assert n_pos_only + n_dual + n_neg_only + n_none == n_tot

        # Fractions stacked top-to-bottom in [0, 1] (with tiny 0.015 gap between strata)
        gap = 0.018
        # Right column (bottom to top: None, Negative only, Dual-sign, Positive only)
        r_none = (0.0, n_none / n_tot)
        r_neg = (r_none[1] + gap, r_none[1] + gap + n_neg_only / n_tot)
        r_dual = (r_neg[1] + gap, r_neg[1] + gap + n_dual / n_tot)
        r_pos = (r_dual[1] + gap, r_dual[1] + gap + n_pos_only / n_tot)
        ymax_s = r_pos[1]

        # Left column (bottom to top: No 2-crit, Published either-sign) aligned cleanly to same top
        l_none = (0.0, n_none / n_tot)
        l_eith_lo = l_none[1] + gap
        l_eith_hi = ymax_s
        # Exact proportional internal split inside l_eith
        h_eith = l_eith_hi - l_eith_lo
        f_neg_in = n_neg_only / n_eith
        f_dual_in = n_dual / n_eith
        f_pos_in = n_pos_only / n_eith
        l_s0 = l_eith_lo
        l_s1 = l_s0 + h_eith * f_neg_in
        l_s2 = l_s1 + h_eith * f_dual_in
        l_s3 = l_eith_hi

        xL0, xL1 = 0.08, 0.24
        xR0, xR1 = 0.56, 0.72

        # Draw smooth Bezier flow ribbons
        draw_bezier_ribbon(ax_b, xL1, l_none[0], l_none[1], xR0, r_none[0], r_none[1], "#CBD4DE", alpha=0.55)
        draw_bezier_ribbon(ax_b, xL1, l_s0, l_s1, xR0, r_neg[0], r_neg[1], C_CRIMSON, alpha=0.45)
        draw_bezier_ribbon(ax_b, xL1, l_s1, l_s2, xR0, r_dual[0], r_dual[1], C_AMBER, alpha=0.52)
        draw_bezier_ribbon(ax_b, xL1, l_s2, l_s3, xR0, r_pos[0], r_pos[1], C_TEAL, alpha=0.58)

        # Draw crisp stratum bars
        for (x0, x1, y0, y1, fc) in [
            (xL0, xL1, l_none[0], l_none[1], "#CBD4DE"),
            (xL0, xL1, l_eith_lo, l_eith_hi, "#3A5F7D"),
            (xR0, xR1, r_none[0], r_none[1], "#CBD4DE"),
            (xR0, xR1, r_neg[0], r_neg[1], C_CRIMSON),
            (xR0, xR1, r_dual[0], r_dual[1], C_AMBER),
            (xR0, xR1, r_pos[0], r_pos[1], C_TEAL),
        ]:
            ax_b.add_patch(
                mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=fc, edgecolor="#111111", lw=0.45, zorder=4)
            )

        # Left column labels
        ax_b.text(0.5 * (xL0 + xL1), 0.5 * (l_eith_lo + l_eith_hi), "71.5%\n(2,189)",
                  ha="center", va="center", fontsize=5.8, fontweight="bold", color="white", zorder=5)
        ax_b.text(0.5 * (xL0 + xL1), 0.5 * (l_none[0] + l_none[1]), "28.5%\n(874)",
                  ha="center", va="center", fontsize=5.4, color="#333333", zorder=5)
        ax_b.text(0.5 * (xL0 + xL1), ymax_s + 0.04, "Published\neither-sign", ha="center", va="bottom",
                  fontsize=5.8, fontweight="bold", color="#222222", linespacing=1.08)
        ax_b.text(0.5 * (xR0 + xR1), ymax_s + 0.04, "Exact sign\npartition", ha="center", va="bottom",
                  fontsize=5.8, fontweight="bold", color="#222222", linespacing=1.08)

        # Right column labels + clean bracket for strictly positive (30.9%)
        for (y0, y1, txt, col, bold) in [
            (r_pos[0], r_pos[1], f"Positive only\n{100*n_pos_only/n_tot:.1f}% ({n_pos_only})", C_TEAL, True),
            (r_dual[0], r_dual[1], f"Dual-sign (+ & −)\n{100*n_dual/n_tot:.1f}% ({n_dual})", "#A85D15", False),
            (r_neg[0], r_neg[1], f"Negative only\n{100*n_neg_only/n_tot:.1f}% ({n_neg_only:,})", C_CRIMSON, True),
            (r_none[0], r_none[1], f"No 2-crit\n{100*n_none/n_tot:.1f}% ({n_none})", "#555555", False),
        ]:
            ax_b.text(xR1 + 0.03, 0.5 * (y0 + y1), txt, ha="left", va="center",
                      fontsize=5.45, color=col, fontweight="bold" if bold else "normal", linespacing=1.08)

        # Subtle bottom summary line (exact 1988 & 2020 G2 & 2-crit numbers, italic n)
        ax_b.text(
            0.02, -0.08,
            rf"2020 ($\it{{n}}$ = {n_tot:,}): Any pos. = {c20['positive_2crit_pct_of_g1']:.1f}% ({n_pos_any}) | "
            f"Any neg. = {100*n_neg_any/n_tot:.1f}% ({n_neg_any:,})\n"
            rf"1988 ($\it{{n}}$ = {int(c88['tested_g1']):,}): Either = {c88['either_2crit_pct_of_g1']:.1f}% | "
            f"Any pos. = {c88['positive_2crit_pct_of_g1']:.1f}% | G2 = {c88['g2_positive_pct']:.1f}% / {c20['g2_positive_pct']:.1f}%",
            ha="left", va="top", fontsize=5.1, color=C_MUTED, linespacing=1.24,
        )
        ax_b.set_xlim(0.0, 1.18)
        ax_b.set_ylim(-0.26, ymax_s + 0.16)
        ax_b.axis("off")

        # =====================================================================
        # PANEL c: Same-Polygon Collision inside Strict Positive 2-Crit CAPAD PAs
        # =====================================================================
        add_panel_label(
            fig, 0.012, 0.556, "c",
            r"Collision in strictly positive 2-crit PAs ($\it{n}$ = 3,314)", dx=0.024
        )
        ax_c = fig.add_axes([0.090, 0.308, 0.390, 0.218])
        rings = ["Interior", "0-2km", "2-5km", "5-10km", "10-25km"]
        ring_labels = ["Int.", "0–2", "2–5", "5–10", "10–25"]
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
        ax_c.text(1.5, 10.6, "Cumming 0–5 km\npositive-spillover zone",
                  ha="center", va="top", fontsize=5.3, color="#3A5F7D", style="italic")

        for es, ss, col, mk, ls, lbl in [
            (tc_e, tc_s, C_GREEN, "o", "-", "Tree cover (ns)"),
            (al_e, al_s, C_CRIMSON, "s", "-", "GloNAF alien cover"),
            (iv_e, iv_s, C_AMBER, "^", "--", "GRIIS invasive cover"),
            (nr_e, nr_s, C_PLUM, "D", "-", "Narrow native cover"),
        ]:
            ax_c.fill_between(rx, es - 1.96 * ss, es + 1.96 * ss, color=col, alpha=0.13, lw=0, zorder=2)
            ax_c.plot(rx, es, ls=ls, marker=mk, color=col, mfc=col, mec="white", mew=0.35, ms=3.5, lw=1.15, label=lbl, zorder=3)

        ax_c.text(1.06, al_e[1] + 0.85, f"+{al_e[1]:.2f} pp*", fontsize=5.55, color=C_CRIMSON, fontweight="bold")
        ax_c.annotate(
            f"−{abs(nr_e[1]):.2f} pp**",
            xy=(1.0, nr_e[1]), xytext=(2.25, -3.55),
            fontsize=5.55, color=C_PLUM, fontweight="bold", ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color=C_PLUM, lw=0.55),
        )
        ax_c.set_xticks(rx)
        ax_c.set_xticklabels(ring_labels)
        ax_c.set_xlabel("Distance outside PA boundary (km)")
        ax_c.set_ylabel("Difference from interior (pp, 95% CI)")
        ax_c.set_ylim(-6.8, 11.2)
        ax_c.legend(loc="lower left", fontsize=5.15, handlelength=1.35, borderaxespad=0.2)

        # =====================================================================
        # PANEL d: Connected Cleveland Dumbbell — High HFP vs Low HFP Amplification
        # =====================================================================
        add_panel_label(
            fig, 0.520, 0.556, "d",
            "Pressure amplification in G2-positive PAs", dx=0.024
        )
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
            # Connecting dumbbell bridge
            ax_d.plot([v_lo, v_hi], [y, y], color="#AEB6BF", lw=1.4, zorder=2)
            # 95% CIs subtly offset ±0.13
            ax_d.hlines(y + 0.14, v_hi - 1.96 * s_hi, v_hi + 1.96 * s_hi, color=C_CRIMSON, lw=1.0, zorder=3)
            ax_d.hlines(y - 0.14, v_lo - 1.96 * s_lo, v_lo + 1.96 * s_lo, color=C_BLUE, lw=0.9, zorder=3)
            ax_d.plot(v_hi, y + 0.14, "o", color=C_CRIMSON, mfc=C_CRIMSON, ms=3.9, zorder=4,
                      label=r"High HFP ($\it{n}$ = 3,333)" if i == 0 else None)
            ax_d.plot(v_lo, y - 0.14, "s", color=C_BLUE, mfc="white", mec=C_BLUE, mew=0.8, ms=3.5, zorder=4,
                      label=r"Low HFP ($\it{n}$ = 4,316)" if i == 0 else None)
            st = p_stars(float(r_hi["p_value"]))
            if st:
                xp = (v_hi + 1.96 * s_hi) + 0.28 if v_hi >= 0 else (v_hi - 1.96 * s_hi) - 0.28
                ax_d.text(xp, y + 0.14, st, va="center", ha="left" if v_hi >= 0 else "right",
                          fontsize=5.9, color=C_CRIMSON, fontweight="bold")
        ax_d.set_yticks(yd)
        ax_d.set_yticklabels([it[2] for it in items_d], fontsize=5.75)
        ax_d.set_xlim(-3.4, 9.8)
        ax_d.set_ylim(-0.65, 4.65)
        ax_d.set_xlabel("0–2 km contrast (pp, 95% CI)")
        ax_d.legend(loc="lower right", fontsize=5.35, handlelength=1.1, borderaxespad=0.2)

        # =====================================================================
        # PANEL e: Split Mechanism Strip — 3-Way Dose–Response vs Null Placebo
        # =====================================================================
        add_panel_label(
            fig, 0.012, 0.246, "e",
            r"Three-way dose–response (0–5 km × G2 × HFP; $\it{n}$ = 4,000) vs pre-gazettal future-PA placebo ($\it{n}$ = 2,412)",
            dx=0.024,
        )
        # Left sub-axis: 3-way dose–response
        ax_e1 = fig.add_axes([0.195, 0.056, 0.305, 0.160])
        items_e1 = [
            ("alien_cover_share", "Alien cover", C_CRIMSON),
            ("invasive_sp_share", "GRIIS invasive", C_AMBER),
            ("native_narrow_cover_share", "Narrow native cover", C_PLUM),
        ]
        ye1 = np.arange(len(items_e1))[::-1]
        ax_e1.axvline(0.0, color="#666666", ls="--", lw=0.55, zorder=1)
        ax_e1.axvspan(-4.4, 7.4, color="#FDF9F8", zorder=0)
        for i, (out, lbl, col) in enumerate(items_e1):
            y = ye1[i]
            row = get_row(
                df2, sample="cumming_pos_any_2020", model="interaction_cumming_max_g2_2020_HFP_z",
                outcome=out, term="ring_0_5km:cumming_max_g2_2020:HFP_z", reference=">25km",
            )
            est, se, pv = float(row["estimate"]) * 100.0, float(row["se"]) * 100.0, float(row["p_value"])
            ax_e1.barh(y, est, height=0.36, color=col, alpha=0.20, edgecolor="none", zorder=2)
            ax_e1.hlines(y, est - 1.96 * se, est + 1.96 * se, color=col, lw=1.15, zorder=3)
            ax_e1.plot(est, y, "o", color=col, mfc=col, mec="white", mew=0.35, ms=4.0, zorder=4)
            if pv < 0.05:
                tag = f"{fmt_signed(est, 2)}{p_stars(pv)}"
            elif pv < 0.10:
                tag = rf"{fmt_signed(est, 2)} ($\it{{P}}$ = {pv:.3f})"
            else:
                tag = f"{fmt_signed(est, 2)} ({fmt_p(pv)})"
            xp = est + 1.96 * se + 0.18 if est >= 0 else est - 1.96 * se - 0.18
            ax_e1.text(xp, y, tag, va="center", ha="left" if est >= 0 else "right",
                       fontsize=5.35, color=col, fontweight="bold" if pv < 0.05 else "normal")
        ax_e1.set_yticks(ye1)
        ax_e1.set_yticklabels([it[1] for it in items_e1], fontsize=5.85)
        ax_e1.set_ylim(-0.6, 2.65)
        ax_e1.set_xlim(-4.4, 7.4)
        ax_e1.set_xticks([-4, -2, 0, 2, 4, 6])
        ax_e1.set_xticklabels(["−4", "−2", "0", "+2", "+4", "+6"])
        ax_e1.set_xlabel("3-way interaction (pp, 95% CI)")
        ax_e1.text(0.98, 0.94, "Dose–response", transform=ax_e1.transAxes, ha="right", va="top",
                   fontsize=5.5, color=C_DARKRED, style="italic")

        # Right sub-axis: Shaded null pre-gazettal future-PA placebo
        ax_e2 = fig.add_axes([0.695, 0.056, 0.282, 0.160])
        items_e2 = [
            ("alien_sp_share", "Future PA: alien share", 100.0),
            ("native_narrow_sp_share", "Future PA: narrow native", 100.0),
            ("tree_cover_earthenv", "Future PA: tree cover", 1.0),
        ]
        ye2 = np.arange(len(items_e2))[::-1]
        ax_e2.axvline(0.0, color="#666666", ls="--", lw=0.55, zorder=1)
        ax_e2.axvspan(-7.4, 12.2, color="#F3F5F8", zorder=0)
        for i, (out, lbl, sc) in enumerate(items_e2):
            y = ye2[i]
            row = get_row(df2, sample="future_pa_placebo", model="ring", outcome=out, term="0-5km", reference=">25km")
            est, se, pv = float(row["estimate"]) * sc, float(row["se"]) * sc, float(row["p_value"])
            ax_e2.hlines(y, est - 1.96 * se, est + 1.96 * se, color=C_SLATE, lw=1.1, zorder=3)
            ax_e2.plot(est, y, "s", color=C_SLATE, mfc="white", mec=C_SLATE, mew=0.85, ms=3.8, zorder=4)
            tag = f"{fmt_signed(est, 2)} ({fmt_p(pv)})"
            ax_e2.text(est + 1.96 * se + 0.30, y, tag, va="center", ha="left", fontsize=5.15, color=C_MUTED)
        ax_e2.set_yticks(ye2)
        ax_e2.set_yticklabels([it[1] for it in items_e2], fontsize=5.8)
        ax_e2.set_ylim(-0.6, 2.65)
        ax_e2.set_xlim(-7.4, 12.2)
        ax_e2.set_xticks([-5, 0, 5, 10])
        ax_e2.set_xticklabels(["−5", "0", "+5", "+10"])
        ax_e2.set_xlabel("Pre-gazettal placebo (pp, 95% CI)")
        ax_e2.text(0.98, 0.94, "Null placebo", transform=ax_e2.transAxes, ha="right", va="top",
                   fontsize=5.5, color=C_SLATE, style="italic")

        out_pdf = V2_DIR / "Fig3_v2.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render_png(out_pdf, h_mm)


def build_fig4_v2():
    p3m = pd.read_csv(P2A_RES / "pillar3_splotopen95k_main_and_biomes.csv", low_memory=False)
    p3a = pd.read_csv(P2A_RES / "pillar3_splotopen95k_alien_and_traits.csv", low_memory=False)

    m_ok = (p3m["status"] == "ok") & (
        ~((p3m["outcome"].isin(["alien_sp_share", "native_narrow_sp_share"])) & (p3m["outcome_version"] == "supplied_panel"))
    )
    p3m_ok = p3m[m_ok]
    pw_ok = p3a[(p3a["row_type"] == "pairwise_composition") & (p3a["status"] == "ok")]

    h_mm = 162.0
    with mpl.rc_context(nature_rc(h_mm)):
        fig = plt.figure()

        # =====================================================================
        # PANEL a: Global 93,256-Plot Alien vs Narrow-Native Diverging Lollipops
        # =====================================================================
        add_panel_label(
            fig, 0.012, 0.986, "a",
            r"Global flora split ($\it{n}$ = 93,256 plots)", dx=0.024
        )
        ax_a = fig.add_axes([0.195, 0.562, 0.285, 0.375])
        items_a = [
            ("Global_All", "has_any_alien", "Interior", "Any alien species\n(vs interior)", 100.0, C_CRIMSON),
            ("Global_All", "alien_cover_share", "Interior", "Alien cover\n(vs interior)", 100.0, C_CRIMSON),
            ("Global_All", "alien_sp_share", "Interior", "Alien sp. share\n(vs interior)", 100.0, C_AMBER),
            ("Global_High_Zabel_CropExp", "alien_cover_share", ">25km", "Cropland frontier:\nalien cover (vs >25 km)", 100.0, C_AMBER),
            ("Global_All", "native_narrow_sp_share", "Interior", "Narrow native share\n(vs interior)", 100.0, C_PLUM),
            ("Global_All", "native_narrow_cover_share", "Interior", "Narrow native cover\n(vs interior)", 100.0, C_PLUM),
        ]
        ya = np.arange(len(items_a))[::-1]
        ax_a.axvline(0.0, color="#666666", ls="--", lw=0.55, zorder=1)
        ax_a.axhspan(1.5, 2.5, color="#FDF6EC", zorder=0)  # Subtle cropland-frontier highlight
        for i, (samp, out, ref, lbl, sc, col) in enumerate(items_a):
            y = ya[i]
            r02 = get_row(p3m_ok, sample=samp, model="ring", outcome=out, term="0-2km", reference=ref)
            r25 = get_row(p3m_ok, sample=samp, model="ring", outcome=out, term="2-5km", reference=ref)
            e02, s02 = float(r02["estimate"]) * sc, float(r02["se"]) * sc
            e25, s25 = float(r25["estimate"]) * sc, float(r25["se"]) * sc
            ax_a.barh(y + 0.14, e02, height=0.25, color=col, alpha=0.20, edgecolor="none", zorder=2)
            ax_a.hlines(y + 0.14, e02 - 1.96 * s02, e02 + 1.96 * s02, color=col, lw=1.1, zorder=3)
            ax_a.plot(e02, y + 0.14, "o", color=col, mfc=col, ms=3.7, zorder=4)
            ax_a.hlines(y - 0.14, e25 - 1.96 * s25, e25 + 1.96 * s25, color=col, lw=0.85, alpha=0.8, zorder=3)
            ax_a.plot(e25, y - 0.14, "s", color=col, mfc="white", mec=col, mew=0.75, ms=3.2, zorder=4)
            st = p_stars(float(r02["p_value"]))
            if st:
                xp = (e02 + 1.96 * s02) + 0.25 if e02 >= 0 else (e02 - 1.96 * s02) - 0.25
                ax_a.text(xp, y + 0.14, st, va="center", ha="left" if e02 >= 0 else "right",
                          fontsize=5.8, color=col, fontweight="bold")

        ax_a.set_yticks(ya)
        ax_a.set_yticklabels([it[3] for it in items_a], fontsize=5.65)
        ax_a.set_xlim(-6.2, 8.8)
        ax_a.set_ylim(-1.15, 6.18)
        ax_a.set_xlabel("Boundary contrast (pp, 95% CI)")
        handles_a = [
            Line2D([0], [0], marker="o", color="#222222", mfc="#222222", lw=1.0, ms=3.6, label="0–2 km"),
            Line2D([0], [0], marker="s", color="#222222", mfc="white", lw=0.85, ms=3.3, label="2–5 km"),
        ]
        ax_a.legend(handles=handles_a, loc="lower right", fontsize=5.4, ncol=2, columnspacing=0.75)
        ax_a.text(
            0.02, 0.98, "MODIS NDVI (0–2 km): +0.029*** vs >25 km",
            transform=ax_a.transAxes, fontsize=5.15, color=C_TEAL, va="top", ha="left", fontweight="bold",
        )

        # =====================================================================
        # PANEL b: Cleveland Connected-Dot Dumbbell Chart across 6 Global Biomes
        # =====================================================================
        add_panel_label(fig, 0.515, 0.986, "b", "Biome alien–native wedge (6 biomes)", dx=0.024)
        ax_b = fig.add_axes([0.675, 0.562, 0.302, 0.375])
        biomes = [
            ("Dryland_Savanna_Steppe_Pooled", "Dryland / Savanna\n(17,420)"),
            ("Tropical_Seasonal_Subtropical_Pooled", "Seasonal Tropical\n(24,638)"),
            ("Temperate_Midlatitude_Pooled", "Temperate\n(33,148)"),
            ("Alpine_Pooled", "Alpine\n(5,416)"),
            ("Tropical_Rainforest_Pooled", "Trop. Rainforest\n(4,594)"),
            ("Boreal_Polar_Pooled", "Boreal / Polar\n(8,035)"),
        ]
        yb = np.arange(len(biomes))[::-1]
        ax_b.axvline(0.0, color="#666666", ls="--", lw=0.55, zorder=1)
        for i, (bsamp, blbl) in enumerate(biomes):
            y = yb[i]
            r_al = get_row(p3m_ok, sample=bsamp, model="ring", outcome="alien_cover_share", term="0-2km", reference="Interior")
            r_nr = get_row(p3m_ok, sample=bsamp, model="ring", outcome="native_narrow_sp_share", term="0-2km", reference="Interior")
            e_al, s_al = float(r_al["estimate"]) * 100.0, float(r_al["se"]) * 100.0
            e_nr, s_nr = float(r_nr["estimate"]) * 100.0, float(r_nr["se"]) * 100.0
            # Connected dumbbell bridge illustrating the alien-vs-native wedge!
            ax_b.plot([e_nr, e_al], [y, y], color="#C4CCD4", lw=2.2, solid_capstyle="round", zorder=2)
            ax_b.hlines(y + 0.14, e_al - 1.96 * s_al, e_al + 1.96 * s_al, color=C_CRIMSON, lw=1.0, zorder=3)
            ax_b.hlines(y - 0.14, e_nr - 1.96 * s_nr, e_nr + 1.96 * s_nr, color=C_PLUM, lw=0.95, zorder=3)
            ax_b.plot(e_al, y + 0.14, "o", color=C_CRIMSON, mfc=C_CRIMSON, ms=3.9, zorder=4,
                      label="Alien cover" if i == 0 else None)
            ax_b.plot(e_nr, y - 0.14, "D", color=C_PLUM, mfc="white", mec=C_PLUM, mew=0.85, ms=3.5, zorder=4,
                      label="Narrow native" if i == 0 else None)
            if float(r_al["p_value"]) < 0.05:
                ax_b.text(e_al + 1.96 * s_al + 0.28, y + 0.14, p_stars(float(r_al["p_value"])),
                          va="center", ha="left", fontsize=5.8, color=C_CRIMSON, fontweight="bold")
            if float(r_nr["p_value"]) < 0.05:
                ax_b.text(e_nr - 1.96 * s_nr - 0.28, y - 0.14, p_stars(float(r_nr["p_value"])),
                          va="center", ha="right", fontsize=5.8, color=C_PLUM, fontweight="bold")

        ax_b.set_yticks(yb)
        ax_b.set_yticklabels([b[1] for b in biomes], fontsize=5.65)
        ax_b.set_xlim(-9.2, 11.2)
        ax_b.set_ylim(-1.15, 5.65)
        ax_b.set_xlabel("0–2 km minus interior (pp, 95% CI)")
        ax_b.legend(loc="lower center", ncol=2, fontsize=5.4, columnspacing=0.8)

        # =====================================================================
        # PANEL c: 2D Biome Compositional Phase-Space Diagram (255,165 pairs)
        # =====================================================================
        add_panel_label(
            fig, 0.012, 0.478, "c",
            "Pairwise native phase space (255,165 pairs)", dx=0.024
        )
        ax_c = fig.add_axes([0.115, 0.074, 0.365, 0.360])
        # Subtle two-quadrant shading: bottom-right = Community Erosion; top-left = Stability
        ax_c.axvspan(0.0, 0.115, ymin=0.0, ymax=0.475, color="#FDF3F2", zorder=0)
        ax_c.axvspan(-0.105, 0.0, ymin=0.475, ymax=1.0, color="#EFF6F5", zorder=0)
        ax_c.axhline(0.0, color="#666666", ls="--", lw=0.55, zorder=1)
        ax_c.axvline(0.0, color="#666666", ls="--", lw=0.55, zorder=1)

        # Clean zero-overlap label placement with thin leaders where dense
        phase_specs = [
            ("Dryland_Savanna_Steppe_Pooled", "continuous_interaction", "0-5km:HFP_z",
             "Dryland / Savanna\n(× HFP)***", C_CRIMSON, "o", (0.064, -0.008), "center", True),
            ("Tropical_Rainforest_Pooled", "ring", "2-5km",
             "Trop. Rainforest\n(2–5 km)***", C_AMBER, "^", (0.016, -0.041), "center", True),
            ("Temperate_Midlatitude_Pooled", "continuous_interaction", "0-5km:HFP_z",
             "Temperate (× HFP)**", C_PLUM, "s", (0.025, 0.014), "left", True),
            ("Tropical_Seasonal_Subtropical_Pooled", "continuous_interaction", "0-5km:HFP_z",
             "Seasonal Trop. (ns)", C_SLATE, "D", (-0.024, -0.023), "right", True),
            ("Alpine_Pooled", "continuous_interaction", "0-5km:HFP_z",
             "Alpine (ns)", C_BLUE, "o", (-0.056, -0.009), "center", True),
            ("Boreal_Polar_Pooled", "continuous_interaction", "0-5km:HFP_z",
             "Boreal / Polar (ns)", C_TEAL, "s", (-0.054, 0.049), "left", False),
        ]
        for samp, mod, term, lbl, col, mk, (tx, ty), ha, use_arrow in phase_specs:
            rx_row = get_row(pw_ok, sample=samp, model=mod, outcome="baselga_beta_sim_native", term=term, reference=">25km")
            ry_row = get_row(pw_ok, sample=samp, model=mod, outcome="jaccard_native", term=term, reference=">25km")
            xe, xs, xp = float(rx_row["estimate"]), float(rx_row["se"]), float(rx_row["p_value"])
            ye, ys, yp = float(ry_row["estimate"]), float(ry_row["se"]), float(ry_row["p_value"])
            sig = (xp < 0.05) or (yp < 0.05)
            ax_c.errorbar(
                xe, ye, xerr=1.96 * xs, yerr=1.96 * ys,
                fmt=mk, color=col, mfc=col if sig else "white", mec=col, mew=0.85,
                ms=4.3 if sig else 3.6, elinewidth=0.95 if sig else 0.7, alpha=0.95 if sig else 0.78, zorder=4,
            )
            if use_arrow:
                ax_c.annotate(
                    lbl, xy=(xe, ye), xytext=(tx, ty),
                    fontsize=5.2, color=col, fontweight="bold" if sig else "normal",
                    ha=ha, va="center", linespacing=1.06,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.45, shrinkA=1, shrinkB=3),
                )
            else:
                ax_c.text(
                    tx, ty, lbl, fontsize=5.25, color=col, fontweight="bold" if sig else "normal",
                    ha=ha, va="center", linespacing=1.06,
                )

        ax_c.text(-0.100, 0.025, "Stability / intact\n(−turnover,\n+retention)",
                  fontsize=5.0, color=C_TEAL, ha="left", va="center", style="italic", linespacing=1.12)
        ax_c.text(0.108, -0.052, "Community erosion\n(+turnover, −retention)",
                  fontsize=5.1, color=C_CRIMSON, ha="right", va="bottom", style="italic", linespacing=1.12)
        ax_c.set_xlim(-0.105, 0.115)
        ax_c.set_ylim(-0.055, 0.061)
        ax_c.set_xticks([-0.08, -0.04, 0.00, 0.04, 0.08])
        ax_c.set_xticklabels(["−0.08", "−0.04", "0.00", "+0.04", "+0.08"])
        ax_c.set_yticks([-0.04, -0.02, 0.00, 0.02, 0.04])
        ax_c.set_yticklabels(["−0.04", "−0.02", "0.00", "+0.02", "+0.04"])
        ax_c.set_xlabel(r"Native species replacement ($\Delta\beta_{\mathrm{sim}}$, 95% CI)")
        ax_c.set_ylabel(r"Native Jaccard retention ($\Delta$ similarity)")

        # =====================================================================
        # PANEL d: Bidirectional Leaf–Height–Seed Functional Trait Spectrum
        # =====================================================================
        add_panel_label(fig, 0.515, 0.478, "d", "Functional trait ruderalization (TRY)", dx=0.024)
        ax_d = fig.add_axes([0.675, 0.074, 0.302, 0.360])
        ax_d.axvspan(-0.46, 0.0, color="#FAF4F7", zorder=0)  # Conservative trait loss zone
        ax_d.axvspan(0.0, 0.36, color="#F2F7FB", zorder=0)   # Acquisitive colonizer gain zone
        ax_d.axvline(0.0, color="#666666", ls="--", lw=0.55, zorder=1)

        tr_items = [
            ("Non_Forest_High_HFP", "ring", "SLA_CWM_z", "2-5km", "Interior",
             "Non-forest high HFP:\nSpecific leaf area", C_BLUE),
            ("Dryland_Savanna_Steppe_Pooled", "ring", "SLA_CWM_z", "0-2km", "Interior",
             "Dryland / Savanna:\nSpecific leaf area", C_AMBER),
            ("Global_All", "ring", "SLA_CWM_z", "2-5km", "Interior",
             "Global all plots:\nSpecific leaf area", C_SLATE),
            ("Non_Forest_High_HFP", "ring", "LDMC_CWM_z", "2-5km", "Interior",
             "Non-forest high HFP:\nLeaf dry matter", C_PLUM),
            ("Tropical_Rainforest_Pooled", "continuous_interaction", "SeedMass_CWM_z", "0-5km:HFP_z", ">25km",
             "Trop. Rainforest:\nSeed mass (× HFP)", C_CRIMSON),
            ("Tropical_Rainforest_Pooled", "continuous_interaction", "PlantHeight_CWM_z", "<=5km_including_Interior:delta_hfp_z", ">25km",
             "Trop. Rainforest:\nCanopy height (× ΔHFP)", C_CRIMSON),
        ]
        yd_t = np.arange(len(tr_items))[::-1]
        ax_d.axhline(2.5, color="#D5DBE2", ls=":", lw=0.65, zorder=1)
        for i, (samp, mod, out, term, ref, lbl, col) in enumerate(tr_items):
            y = yd_t[i]
            row = get_row(p3m_ok, sample=samp, model=mod, outcome=out, term=term, reference=ref)
            est, se, pv = float(row["estimate"]), float(row["se"]), float(row["p_value"])
            ax_d.barh(y, est, height=0.34, color=col, alpha=0.20, edgecolor="none", zorder=2)
            ax_d.hlines(y, est - 1.96 * se, est + 1.96 * se, color=col, lw=1.15, zorder=3)
            ax_d.plot(est, y, "o" if est < 0 else "^", color=col, mfc=col, mec="white", mew=0.35, ms=4.1, zorder=4)
            xp = est + 1.96 * se + 0.015 if est >= 0 else est - 1.96 * se - 0.015
            ax_d.text(xp, y, f"{fmt_signed(est, 2)}{p_stars(pv)}", va="center",
                      ha="left" if est >= 0 else "right", fontsize=5.55, color=col, fontweight="bold")

        ax_d.text(-0.44, 5.75, "← Conservative traits", fontsize=5.25, color=C_PLUM, ha="left", va="center", style="italic")
        ax_d.text(0.34, 5.75, "Acquisitive →", fontsize=5.25, color=C_BLUE, ha="right", va="center", style="italic")
        ax_d.text(
            0.97, 0.03,
            "Strict IUCN Ia–II (0–2 km):\nAlien +2.3 pp* | Narrow −3.7 pp**",
            transform=ax_d.transAxes, ha="right", va="bottom", fontsize=5.0, color=C_MUTED, linespacing=1.18,
        )
        ax_d.set_yticks(yd_t)
        ax_d.set_yticklabels([it[5] for it in tr_items], fontsize=5.6)
        ax_d.set_ylim(-1.18, 6.08)
        ax_d.set_xlim(-0.46, 0.36)
        ax_d.set_xticks([-0.4, -0.2, 0.0, 0.2])
        ax_d.set_xticklabels(["−0.4", "−0.2", "0.0", "+0.2"])
        ax_d.set_xlabel("Functional trait shift (s.d., 95% CI)")

        out_pdf = V2_DIR / "Fig4_v2.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render_png(out_pdf, h_mm)


if __name__ == "__main__":
    print("=== Building Nature Art v2 Figures 3 & 4 ===", flush=True)
    r3 = build_fig3_v2()
    r4 = build_fig4_v2()
    print(json.dumps([r3, r4], indent=2))
