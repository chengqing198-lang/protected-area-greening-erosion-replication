"""Generate 3 genuinely distinct publication-native variants (A, B, C) for Figure 3 and Figure 4.
Writes strictly to figure_gallery_user_selection_v3/ (zero mutation to frozen Phase 1–3 assets).

Figure 3 (Australia CAPAD 2020 x Cumming 2025 Direct Collision):
  - Variant A (Nature London Minimalist Editorial): Borderless EPSG:3577 Australia collision map +
    Wauchope Bezier alluvial sign decomposition + CI-ribbon cross-fence curves + connected dumbbells +
    split 3-way dose–response vs null placebo.
  - Variant B (Science / PNAS Quantitative Structural Synthesis): Framed pale-ocean EPSG:3577 Australia
    collision map with subtle lat/lon grid + paired 1988 vs 2020 100%-stacked directional sign bars
    (Positive only / Dual-sign / Negative only / None) + nested 90%/95% thick-thin distance intervals +
    mirrored High-vs-Low HFP butterfly bars + unified Dose–Response vs Placebo nested interval panel
    in Okabe-Ito navy/vermilion/gold.
  - Variant C (Econometrics & Conservation Classic): Light-grey faceted strip headers + framed Australia
    map (forest-to-burgundy) + grouped 1988 vs 2020 horizontal bar comparison of Cumming criteria +
    capped 95% CI cross-fence error-bar plot + classic capped High/Low HFP forest plot + unified
    6-row econometric coefficient table-plot with right-aligned exact Est. (s.e.) column & shaded placebo.

Figure 4 (Global 93,390-Plot Biomes, Cropland Frontiers & Functional Trait Spectrum):
  - Variant A (Nature London Minimalist Editorial): Diverging lollipop global split + Cleveland 6-biome
    connected dumbbell wedge + 2D pairwise native phase space (Delta beta_sim vs Delta Jaccard crosshairs) +
    bidirectional TRY functional trait spectrum.
  - Variant B (Science / PNAS Quantitative Structural Synthesis): Grouped vertical bar+CI global split (A) +
    mirrored diverging butterfly biome bar chart (Narrow native left vs Alien cover right, B) +
    paired 6-biome dual-column slope/interval matrix for beta_sim & Jaccard (C) +
    monotonically sorted 90%/95% nested TRY trait interval ladder (D) in Okabe-Ito navy/vermilion/sky.
  - Variant C (Econometrics & Conservation Classic): 2x2 light-grey faceted strip layout —
    capped horizontal global split (a), dual-subcolumn aligned 6-biome Alien vs Native capped forest plots (b),
    capped 6-biome pairwise turnover & retention classic dot-whiskers (c), and capped TRY trait coefficient
    plot with right-aligned exact Est. (s.e.) column (d) in navy/burgundy/forest.
"""
import json
import shutil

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

from v3_gallery_common import (
    CAPAD_SHP,
    NE_COUNTRIES_50M,
    OUT_DIR,
    P2A_DATA,
    P2A_RES,
    PAL_B,
    PAL_C,
    V2_SRC_DIR,
    add_facet_strip,
    add_panel_label,
    fmt_p,
    fmt_signed,
    get_row,
    make_rc,
    p_stars,
    verify_and_render,
)


def load_fig3_data():
    s2 = json.loads((P2A_RES / "pillar2_summary.json").read_text(encoding="utf-8"))
    df2 = pd.read_csv(P2A_RES / "pillar2_australia_splotopen_capad_collision.csv")

    xmin, xmax = -2180000.0, 2320000.0
    ymin, ymax = -4920000.0, -960000.0
    countries = gpd.read_file(NE_COUNTRIES_50M)
    aus_gdf = countries[countries["ISO_A3_EH"] == "AUS"].to_crs("EPSG:3577")
    aus_polys = []
    for geom in aus_gdf.geometry:
        geoms = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        for poly in geoms:
            coords = np.asarray(poly.exterior.coords, dtype=np.float64)
            if coords[:, 0].max() < xmin or coords[:, 0].min() > xmax:
                continue
            if coords[:, 1].max() < ymin or coords[:, 1].min() > ymax:
                continue
            aus_polys.append(coords)

    aus_df = pd.read_parquet(
        P2A_DATA / "australia_capad_collision_panel.parquet",
        columns=["Longitude", "Latitude", "alien_cover_share", "cumming_has_pos_2crit_2020_all", "nearest_objecti_all"],
    )
    tf_aus = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3577", always_xy=True)
    px, py = tf_aus.transform(aus_df["Longitude"].to_numpy(), aus_df["Latitude"].to_numpy())
    aus_df["x"], aus_df["y"] = px, py
    aus_df = aus_df[(aus_df["x"] >= xmin) & (aus_df["x"] <= xmax) & (aus_df["y"] >= ymin) & (aus_df["y"] <= ymax)].copy()

    cap = gpd.read_file(CAPAD_SHP, columns=["OBJECTI", "GIS_ARE", "geometry"])
    pos_ids = set(aus_df.loc[aus_df["cumming_has_pos_2crit_2020_all"] == 1, "nearest_objecti_all"].dropna().unique())
    cap_main = cap.cx[xmin:xmax, ymin:ymax]
    cap_vis = cap_main[(cap_main["GIS_ARE"] >= 150.0) | (cap_main["OBJECTI"].isin(pos_ids))].copy()
    cap_vis["geom_s"] = cap_vis.geometry.simplify(8000.0, preserve_topology=True)
    pa_other, pa_pos = [], []
    for _, row in cap_vis.iterrows():
        g = row["geom_s"]
        if g is None or g.is_empty:
            continue
        is_pos = row["OBJECTI"] in pos_ids
        geoms = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
        for poly in geoms:
            if poly.geom_type == "Polygon":
                coords = np.asarray(poly.exterior.coords, dtype=np.float64)
                if len(coords) >= 4:
                    (pa_pos if is_pos else pa_other).append(coords)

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

    # Subtle geographic graticule lines in EPSG:3577 for framed Variants B & C
    grat_aus = []
    for lat_g in [-15, -25, -35]:
        lons = np.linspace(112, 156, 80)
        xg, yg = tf_aus.transform(lons, np.full_like(lons, lat_g))
        grat_aus.append(np.column_stack([xg, yg]))
    for lon_g in [120, 130, 140, 150]:
        lats = np.linspace(-44, -10, 80)
        xg, yg = tf_aus.transform(np.full_like(lats, lon_g), lats)
        grat_aus.append(np.column_stack([xg, yg]))

    return s2, df2, (xmin, xmax, ymin, ymax), aus_polys, pa_other, pa_pos, agg, grat_aus


# ==============================================================================
# FIGURE 3: VARIANTS A, B, C
# ==============================================================================
def build_fig3_variant_A():
    dst_pdf = OUT_DIR / "Fig3_Variant_A.pdf"
    shutil.copy2(V2_SRC_DIR / "Fig3_v2.pdf", dst_pdf)
    return verify_and_render(dst_pdf, 188.0)


def build_fig3_variant_B(s2, df2, bounds, aus_polys, pa_other, pa_pos, agg, grat_aus):
    """Variant B — Science / PNAS Quantitative Structural Synthesis:
    - A: Framed pale-ocean EPSG:3577 Australia map with graticule & Okabe-Ito navy-gold-vermilion alien palette
    - B: Paired 1988 vs 2020 100%-stacked horizontal directional bars (Positive only / Dual-sign / Negative only / None)
    - C: Nested 90%/95% thick-thin distance intervals inside strictly positive 2-crit PAs
    - D: Diverging grouped High-HFP vs Low-HFP bar + CI contrast across G2-positive PAs
    - E: Centered unified Dose–Response vs Placebo nested 90%/95% interval panel
    """
    xmin, xmax, ymin, ymax = bounds
    h_mm = 190.0
    P = PAL_B
    with mpl.rc_context(make_rc(h_mm, "B")):
        fig = plt.figure()

        # PANEL A: Framed Pale-Ocean Australia Map
        add_panel_label(fig, 0.012, 0.986, "A", r"Australia CAPAD collision ($\it{n}$ = 10,987 plots)", dx=0.025, style="B")
        ax_a = fig.add_axes([0.014, 0.625, 0.478, 0.330])
        ax_a.set_facecolor(P["ocean"])
        ax_a.add_collection(LineCollection(grat_aus, colors="#D5E1EC", linewidths=0.35, zorder=1, rasterized=False))
        ax_a.add_collection(PolyCollection(aus_polys, facecolors="#EFF1F3", edgecolors="#687684", linewidths=0.42, zorder=2, rasterized=False))
        ax_a.add_collection(PolyCollection(pa_other, facecolors="#D4E2EE", edgecolors="none", alpha=0.80, zorder=3, rasterized=False))
        ax_a.add_collection(PolyCollection(pa_pos, facecolors="#90BBE0", edgecolors=P["navy"], linewidths=0.22, alpha=0.92, zorder=4, rasterized=False))

        cmap_b = mcolors.LinearSegmentedColormap.from_list("sci_aus", [P["navy"], P["sky"], "#F5ECCD", P["gold"], P["vermilion"], P["darkorange"]], N=256)
        norm_b = mcolors.Normalize(vmin=0.0, vmax=35.0)
        sizes = 3.0 + 2.6 * np.log1p(agg["n"].to_numpy())
        ax_a.scatter(agg["gx"], agg["gy"], s=sizes, c=cmap_b(norm_b(np.clip(agg["alien_pct"].to_numpy(), 0.0, 35.0))),
                     edgecolors="#1A1A1A", linewidths=0.14, alpha=0.92, zorder=5, rasterized=False)
        sb_x0, sb_y = -2000000.0, -4550000.0
        ax_a.plot([sb_x0, sb_x0 + 500000.0], [sb_y, sb_y], color="#111111", lw=1.2, zorder=6)
        ax_a.text(sb_x0 + 250000.0, sb_y + 90000, "500 km", ha="center", va="bottom", fontsize=5.2, fontweight="bold")
        ax_a.add_patch(mpatches.Rectangle((-2020000, -1480000), 210000, 140000, facecolor="#90BBE0", edgecolor=P["navy"], lw=0.35, zorder=6))
        ax_a.text(-1760000, -1410000, "Positive 2-crit PA", va="center", ha="left", fontsize=5.1)
        ax_a.set_xlim(xmin, xmax); ax_a.set_ylim(ymin, ymax); ax_a.set_aspect("equal")
        ax_a.set_xticks([]); ax_a.set_yticks([])
        for sp in ax_a.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("#8C99A8")

        cax = fig.add_axes([0.075, 0.598, 0.350, 0.012])
        gs_c = np.linspace(0.0, 35.0, 96)
        for gi in range(len(gs_c) - 1):
            cax.add_patch(mpatches.Rectangle((gs_c[gi], 0), gs_c[gi + 1] - gs_c[gi], 1, facecolor=cmap_b(norm_b(0.5 * (gs_c[gi] + gs_c[gi + 1]))), edgecolor="none"))
        cax.set_xlim(0, 35); cax.set_ylim(0, 1); cax.set_yticks([])
        cax.set_xticks([0, 10, 20, 35]); cax.set_xticklabels(["0%", "10%", "20%", "≥35%"], fontsize=5.5)
        cax.set_title("Mean GloNAF alien plant cover (%)", fontsize=5.6, pad=2.0)

        # PANEL B: Paired 1988 vs 2020 100%-Stacked Directional Partition Bars (Science quantitative matrix!)
        add_panel_label(fig, 0.515, 0.986, "B", "1988 vs 2020 CAPAD directional sign partition", dx=0.025, style="B")
        ax_b = fig.add_axes([0.595, 0.650, 0.382, 0.282])
        rows_yr = []
        for yr in ["2020", "1988"]:
            c = s2["cumming"][yr]
            nt = int(c["tested_g1"])
            ne = int(c["either_2crit"])
            np_a = int(c["positive_2crit"])
            nn_a = int(c["negative_2crit"])
            rows_yr.append((
                f"{yr}\n(n={nt:,})",
                100.0 * (ne - nn_a) / nt,           # Positive only
                100.0 * (np_a + nn_a - ne) / nt,    # Dual-sign
                100.0 * (ne - np_a) / nt,           # Negative only
                100.0 * (nt - ne) / nt,             # None
                100.0 * np_a / nt,                  # Any positive
                100.0 * nn_a / nt,                  # Any negative
                c["g2_positive_pct"],
            ))
        yb = np.array([1.0, 0.0])
        cols_st = [P["teal"], P["gold"], P["vermilion"], "#CFD6DE"]
        lbls_st = ["Positive only", "Dual-sign (+ & −)", "Negative only", "No 2-crit"]
        for i, (ylbl, p_po, p_du, p_ne, p_no, p_anyp, p_anyn, g2p) in enumerate(rows_yr):
            y = yb[i]
            vals = [p_po, p_du, p_ne, p_no]
            left = 0.0
            for j, v in enumerate(vals):
                ax_b.barh(y, v, left=left, height=0.46, color=cols_st[j], edgecolor="white", lw=0.6,
                          label=lbls_st[j] if i == 0 else None)
                tc = "white" if j in (0, 2) else "#1A1A1A"
                ax_b.text(left + 0.5 * v, y, f"{v:.1f}%", ha="center", va="center", fontsize=5.5, fontweight="bold", color=tc)
                left += v
            # Crisp summary line cleanly beneath each stacked bar (100% within [0, 100])
            ax_b.text(0.0, y - 0.30,
                      f"Either: {100-p_no:.1f}%  |  Any pos.: {p_anyp:.1f}%  |  Any neg.: {p_anyn:.1f}%  |  G2: {g2p:.1f}%",
                      ha="left", va="top", fontsize=5.0, color="#444444")
        ax_b.set_yticks(yb); ax_b.set_yticklabels([r[0] for r in rows_yr], fontsize=5.8, fontweight="bold")
        ax_b.set_xlim(0, 100); ax_b.set_ylim(-0.58, 1.55)
        ax_b.set_xticks([0, 25, 50, 75, 100]); ax_b.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax_b.set_xlabel("Share of qualifying CAPAD reserves (%)")
        ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, 1.15), ncol=2, frameon=False, fontsize=5.35, columnspacing=0.9)

        # PANEL C: Nested 90%/95% Thick-Thin Distance Intervals inside Positive 2-Crit CAPAD PAs
        add_panel_label(fig, 0.012, 0.556, "C", r"Same-polygon collision in positive 2-crit PAs ($\it{n}$ = 3,314)", dx=0.025, style="B")
        ax_c = fig.add_axes([0.088, 0.312, 0.400, 0.214])
        rings = ["Interior", "0-2km", "2-5km", "5-10km", "10-25km"]
        rx = np.arange(len(rings), dtype=float)
        ax_c.axhline(0.0, color="#555555", ls="--", lw=0.6, zorder=1)
        ax_c.axvspan(0.5, 2.5, color="#EEF4FA", zorder=0)
        for out, sc, col, mk, dx, lbl in [
            ("tree_cover_earthenv", 1.0, P["teal"], "o", -0.18, "Tree cover (ns)"),
            ("alien_cover_share", 100.0, P["vermilion"], "s", -0.06, "GloNAF alien cover"),
            ("invasive_cover_share", 100.0, P["gold"], "^", +0.06, "GRIIS invasive cover"),
            ("native_narrow_cover_share", 100.0, P["magenta"], "D", +0.18, "Narrow native cover"),
        ]:
            es, ss = [], []
            for r in rings:
                if r == "Interior":
                    es.append(0.0); ss.append(0.0)
                else:
                    row = get_row(df2, sample="cumming_pos_2crit_2020", model="ring", outcome=out, term=r, reference="Interior")
                    es.append(float(row["estimate"]) * sc); ss.append(float(row["se"]) * sc)
            es, ss = np.array(es), np.array(ss)
            ax_c.plot(rx + dx, es, color=col, lw=0.8, alpha=0.6, zorder=2)
            ax_c.vlines(rx + dx, es - 1.96 * ss, es + 1.96 * ss, color=col, lw=0.8, zorder=3)
            ax_c.vlines(rx + dx, es - 1.645 * ss, es + 1.645 * ss, color=col, lw=1.9, alpha=0.85, zorder=4)
            ax_c.plot(rx + dx, es, marker=mk, ls="none", color=col, mfc=col, mec="white", mew=0.35, ms=3.7, label=lbl, zorder=5)
        ax_c.set_xticks(rx); ax_c.set_xticklabels(["Int.", "0–2", "2–5", "5–10", "10–25"])
        ax_c.set_ylim(-6.8, 11.4)
        ax_c.set_xlabel("Distance outside PA boundary (km)")
        ax_c.set_ylabel("Difference vs interior (pp; 90/95% CI)")
        ax_c.legend(loc="upper left", ncol=2, fontsize=5.1, columnspacing=0.55, handletextpad=0.25)

        # PANEL D: Grouped Bar + CI Contrast (High HFP vs Low HFP in G2-Positive PAs)
        add_panel_label(fig, 0.515, 0.556, "D", "Human-pressure amplification (G2-positive PAs)", dx=0.025, style="B")
        ax_d = fig.add_axes([0.658, 0.312, 0.320, 0.214])
        items_d = [
            ("alien_cover_share", "Interior", "Alien cover\n(vs int.)", 100.0),
            ("alien_sp_share", "Interior", "Alien share\n(vs int.)", 100.0),
            ("invasive_sp_share", "Interior", "GRIIS inv.\n(vs int.)", 100.0),
            ("native_narrow_sp_share", "Interior", "Narrow nat.\n(vs int.)", 100.0),
            ("native_narrow_cover_share", ">25km", "Narrow cov.\n(vs >25)", 100.0),
        ]
        yd = np.arange(len(items_d))[::-1]
        ax_d.axvline(0.0, color="#555555", ls="--", lw=0.6, zorder=1)
        for i, (col, ref, lbl, sc) in enumerate(items_d):
            y = yd[i]
            r_hi = get_row(df2, sample="positive_high_hfp", model="ring", outcome=col, term="0-2km", reference=ref)
            r_lo = get_row(df2, sample="positive_low_hfp", model="ring", outcome=col, term="0-2km", reference=ref)
            vh, sh = float(r_hi["estimate"]) * sc, float(r_hi["se"]) * sc
            vl, sl = float(r_lo["estimate"]) * sc, float(r_lo["se"]) * sc
            ax_d.barh(y + 0.18, vh, height=0.30, color=P["vermilion"], alpha=0.82, label="High HFP (3,333)" if i == 0 else None, zorder=2)
            ax_d.hlines(y + 0.18, vh - 1.96 * sh, vh + 1.96 * sh, color="#111111", lw=0.85, zorder=3)
            ax_d.barh(y - 0.18, vl, height=0.30, color=P["sky"], alpha=0.78, label="Low HFP (4,316)" if i == 0 else None, zorder=2)
            ax_d.hlines(y - 0.18, vl - 1.96 * sl, vl + 1.96 * sl, color="#111111", lw=0.85, zorder=3)
            st = p_stars(float(r_hi["p_value"]))
            if st:
                xp = vh + 1.96 * sh + 0.25 if vh >= 0 else vh - 1.96 * sh - 0.25
                ax_d.text(xp, y + 0.18, st, va="center", ha="left" if vh >= 0 else "right", fontsize=5.8, color=P["vermilion"], fontweight="bold")
        ax_d.set_yticks(yd); ax_d.set_yticklabels([it[2] for it in items_d], fontsize=5.65)
        ax_d.set_xlim(-3.5, 9.8); ax_d.set_ylim(-0.65, 4.65)
        ax_d.set_xlabel("0–2 km contrast (pp, 95% CI)")
        ax_d.legend(loc="lower right", fontsize=5.25)

        # PANEL E: Unified Bottom Strip — 3-Way Dose–Response vs Null Placebo (Nested 90%/95% CI)
        add_panel_label(fig, 0.012, 0.246, "E", r"Three-way dose–response (0–5 km × G2 × HFP; $\it{n}$ = 4,000) vs pre-gazettal placebo ($\it{n}$ = 2,412)", dx=0.025, style="B")
        ax_e = fig.add_axes([0.235, 0.056, 0.742, 0.162])
        items_e = [
            ("cumming_pos_any_2020", "interaction_cumming_max_g2_2020_HFP_z", "alien_cover_share", "ring_0_5km:cumming_max_g2_2020:HFP_z", ">25km", "3-way dose: GloNAF alien cover", 100.0, P["vermilion"]),
            ("cumming_pos_any_2020", "interaction_cumming_max_g2_2020_HFP_z", "invasive_sp_share", "ring_0_5km:cumming_max_g2_2020:HFP_z", ">25km", "3-way dose: GRIIS invasive share", 100.0, P["gold"]),
            ("cumming_pos_any_2020", "interaction_cumming_max_g2_2020_HFP_z", "native_narrow_cover_share", "ring_0_5km:cumming_max_g2_2020:HFP_z", ">25km", "3-way dose: Narrow native cover", 100.0, P["magenta"]),
            ("future_pa_placebo", "ring", "alien_sp_share", "0-5km", ">25km", "Placebo (future PA): Alien share", 100.0, P["grey"]),
            ("future_pa_placebo", "ring", "native_narrow_sp_share", "0-5km", ">25km", "Placebo (future PA): Narrow native", 100.0, P["grey"]),
            ("future_pa_placebo", "ring", "tree_cover_earthenv", "0-5km", ">25km", "Placebo (future PA): Tree cover", 1.0, P["grey"]),
        ]
        ye = np.arange(len(items_e))[::-1]
        ax_e.axhspan(-0.55, 2.5, color="#F2F5F8", zorder=0)
        ax_e.axhline(2.5, color="#B8C2CC", ls=":", lw=0.75, zorder=1)
        ax_e.axvline(0.0, color="#555555", ls="--", lw=0.6, zorder=1)
        for i, (samp, mod, out, term, ref, lbl, sc, col) in enumerate(items_e):
            y = ye[i]
            row = get_row(df2, sample=samp, model=mod, outcome=out, term=term, reference=ref)
            est, se, pv = float(row["estimate"]) * sc, float(row["se"]) * sc, float(row["p_value"])
            is_pl = "Placebo" in lbl
            ax_e.hlines(y, est - 1.96 * se, est + 1.96 * se, color=col, lw=0.9, zorder=2)
            ax_e.hlines(y, est - 1.645 * se, est + 1.645 * se, color=col, lw=2.2, alpha=0.85, zorder=3)
            ax_e.plot(est, y, "s" if is_pl else "o", color=col, mfc="white" if is_pl else col, mec=col, mew=0.85, ms=3.9, zorder=4)
            tag = f"{fmt_signed(est, 2)}{p_stars(pv)}" if pv < 0.05 else rf"{fmt_signed(est, 2)} ($\it{{P}}$ = {pv:.3f})" if pv < 0.10 else f"{fmt_signed(est, 2)} ({fmt_p(pv)})"
            put_right = (est >= 0) or (out == "tree_cover_earthenv")
            xp = est + 1.96 * se + 0.22 if put_right else est - 1.96 * se - 0.22
            ax_e.text(xp, y, tag, va="center", ha="left" if put_right else "right", fontsize=5.25, color=col, fontweight="bold" if pv < 0.05 else "normal")
        ax_e.set_yticks(ye); ax_e.set_yticklabels([it[5] for it in items_e], fontsize=5.65)
        ax_e.set_xlim(-7.2, 10.6); ax_e.set_ylim(-0.6, 5.6)
        ax_e.set_xlabel("Effect size (pp; 90% thick / 95% thin CI)")
        ax_e.text(10.3, 4.2, "Dose–response\nmechanism", ha="right", va="center", fontsize=5.3, color=P["vermilion"], style="italic")
        ax_e.text(10.3, 1.5, "Null pre-gazettal\nplacebo", ha="right", va="center", fontsize=5.3, color=P["grey"], style="italic")

        out_pdf = OUT_DIR / "Fig3_Variant_B.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


def build_fig3_variant_C(s2, df2, bounds, aus_polys, pa_other, pa_pos, agg, grat_aus):
    """Variant C — Econometrics & Conservation Classic:
    Light-grey faceted strips, framed Australia map (forest/burgundy), grouped 1988 vs 2020 horizontal bar
    comparison of Cumming criteria, capped 95% CI error-bar plots, and right-aligned Est. (s.e.) table column.
    """
    xmin, xmax, ymin, ymax = bounds
    h_mm = 192.0
    P = PAL_C
    with mpl.rc_context(make_rc(h_mm, "C")):
        fig = plt.figure()

        # (a) Framed Australia map (classic forest-to-burgundy palette)
        ax_a = fig.add_axes([0.018, 0.630, 0.455, 0.312])
        ax_a.set_facecolor(P["ocean"])
        ax_a.add_collection(LineCollection(grat_aus, colors="#DFE5EB", linewidths=0.35, zorder=1, rasterized=False))
        ax_a.add_collection(PolyCollection(aus_polys, facecolors=P["land"], edgecolors="#6B747E", linewidths=0.40, zorder=2, rasterized=False))
        ax_a.add_collection(PolyCollection(pa_other, facecolors="#DCE6DF", edgecolors="none", alpha=0.80, zorder=3, rasterized=False))
        ax_a.add_collection(PolyCollection(pa_pos, facecolors="#9FC4B1", edgecolors=P["forest"], linewidths=0.22, alpha=0.92, zorder=4, rasterized=False))
        cmap_c = mcolors.LinearSegmentedColormap.from_list("cls_aus", [P["forest"], "#9BC2AD", "#F3EEE2", P["ochre"], P["burgundy"], P["wine"]], N=256)
        norm_c = mcolors.Normalize(vmin=0.0, vmax=35.0)
        ax_a.scatter(agg["gx"], agg["gy"], s=2.8 + 2.5 * np.log1p(agg["n"].to_numpy()),
                     c=cmap_c(norm_c(np.clip(agg["alien_pct"].to_numpy(), 0.0, 35.0))),
                     edgecolors="#222222", linewidths=0.14, alpha=0.90, zorder=5, rasterized=False)
        sb_x0, sb_y = -2000000.0, -4550000.0
        ax_a.plot([sb_x0, sb_x0 + 500000.0], [sb_y, sb_y], color="#1A1E22", lw=1.1, zorder=6)
        ax_a.text(sb_x0 + 250000.0, sb_y + 90000, "500 km", ha="center", va="bottom", fontsize=5.1)
        ax_a.set_xlim(xmin, xmax); ax_a.set_ylim(ymin, ymax); ax_a.set_aspect("equal")
        ax_a.set_xticks([]); ax_a.set_yticks([])
        for sp in ax_a.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("#8E969E")
        add_facet_strip(fig, ax_a, "a", "Australia CAPAD collision (n = 10,987)", height_fig=0.022, pad_fig=0.008)

        cax = fig.add_axes([0.075, 0.602, 0.340, 0.011])
        gs_c = np.linspace(0, 35, 96)
        for gi in range(len(gs_c) - 1):
            cax.add_patch(mpatches.Rectangle((gs_c[gi], 0), gs_c[gi + 1] - gs_c[gi], 1, facecolor=cmap_c(norm_c(0.5 * (gs_c[gi] + gs_c[gi + 1]))), edgecolor="none"))
        cax.set_xlim(0, 35); cax.set_ylim(0, 1); cax.set_yticks([])
        cax.set_xticks([0, 10, 20, 35]); cax.set_xticklabels(["0%", "10%", "20%", "≥35%"], fontsize=5.4)
        cax.set_title("Naturalized alien cover (%)", fontsize=5.5, pad=1.8)

        # (b) Grouped 1988 vs 2020 Horizontal Bar Comparison (4 Cumming metrics)
        ax_b = fig.add_axes([0.640, 0.630, 0.340, 0.312])
        c88, c20 = s2["cumming"]["1988"], s2["cumming"]["2020"]
        m_lbls = ["G2 positive\n(B vs C ≥ 0.1)", "Either-sign\n2-criterion", "Any negative\n2-criterion", "Any positive\n2-criterion"]
        v88 = [c88["g2_positive_pct"], c88["either_2crit_pct_of_g1"], 100 * c88["negative_2crit"] / c88["tested_g1"], c88["positive_2crit_pct_of_g1"]]
        v20 = [c20["g2_positive_pct"], c20["either_2crit_pct_of_g1"], 100 * c20["negative_2crit"] / c20["tested_g1"], c20["positive_2crit_pct_of_g1"]]
        yb = np.arange(len(m_lbls))[::-1]
        ax_b.grid(axis="x", color="#ECEFF2", lw=0.45)
        ax_b.barh(yb + 0.18, v20, height=0.33, color=P["navy"], edgecolor="#111111", lw=0.45, label="2020 (n = 3,063–3,768)")
        ax_b.barh(yb - 0.18, v88, height=0.33, color="#D8DFE8", edgecolor="#111111", lw=0.45, label="1988 (n = 3,064–3,768)")
        for i in range(len(m_lbls)):
            ax_b.text(v20[i] + 1.5, yb[i] + 0.18, f"{v20[i]:.1f}%", va="center", ha="left", fontsize=5.4, color=P["navy"], fontweight="bold")
            ax_b.text(v88[i] + 1.5, yb[i] - 0.18, f"{v88[i]:.1f}%", va="center", ha="left", fontsize=5.2, color="#444444")
        ax_b.set_yticks(yb); ax_b.set_yticklabels(m_lbls, fontsize=5.65)
        ax_b.set_xlim(0, 114); ax_b.set_xlabel("Qualifying CAPAD reserves (%)")
        ax_b.legend(loc="lower right", fontsize=5.2)
        add_facet_strip(fig, ax_b, "b", "Cumming CAPAD replication (1988 & 2020)", height_fig=0.022, pad_fig=0.008)

        # (c) Capped Error-Bar Cross-Fence Collision
        ax_c = fig.add_axes([0.088, 0.314, 0.390, 0.214])
        rings = ["Interior", "0-2km", "2-5km", "5-10km", "10-25km"]
        rx = np.arange(len(rings), dtype=float)
        ax_c.axhline(0.0, color="#444444", ls="--", lw=0.6, zorder=1)
        ax_c.grid(axis="y", color="#ECEFF2", lw=0.45)
        for out, sc, col, mk, filled, dx, lbl in [
            ("tree_cover_earthenv", 1.0, P["forest"], "o", True, -0.15, "Tree cover"),
            ("alien_cover_share", 100.0, P["burgundy"], "s", True, -0.05, "GloNAF alien"),
            ("invasive_cover_share", 100.0, P["ochre"], "^", False, +0.05, "GRIIS invasive"),
            ("native_narrow_cover_share", 100.0, P["navy"], "D", True, +0.15, "Narrow native"),
        ]:
            es, ss = [], []
            for r in rings:
                if r == "Interior":
                    es.append(0.0); ss.append(0.0)
                else:
                    row = get_row(df2, sample="cumming_pos_2crit_2020", model="ring", outcome=out, term=r, reference="Interior")
                    es.append(float(row["estimate"]) * sc); ss.append(float(row["se"]) * sc)
            ax_c.errorbar(rx + dx, es, yerr=1.96 * np.array(ss), fmt=mk + "-", color=col,
                          mfc=col if filled else "white", mec=col, mew=0.8, ms=3.5, lw=0.9,
                          elinewidth=0.75, capsize=1.6, capthick=0.65, label=lbl, zorder=3)
        ax_c.set_xticks(rx); ax_c.set_xticklabels(["Int.", "0–2", "2–5", "5–10", "10–25"])
        ax_c.set_ylim(-6.8, 11.4); ax_c.set_xlabel("Distance outside PA (km)"); ax_c.set_ylabel("Diff. vs interior (pp)")
        ax_c.legend(loc="upper left", ncol=2, fontsize=5.15, columnspacing=0.55)
        add_facet_strip(fig, ax_c, "c", "Collision inside positive 2-crit PAs (n = 3,314)", height_fig=0.022, pad_fig=0.008)

        # (d) Classic Capped High vs Low HFP Forest Plot
        ax_d = fig.add_axes([0.655, 0.314, 0.325, 0.214])
        items_d = [
            ("alien_cover_share", "Interior", "Alien cover\n(vs int.)", 100.0),
            ("alien_sp_share", "Interior", "Alien share\n(vs int.)", 100.0),
            ("invasive_sp_share", "Interior", "GRIIS inv.\n(vs int.)", 100.0),
            ("native_narrow_sp_share", "Interior", "Narrow nat.\n(vs int.)", 100.0),
            ("native_narrow_cover_share", ">25km", "Narrow cov.\n(vs >25)", 100.0),
        ]
        yd = np.arange(len(items_d))[::-1]
        ax_d.axvline(0.0, color="#444444", ls="--", lw=0.6, zorder=1)
        ax_d.grid(axis="x", color="#ECEFF2", lw=0.45)
        for i, (col, ref, lbl, sc) in enumerate(items_d):
            y = yd[i]
            rh = get_row(df2, sample="positive_high_hfp", model="ring", outcome=col, term="0-2km", reference=ref)
            rl = get_row(df2, sample="positive_low_hfp", model="ring", outcome=col, term="0-2km", reference=ref)
            ax_d.errorbar(float(rh["estimate"]) * sc, y + 0.15, xerr=1.96 * float(rh["se"]) * sc, fmt="o", color=P["burgundy"],
                          mfc=P["burgundy"], ms=3.8, lw=0.9, capsize=1.8, capthick=0.65, label="High HFP (3,333)" if i == 0 else None)
            ax_d.errorbar(float(rl["estimate"]) * sc, y - 0.15, xerr=1.96 * float(rl["se"]) * sc, fmt="s", color=P["navy"],
                          mfc="white", mec=P["navy"], mew=0.8, ms=3.5, lw=0.85, capsize=1.8, capthick=0.65, label="Low HFP (4,316)" if i == 0 else None)
        ax_d.set_yticks(yd); ax_d.set_yticklabels([it[2] for it in items_d], fontsize=5.65)
        ax_d.set_xlim(-3.4, 9.8); ax_d.set_ylim(-0.65, 4.65); ax_d.set_xlabel("0–2 km contrast (pp, 95% CI)")
        ax_d.legend(loc="lower right", fontsize=5.25)
        add_facet_strip(fig, ax_d, "d", "Pressure amplification (G2-positive PAs)", height_fig=0.022, pad_fig=0.008)

        # (e) Unified 6-Row Econometric Coefficient Table-Plot with Est. (s.e.) Right Column
        ax_e = fig.add_axes([0.235, 0.054, 0.595, 0.165])
        items_e = [
            ("cumming_pos_any_2020", "interaction_cumming_max_g2_2020_HFP_z", "alien_cover_share", "ring_0_5km:cumming_max_g2_2020:HFP_z", ">25km", "3-way: GloNAF alien cover", 100.0, P["burgundy"], True),
            ("cumming_pos_any_2020", "interaction_cumming_max_g2_2020_HFP_z", "invasive_sp_share", "ring_0_5km:cumming_max_g2_2020:HFP_z", ">25km", "3-way: GRIIS invasive share", 100.0, P["ochre"], True),
            ("cumming_pos_any_2020", "interaction_cumming_max_g2_2020_HFP_z", "native_narrow_cover_share", "ring_0_5km:cumming_max_g2_2020:HFP_z", ">25km", "3-way: Narrow native cover", 100.0, P["navy"], True),
            ("future_pa_placebo", "ring", "alien_sp_share", "0-5km", ">25km", "Placebo: Future PA alien", 100.0, P["slate"], False),
            ("future_pa_placebo", "ring", "native_narrow_sp_share", "0-5km", ">25km", "Placebo: Future PA narrow", 100.0, P["slate"], False),
            ("future_pa_placebo", "ring", "tree_cover_earthenv", "0-5km", ">25km", "Placebo: Future PA tree", 1.0, P["slate"], False),
        ]
        ye = np.arange(len(items_e))[::-1]
        ax_e.axhspan(-0.55, 2.5, color="#F3F5F7", zorder=0)
        ax_e.axhline(2.5, color="#C2C8D0", ls=":", lw=0.7, zorder=1)
        ax_e.axvline(0.0, color="#444444", ls="--", lw=0.6, zorder=1)
        ax_e.grid(axis="x", color="#ECEFF2", lw=0.45)
        for i, (samp, mod, out, term, ref, lbl, sc, col, filled) in enumerate(items_e):
            y = ye[i]
            row = get_row(df2, sample=samp, model=mod, outcome=out, term=term, reference=ref)
            est, se, pv = float(row["estimate"]) * sc, float(row["se"]) * sc, float(row["p_value"])
            ax_e.errorbar(est, y, xerr=1.96 * se, fmt="o" if filled else "s", color=col,
                          mfc=col if filled else "white", mec=col, mew=0.8, ms=3.8, lw=0.9, capsize=1.8, capthick=0.65, zorder=3)
            ax_e.text(7.85, y, f"{fmt_signed(est, 2)} ({se:.2f}){p_stars(pv)}", va="center", ha="left",
                      fontsize=5.45, color=col, fontweight="bold" if pv < 0.05 else "normal", clip_on=False)
        ax_e.text(7.85, 5.7, "Est. (s.e.)", va="bottom", ha="left", fontsize=5.45, fontweight="bold", color="#333333", clip_on=False)
        ax_e.set_yticks(ye); ax_e.set_yticklabels([it[5] for it in items_e], fontsize=5.65)
        ax_e.set_xlim(-7.2, 7.4); ax_e.set_ylim(-0.6, 5.6); ax_e.set_xlabel("Effect size (pp, 95% CI)")
        add_facet_strip(fig, ax_e, "e", "Dose–response (n = 4,000) & pre-gazettal placebo (n = 2,412)", height_fig=0.022, pad_fig=0.008)

        out_pdf = OUT_DIR / "Fig3_Variant_C.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


# ==============================================================================
# FIGURE 4: VARIANTS A, B, C
# ==============================================================================
def load_fig4_data():
    p3m = pd.read_csv(P2A_RES / "pillar3_splotopen95k_main_and_biomes.csv", low_memory=False)
    p3a = pd.read_csv(P2A_RES / "pillar3_splotopen95k_alien_and_traits.csv", low_memory=False)
    m_ok = (p3m["status"] == "ok") & (~((p3m["outcome"].isin(["alien_sp_share", "native_narrow_sp_share"])) & (p3m["outcome_version"] == "supplied_panel")))
    return p3m[m_ok], p3a[(p3a["row_type"] == "pairwise_composition") & (p3a["status"] == "ok")]


def build_fig4_variant_A():
    dst_pdf = OUT_DIR / "Fig4_Variant_A.pdf"
    shutil.copy2(V2_SRC_DIR / "Fig4_v2.pdf", dst_pdf)
    return verify_and_render(dst_pdf, 162.0)


def build_fig4_variant_B(p3m_ok, pw_ok):
    """Variant B — Science / PNAS Quantitative Structural Synthesis:
    - A: Grouped vertical bar + 95% CI chart for Global 93,256-plot & Cropland-frontier contrasts
    - B: Mirrored butterfly horizontal bar chart across 6 biomes (Narrow native left vs Alien cover right!)
    - C: Paired 6-biome dual-metric horizontal interval matrix (beta_sim vs Jaccard on shared biome y-axis!)
    - D: Monotonically sorted 90%/95% nested TRY functional trait ladder in Okabe-Ito navy/vermilion/sky.
    """
    h_mm = 166.0
    P = PAL_B
    with mpl.rc_context(make_rc(h_mm, "B")):
        fig = plt.figure()

        # PANEL A: Grouped Vertical Bar + 95% CI Chart (0–2 km vs 2–5 km)
        add_panel_label(fig, 0.012, 0.986, "A", r"Global & cropland-frontier flora ($\it{n}$ = 93,256)", dx=0.025, style="B")
        ax_a = fig.add_axes([0.088, 0.568, 0.405, 0.365])
        items_a = [
            ("Global_All", "has_any_alien", "Interior", "Any\nalien", 100.0),
            ("Global_All", "alien_cover_share", "Interior", "Alien\ncover", 100.0),
            ("Global_High_Zabel_CropExp", "alien_cover_share", ">25km", "Cropland\nalien*", 100.0),
            ("Global_All", "native_narrow_sp_share", "Interior", "Narrow\nshare", 100.0),
            ("Global_All", "native_narrow_cover_share", "Interior", "Narrow\ncover", 100.0),
        ]
        xa = np.arange(len(items_a), dtype=float)
        ax_a.axhline(0.0, color="#444444", ls="--", lw=0.6, zorder=1)
        ax_a.axvspan(1.52, 2.48, color="#FFF6E6", zorder=0)
        for i, (samp, out, ref, lbl, sc) in enumerate(items_a):
            r02 = get_row(p3m_ok, sample=samp, model="ring", outcome=out, term="0-2km", reference=ref)
            r25 = get_row(p3m_ok, sample=samp, model="ring", outcome=out, term="2-5km", reference=ref)
            e02, s02 = float(r02["estimate"]) * sc, float(r02["se"]) * sc
            e25, s25 = float(r25["estimate"]) * sc, float(r25["se"]) * sc
            c1 = P["vermilion"] if e02 >= 0 else P["navy"]
            c2 = P["gold"] if e02 >= 0 else P["sky"]
            ax_a.bar(i - 0.17, e02, width=0.31, color=c1, edgecolor="#111111", lw=0.45, alpha=0.90, zorder=2)
            ax_a.vlines(i - 0.17, e02 - 1.96 * s02, e02 + 1.96 * s02, color="#111111", lw=0.85, zorder=3)
            ax_a.bar(i + 0.17, e25, width=0.31, color=c2, edgecolor="#111111", lw=0.45, alpha=0.80, zorder=2)
            ax_a.vlines(i + 0.17, e25 - 1.96 * s25, e25 + 1.96 * s25, color="#111111", lw=0.85, zorder=3)
            st = p_stars(float(r02["p_value"]))
            if st:
                ty = e02 + 1.96 * s02 + 0.25 if e02 >= 0 else e02 - 1.96 * s02 - 0.25
                ax_a.text(i - 0.17, ty, st, ha="center", va="bottom" if e02 >= 0 else "top", fontsize=5.6, color=c1, fontweight="bold")
        ax_a.set_xticks(xa); ax_a.set_xticklabels([it[3] for it in items_a], fontsize=5.6)
        ax_a.set_ylim(-5.6, 8.2); ax_a.set_ylabel("Boundary contrast (pp, 95% CI)")
        leg_a = [
            mpatches.Patch(facecolor=P["vermilion"], edgecolor="#111111", lw=0.4, label="0–2 km (alien / +)"),
            mpatches.Patch(facecolor=P["gold"], edgecolor="#111111", lw=0.4, label="2–5 km (alien)"),
            mpatches.Patch(facecolor=P["navy"], edgecolor="#111111", lw=0.4, label="0–2 km (native / −)"),
            mpatches.Patch(facecolor=P["sky"], edgecolor="#111111", lw=0.4, label="2–5 km (native)"),
        ]
        ax_a.legend(handles=leg_a, loc="lower left", ncol=2, fontsize=4.95, columnspacing=0.55, handlelength=0.85)
        ax_a.text(0.98, 0.96, "MODIS NDVI (0–2 km): +0.029***", transform=ax_a.transAxes, ha="right", va="top",
                  fontsize=5.2, color=P["teal"], fontweight="bold")

        # PANEL B: Mirrored Diverging Butterfly Bar Chart across 6 Global Biomes!
        add_panel_label(fig, 0.515, 0.986, "B", "Biome butterfly contrast (0–2 km vs interior)", dx=0.025, style="B")
        ax_b = fig.add_axes([0.675, 0.568, 0.302, 0.365])
        biomes = [
            ("Dryland_Savanna_Steppe_Pooled", "Dryland / Savanna"),
            ("Tropical_Seasonal_Subtropical_Pooled", "Seasonal Tropical"),
            ("Temperate_Midlatitude_Pooled", "Temperate"),
            ("Alpine_Pooled", "Alpine"),
            ("Tropical_Rainforest_Pooled", "Trop. Rainforest"),
            ("Boreal_Polar_Pooled", "Boreal / Polar"),
        ]
        yb = np.arange(len(biomes))[::-1]
        ax_b.axvline(0.0, color="#222222", lw=0.75, zorder=2)
        for i, (bsamp, blbl) in enumerate(biomes):
            y = yb[i]
            ra = get_row(p3m_ok, sample=bsamp, model="ring", outcome="alien_cover_share", term="0-2km", reference="Interior")
            rn = get_row(p3m_ok, sample=bsamp, model="ring", outcome="native_narrow_sp_share", term="0-2km", reference="Interior")
            ea, sa = float(ra["estimate"]) * 100.0, float(ra["se"]) * 100.0
            en, sn = float(rn["estimate"]) * 100.0, float(rn["se"]) * 100.0
            ax_b.barh(y + 0.17, ea, height=0.31, color=P["vermilion"], alpha=0.86, label="Alien cover (+)" if i == 0 else None, zorder=2)
            ax_b.hlines(y + 0.17, ea - 1.96 * sa, ea + 1.96 * sa, color="#111111", lw=0.85, zorder=3)
            ax_b.barh(y - 0.17, en, height=0.31, color=P["navy"], alpha=0.82, label="Narrow native (−)" if i == 0 else None, zorder=2)
            ax_b.hlines(y - 0.17, en - 1.96 * sn, en + 1.96 * sn, color="#111111", lw=0.85, zorder=3)
            if float(ra["p_value"]) < 0.05:
                ax_b.text(ea + 1.96 * sa + 0.25, y + 0.17, p_stars(float(ra["p_value"])), va="center", ha="left", fontsize=5.7, color=P["vermilion"], fontweight="bold")
            if float(rn["p_value"]) < 0.05:
                ax_b.text(en - 1.96 * sn - 0.25, y - 0.17, p_stars(float(rn["p_value"])), va="center", ha="right", fontsize=5.7, color=P["navy"], fontweight="bold")
        ax_b.set_yticks(yb); ax_b.set_yticklabels([b[1] for b in biomes], fontsize=5.75)
        ax_b.set_xlim(-9.5, 10.8); ax_b.set_ylim(-0.7, 5.7)
        ax_b.set_xlabel("0–2 km minus interior (pp, 95% CI)")
        ax_b.legend(loc="lower right", fontsize=5.2)

        # PANEL C: Dual-Column Paired Biome Turnover vs Retention Matrix (255,165 pairs)
        add_panel_label(fig, 0.012, 0.478, "C", "Pairwise native replacement vs retention (255,165 pairs)", dx=0.025, style="B")
        ax_c1 = fig.add_axes([0.160, 0.072, 0.155, 0.345])
        ax_c2 = fig.add_axes([0.335, 0.072, 0.155, 0.345])
        pw_biomes = [
            ("Dryland_Savanna_Steppe_Pooled", "continuous_interaction", "0-5km:HFP_z", "Dryland (×HFP)"),
            ("Tropical_Rainforest_Pooled", "ring", "2-5km", "Rainforest (2–5)"),
            ("Temperate_Midlatitude_Pooled", "continuous_interaction", "0-5km:HFP_z", "Temperate (×HFP)"),
            ("Tropical_Seasonal_Subtropical_Pooled", "continuous_interaction", "0-5km:HFP_z", "Seasonal (×HFP)"),
            ("Alpine_Pooled", "continuous_interaction", "0-5km:HFP_z", "Alpine (×HFP)"),
            ("Boreal_Polar_Pooled", "continuous_interaction", "0-5km:HFP_z", "Boreal (×HFP)"),
        ]
        yc = np.arange(len(pw_biomes))[::-1]
        for ax_sub, out_k, col, ttl, xlim in [
            (ax_c1, "baselga_beta_sim_native", P["vermilion"], r"Replacement ($\Delta\beta_{\mathrm{sim}}$)", (-0.145, 0.125)),
            (ax_c2, "jaccard_native", P["navy"], r"Retention ($\Delta$Jaccard)", (-0.068, 0.092)),
        ]:
            ax_sub.axvline(0.0, color="#555555", ls="--", lw=0.55, zorder=1)
            for i, (samp, mod, term, lbl) in enumerate(pw_biomes):
                y = yc[i]
                row = get_row(pw_ok, sample=samp, model=mod, outcome=out_k, term=term, reference=">25km")
                est, se, pv = float(row["estimate"]), float(row["se"]), float(row["p_value"])
                sig = pv < 0.05
                ax_sub.hlines(y, est - 1.96 * se, est + 1.96 * se, color=col if sig else P["grey"], lw=0.85, zorder=2)
                ax_sub.hlines(y, est - 1.645 * se, est + 1.645 * se, color=col if sig else P["grey"], lw=2.0, alpha=0.85, zorder=3)
                ax_sub.plot(est, y, "o", color=col if sig else P["grey"], mfc=(col if sig else "white"),
                            mec=col if sig else P["grey"], mew=0.8, ms=3.8, zorder=4)
                st = p_stars(pv)
                if st:
                    xp = est + 1.96 * se + (0.005 if out_k == "baselga_beta_sim_native" else 0.003) if est >= 0 else est - 1.96 * se - (0.005 if out_k == "baselga_beta_sim_native" else 0.003)
                    ax_sub.text(xp, y, st, va="center", ha="left" if est >= 0 else "right", fontsize=5.5, color=col, fontweight="bold")
            ax_sub.set_yticks(yc)
            ax_sub.set_yticklabels([b[3] for b in pw_biomes] if ax_sub is ax_c1 else [], fontsize=5.5)
            ax_sub.set_xlim(*xlim); ax_sub.set_ylim(-0.6, 5.65)
            ax_sub.set_title(ttl, fontsize=6.0, fontweight="bold", pad=3)
            ax_sub.set_xlabel("Effect (90/95% CI)", fontsize=6.0)

        # PANEL D: Monotonically Sorted 90%/95% Nested TRY Trait Ladder
        add_panel_label(fig, 0.515, 0.478, "D", "TRY functional trait gradient (sorted)", dx=0.025, style="B")
        ax_d = fig.add_axes([0.675, 0.072, 0.302, 0.355])
        tr_items = [
            ("Non_Forest_High_HFP", "ring", "SLA_CWM_z", "2-5km", "Interior", "Non-forest high HFP: SLA", P["sky"]),
            ("Dryland_Savanna_Steppe_Pooled", "ring", "SLA_CWM_z", "0-2km", "Interior", "Dryland / Savanna: SLA", P["teal"]),
            ("Global_All", "ring", "SLA_CWM_z", "2-5km", "Interior", "Global all plots: SLA", P["navy"]),
            ("Tropical_Rainforest_Pooled", "continuous_interaction", "PlantHeight_CWM_z", "<=5km_including_Interior:delta_hfp_z", ">25km", "Rainforest: Height (×ΔHFP)", P["gold"]),
            ("Non_Forest_High_HFP", "ring", "LDMC_CWM_z", "2-5km", "Interior", "Non-forest high HFP: LDMC", P["magenta"]),
            ("Tropical_Rainforest_Pooled", "continuous_interaction", "SeedMass_CWM_z", "0-5km:HFP_z", ">25km", "Rainforest: Seed mass (×HFP)", P["vermilion"]),
        ]
        yd = np.arange(len(tr_items))[::-1]
        ax_d.axvline(0.0, color="#555555", ls="--", lw=0.6, zorder=1)
        ax_d.axvspan(-0.46, 0.0, color="#FFF6F0", zorder=0)
        ax_d.axvspan(0.0, 0.43, color="#EFF6FB", zorder=0)
        for i, (samp, mod, out, term, ref, lbl, col) in enumerate(tr_items):
            y = yd[i]
            row = get_row(p3m_ok, sample=samp, model=mod, outcome=out, term=term, reference=ref)
            est, se, pv = float(row["estimate"]), float(row["se"]), float(row["p_value"])
            ax_d.hlines(y, est - 1.96 * se, est + 1.96 * se, color=col, lw=0.9, zorder=2)
            ax_d.hlines(y, est - 1.645 * se, est + 1.645 * se, color=col, lw=2.3, alpha=0.88, zorder=3)
            ax_d.plot(est, y, "o" if est < 0 else "^", color=col, mfc=col, mec="white", mew=0.4, ms=4.2, zorder=4)
            xp = est + 1.96 * se + 0.015 if est >= 0 else est - 1.96 * se - 0.015
            ax_d.text(xp, y, f"{fmt_signed(est, 2)}{p_stars(pv)}", va="center",
                      ha="left" if est >= 0 else "right", fontsize=5.5, color=col, fontweight="bold")
        ax_d.set_yticks(yd); ax_d.set_yticklabels([it[5] for it in tr_items], fontsize=5.55)
        ax_d.set_xlim(-0.46, 0.43); ax_d.set_ylim(-0.7, 5.75)
        ax_d.set_xlabel("Trait shift (s.d.; 90% / 95% CI)")

        out_pdf = OUT_DIR / "Fig4_Variant_B.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


def build_fig4_variant_C(p3m_ok, pw_ok):
    """Variant C — Econometrics & Conservation Classic:
    2x2 light-grey faceted strip headers, capped 95% CI hollow/filled markers, subtle guide hairlines,
    and right-aligned Est. (s.e.) numerical column on Panel (d).
    """
    h_mm = 166.0
    P = PAL_C
    with mpl.rc_context(make_rc(h_mm, "C")):
        fig = plt.figure()

        # (a) Global Flora Capped Forest Plot
        ax_a = fig.add_axes([0.195, 0.562, 0.285, 0.348])
        items_a = [
            ("Global_All", "has_any_alien", "Interior", "Any alien sp.\n(vs int.)", 100.0, P["burgundy"]),
            ("Global_All", "alien_cover_share", "Interior", "Alien cover\n(vs int.)", 100.0, P["burgundy"]),
            ("Global_All", "alien_sp_share", "Interior", "Alien sp. share\n(vs int.)", 100.0, P["ochre"]),
            ("Global_High_Zabel_CropExp", "alien_cover_share", ">25km", "Cropland front.\nalien (vs >25)", 100.0, P["ochre"]),
            ("Global_All", "native_narrow_sp_share", "Interior", "Narrow native\n(vs int.)", 100.0, P["navy"]),
            ("Global_All", "native_narrow_cover_share", "Interior", "Narrow cover\n(vs int.)", 100.0, P["navy"]),
        ]
        ya = np.arange(len(items_a))[::-1]
        ax_a.axvline(0.0, color="#444444", ls="--", lw=0.6, zorder=1)
        ax_a.grid(axis="x", color="#ECEFF2", lw=0.45)
        for i, (samp, out, ref, lbl, sc, col) in enumerate(items_a):
            y = ya[i]
            r02 = get_row(p3m_ok, sample=samp, model="ring", outcome=out, term="0-2km", reference=ref)
            r25 = get_row(p3m_ok, sample=samp, model="ring", outcome=out, term="2-5km", reference=ref)
            ax_a.errorbar(float(r02["estimate"]) * sc, y + 0.14, xerr=1.96 * float(r02["se"]) * sc, fmt="o", color=col, mfc=col, ms=3.7, lw=0.9, capsize=1.8, capthick=0.65)
            ax_a.errorbar(float(r25["estimate"]) * sc, y - 0.14, xerr=1.96 * float(r25["se"]) * sc, fmt="s", color=col, mfc="white", mec=col, mew=0.8, ms=3.4, lw=0.8, capsize=1.8, capthick=0.65)
        ax_a.set_yticks(ya); ax_a.set_yticklabels([it[3] for it in items_a], fontsize=5.65)
        ax_a.set_xlim(-6.2, 8.8); ax_a.set_ylim(-1.1, 5.65); ax_a.set_xlabel("Boundary contrast (pp, 95% CI)")
        ax_a.legend(handles=[
            Line2D([0], [0], marker="o", color="#222222", mfc="#222222", ms=3.5, lw=0.9, label="0–2 km"),
            Line2D([0], [0], marker="s", color="#222222", mfc="white", ms=3.3, lw=0.8, label="2–5 km"),
        ], loc="lower right", ncol=2, fontsize=5.25, columnspacing=0.7)
        add_facet_strip(fig, ax_a, "a", "Global flora split (n = 93,256 plots)", height_fig=0.024, pad_fig=0.008)

        # (b) 6-Biome Capped Paired Forest Plot
        ax_b = fig.add_axes([0.675, 0.562, 0.302, 0.348])
        biomes = [
            ("Dryland_Savanna_Steppe_Pooled", "Dryland / Savanna"),
            ("Tropical_Seasonal_Subtropical_Pooled", "Seasonal Tropical"),
            ("Temperate_Midlatitude_Pooled", "Temperate"),
            ("Alpine_Pooled", "Alpine"),
            ("Tropical_Rainforest_Pooled", "Trop. Rainforest"),
            ("Boreal_Polar_Pooled", "Boreal / Polar"),
        ]
        yb = np.arange(len(biomes))[::-1]
        ax_b.axvline(0.0, color="#444444", ls="--", lw=0.6, zorder=1)
        ax_b.grid(axis="x", color="#ECEFF2", lw=0.45)
        for i, (bsamp, blbl) in enumerate(biomes):
            y = yb[i]
            ra = get_row(p3m_ok, sample=bsamp, model="ring", outcome="alien_cover_share", term="0-2km", reference="Interior")
            rn = get_row(p3m_ok, sample=bsamp, model="ring", outcome="native_narrow_sp_share", term="0-2km", reference="Interior")
            ax_b.errorbar(float(ra["estimate"]) * 100, y + 0.15, xerr=1.96 * float(ra["se"]) * 100, fmt="o", color=P["burgundy"], mfc=P["burgundy"], ms=3.7, lw=0.9, capsize=1.8, capthick=0.65, label="Alien cover" if i == 0 else None)
            ax_b.errorbar(float(rn["estimate"]) * 100, y - 0.15, xerr=1.96 * float(rn["se"]) * 100, fmt="D", color=P["navy"], mfc="white", mec=P["navy"], mew=0.8, ms=3.4, lw=0.85, capsize=1.8, capthick=0.65, label="Narrow native" if i == 0 else None)
        ax_b.set_yticks(yb); ax_b.set_yticklabels([b[1] for b in biomes], fontsize=5.65)
        ax_b.set_xlim(-9.2, 10.8); ax_b.set_ylim(-1.1, 5.65); ax_b.set_xlabel("0–2 km minus interior (pp, 95% CI)")
        ax_b.legend(loc="lower center", ncol=2, fontsize=5.3)
        add_facet_strip(fig, ax_b, "b", "Biome divergence (6 global biomes)", height_fig=0.024, pad_fig=0.008)

        # (c) Pairwise Turnover & Retention Capped Classic Forest Plot
        ax_c = fig.add_axes([0.195, 0.068, 0.285, 0.348])
        pw_items = [
            ("Dryland_Savanna_Steppe_Pooled", "continuous_interaction", "baselga_beta_sim_native", "0-5km:HFP_z", "Dryland:\nβ_sim × HFP", P["burgundy"], "o", True),
            ("Dryland_Savanna_Steppe_Pooled", "continuous_interaction", "jaccard_native", "0-5km:HFP_z", "Dryland:\nJaccard × HFP", P["navy"], "s", False),
            ("Tropical_Rainforest_Pooled", "ring", "baselga_beta_sim_native", "2-5km", "Rainforest:\nβ_sim (2–5 km)", P["ochre"], "^", True),
            ("Tropical_Rainforest_Pooled", "ring", "jaccard_native", "2-5km", "Rainforest:\nJaccard (2–5 km)", P["forest"], "D", False),
            ("Temperate_Midlatitude_Pooled", "continuous_interaction", "baselga_beta_sim_native", "0-5km:HFP_z", "Temperate:\nβ_sim × HFP", P["burgundy"], "o", True),
            ("Temperate_Midlatitude_Pooled", "continuous_interaction", "jaccard_native", "0-5km:HFP_z", "Temperate:\nJaccard × HFP", P["navy"], "s", False),
        ]
        yc = np.arange(len(pw_items))[::-1]
        ax_c.axvline(0.0, color="#444444", ls="--", lw=0.6, zorder=1)
        ax_c.grid(axis="x", color="#ECEFF2", lw=0.45)
        for i, (samp, mod, out, term, lbl, col, mk, filled) in enumerate(pw_items):
            y = yc[i]
            row = get_row(pw_ok, sample=samp, model=mod, outcome=out, term=term, reference=">25km")
            est, se, pv = float(row["estimate"]), float(row["se"]), float(row["p_value"])
            ax_c.errorbar(est, y, xerr=1.96 * se, fmt=mk, color=col, mfc=col if filled else "white",
                          mec=col, mew=0.8, ms=3.7, lw=0.9, capsize=1.8, capthick=0.65)
            xp = est + 1.96 * se + 0.003 if est >= 0 else est - 1.96 * se - 0.003
            ax_c.text(xp, y, f"{fmt_signed(est, 3)}{p_stars(pv)}", va="center", ha="left" if est >= 0 else "right", fontsize=5.35, color=col, fontweight="bold")
        lbls_c = [it[4].replace("β_sim", r"$\beta_{\mathrm{sim}}$") for it in pw_items]
        ax_c.set_yticks(yc); ax_c.set_yticklabels(lbls_c, fontsize=5.65)
        ax_c.set_xlim(-0.088, 0.136); ax_c.set_ylim(-0.65, 5.65); ax_c.set_xlabel("Native turnover / retention (95% CI)")
        add_facet_strip(fig, ax_c, "c", "Pairwise native turnover (255k pairs)", height_fig=0.024, pad_fig=0.008)

        # (d) TRY Trait Capped Coefficient Plot + Est. (s.e.) Right Column
        ax_d = fig.add_axes([0.675, 0.068, 0.215, 0.348])
        tr_items = [
            ("Non_Forest_High_HFP", "ring", "SLA_CWM_z", "2-5km", "Interior", "Non-forest HFP:\nSLA (2–5)", P["forest"], "^"),
            ("Dryland_Savanna_Steppe_Pooled", "ring", "SLA_CWM_z", "0-2km", "Interior", "Dryland:\nSLA (0–2)", P["ochre"], "^"),
            ("Global_All", "ring", "SLA_CWM_z", "2-5km", "Interior", "Global all:\nSLA (2–5)", P["slate"], "^"),
            ("Non_Forest_High_HFP", "ring", "LDMC_CWM_z", "2-5km", "Interior", "Non-forest HFP:\nLDMC (2–5)", P["navy"], "o"),
            ("Tropical_Rainforest_Pooled", "continuous_interaction", "SeedMass_CWM_z", "0-5km:HFP_z", ">25km", "Rainforest:\nSeed mass × HFP", P["burgundy"], "o"),
            ("Tropical_Rainforest_Pooled", "continuous_interaction", "PlantHeight_CWM_z", "<=5km_including_Interior:delta_hfp_z", ">25km", "Rainforest:\nHeight × ΔHFP", P["burgundy"], "o"),
        ]
        yd = np.arange(len(tr_items))[::-1]
        ax_d.axvline(0.0, color="#444444", ls="--", lw=0.6, zorder=1)
        ax_d.axhline(2.5, color="#D0D6DC", ls=":", lw=0.6)
        ax_d.grid(axis="x", color="#ECEFF2", lw=0.45)
        for i, (samp, mod, out, term, ref, lbl, col, mk) in enumerate(tr_items):
            y = yd[i]
            row = get_row(p3m_ok, sample=samp, model=mod, outcome=out, term=term, reference=ref)
            est, se, pv = float(row["estimate"]), float(row["se"]), float(row["p_value"])
            ax_d.errorbar(est, y, xerr=1.96 * se, fmt=mk, color=col, mfc=col, ms=3.8, lw=0.9, capsize=1.8, capthick=0.65)
            ax_d.text(0.32, y, f"{fmt_signed(est, 2)} ({se:.2f}){p_stars(pv)}", va="center", ha="left",
                      fontsize=5.25, color=col, fontweight="bold", clip_on=False)
        ax_d.text(0.32, 5.65, "Est. (s.e.)", va="bottom", ha="left", fontsize=5.25, fontweight="bold", color="#333333", clip_on=False)
        ax_d.set_yticks(yd); ax_d.set_yticklabels([it[5] for it in tr_items], fontsize=5.5)
        ax_d.set_xlim(-0.36, 0.29); ax_d.set_ylim(-0.65, 5.65)
        ax_d.set_xticks([-0.3, -0.15, 0.0, 0.15]); ax_d.set_xticklabels(["−0.30", "−0.15", "0.00", "+0.15"], fontsize=5.5)
        ax_d.set_xlabel("TRY trait shift (s.d.)")
        add_facet_strip(fig, ax_d, "d", "TRY trait ruderalization", height_fig=0.024, pad_fig=0.008)

        out_pdf = OUT_DIR / "Fig4_Variant_C.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


if __name__ == "__main__":
    print("=== Building v3 Gallery: Figures 3 & 4 (Variants A, B, C) ===", flush=True)
    s2, df2, bounds, aus_polys, pa_other, pa_pos, agg, grat_aus = load_fig3_data()
    res = [
        build_fig3_variant_A(),
        build_fig3_variant_B(s2, df2, bounds, aus_polys, pa_other, pa_pos, agg, grat_aus),
        build_fig3_variant_C(s2, df2, bounds, aus_polys, pa_other, pa_pos, agg, grat_aus),
    ]
    p3m_ok, pw_ok = load_fig4_data()
    res.extend([
        build_fig4_variant_A(),
        build_fig4_variant_B(p3m_ok, pw_ok),
        build_fig4_variant_C(p3m_ok, pw_ok),
    ])
    (OUT_DIR / "audit_figs_3_4.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("=== DONE Figs 3–4 (6 variants verified) ===", flush=True)
