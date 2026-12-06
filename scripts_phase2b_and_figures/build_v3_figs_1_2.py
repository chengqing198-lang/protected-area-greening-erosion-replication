"""Generate 3 genuinely distinct publication-native variants (A, B, C) for Figure 1 and Figure 2.
Writes strictly to figure_gallery_user_selection_v3/ (zero mutation to frozen Phase 1–3 assets).

Figure 1 (Global Synthesis & Boundary Spillover Paradox):
  - Variant A (Nature London Minimalist Editorial): Borderless world map + concentric ring schematic +
    CI-ribbon curves + right-margin direct end-of-line labels + diverging lollipop stems (low-sat teal/crimson).
  - Variant B (Science / PNAS Quantitative Structural Synthesis): Framed pale-ocean world map +
    vertically aligned latitudinal plot-density strip + nested 90%/95% thick-thin interval tracks +
    split 2-column bottom panel (Edge pressure bars | Trait shift profile) in Okabe-Ito navy/vermilion/sky.
  - Variant C (Econometrics & Conservation Classic): Faceted light-grey strip headers (no black boxes) +
    framed world map + linear horizontal transect schematic + capped 95% CI hollow/filled markers +
    classic econometrics horizontal coefficient plot with right-aligned exact estimate column.

Figure 2 (BioTIME 2.0 Longitudinal BACI, Secular Regime Flip & Temporal Homogenization):
  - Variant A (Nature London Minimalist Editorial): Clean 2x2 airy layout, shaded CI ribbons,
    diverging lollipop homogenization panel, teal/crimson/amber.
  - Variant B (Science / PNAS Quantitative Structural Synthesis): Asymmetric 2-column layout —
    Left column stacks BACI event ribbon (A) over shared-x paired Turnover + Retention ribbons (B, C);
    Right tall column displays 90%/95% nested thick-thin homogenization intervals + exact decadal table (D).
  - Variant C (Econometrics & Conservation Classic): 2x2 light-grey faceted strips, capped 95% CI
    error bars, hollow vs filled geometric markers, faint horizontal guide lines, classic navy/burgundy/forest.
"""
import json
import shutil

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from v3_gallery_common import (
    OUT_DIR,
    P1_RES,
    P2A_RES,
    P2B_DATA,
    PAL_A,
    PAL_B,
    PAL_C,
    TF_ROBIN,
    V2_SRC_DIR,
    add_facet_strip,
    add_panel_label,
    build_robinson_basemap,
    draw_robinson_world,
    fmt_p,
    fmt_signed,
    get_row,
    make_rc,
    p_stars,
    verify_and_render,
)


def load_fig1_data():
    t4 = pd.read_csv(P1_RES / "table4_pairwise_beta_and_homogenization.csv")
    t5 = pd.read_csv(P1_RES / "table5_causal_robustness_and_heterogeneity.csv")
    t6 = pd.read_csv(P1_RES / "table6_splotopen_independent_replication.csv")

    rings_c = ["Interior", "0-2 km", "2-5 km", "5-10 km", "10-25 km"]
    p5 = t5[(t5["analysis"] == "IUCN_strict") & (t5["reference"] == ">25 km") & (t5["ring"].isin(rings_c))].copy()
    p5["z_est"] = p5["estimate"] / p5["y_sd"]
    p5["z_se"] = p5["se"] / p5["y_sd"]
    p5["z_lo"] = p5["ci_low"] / p5["y_sd"]
    p5["z_hi"] = p5["ci_high"] / p5["y_sd"]
    pc = {col: p5[p5["outcome"] == col].set_index("ring").loc[rings_c] for col in
          ["earthenv_tree_cover_pct", "modis_ndvi_2006_mean", "log_richness", "spec_sp_share_loso"]}

    rings_d = ["0-2 km", "2-5 km", "5-10 km", "10-25 km"]
    p4 = t4[(t4["definition"] == "dist_pa_pre_km") & (t4["analysis"] == "retention") &
            (t4["reference"] == ">25 km") & (t4["ring"].isin(rings_d))].copy()
    pd_map = {}
    for key, strat, outc in [
        ("low_bc", "low_HFP", "bray_curtis_similarity"),
        ("high_bc", "high_HFP", "bray_curtis_similarity"),
        ("high_spec", "high_HFP", "specialist_jaccard_similarity"),
        ("high_gen", "high_HFP", "generalist_jaccard_similarity"),
    ]:
        pd_map[key] = p4[(p4["stratum"] == strat) & (p4["outcome"] == outc)].set_index("ring").loc[rings_d]

    p6 = t6[(t6["timing"] == "observed") & (t6["definition"] == "dist_pa_pre_km") &
            (t6["analysis"] == "replication") & (t6["controls"] != "none") &
            (t6["stratum"] == "all") & (t6["reference"] == "Interior") & (t6["ring"] == "0-2 km")].copy()
    p6["z_est"] = p6["estimate"] / p6["y_sd"]
    p6["z_se"] = p6["se"] / p6["y_sd"]
    p6["z_lo"] = p6["ci_low"] / p6["y_sd"]
    p6["z_hi"] = p6["ci_high"] / p6["y_sd"]

    e_specs = [
        ("delta_hfp_2000_2020", "20-yr ΔHuman Footprint", "pressure"),
        ("hfp_2010", "Human Footprint (2010)", "pressure"),
        ("earthenv_cropland_pct", "Cropland cover (1 km)", "pressure"),
        ("log_plant_richness", "Plant species richness (log)", "count"),
        ("SLA_CWM", "Specific leaf area (SLA)", "colonizer"),
        ("LDMC_CWM", "Leaf dry matter content (LDMC)", "competitor"),
        ("PlantHeight_CWM", "Canopy height", "competitor"),
        ("SeedMass_CWM", "Seed mass", "competitor"),
        ("SeedMass_CWV", "Seed-mass dispersion", "competitor"),
    ]
    e_rows = []
    for col, lbl, grp in e_specs:
        r = p6[p6["outcome"] == col].iloc[0]
        e_rows.append(dict(outcome=col, label=lbl, group=grp, z_est=float(r["z_est"]),
                           z_se=float(r["z_se"]), z_lo=float(r["z_lo"]), z_hi=float(r["z_hi"]),
                           p_value=float(r["p_value"])))
    df_e = pd.DataFrame(e_rows)

    # Real plot coordinates (135,089 plots) binned at 1.25 deg + latitudinal histogram
    map_bins = {}
    lat_hist = {}
    lat_edges = np.arange(-55.0, 80.0, 5.0)
    lat_mids = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    _, y_mids = TF_ROBIN.transform(np.zeros_like(lat_mids), lat_mids)
    for key, fname in [
        ("splotopen", "train_splotopen_1km_harmonized.parquet"),
        ("predicts", "train_predicts_1km_harmonized.parquet"),
        ("biotime2", "train_biotime2_1km_harmonized.parquet"),
    ]:
        df = pd.read_parquet(P2B_DATA / fname, columns=["Longitude", "Latitude"]).dropna()
        df = df[(df["Latitude"] >= -58.0) & (df["Latitude"] <= 84.0)]
        h, _ = np.histogram(df["Latitude"].to_numpy(), bins=lat_edges)
        lat_hist[key] = h
        clon = np.round(df["Longitude"].to_numpy() / 1.25) * 1.25
        clat = np.round(df["Latitude"].to_numpy() / 1.25) * 1.25
        agg = pd.DataFrame({"lon": clon, "lat": clat}).groupby(["lon", "lat"], as_index=False).size().rename(columns={"size": "n"})
        x, y = TF_ROBIN.transform(agg["lon"].to_numpy(), agg["lat"].to_numpy())
        agg["x"], agg["y"] = x, y
        map_bins[key] = agg
    return rings_c, pc, rings_d, pd_map, df_e, map_bins, (lat_mids, y_mids, lat_hist)


# ==============================================================================
# FIGURE 1: VARIANTS A, B, C
# ==============================================================================
def build_fig1_variant_A():
    # Verified Nature London Minimalist Editorial (direct copy of audited v2 + re-verified)
    dst_pdf = OUT_DIR / "Fig1_Variant_A.pdf"
    shutil.copy2(V2_SRC_DIR / "Fig1_v2.pdf", dst_pdf)
    return verify_and_render(dst_pdf, 188.0)


def build_fig1_variant_B(rings_c, pc, rings_d, pd_map, df_e, map_bins, lat_info, basemap):
    """Variant B — Science / PNAS Quantitative Structural Synthesis:
    - A: Framed pale-ocean Robinson world map paired with vertically locked latitudinal plot-density strip
    - B & C: Nested 90%/95% thick-thin interval tracks (strict IUCN gradient + pressure-gated sign flip)
    - D & E: Split 2-column bottom panel (Edge pressure vertical bars | Trait ruderalization nested intervals)
    """
    land_polys, frame_poly, grat_lines, bounds = basemap
    lat_mids, y_mids, lat_hist = lat_info
    h_mm = 190.0
    P = PAL_B
    with mpl.rc_context(make_rc(h_mm, "B")):
        fig = plt.figure()

        # PANEL A: Framed Robinson World Map + Aligned Latitudinal Sampling Density Strip
        add_panel_label(fig, 0.012, 0.986, "A", "Global empirical coverage (135,089 plots across 3 databases)", dx=0.025, style="B")
        ax_m = fig.add_axes([0.012, 0.676, 0.720, 0.284])
        draw_robinson_world(ax_m, land_polys, frame_poly, grat_lines, bounds, framed=True,
                            land_fc=P["land"], ocean_fc=P["ocean"], coast_ec=P["coast"], coast_lw=0.22)
        for key, col, sz, al, zo in [
            ("splotopen", P["teal"], 2.0, 0.50, 4),
            ("predicts", P["navy"], 2.2, 0.65, 5),
            ("biotime2", P["vermilion"], 2.4, 0.75, 6),
        ]:
            d = map_bins[key]
            ax_m.scatter(d["x"], d["y"], s=1.0 + sz * np.log1p(d["n"].to_numpy()),
                         c=col, alpha=al, lw=0, zorder=zo, rasterized=False)
        fig.canvas.draw()
        mpos = ax_m.get_position()

        # Latitudinal sampling-density strip right of world map (Science/PNAS quantitative margin)
        ax_l = fig.add_axes([0.785, mpos.y0, 0.195, mpos.height])
        ymin_m, ymax_m = ax_m.get_ylim()
        ax_l.set_ylim(ymin_m, ymax_m)
        sp_k = lat_hist["splotopen"] / 1e3
        pr_k = lat_hist["predicts"] / 1e3
        bt_k = lat_hist["biotime2"] / 1e3
        dy_bar = np.median(np.diff(y_mids)) * 0.78
        ax_l.barh(y_mids, sp_k, height=dy_bar, color=P["teal"], alpha=0.85, label="sPlotOpen")
        ax_l.barh(y_mids, pr_k, left=sp_k, height=dy_bar, color=P["navy"], alpha=0.88, label="PREDICTS")
        ax_l.barh(y_mids, bt_k, left=sp_k + pr_k, height=dy_bar, color=P["vermilion"], alpha=0.90, label="BioTIME 2.0")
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

        # PANEL B: Strict IUCN Ia–II Gradient — Nested 90% (thick) & 95% (thin) Point-Interval Tracks
        add_panel_label(fig, 0.012, 0.625, "B", "Strict IUCN Ia–II gradient (660 PREDICTS studies)", dx=0.025, style="B")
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
            # 95% thin + 90% thick nested Science/PNAS intervals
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

        # PANEL C: Pressure-Gated Sign Flip — Nested 90%/95% Intervals with Clean Legend
        add_panel_label(fig, 0.515, 0.625, "C", "Pressure-gated sign flip (216,027 pairs)", dx=0.025, style="B")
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

        # BOTTOM SPLIT ROW: Panel D (Edge pressure + Richness vertical bars) & Panel E (4-Trait Ruderalization)
        add_panel_label(fig, 0.012, 0.305, "D", r"Edge pressure & richness (sPlotOpen, $\it{n}$ = 15,141)", dx=0.025, style="B")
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

        add_panel_label(fig, 0.485, 0.305, "E", "Competition–colonization trait ruderalization", dx=0.025, style="B")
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

        out_pdf = OUT_DIR / "Fig1_Variant_B.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


def build_fig1_variant_C(rings_c, pc, rings_d, pd_map, df_e, map_bins, basemap):
    """Variant C — Econometrics & Conservation Classic:
    - Clean light-grey faceted strip headers (zero black boxes)
    - Framed global map (a) + linear cross-fence transect diagram (b)
    - Capped 95% CI hollow/filled geometric markers (c, d)
    - Classic econometrics coefficient plot with right-aligned exact estimate column (e)
    """
    land_polys, frame_poly, grat_lines, bounds = basemap
    h_mm = 192.0
    P = PAL_C
    with mpl.rc_context(make_rc(h_mm, "C")):
        fig = plt.figure()

        # (a) Framed Robinson map
        ax_a = fig.add_axes([0.018, 0.688, 0.560, 0.258])
        draw_robinson_world(ax_a, land_polys, frame_poly, grat_lines, bounds, framed=True,
                            land_fc=P["land"], ocean_fc=P["ocean"], coast_ec=P["coast"], coast_lw=0.20)
        for key, col, sz, al, zo in [
            ("splotopen", P["forest"], 1.9, 0.48, 4),
            ("predicts", P["navy"], 2.1, 0.65, 5),
            ("biotime2", P["ochre"], 2.3, 0.72, 6),
        ]:
            d = map_bins[key]
            ax_a.scatter(d["x"], d["y"], s=1.0 + sz * np.log1p(d["n"].to_numpy()),
                         c=col, alpha=al, lw=0, zorder=zo, rasterized=False)
        fig.canvas.draw()
        apos = ax_a.get_position()
        add_facet_strip(fig, ax_a, "a", "Global sampling network (135,089 plots)", height_fig=0.022, pad_fig=0.008)

        leg_a = [
            Line2D([0], [0], marker="o", ls="none", ms=3.5, mfc=P["forest"], mec="none", label="sPlotOpen (93,390)"),
            Line2D([0], [0], marker="s", ls="none", ms=3.3, mfc=P["navy"], mec="none", label="PREDICTS (25,962)"),
            Line2D([0], [0], marker="^", ls="none", ms=3.5, mfc=P["ochre"], mec="none", label="BioTIME 2.0 (15,737)"),
        ]
        fig.legend(handles=leg_a, loc="upper left", bbox_to_anchor=(0.018, apos.y0 - 0.006),
                   ncol=3, frameon=False, fontsize=5.45, handletextpad=0.22, columnspacing=0.65)

        # (b) Linear horizontal boundary transect schematic aligned 1:1 vertically with (a)!
        ax_b = fig.add_axes([0.605, apos.y0, 0.377, apos.height])
        ax_b.set_xlim(0, 6.0); ax_b.set_ylim(0, 4.2); ax_b.axis("off")
        zones = [
            (0.05, 0.95, P["forest"], "white", "PA\ninterior", "0 km"),
            (1.00, 1.90, "#F3D9DF", P["burgundy"], "0–2\nkm", "Edge"),
            (1.92, 2.82, "#F8E7EB", P["burgundy"], "2–5\nkm", "Buffer"),
            (2.84, 3.74, "#F5F2F3", "#444444", "5–10\nkm", ""),
            (3.76, 4.66, "#F3F4F6", "#555555", "10–25\nkm", ""),
            (4.72, 5.95, "#E8ECEF", "#333333", ">25 km\ncontrol", "Ref."),
        ]
        for x0, x1, fc, tc, lbl, subl in zones:
            ax_b.add_patch(mpatches.Rectangle((x0, 2.05), x1 - x0, 1.30, facecolor=fc, edgecolor="#88929B", lw=0.45))
            ax_b.text(0.5 * (x0 + x1), 2.70, lbl, ha="center", va="center", fontsize=5.35, fontweight="bold", color=tc, linespacing=1.08)
            if subl:
                ax_b.text(0.5 * (x0 + x1), 3.48, subl, ha="center", va="bottom", fontsize=5.0, color="#555555")
        ax_b.axvline(0.975, ymin=0.42, ymax=0.86, color="#111111", lw=1.0, ls="--")
        ax_b.text(0.975, 1.75, "PA fence", ha="center", va="top", fontsize=5.0, fontweight="bold", color="#111111")
        # Schematic response arrows neatly inside [0, 6.0] (zero right-edge clipping!)
        ax_b.annotate("", xy=(1.05, 1.15), xytext=(0.12, 1.15), arrowprops=dict(arrowstyle="->", color=P["forest"], lw=1.0))
        ax_b.text(1.20, 1.15, "Greenness & richness (neutral / +)", va="center", ha="left", fontsize=5.2, color=P["forest"])
        ax_b.annotate("", xy=(1.05, 0.56), xytext=(0.12, 0.56), arrowprops=dict(arrowstyle="->", color=P["burgundy"], lw=1.0))
        ax_b.text(1.20, 0.56, "Specialists & traits (− under high HFP)", va="center", ha="left", fontsize=5.2, color=P["burgundy"], fontweight="bold")
        add_facet_strip(fig, ax_b, "b", "Cross-boundary transect design", height_fig=0.022, pad_fig=0.008)

        # (c) Strict IUCN Ia–II Capped Econometric Error-Bar Plot
        ax_c = fig.add_axes([0.088, 0.376, 0.388, 0.220])
        xc = np.arange(len(rings_c), dtype=float)
        ax_c.axhline(0.0, color="#555555", ls="--", lw=0.6, zorder=1)
        ax_c.axvline(0.5, color="#C8CED6", ls=":", lw=0.7, zorder=1)
        ax_c.grid(axis="y", color="#ECEFF2", lw=0.45)
        for col, lbl, clr, mk, filled, dx in [
            ("earthenv_tree_cover_pct", "Tree cover", P["forest"], "o", True, -0.15),
            ("modis_ndvi_2006_mean", "MODIS NDVI", P["navy"], "s", True, -0.05),
            ("log_richness", "Total richness", P["slate"], "D", False, +0.05),
            ("spec_sp_share_loso", "Specialists", P["burgundy"], "^", True, +0.15),
        ]:
            df = pc[col]
            y = df["z_est"].to_numpy()
            yerr = np.vstack([y - df["z_lo"].to_numpy(), df["z_hi"].to_numpy() - y])
            ax_c.errorbar(xc + dx, y, yerr=yerr, fmt=mk + "-", color=clr, lw=0.85, elinewidth=0.8,
                          capsize=1.8, capthick=0.65, ms=3.6, mfc=clr if filled else "white", mec=clr, mew=0.8, label=lbl, zorder=3)
        ax_c.set_xticks(xc); ax_c.set_xticklabels(["Int.", "0–2", "2–5", "5–10", "10–25"])
        ax_c.set_ylim(-0.30, 0.77)
        ax_c.set_xlabel("Distance outside strict PA (km)")
        ax_c.set_ylabel("Effect vs >25 km control (s.d.)")
        ax_c.legend(loc="upper right", ncol=2, fontsize=5.45, columnspacing=0.55, handletextpad=0.25)
        add_facet_strip(fig, ax_c, "c", "Strict IUCN Ia–II gradient (660 studies)", height_fig=0.022, pad_fig=0.008)

        # (d) Pressure-Gated Sign Flip Capped Classic Plot
        ax_d = fig.add_axes([0.578, 0.376, 0.402, 0.220])
        xd = np.arange(len(rings_d), dtype=float)
        ax_d.axhline(0.0, color="#555555", ls="--", lw=0.6, zorder=1)
        ax_d.grid(axis="y", color="#ECEFF2", lw=0.45)
        for key, lbl, clr, mk, filled, dx in [
            ("low_bc", "Low HFP: Bray–Curtis", P["navy"], "o", True, -0.15),
            ("high_bc", "High HFP: Bray–Curtis", P["burgundy"], "s", True, -0.05),
            ("high_spec", "High HFP: Specialists", P["wine"], "^", True, +0.05),
            ("high_gen", "High HFP: Generalists", P["slate"], "o", False, +0.15),
        ]:
            df = pd_map[key]
            y = df["estimate"].to_numpy()
            yerr = np.vstack([y - df["ci_low"].to_numpy(), df["ci_high"].to_numpy() - y])
            ax_d.errorbar(xd + dx, y, yerr=yerr, fmt=mk + ("-" if filled else "--"), color=clr, lw=0.85,
                          elinewidth=0.8, capsize=1.8, capthick=0.65, ms=3.6, mfc=clr if filled else "white",
                          mec=clr, mew=0.8, label=lbl, zorder=3)
        ax_d.set_xticks(xd); ax_d.set_xticklabels(["0–2", "2–5", "5–10", "10–25"])
        ax_d.set_ylim(-0.122, 0.155)
        ax_d.set_xlabel("Exterior distance ring (km)")
        ax_d.set_ylabel("Retention to PA interior vs >25 km")
        ax_d.legend(loc="upper center", ncol=2, fontsize=5.3, columnspacing=0.55, handletextpad=0.25)
        add_facet_strip(fig, ax_d, "d", "Pressure-gated sign flip (216,027 pairs)", height_fig=0.022, pad_fig=0.008)

        # (e) Classic Econometrics Horizontal Coefficient Table-Plot
        ax_e = fig.add_axes([0.280, 0.055, 0.560, 0.228])
        ye = np.arange(len(df_e))[::-1]
        ax_e.axvline(0.0, color="#444444", ls="--", lw=0.6, zorder=1)
        ax_e.axhline(5.5, color="#D0D6DC", lw=0.6, ls=":")
        ax_e.axhline(4.5, color="#D0D6DC", lw=0.6, ls=":")
        ax_e.grid(axis="x", color="#ECEFF2", lw=0.45)
        g_map = {
            "pressure": (P["navy"], "s", True),
            "count": (P["slate"], "D", False),
            "colonizer": (P["forest"], "^", True),
            "competitor": (P["burgundy"], "o", True),
        }
        for i, row in df_e.iterrows():
            clr, mk, filled = g_map[row["group"]]
            yy = ye[i]
            val = row["z_est"]
            xerr = [[val - row["z_lo"]], [row["z_hi"] - val]]
            ax_e.errorbar(val, yy, xerr=xerr, fmt=mk, color=clr, elinewidth=0.85, capsize=2.0, capthick=0.7,
                          ms=4.0, mfc=clr if filled else "white", mec=clr, mew=0.85, zorder=3)
            # Clean right-hand numeric estimate column outside axes!
            ax_e.text(0.675, yy, f"{fmt_signed(val, 2)} ({row['z_se']:.2f}){p_stars(row['p_value'])}",
                      va="center", ha="left", fontsize=5.6, color=clr,
                      fontweight="bold" if row["p_value"] < 0.05 else "normal", clip_on=False)
        ax_e.text(0.675, 8.75, "Est. (s.e.)", va="bottom", ha="left", fontsize=5.6, fontweight="bold", color="#333333", clip_on=False)
        ax_e.set_yticks(ye); ax_e.set_yticklabels(df_e["label"].tolist(), fontsize=5.95)
        ax_e.set_xlim(-0.38, 0.64); ax_e.set_ylim(-0.6, 8.6)
        ax_e.set_xlabel("0–2 km exterior edge minus PA interior (standardized s.d., 95% CI)")
        add_facet_strip(fig, ax_e, "e", "Independent sPlotOpen plant plots (n = 15,141): pressure, richness & traits", height_fig=0.022, pad_fig=0.008)

        out_pdf = OUT_DIR / "Fig1_Variant_C.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


# ==============================================================================
# FIGURE 2: VARIANTS A, B, C
# ==============================================================================
def load_fig2_data():
    baci = pd.read_csv(P2A_RES / "pillar1_biotime2_baci_event_study.csv", low_memory=False)
    sec = pd.read_csv(P2A_RES / "pillar1_biotime2_secular_trajectories.csv", low_memory=False)
    hom = pd.read_csv(P2A_RES / "pillar1_biotime2_temporal_homogenization.csv", low_memory=False)
    return baci, sec, hom


def build_fig2_variant_A():
    dst_pdf = OUT_DIR / "Fig2_Variant_A.pdf"
    shutil.copy2(V2_SRC_DIR / "Fig2_v2.pdf", dst_pdf)
    return verify_and_render(dst_pdf, 154.0)


def build_fig2_variant_B(baci, sec, hom):
    """Variant B — Science / PNAS Quantitative Structural Synthesis:
    Asymmetric 2-column composition:
      - Left column (56% width): Top = BACI event study ribbon (A); Bottom = Shared-x vertically stacked
        Turnover (B) and Jaccard Retention (C) panels showing mirror divergence on one aligned distance axis!
      - Right tall column (42% width): Full-height Temporal Biotic Homogenization nested 90%/95% interval
        strip with explicit decadal magnitude annotations (D) in Okabe-Ito navy/vermilion/sky.
    """
    h_mm = 160.0
    P = PAL_B
    with mpl.rc_context(make_rc(h_mm, "B")):
        fig = plt.figure()

        # PANEL A (Top-left): BACI Event Study with Shaded 95% CI Ribbon
        add_panel_label(fig, 0.012, 0.985, "A", "Staggered PA designation BACI event study", dx=0.024, style="B")
        ax_a = fig.add_axes([0.105, 0.655, 0.445, 0.285])
        bins = ["-5", "-4", "-3", "-2", "-1", "0", "+1", "+2", "+3", "+4", "+5", "+6_10"]
        bin_lbl = ["−5", "−4", "−3", "−2", "−1", "0", "+1", "+2", "+3", "+4", "+5", "+6–10"]
        bx = np.arange(len(bins), dtype=float)
        ax_a.axhline(0.0, color="#666666", ls="--", lw=0.55, zorder=1)
        ax_a.axvline(4.5, color="#444444", ls=":", lw=0.8, zorder=1)
        ax_a.axvspan(4.5, len(bins) - 0.5, color="#EEF4FA", zorder=0)
        for exp, col, mk, lbl in [
            ("Interior_Designation_BACI", P["navy"], "o", r"Interior PA (pretrend $\it{P}$ = 0.39)"),
            ("Edge_0_5km_Clean_BACI", P["vermilion"], "s", r"0–5 km edge (pretrend $\it{P}$ < 0.001)"),
        ]:
            sub = baci[(baci["experiment"] == exp) & (baci["estimator"] == "TWFE_event") &
                       (baci["sample"] == "switchers_and_global_far") & (baci["fe_spec"] == "Plot+StudyYear") &
                       (baci["stratum"] == "All") & (baci["outcome"] == "log_richness")]
            es = np.array([0.0 if pd.isna(sub[sub["term"] == b].iloc[0]["estimate"]) else float(sub[sub["term"] == b].iloc[0]["estimate"]) for b in bins])
            ss = np.array([0.0 if pd.isna(sub[sub["term"] == b].iloc[0]["se"]) else float(sub[sub["term"] == b].iloc[0]["se"]) for b in bins])
            ax_a.fill_between(bx, es - 1.96 * ss, es + 1.96 * ss, color=col, alpha=0.14, lw=0, zorder=2)
            ax_a.plot(bx, es, marker=mk, color=col, mfc=col if mk == "o" else "white", mec=col, mew=0.8, ms=3.4, lw=1.2, label=lbl, zorder=3)
        ax_a.text(4.8, 0.185, "Post-designation", fontsize=5.5, color=P["navy"], va="top", style="italic")
        t_idx = [0, 2, 4, 6, 8, 11]
        ax_a.set_xticks([bx[i] for i in t_idx]); ax_a.set_xticklabels([bin_lbl[i] for i in t_idx])
        ax_a.set_ylim(-0.22, 0.205)
        ax_a.set_xlabel(r"Years relative to designation ($\tau = -1$ ref.)", fontsize=6.4)
        ax_a.set_ylabel(r"$\Delta$ log(1 + Richness)", fontsize=6.5)
        ax_a.legend(loc="lower left", fontsize=5.35, handlelength=1.3)

        # PANELS B & C (Bottom-left vertically stacked, shared x-axis!): Mirror Turnover & Retention
        add_panel_label(fig, 0.012, 0.565, "B", "Secular turnover & retention (shared boundary axis)", dx=0.024, style="B")
        rings = ["Interior", "0-2km", "2-5km", "5-10km", "10-25km", ">25km"]
        r_lbl = ["Int.", "0–2", "2–5", "5–10", "10–25", ">25"]
        rx = np.arange(len(rings), dtype=float)

        ax_b = fig.add_axes([0.105, 0.304, 0.445, 0.205])
        ax_c = fig.add_axes([0.105, 0.072, 0.445, 0.205])

        for ax_cur, out_k, ylbl, ylim, ann_txt, ann_xy, ann_tx, is_top in [
            (ax_b, "baselga_beta_sim_t0", r"$\Delta\beta_{\mathrm{sim}}$ / decade", (-0.038, 0.098),
             r"+0.039*** ($\it{P} = 3.5 \times 10^{-6}$)", (2.0, 0.0394), (2.75, 0.078), True),
            (ax_c, "jaccard_sim_t0", r"$\Delta$ Jaccard / dec.", (-0.150, 0.062),
             r"−0.064*** ($\it{P} = 1.4 \times 10^{-7}$)", (2.0, -0.0637), (3.30, -0.128), False),
        ]:
            ax_cur.axhline(0.0, color="#666666", ls="--", lw=0.55, zorder=1)
            ax_cur.axvspan(0.5, 2.5, color="#FFF3EC", zorder=0)
            for strat, col, mk, ls, lbl in [
                ("MODIS_Greening_HighHFP", P["vermilion"], "o", "-", "Greening high HFP"),
                ("High_HFP", P["gold"], "^", "--", "All high HFP"),
                ("Low_HFP", P["navy"], "s", "-", "Low HFP"),
            ]:
                es, ss = [], []
                for r in rings:
                    if r == "Interior":
                        es.append(0.0); ss.append(0.0)
                    else:
                        row = get_row(sec, model="2A_differential_decadal_slope", sample="n_years_ge3",
                                      stratum=strat, outcome=out_k, ring=r, reference="Interior")
                        es.append(float(row["estimate"])); ss.append(float(row["se"]))
                es, ss = np.array(es), np.array(ss)
                ax_cur.fill_between(rx, es - 1.96 * ss, es + 1.96 * ss, color=col, alpha=0.14, lw=0, zorder=2)
                ax_cur.plot(rx, es, marker=mk, ls=ls, color=col, mfc=col if mk != "s" else "white",
                            mec=col, mew=0.8, ms=3.5, lw=1.2, label=lbl, zorder=3)
            ax_cur.annotate(ann_txt, xy=ann_xy, xytext=ann_tx, fontsize=5.35, color=P["vermilion"],
                            fontweight="bold", ha="center", arrowprops=dict(arrowstyle="->", color=P["vermilion"], lw=0.55))
            ax_cur.set_ylim(*ylim)
            ax_cur.set_ylabel(ylbl, fontsize=6.4)
            ax_cur.set_xticks(rx)
            if is_top:
                ax_cur.set_xticklabels([])
                ax_cur.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), fontsize=5.15, ncol=3,
                              handlelength=1.15, columnspacing=0.65, handletextpad=0.25)
                ax_cur.text(1.5, 0.091, "0–5 km edge", fontsize=5.2, color=P["vermilion"], ha="center", va="top", style="italic")
            else:
                ax_cur.set_xticklabels(r_lbl)
                ax_cur.set_xlabel("Distance outside PA boundary (km)", fontsize=6.5)

        # PANEL C (Right tall column): Full-height Nested 90%/95% Temporal Homogenization Intervals
        add_panel_label(fig, 0.580, 0.985, "C", "Temporal biotic homogenization (28,381 pairs)", dx=0.024, style="B")
        ax_d = fig.add_axes([0.625, 0.072, 0.352, 0.865])
        hm = hom[(hom["record_type"] == "estimate") & (hom["status"] == "ok") &
                 (hom["min_shared_span"] == 3) & (hom["ring_scheme"] == "ring4_start")]
        hom_items = [
            ("adjusted_pair_slope", "All", "jaccard_dissim_ij", "Edge_0_5km", "Interior",
             "All landscapes\nJaccard (0–5 vs int.)", P["grey"]),
            ("adjusted_pair_slope", "All", "bc_dissim_ij", "Edge_0_5km", "Interior",
             "All landscapes\nBray–Curtis (0–5 vs int.)", P["grey"]),
            ("adjusted_pair_slope", "High_HFP", "bc_dissim_ij", "Edge_0_5km", "Interior",
             "High-HFP landscapes\nBray–Curtis (0–5 vs int.)", P["gold"]),
            ("adjusted_pair_slope", "MODIS_Greening", "jaccard_dissim_ij", "Edge_0_5km", "Interior",
             "MODIS-greening edges\nJaccard (0–5 vs int.)", P["vermilion"]),
            ("adjusted_pair_slope", "MODIS_Greening", "bc_dissim_ij", "Edge_0_5km", "Far_gt25km",
             "MODIS-greening edges\nBray–Curtis (0–5 vs >25)", P["vermilion"]),
            ("pair_year_differential_decadal_slope", "MODIS_Greening", "bc_dissim_ij", "Edge_0_5km", "Far_gt25km",
             "Greening panel FE\nBray–Curtis (vs >25 km)", P["magenta"]),
        ]
        yd = np.arange(len(hom_items))[::-1]
        ax_d.axvline(0.0, color="#444444", ls="--", lw=0.65, zorder=1)
        ax_d.axvspan(-0.148, 0.0, color="#FFF6F0", zorder=0)
        for i, (mod, strat, out, ring, ref, lbl, col) in enumerate(hom_items):
            y = yd[i]
            row = get_row(hm, model=mod, stratum=strat, outcome=out, ring=ring, reference=ref)
            est, se, pv = float(row["estimate"]), float(row["se"]), float(row["p_value"])
            # Crisp label sitting cleanly ABOVE each horizontal interval bar (zero left y-margin squeeze!)
            ax_d.text(-0.143, y + 0.22, lbl.replace("\n", " — "), fontsize=5.55, color="#1A1E22",
                      fontweight="bold" if col in (P["vermilion"], P["magenta"]) else "normal", va="bottom", ha="left")
            ax_d.hlines(y - 0.06, est - 1.96 * se, est + 1.96 * se, color=col, lw=1.0, zorder=2)
            ax_d.hlines(y - 0.06, est - 1.645 * se, est + 1.645 * se, color=col, lw=2.6, alpha=0.88, zorder=3)
            ax_d.plot(est, y - 0.06, "o", color=col, mfc=col, mec="white", mew=0.45, ms=4.5, zorder=4)
            ax_d.text(est - 1.96 * se - 0.003, y - 0.06, f"{fmt_signed(est, 3)}{p_stars(pv)}",
                      va="center", ha="right", fontsize=5.65, color=col, fontweight="bold")
            if i < len(hom_items) - 1:
                ax_d.axhline(y - 0.48, color="#E4E8EE", lw=0.5, zorder=1)
        ax_d.text(-0.143, 5.72, "← Faster temporal homogenization (90% / 95% CI)",
                  fontsize=5.4, color=P["vermilion"], ha="left", va="center", style="italic")
        ax_d.set_yticks([])
        ax_d.set_ylim(-0.55, 6.02)
        ax_d.set_xlim(-0.148, 0.015)
        ax_d.set_xticks([-0.12, -0.09, -0.06, -0.03, 0.00])
        ax_d.set_xticklabels(["−0.12", "−0.09", "−0.06", "−0.03", "0.00"])
        ax_d.set_xlabel(r"$\Delta$ Spatial $\beta$-dissimilarity per decade", fontsize=6.4)

        out_pdf = OUT_DIR / "Fig2_Variant_B.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


def build_fig2_variant_C(baci, sec, hom):
    """Variant C — Econometrics & Conservation Classic:
    2x2 light-grey faceted strip headers, capped 95% CI error bars, hollow/solid geometric shapes,
    subtle horizontal reference hairlines, slate-navy/burgundy/forest classic palette.
    """
    h_mm = 158.0
    P = PAL_C
    with mpl.rc_context(make_rc(h_mm, "C")):
        fig = plt.figure()

        # (a) BACI Event Study Capped Error Bars
        ax_a = fig.add_axes([0.098, 0.562, 0.375, 0.342])
        bins = ["-5", "-4", "-3", "-2", "-1", "0", "+1", "+2", "+3", "+4", "+5", "+6_10"]
        bin_lbl = ["−5", "−4", "−3", "−2", "−1", "0", "+1", "+2", "+3", "+4", "+5", "+6–10"]
        bx = np.arange(len(bins), dtype=float)
        ax_a.axhline(0.0, color="#444444", ls="--", lw=0.6, zorder=1)
        ax_a.axvline(4.5, color="#777777", ls=":", lw=0.8, zorder=1)
        ax_a.grid(axis="y", color="#ECEFF2", lw=0.45)
        for exp, col, mk, filled, off, lbl in [
            ("Interior_Designation_BACI", P["forest"], "o", True, -0.15, r"Interior PA (pretrend $\it{P}$ = 0.39)"),
            ("Edge_0_5km_Clean_BACI", P["burgundy"], "s", False, +0.15, r"0–5 km edge (pretrend $\it{P}$ < 0.001)"),
        ]:
            sub = baci[(baci["experiment"] == exp) & (baci["estimator"] == "TWFE_event") &
                       (baci["sample"] == "switchers_and_global_far") & (baci["fe_spec"] == "Plot+StudyYear") &
                       (baci["stratum"] == "All") & (baci["outcome"] == "log_richness")]
            es = np.array([0.0 if pd.isna(sub[sub["term"] == b].iloc[0]["estimate"]) else float(sub[sub["term"] == b].iloc[0]["estimate"]) for b in bins])
            ss = np.array([0.0 if pd.isna(sub[sub["term"] == b].iloc[0]["se"]) else float(sub[sub["term"] == b].iloc[0]["se"]) for b in bins])
            ax_a.errorbar(bx + off, es, yerr=1.96 * ss, fmt=mk + "-", color=col,
                          mfc=col if filled else "white", mec=col, mew=0.8, ms=3.3, lw=0.95,
                          elinewidth=0.75, capsize=1.6, capthick=0.65, label=lbl, zorder=3)
        t_idx = [0, 2, 4, 6, 8, 11]
        ax_a.set_xticks([bx[i] for i in t_idx]); ax_a.set_xticklabels([bin_lbl[i] for i in t_idx])
        ax_a.set_ylim(-0.252, 0.205)
        ax_a.set_xlabel(r"Years relative to designation ($\tau = -1$ ref.)")
        ax_a.set_ylabel(r"$\Delta$ log(1 + Richness) (95% CI)")
        ax_a.legend(loc="lower left", fontsize=5.35)
        add_facet_strip(fig, ax_a, "a", "Staggered PA designation event study", height_fig=0.025, pad_fig=0.008)

        # (b) & (c) Capped Error-Bar Distance Profiles
        rings = ["Interior", "0-2km", "2-5km", "5-10km", "10-25km", ">25km"]
        r_lbl = ["Int.", "0–2", "2–5", "5–10", "10–25", ">25"]
        rx = np.arange(len(rings), dtype=float)

        ax_b = fig.add_axes([0.598, 0.562, 0.378, 0.342])
        ax_c = fig.add_axes([0.098, 0.072, 0.375, 0.342])
        for ax_cur, out_k, ylbl, ylim, leg_loc, strip_l, strip_t in [
            (ax_b, "baselga_beta_sim_t0", r"$\Delta$ Turnover $\beta_{\mathrm{sim}}$ / decade", (-0.044, 0.098), "lower right", "b", "Turnover acceleration on greening edges"),
            (ax_c, "jaccard_sim_t0", r"$\Delta$ Jaccard retention / decade", (-0.155, 0.068), "upper right", "c", "Assemblage erosion vs low-pressure stability"),
        ]:
            ax_cur.axhline(0.0, color="#444444", ls="--", lw=0.6, zorder=1)
            ax_cur.axvline(0.5, color="#C8CED6", ls=":", lw=0.7, zorder=1)
            ax_cur.grid(axis="y", color="#ECEFF2", lw=0.45)
            for strat, col, mk, filled, dx, lbl in [
                ("MODIS_Greening_HighHFP", P["burgundy"], "o", True, -0.14, "Greening high HFP"),
                ("High_HFP", P["ochre"], "^", True, 0.0, "All high HFP"),
                ("Low_HFP", P["navy"], "s", False, +0.14, "Low HFP"),
            ]:
                es, ss = [], []
                for r in rings:
                    if r == "Interior":
                        es.append(0.0); ss.append(0.0)
                    else:
                        row = get_row(sec, model="2A_differential_decadal_slope", sample="n_years_ge3",
                                      stratum=strat, outcome=out_k, ring=r, reference="Interior")
                        es.append(float(row["estimate"])); ss.append(float(row["se"]))
                es, ss = np.array(es), np.array(ss)
                ax_cur.errorbar(rx + dx, es, yerr=1.96 * ss, fmt=mk + "-", color=col,
                                mfc=col if filled else "white", mec=col, mew=0.8, ms=3.5,
                                lw=0.95, elinewidth=0.75, capsize=1.8, capthick=0.65, label=lbl, zorder=3)
            ax_cur.set_xticks(rx); ax_cur.set_xticklabels(r_lbl)
            ax_cur.set_ylim(*ylim)
            ax_cur.set_xlabel("Distance outside PA boundary (km)")
            ax_cur.set_ylabel(ylbl)
            ax_cur.legend(loc=leg_loc, fontsize=5.35)
            add_facet_strip(fig, ax_cur, strip_l, strip_t, height_fig=0.025, pad_fig=0.008)

        # (d) Classic Capped Econometric Forest Plot
        ax_d = fig.add_axes([0.675, 0.072, 0.301, 0.342])
        hm = hom[(hom["record_type"] == "estimate") & (hom["status"] == "ok") &
                 (hom["min_shared_span"] == 3) & (hom["ring_scheme"] == "ring4_start")]
        hom_items = [
            ("adjusted_pair_slope", "All", "jaccard_dissim_ij", "Edge_0_5km", "Interior", "All: Jaccard\n(0–5 vs int.)", P["slate"], "o", False),
            ("adjusted_pair_slope", "All", "bc_dissim_ij", "Edge_0_5km", "Interior", "All: Bray–Curtis\n(0–5 vs int.)", P["slate"], "s", False),
            ("adjusted_pair_slope", "High_HFP", "bc_dissim_ij", "Edge_0_5km", "Interior", "High HFP: BC\n(0–5 vs int.)", P["ochre"], "^", True),
            ("adjusted_pair_slope", "MODIS_Greening", "jaccard_dissim_ij", "Edge_0_5km", "Interior", "Greening: Jaccard\n(0–5 vs int.)", P["burgundy"], "o", True),
            ("adjusted_pair_slope", "MODIS_Greening", "bc_dissim_ij", "Edge_0_5km", "Far_gt25km", "Greening: BC\n(0–5 vs >25)", P["burgundy"], "s", True),
            ("pair_year_differential_decadal_slope", "MODIS_Greening", "bc_dissim_ij", "Edge_0_5km", "Far_gt25km", "Greening Panel FE:\nBC (0–5 vs >25)", P["navy"], "D", True),
        ]
        yd = np.arange(len(hom_items))[::-1]
        ax_d.axvline(0.0, color="#444444", ls="--", lw=0.6, zorder=1)
        ax_d.grid(axis="x", color="#ECEFF2", lw=0.45)
        for i, (mod, strat, out, ring, ref, lbl, col, mk, filled) in enumerate(hom_items):
            y = yd[i]
            row = get_row(hm, model=mod, stratum=strat, outcome=out, ring=ring, reference=ref)
            est, se, pv = float(row["estimate"]), float(row["se"]), float(row["p_value"])
            ax_d.errorbar(est, y, xerr=1.96 * se, fmt=mk, color=col, mfc=col if filled else "white",
                          mec=col, mew=0.85, ms=3.9, elinewidth=0.9, capsize=2.0, capthick=0.7, zorder=3)
            ax_d.text(est - 1.96 * se - 0.004, y, f"{fmt_signed(est, 3)}{p_stars(pv)}",
                      va="center", ha="right", fontsize=5.55, color=col, fontweight="bold")
        ax_d.set_yticks(yd); ax_d.set_yticklabels([it[5] for it in hom_items], fontsize=5.65)
        ax_d.set_xlim(-0.148, 0.015); ax_d.set_ylim(-0.6, 5.75)
        ax_d.set_xticks([-0.12, -0.09, -0.06, -0.03, 0.00])
        ax_d.set_xticklabels(["−0.12", "−0.09", "−0.06", "−0.03", "0.00"])
        ax_d.set_xlabel(r"$\Delta$ Spatial $\beta$-dissimilarity / dec. (95% CI)")
        add_facet_strip(fig, ax_d, "d", "Temporal homogenization (28,381 pairs)", height_fig=0.025, pad_fig=0.008)

        out_pdf = OUT_DIR / "Fig2_Variant_C.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render(out_pdf, h_mm)


if __name__ == "__main__":
    print("=== Building v3 Gallery: Figures 1 & 2 (Variants A, B, C) ===", flush=True)
    basemap = build_robinson_basemap(-58.0, 84.0)
    rings_c, pc, rings_d, pd_map, df_e, map_bins, lat_info = load_fig1_data()
    res = [
        build_fig1_variant_A(),
        build_fig1_variant_B(rings_c, pc, rings_d, pd_map, df_e, map_bins, lat_info, basemap),
        build_fig1_variant_C(rings_c, pc, rings_d, pd_map, df_e, map_bins, basemap),
    ]
    baci, sec, hom = load_fig2_data()
    res.extend([
        build_fig2_variant_A(),
        build_fig2_variant_B(baci, sec, hom),
        build_fig2_variant_C(baci, sec, hom),
    ])
    (OUT_DIR / "audit_figs_1_2.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("=== DONE Figs 1–2 (6 variants verified) ===", flush=True)
