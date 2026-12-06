"""Build Nature Art Department v2 Figures 1 and 2 (100% frozen audited data, genuine Arial, 0 bitmaps).

Figure 1 (159.2 x 186.0 mm): Global Synthesis & Boundary Paradox (5 panels a–e)
  - a: Borderless Robinson world map of all 135,089 real empirical plots (Wauchope 2022 + Mo 2023 style)
  - b: Concentric PA-boundary schematic (Cumming 2025 Fig. 2 style)
  - c: Strict IUCN Ia–II boundary gradient (660 PREDICTS studies; zero internal B1/B2/B3 labels)
  - d: Pressure-gated retention sign flip across 216,027 pairs (italic P = 4.6 x 10^-8)
  - e: Diverging horizontal lollipop + 95% CI plot of sPlotOpen edge pressure, flat richness & trait ruderalization

Figure 2 (159.2 x 154.0 mm): Longitudinal BioTIME 2.0 Turnover & Homogenization (4 panels a–d)
  - a: Staggered reserve-designation BACI event study (italic pretrend P)
  - b: Decadal turnover collapse (Delta beta_sim / decade) on greening high-pressure edges
  - c: Decadal baseline assemblage retention (Delta Jaccard / decade)
  - d: Diverging lollipop + 95% CI temporal biotic homogenization across balanced pairs (28,381 pairs)
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from nature_art_style import (
    C_AMBER,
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
    P1_RES,
    P2A_RES,
    P2B_DATA,
    TF_ROBIN,
    V2_DIR,
    add_panel_label,
    build_borderless_robinson_land,
    draw_borderless_world,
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


def load_global_plot_bins():
    """Aggregate all 135,089 real empirical plots cleanly onto 1.25-deg cells for crisp pure-vector map."""
    specs = [
        ("splotopen", P2B_DATA / "train_splotopen_1km_harmonized.parquet", C_GREEN, "sPlotOpen (n = 93,390)"),
        ("predicts", P2B_DATA / "train_predicts_1km_harmonized.parquet", C_BLUE, "PREDICTS (n = 25,962)"),
        ("biotime2", P2B_DATA / "train_biotime2_1km_harmonized.parquet", C_AMBER, "BioTIME 2.0 (n = 15,737)"),
    ]
    out = {}
    total_n = 0
    for key, path, col, lbl in specs:
        df = pd.read_parquet(path, columns=["Longitude", "Latitude"])
        df = df.dropna()
        df = df[(df["Latitude"] >= -58.0) & (df["Latitude"] <= 84.0)]
        total_n += len(df)
        cell_lon = np.round(df["Longitude"].to_numpy() / 1.25) * 1.25
        cell_lat = np.round(df["Latitude"].to_numpy() / 1.25) * 1.25
        agg = (
            pd.DataFrame({"lon": cell_lon, "lat": cell_lat})
            .groupby(["lon", "lat"], as_index=False)
            .size()
            .rename(columns={"size": "n"})
        )
        x, y = TF_ROBIN.transform(agg["lon"].to_numpy(), agg["lat"].to_numpy())
        agg["x"] = x
        agg["y"] = y
        out[key] = {"df": agg, "color": col, "label": lbl, "n_plots": len(df)}
    print(f"  [FIG1 MAP] Loaded {total_n:,} real empirical plots across 3 databases", flush=True)
    return out


def build_fig1_v2():
    # Load frozen audited Pilot tables
    t4 = pd.read_csv(P1_RES / "table4_pairwise_beta_and_homogenization.csv")
    t5 = pd.read_csv(P1_RES / "table5_causal_robustness_and_heterogeneity.csv")
    t6 = pd.read_csv(P1_RES / "table6_splotopen_independent_replication.csv")

    rings_c = ["Interior", "0-2 km", "2-5 km", "5-10 km", "10-25 km"]
    p5 = t5[(t5["analysis"] == "IUCN_strict") & (t5["reference"] == ">25 km") & (t5["ring"].isin(rings_c))].copy()
    p5["z_est"] = p5["estimate"] / p5["y_sd"]
    p5["z_lo"] = p5["ci_low"] / p5["y_sd"]
    p5["z_hi"] = p5["ci_high"] / p5["y_sd"]
    panel_c = {}
    for col in ["earthenv_tree_cover_pct", "modis_ndvi_2006_mean", "log_richness", "spec_sp_share_loso"]:
        panel_c[col] = p5[p5["outcome"] == col].set_index("ring").loc[rings_c]

    rings_d = ["0-2 km", "2-5 km", "5-10 km", "10-25 km"]
    p4 = t4[
        (t4["definition"] == "dist_pa_pre_km")
        & (t4["analysis"] == "retention")
        & (t4["reference"] == ">25 km")
        & (t4["ring"].isin(rings_d))
    ].copy()
    panel_d = {}
    for key, strat, outc in [
        ("low_bc", "low_HFP", "bray_curtis_similarity"),
        ("high_bc", "high_HFP", "bray_curtis_similarity"),
        ("high_spec", "high_HFP", "specialist_jaccard_similarity"),
        ("high_gen", "high_HFP", "generalist_jaccard_similarity"),
    ]:
        panel_d[key] = p4[(p4["stratum"] == strat) & (p4["outcome"] == outc)].set_index("ring").loc[rings_d]

    p6 = t6[
        (t6["timing"] == "observed")
        & (t6["definition"] == "dist_pa_pre_km")
        & (t6["analysis"] == "replication")
        & (t6["controls"] != "none")
        & (t6["stratum"] == "all")
        & (t6["reference"] == "Interior")
        & (t6["ring"] == "0-2 km")
    ].copy()
    p6["z_est"] = p6["estimate"] / p6["y_sd"]
    p6["z_lo"] = p6["ci_low"] / p6["y_sd"]
    p6["z_hi"] = p6["ci_high"] / p6["y_sd"]

    # Clean Nature prose labels — ZERO (B1)/(B2)/(B3) or CWM/CWV jargon!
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
        e_rows.append(
            dict(
                outcome=col, label=lbl, group=grp,
                z_est=float(r["z_est"]), z_lo=float(r["z_lo"]), z_hi=float(r["z_hi"]),
                p_value=float(r["p_value"]),
            )
        )
    df_e = pd.DataFrame(e_rows)

    land_polys, bounds = build_borderless_robinson_land(-58.0, 84.0)
    map_bins = load_global_plot_bins()

    h_mm = 188.0
    with mpl.rc_context(nature_rc(h_mm)):
        fig = plt.figure()

        # =====================================================================
        # PANEL a: Borderless Robinson World Map of 135,089 Empirical Plots
        # =====================================================================
        add_panel_label(
            fig, 0.012, 0.986, "a",
            "Global biodiversity monitoring synthesis (135,089 plots)", dx=0.024
        )
        ax_a = fig.add_axes([0.008, 0.675, 0.640, 0.285])
        draw_borderless_world(ax_a, land_polys, bounds, land_fc="#E8EAED", coast_ec="#B8C0C8", coast_lw=0.20)

        # Plot sPlotOpen first (largest), then PREDICTS, then BioTIME on top for clean visibility
        for key, sz_scale, alpha_v, zo in [
            ("splotopen", 2.1, 0.52, 3),
            ("predicts", 2.3, 0.65, 4),
            ("biotime2", 2.5, 0.72, 5),
        ]:
            d = map_bins[key]["df"]
            sizes = 1.0 + sz_scale * np.log1p(d["n"].to_numpy())
            ax_a.scatter(
                d["x"], d["y"], s=sizes, c=map_bins[key]["color"],
                alpha=alpha_v, linewidths=0, edgecolors="none", zorder=zo, rasterized=False,
            )

        # Clean horizontal frameless legend directly below Panel a (no overlap with Antarctica/land)
        leg_a = [
            Line2D([0], [0], marker="o", ls="none", ms=3.8, mfc=C_GREEN, mec="none", alpha=0.85,
                   label=r"sPlotOpen flora ($\it{n}$ = 93,390)"),
            Line2D([0], [0], marker="o", ls="none", ms=3.8, mfc=C_BLUE, mec="none", alpha=0.88,
                   label=r"PREDICTS multi-taxon ($\it{n}$ = 25,962)"),
            Line2D([0], [0], marker="o", ls="none", ms=3.8, mfc=C_AMBER, mec="none", alpha=0.90,
                   label=r"BioTIME 2.0 time series ($\it{n}$ = 15,737)"),
        ]
        fig.legend(
            handles=leg_a, loc="upper left", bbox_to_anchor=(0.012, 0.672),
            ncol=3, frameon=False, fontsize=5.65, handletextpad=0.25, columnspacing=0.85,
        )

        # =====================================================================
        # PANEL b: Concentric PA-Boundary Design Schematic (Cumming 2025 style)
        # =====================================================================
        add_panel_label(fig, 0.662, 0.986, "b", "Boundary spillover design", dx=0.024)
        ax_b = fig.add_axes([0.662, 0.652, 0.332, 0.308])
        ax_b.set_xlim(-1.22, 1.52)
        ax_b.set_ylim(-1.38, 1.06)
        ax_b.set_aspect("equal")
        ax_b.axis("off")

        cx, cy = -0.34, 0.08
        ring_defs = [
            (0.86, "#F5F6F7", "#C2CAD2", "--", 0.55),  # >25 km control
            (0.71, "#FAEDE8", "#D9A89D", "-", 0.45),   # 10-25 km
            (0.57, "#F7DDD5", "#D18E7E", "-", 0.45),   # 5-10 km
            (0.44, "#F2C6BA", "#C96A59", "-", 0.55),   # 2-5 km
            (0.32, "#E8A798", C_CRIMSON, "-", 0.70),   # 0-2 km focal edge
            (0.20, C_TEAL, "#104E47", "-", 0.85),      # PA Interior
        ]
        for rad, fc, ec, ls, lw in ring_defs:
            ax_b.add_patch(
                mpatches.Circle((cx, cy), rad, facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=lw, zorder=2)
            )
        ax_b.text(cx, cy, "PA\nint.", ha="center", va="center", fontsize=5.5, fontweight="bold", color="white", zorder=5)

        # Clean evenly-fanned horizontal leader callouts on the right (ZERO overlap, ZERO clipping!)
        ring_callouts = [
            (0.26, 48, 0.66, "0–2 km", C_DARKRED, True),
            (0.38, 22, 0.34, "2–5 km", C_CRIMSON, False),
            (0.50, 0,  0.04, "5–10 km", "#7B3A2E", False),
            (0.64, -22, -0.26, "10–25 km", "#555555", False),
            (0.78, -46, -0.58, ">25 km\ncontrol", "#555555", False),
        ]
        x_elbow = 0.62
        x_text = 0.68
        for rad, ang_deg, y_lbl, txt, col, bold in ring_callouts:
            ang = np.deg2rad(ang_deg)
            x0, y0 = cx + rad * np.cos(ang), cy + rad * np.sin(ang)
            ax_b.plot([x0, x_elbow, x_text - 0.03], [y0, y_lbl, y_lbl], color=col, lw=0.48, zorder=4)
            ax_b.plot(x0, y0, "o", ms=1.6, color=col, zorder=5)
            ax_b.text(
                x_text, y_lbl, txt, fontsize=5.4, color=col,
                fontweight="bold" if bold else "normal",
                va="center", ha="left", linespacing=1.05,
            )

        # Compact bottom paradox legend inside Panel b (centered cleanly under whole panel)
        ax_b.text(
            0.14, -0.96,
            "High-pressure boundary paradox:", ha="center", va="top",
            fontsize=5.65, fontweight="bold", color=C_CHARCOAL,
        )
        ax_b.text(
            0.14, -1.11,
            "Canopy greenness & richness ↑ or flat\nSpecialists, traits & retention ↓",
            ha="center", va="top", fontsize=5.4, color=C_DARKRED, linespacing=1.22,
        )

        # =====================================================================
        # PANEL c: Strict IUCN Ia–II Boundary Gradient (660 PREDICTS Studies)
        # =====================================================================
        add_panel_label(
            fig, 0.012, 0.618, "c",
            "Strict IUCN Ia–II gradient (660 PREDICTS studies)", dx=0.024
        )
        ax_c = fig.add_axes([0.088, 0.370, 0.375, 0.218])
        xc = np.arange(len(rings_c), dtype=float)
        ax_c.axhline(0.0, color="#777777", ls="--", lw=0.55, zorder=1)
        ax_c.axvspan(-0.35, 0.48, color="#EFF6F5", zorder=0)
        ax_c.axvline(0.48, color="#A8C7C3", ls=":", lw=0.65, zorder=1)
        ax_c.text(0.05, 0.72, "PA\nint.", fontsize=5.7, color=C_TEAL, ha="center", va="top", fontweight="bold")

        for col, lbl, clr, mk, ls in [
            ("earthenv_tree_cover_pct", "Tree cover", C_GREEN, "o", "-"),
            ("modis_ndvi_2006_mean", "MODIS NDVI", C_BLUE, "s", "-"),
            ("log_richness", "Total richness", C_SLATE, "D", "--"),
            ("spec_sp_share_loso", "Primary specialists", C_CRIMSON, "^", "-"),
        ]:
            df = panel_c[col]
            y = df["z_est"].to_numpy()
            lo, hi = df["z_lo"].to_numpy(), df["z_hi"].to_numpy()
            ax_c.fill_between(xc, lo, hi, color=clr, alpha=0.14 if ls == "-" else 0.09, lw=0, zorder=2)
            ax_c.plot(
                xc, y, color=clr, ls=ls, lw=1.2, marker=mk, ms=3.5,
                mfc=clr if ls == "-" else "white", mec=clr, mew=0.75, label=lbl, zorder=3,
            )

        spec_25 = panel_c["spec_sp_share_loso"].loc["2-5 km"]
        ax_c.annotate(
            fmt_p(float(spec_25["p_value"])),
            xy=(2.0, float(spec_25["z_est"])), xytext=(2.45, -0.265),
            fontsize=5.8, color=C_CRIMSON, ha="center",
            arrowprops=dict(arrowstyle="-", color=C_CRIMSON, lw=0.55),
        )
        ax_c.set_xlim(-0.35, 4.25)
        ax_c.set_ylim(-0.31, 0.76)
        ax_c.set_xticks(xc)
        ax_c.set_xticklabels(["Int.", "0–2", "2–5", "5–10", "10–25"])
        ax_c.set_xlabel("Distance outside strict PA (km)")
        ax_c.set_ylabel("Effect vs >25 km control (s.d.)")
        ax_c.legend(
            loc="upper right", ncol=2, columnspacing=0.6, handletextpad=0.3,
            handlelength=1.3, borderaxespad=0.15, fontsize=5.65,
        )

        # =====================================================================
        # PANEL d: Pressure-Gated Community Retention Sign Flip (216,027 Pairs)
        # =====================================================================
        add_panel_label(
            fig, 0.495, 0.618, "d",
            "Pressure-gated sign flip (216,027 pairs)", dx=0.024
        )
        ax_d = fig.add_axes([0.562, 0.370, 0.285, 0.218])
        xd = np.arange(len(rings_d), dtype=float)
        ax_d.axhline(0.0, color="#777777", ls="--", lw=0.55, zorder=1)
        ax_d.axvspan(-0.22, 1.35, color="#FDF4F3", zorder=0)

        end_y = {"low_bc": 0.036, "high_bc": 0.002, "high_gen": -0.028, "high_spec": -0.062}
        for key, lbl, clr, mk, ls in [
            ("low_bc", "Low HFP:\nBray–Curtis", C_TEAL, "o", "-"),
            ("high_bc", "High HFP:\nBray–Curtis", C_PLUM, "s", "-"),
            ("high_gen", "High HFP:\nGeneralists", C_SLATE, "o", "--"),
            ("high_spec", "High HFP:\nSpecialists", C_CRIMSON, "^", "-"),
        ]:
            df = panel_d[key]
            y = df["estimate"].to_numpy()
            lo, hi = df["ci_low"].to_numpy(), df["ci_high"].to_numpy()
            ax_d.fill_between(xd, lo, hi, color=clr, alpha=0.14 if ls == "-" else 0.08, lw=0, zorder=2)
            ax_d.plot(
                xd, y, color=clr, ls=ls, lw=1.2, marker=mk, ms=3.5,
                mfc=clr if ls == "-" else "white", mec=clr, mew=0.75, zorder=3,
            )
            ax_d.plot([xd[-1] + 0.08, xd[-1] + 0.24], [y[-1], end_y[key]], color=clr, lw=0.5, alpha=0.75, clip_on=False)
            ax_d.text(
                xd[-1] + 0.28, end_y[key], lbl, color=clr, fontsize=5.75,
                fontweight="bold" if key in ("low_bc", "high_spec") else "normal",
                va="center", ha="left", clip_on=False, linespacing=1.08,
            )

        spec_02 = panel_d["high_spec"].loc["0-2 km"]
        ax_d.annotate(
            fmt_p(float(spec_02["p_value"])),
            xy=(0.0, float(spec_02["estimate"])), xytext=(1.15, -0.106),
            fontsize=5.8, color=C_CRIMSON, ha="center",
            arrowprops=dict(arrowstyle="-", color=C_CRIMSON, lw=0.55),
        )
        ax_d.set_xlim(-0.22, 3.16)
        ax_d.set_ylim(-0.122, 0.108)
        ax_d.set_xticks(xd)
        ax_d.set_xticklabels(["0–2", "2–5", "5–10", "10–25"])
        ax_d.set_xlabel("Exterior distance ring (km)")
        ax_d.set_ylabel("Retention to PA interior vs >25 km")

        # =====================================================================
        # PANEL e: Independent Plant Plots — Diverging Lollipop + 95% CI
        # =====================================================================
        add_panel_label(
            fig, 0.012, 0.312, "e",
            r"Independent plant plots: flat richness masks trait ruderalization (sPlotOpen, $\it{n}$ = 15,141)",
            dx=0.024,
        )
        ax_e = fig.add_axes([0.280, 0.056, 0.695, 0.232])
        ye = np.arange(len(df_e))[::-1]
        ax_e.axvline(0.0, color="#666666", ls="--", lw=0.55, zorder=1)
        ax_e.axhspan(5.5, 8.6, color="#F6F7F9", zorder=0)
        ax_e.axhspan(-0.55, 4.5, color="#FDF6F5", zorder=0)
        ax_e.axhline(5.5, color="#D8DDE3", lw=0.5, zorder=1)
        ax_e.axhline(4.5, color="#D8DDE3", lw=0.5, zorder=1)

        g_style = {
            "pressure": (C_PLUM, "s", True),
            "count": (C_SLATE, "D", False),
            "colonizer": (C_BLUE, "^", True),
            "competitor": (C_CRIMSON, "o", True),
        }
        for i, row in df_e.iterrows():
            clr, mk, filled = g_style[row["group"]]
            yy = ye[i]
            val, lo, hi = row["z_est"], row["z_lo"], row["z_hi"]
            # Subtle zero-anchored lollipop bar + crisp 95% CI whisker + marker head
            ax_e.barh(yy, val, height=0.32, color=clr, alpha=0.18, edgecolor="none", zorder=2)
            ax_e.hlines(yy, lo, hi, color=clr, lw=1.25, zorder=3)
            ax_e.plot(
                val, yy, marker=mk, ms=4.1, color=clr,
                mfc=clr if filled else "white", mec=clr, mew=0.85, zorder=4,
            )
            st = p_stars(row["p_value"])
            txt = f"{fmt_signed(val, 2)}{st}"
            tx = hi + 0.016 if val >= 0 else lo - 0.016
            ha = "left" if val >= 0 else "right"
            ax_e.text(tx, yy, txt, va="center", ha=ha, fontsize=5.85, color=clr,
                      fontweight="bold" if st else "normal")

        ax_e.text(0.765, 7.0, "Edge pressure", fontsize=6.0, color=C_PLUM, ha="right", va="center", style="italic")
        ax_e.text(0.765, 5.0, "Species count", fontsize=6.0, color=C_SLATE, ha="right", va="center", style="italic")
        ax_e.text(
            0.765, 1.8, "Competition–colonization\ntrait ruderalization",
            fontsize=6.0, color=C_CRIMSON, ha="right", va="center", style="italic", linespacing=1.18,
        )

        ax_e.set_yticks(ye)
        ax_e.set_yticklabels(df_e["label"].tolist(), fontsize=6.15)
        ax_e.set_ylim(-0.6, 8.6)
        ax_e.set_xlim(-0.44, 0.785)
        ax_e.set_xlabel("0–2 km exterior edge minus PA interior (standardized s.d., 95% CI)")

        out_pdf = V2_DIR / "Fig1_v2.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render_png(out_pdf, h_mm)


def build_fig2_v2():
    baci = pd.read_csv(P2A_RES / "pillar1_biotime2_baci_event_study.csv", low_memory=False)
    sec = pd.read_csv(P2A_RES / "pillar1_biotime2_secular_trajectories.csv", low_memory=False)
    hom = pd.read_csv(P2A_RES / "pillar1_biotime2_temporal_homogenization.csv", low_memory=False)

    h_mm = 154.0
    with mpl.rc_context(nature_rc(h_mm)):
        fig = plt.figure()

        # =====================================================================
        # PANEL a: Staggered Reserve-Designation BACI Event Study
        # =====================================================================
        add_panel_label(fig, 0.012, 0.985, "a", "Staggered PA designation event study", dx=0.024)
        ax_a = fig.add_axes([0.100, 0.568, 0.370, 0.365])
        bins = ["-5", "-4", "-3", "-2", "-1", "0", "+1", "+2", "+3", "+4", "+5", "+6_10"]
        bin_lbl = ["−5", "−4", "−3", "−2", "−1", "0", "+1", "+2", "+3", "+4", "+5", "+6–10"]
        bx = np.arange(len(bins), dtype=float)
        ax_a.axhline(0.0, color="#777777", ls="--", lw=0.55, zorder=1)
        ax_a.axvline(4.5, color="#8A94A0", ls=":", lw=0.75, zorder=1)
        ax_a.axvspan(4.5, len(bins) - 0.5, color="#F3F6F8", zorder=0)

        for exp, col, mk, off, lbl in [
            ("Interior_Designation_BACI", C_TEAL, "o", -0.14, r"Interior PA (pretrend $\it{P}$ = 0.39)"),
            ("Edge_0_5km_Clean_BACI", C_CRIMSON, "s", +0.14, r"0–5 km edge (pretrend $\it{P}$ < 0.001)"),
        ]:
            sub = baci[
                (baci["experiment"] == exp)
                & (baci["estimator"] == "TWFE_event")
                & (baci["sample"] == "switchers_and_global_far")
                & (baci["fe_spec"] == "Plot+StudyYear")
                & (baci["stratum"] == "All")
                & (baci["outcome"] == "log_richness")
            ]
            es, ss = [], []
            for b in bins:
                r = sub[sub["term"] == b].iloc[0]
                es.append(0.0 if pd.isna(r["estimate"]) else float(r["estimate"]))
                ss.append(0.0 if pd.isna(r["se"]) else float(r["se"]))
            es, ss = np.array(es), np.array(ss)
            ax_a.errorbar(
                bx + off, es, yerr=1.96 * ss,
                fmt=mk + "-", color=col, mfc=col if mk == "o" else "white",
                mec=col, mew=0.75, ms=3.3, lw=1.05, elinewidth=0.85, label=lbl, zorder=3,
            )

        ax_a.text(4.78, 0.185, "Post-designation", fontsize=5.7, color=C_MUTED, va="top", style="italic")
        tick_idx = [0, 2, 4, 6, 8, 11]
        ax_a.set_xticks([bx[i] for i in tick_idx])
        ax_a.set_xticklabels([bin_lbl[i] for i in tick_idx])
        ax_a.set_xlim(-0.55, len(bins) - 0.45)
        ax_a.set_ylim(-0.225, 0.200)
        ax_a.set_xlabel(r"Years relative to designation ($\tau = -1$ ref.)")
        ax_a.set_ylabel(r"$\Delta$ log(1 + Richness) (95% CI)")
        ax_a.legend(loc="lower left", fontsize=5.55, handlelength=1.4, borderaxespad=0.25)

        # =====================================================================
        # PANEL b: Decadal Turnover Collapse on Greening Edges
        # =====================================================================
        add_panel_label(fig, 0.510, 0.985, "b", "Turnover acceleration on greening edges", dx=0.024)
        ax_b = fig.add_axes([0.600, 0.568, 0.375, 0.365])
        rings = ["Interior", "0-2km", "2-5km", "5-10km", "10-25km", ">25km"]
        r_lbl = ["Int.", "0–2", "2–5", "5–10", "10–25", ">25"]
        rx = np.arange(len(rings), dtype=float)
        ax_b.axhline(0.0, color="#777777", ls="--", lw=0.55, zorder=1)
        ax_b.axvspan(0.5, 2.5, color="#FDF3F2", zorder=0)
        ax_b.text(1.5, 0.094, "0–5 km edge", fontsize=5.5, color=C_CRIMSON, ha="center", va="top", style="italic")

        for strat, col, mk, ls, lbl in [
            ("MODIS_Greening_HighHFP", C_CRIMSON, "o", "-", r"Greening high HFP ($\it{n}$ = 8,677)"),
            ("High_HFP", C_AMBER, "^", "--", r"All high HFP ($\it{n}$ = 10,303)"),
            ("Low_HFP", C_BLUE, "s", "-", r"Low HFP ($\it{n}$ = 9,820)"),
        ]:
            es, ss = [], []
            for r in rings:
                if r == "Interior":
                    es.append(0.0); ss.append(0.0)
                else:
                    row = get_row(
                        sec, model="2A_differential_decadal_slope", sample="n_years_ge3",
                        stratum=strat, outcome="baselga_beta_sim_t0", ring=r, reference="Interior",
                    )
                    es.append(float(row["estimate"])); ss.append(float(row["se"]))
            es, ss = np.array(es), np.array(ss)
            ax_b.fill_between(rx, es - 1.96 * ss, es + 1.96 * ss, color=col, alpha=0.13, lw=0, zorder=2)
            ax_b.plot(
                rx, es, marker=mk, ls=ls, color=col, mfc=col if mk != "s" else "white",
                mec=col, mew=0.75, ms=3.5, lw=1.15, label=lbl, zorder=3,
            )

        r_b2 = get_row(
            sec, model="2A_differential_decadal_slope", sample="n_years_ge3",
            stratum="MODIS_Greening_HighHFP", outcome="baselga_beta_sim_t0", ring="2-5km", reference="Interior",
        )
        ax_b.annotate(
            f"+{r_b2['estimate']:.3f} / dec***\n({fmt_p(float(r_b2['p_value']))})",
            xy=(2.0, float(r_b2["estimate"])), xytext=(2.45, 0.077),
            fontsize=5.55, color=C_CRIMSON, fontweight="bold", ha="center",
            arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.55),
        )
        ax_b.set_xticks(rx)
        ax_b.set_xticklabels(r_lbl)
        ax_b.set_ylim(-0.044, 0.098)
        ax_b.set_xlabel("Distance outside PA boundary (km)")
        ax_b.set_ylabel(r"$\Delta$ Turnover $\beta_{\mathrm{sim}}$ per decade vs interior")
        ax_b.legend(loc="lower right", fontsize=5.35, handlelength=1.4, borderaxespad=0.2)

        # =====================================================================
        # PANEL c: Baseline Assemblage Retention
        # =====================================================================
        add_panel_label(fig, 0.012, 0.478, "c", "Assemblage erosion vs low-pressure stability", dx=0.024)
        ax_c = fig.add_axes([0.100, 0.072, 0.370, 0.365])
        ax_c.axhline(0.0, color="#777777", ls="--", lw=0.55, zorder=1)
        ax_c.axvspan(0.5, 2.5, color="#FDF3F2", zorder=0)

        for strat, col, mk, ls, lbl in [
            ("MODIS_Greening_HighHFP", C_CRIMSON, "o", "-", "Greening high HFP"),
            ("High_HFP", C_AMBER, "^", "--", "All high HFP"),
            ("Low_HFP", C_BLUE, "s", "-", "Low HFP"),
        ]:
            es, ss = [], []
            for r in rings:
                if r == "Interior":
                    es.append(0.0); ss.append(0.0)
                else:
                    row = get_row(
                        sec, model="2A_differential_decadal_slope", sample="n_years_ge3",
                        stratum=strat, outcome="jaccard_sim_t0", ring=r, reference="Interior",
                    )
                    es.append(float(row["estimate"])); ss.append(float(row["se"]))
            es, ss = np.array(es), np.array(ss)
            ax_c.fill_between(rx, es - 1.96 * ss, es + 1.96 * ss, color=col, alpha=0.13, lw=0, zorder=2)
            ax_c.plot(
                rx, es, marker=mk, ls=ls, color=col, mfc=col if mk != "s" else "white",
                mec=col, mew=0.75, ms=3.5, lw=1.15, label=lbl, zorder=3,
            )

        r_c2 = get_row(
            sec, model="2A_differential_decadal_slope", sample="n_years_ge3",
            stratum="MODIS_Greening_HighHFP", outcome="jaccard_sim_t0", ring="2-5km", reference="Interior",
        )
        ax_c.annotate(
            f"−{abs(r_c2['estimate']):.3f} / dec***\n({fmt_p(float(r_c2['p_value']))})",
            xy=(2.0, float(r_c2["estimate"])), xytext=(3.60, -0.125),
            fontsize=5.55, color=C_CRIMSON, fontweight="bold", ha="center",
            arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.55),
        )
        ax_c.set_xticks(rx)
        ax_c.set_xticklabels(r_lbl)
        ax_c.set_ylim(-0.155, 0.068)
        ax_c.set_xlabel("Distance outside PA boundary (km)")
        ax_c.set_ylabel(r"$\Delta$ Jaccard retention per decade vs interior")
        ax_c.legend(loc="upper right", fontsize=5.45, handlelength=1.4, borderaxespad=0.2)

        # =====================================================================
        # PANEL d: Diverging Lollipop + 95% CI Temporal Homogenization (28,381 pairs)
        # =====================================================================
        add_panel_label(fig, 0.510, 0.478, "d", "Temporal biotic homogenization (28,381 pairs)", dx=0.024)
        ax_d = fig.add_axes([0.680, 0.072, 0.295, 0.365])
        hm = hom[
            (hom["record_type"] == "estimate")
            & (hom["status"] == "ok")
            & (hom["min_shared_span"] == 3)
            & (hom["ring_scheme"] == "ring4_start")
        ]
        hom_items = [
            ("adjusted_pair_slope", "All", "jaccard_dissim_ij", "Edge_0_5km", "Interior",
             "All sites: Jaccard\n(0–5 km vs interior)", C_SLATE),
            ("adjusted_pair_slope", "All", "bc_dissim_ij", "Edge_0_5km", "Interior",
             "All sites: Bray–Curtis\n(0–5 km vs interior)", C_SLATE),
            ("adjusted_pair_slope", "High_HFP", "bc_dissim_ij", "Edge_0_5km", "Interior",
             "High HFP: Bray–Curtis\n(0–5 km vs interior)", C_AMBER),
            ("adjusted_pair_slope", "MODIS_Greening", "jaccard_dissim_ij", "Edge_0_5km", "Interior",
             "Greening: Jaccard\n(0–5 km vs interior)", C_CRIMSON),
            ("adjusted_pair_slope", "MODIS_Greening", "bc_dissim_ij", "Edge_0_5km", "Far_gt25km",
             "Greening: Bray–Curtis\n(0–5 km vs >25 km)", C_CRIMSON),
            ("pair_year_differential_decadal_slope", "MODIS_Greening", "bc_dissim_ij", "Edge_0_5km", "Far_gt25km",
             "Greening panel:\nBray–Curtis (vs >25 km)", C_PLUM),
        ]
        yd = np.arange(len(hom_items))[::-1]
        ax_d.axvline(0.0, color="#666666", ls="--", lw=0.55, zorder=1)
        ax_d.axvspan(-0.145, 0.0, color="#FDF6F5", zorder=0)

        for i, (mod, strat, out, ring, ref, lbl, col) in enumerate(hom_items):
            y = yd[i]
            row = get_row(hm, model=mod, stratum=strat, outcome=out, ring=ring, reference=ref)
            est, se, pv = float(row["estimate"]), float(row["se"]), float(row["p_value"])
            # Diverging tinted lollipop stem + 95% CI whisker + solid dot
            ax_d.barh(y, est, height=0.34, color=col, alpha=0.20, edgecolor="none", zorder=2)
            ax_d.hlines(y, est - 1.96 * se, est + 1.96 * se, color=col, lw=1.2, zorder=3)
            ax_d.plot(est, y, "o", color=col, mfc=col, mec="white", mew=0.4, ms=4.2, zorder=4)
            sign_str = f"−{abs(est):.3f}" if est < 0 else f"+{est:.3f}"
            ax_d.text(
                est - 1.96 * se - 0.003, y, f"{sign_str}{p_stars(pv)}",
                va="center", ha="right", fontsize=5.65, color=col, fontweight="bold",
            )

        ax_d.text(
            -0.140, 5.72, "← Faster temporal homogenization",
            fontsize=5.55, color=C_CRIMSON, va="center", ha="left", style="italic",
        )
        ax_d.set_yticks(yd)
        ax_d.set_yticklabels([it[5] for it in hom_items], fontsize=5.75)
        ax_d.set_ylim(-0.6, 6.08)
        ax_d.set_xlim(-0.146, 0.015)
        ax_d.set_xticks([-0.12, -0.09, -0.06, -0.03, 0.00])
        ax_d.set_xticklabels(["−0.12", "−0.09", "−0.06", "−0.03", "0.00"])
        ax_d.set_xlabel(r"$\Delta$ Spatial $\beta$-dissimilarity per decade (95% CI)")

        out_pdf = V2_DIR / "Fig2_v2.pdf"
        fig.savefig(out_pdf, format="pdf", bbox_inches=None)
        plt.close(fig)
    return verify_and_render_png(out_pdf, h_mm)


if __name__ == "__main__":
    print("=== Building Nature Art v2 Figures 1 & 2 ===", flush=True)
    r1 = build_fig1_v2()
    r2 = build_fig2_v2()
    print(json.dumps([r1, r2], indent=2))
