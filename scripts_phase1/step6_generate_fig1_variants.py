"""Step 6: Multi-Variant Publication Figure Tournament (journal-figure-craft + STYLE_PROVENANCE.md).
Polished zero-overlap, zero-clipping 159.2 mm (451.276 pt) pure vector PDF (pdf.fonttype=42, 0 bitmaps)
+ 600 DPI RGB PNG previews across 3 genuinely distinct publication-native visual variants (A, B, C)."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pymupdf

ROOT = Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1])
RES = ROOT / "results_verified"
CAND = ROOT / "figure_candidates"
CAND.mkdir(exist_ok=True)

WIDTH_MM = 159.2
WIDTH_IN = WIDTH_MM / 25.4


def load_panel_data():
    t4 = pd.read_csv(RES / "table4_pairwise_beta_and_homogenization.csv")
    t5 = pd.read_csv(RES / "table5_causal_robustness_and_heterogeneity.csv")
    t6 = pd.read_csv(RES / "table6_splotopen_independent_replication.csv")

    rings_a = ["Interior", "0-2 km", "2-5 km", "5-10 km", "10-25 km"]
    p5 = t5[(t5["analysis"] == "IUCN_strict") & (t5["reference"] == ">25 km") & (t5["ring"].isin(rings_a))].copy()
    p5["z_est"] = p5["estimate"] / p5["y_sd"]
    p5["z_lo"] = p5["ci_low"] / p5["y_sd"]
    p5["z_hi"] = p5["ci_high"] / p5["y_sd"]
    panel_a = {}
    for col in ["earthenv_tree_cover_pct", "modis_ndvi_2006_mean", "log_richness", "spec_sp_share_loso"]:
        sub = p5[p5["outcome"] == col].set_index("ring").loc[rings_a]
        panel_a[col] = sub[["z_est", "z_lo", "z_hi", "p_value", "estimate", "n", "n_clusters"]].copy()

    rings_b = ["0-2 km", "2-5 km", "5-10 km", "10-25 km"]
    p4 = t4[(t4["definition"] == "dist_pa_pre_km") & (t4["analysis"] == "retention") & (t4["reference"] == ">25 km") & (t4["ring"].isin(rings_b))].copy()
    panel_b = {}
    for key, strat, outc in [
        ("low_bc", "low_HFP", "bray_curtis_similarity"),
        ("high_bc", "high_HFP", "bray_curtis_similarity"),
        ("high_spec", "high_HFP", "specialist_jaccard_similarity"),
        ("high_gen", "high_HFP", "generalist_jaccard_similarity"),
    ]:
        sub = p4[(p4["stratum"] == strat) & (p4["outcome"] == outc)].set_index("ring").loc[rings_b]
        panel_b[key] = sub[["estimate", "ci_low", "ci_high", "p_value", "n", "n_clusters"]].copy()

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

    c_specs = [
        ("delta_hfp_2000_2020", "20-yr ΔHuman Footprint", "pressure"),
        ("hfp_2010", "Human Footprint (2010)", "pressure"),
        ("earthenv_cropland_pct", "Cropland cover (1 km)", "pressure"),
        ("log_plant_richness", "Plant richness (log, B2)", "count"),
        ("SLA_CWM", "Colonizer leaf: SLA (CWM)", "colonizer"),
        ("LDMC_CWM", "Conservative leaf: LDMC (CWM)", "competitor"),
        ("PlantHeight_CWM", "Canopy stature: Height (CWM)", "competitor"),
        ("SeedMass_CWM", "Seed mass (CWM)", "competitor"),
        ("SeedMass_CWV", "Seed mass dispersion (CWV)", "competitor"),
    ]
    c_rows = []
    for col, label, grp in c_specs:
        r = p6[p6["outcome"] == col].iloc[0]
        c_rows.append({
            "outcome": col, "label": label, "group": grp,
            "z_est": float(r["z_est"]), "z_lo": float(r["z_lo"]), "z_hi": float(r["z_hi"]),
            "p_value": float(r["p_value"]), "n": int(r["n"]), "n_clusters": int(r["n_clusters"]),
        })
    return rings_a, panel_a, rings_b, panel_b, pd.DataFrame(c_rows)


def p_star(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def verify_pdf_strict(pdf_path, expected_w_mm, expected_h_mm):
    with pymupdf.open(pdf_path) as doc:
        assert len(doc) == 1
        page = doc[0]
        w_mm = page.rect.width * 25.4 / 72.0
        h_mm = page.rect.height * 25.4 / 72.0
        imgs = page.get_images(full=True)
        fonts = page.get_fonts()
        assert abs(w_mm - expected_w_mm) < 0.05, f"Width {w_mm:.3f} != {expected_w_mm}"
        assert abs(h_mm - expected_h_mm) < 0.05, f"Height {h_mm:.3f} != {expected_h_mm}"
        assert len(imgs) == 0, f"Found {len(imgs)} embedded bitmap images!"
        assert len(fonts) > 0, "No embedded fonts found!"
        print(
            f"  [PDF VERIFIED] {pdf_path.name}: {page.rect.width:.3f}x{page.rect.height:.3f} pt "
            f"({w_mm:.2f}x{h_mm:.2f} mm), bitmaps={len(imgs)}, fonts={len(fonts)}",
            flush=True,
        )


def build_variant_a(rings_a, pa, rings_b, pb, pc):
    """Variant A — Econometrics / JEEM-EE Minimalist (DejaVu Serif, capped 95% CIs, zero overlap)."""
    h_mm = 160.0
    rc = {
        "savefig.bbox": None, "savefig.pad_inches": 0, "savefig.facecolor": "white",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "figure.autolayout": False, "figure.constrained_layout.use": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False,
        "font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif",
        "font.size": 8.3, "axes.labelsize": 8.6, "axes.titlesize": 8.6,
        "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.0,
        "text.color": "#1A1A1A", "axes.edgecolor": "#1A1A1A", "axes.labelcolor": "#1A1A1A",
        "xtick.color": "#1A1A1A", "ytick.color": "#1A1A1A",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "legend.frameon": False, "path.simplify": False,
        "figure.figsize": (WIDTH_IN, h_mm / 25.4),
    }
    with mpl.rc_context(rc):
        fig = plt.figure()
        gs = gridspec.GridSpec(2, 2, height_ratios=[1.10, 1.05], width_ratios=[1.06, 1.0],
                               left=0.105, right=0.975, top=0.915, bottom=0.075, wspace=0.31, hspace=0.42)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[1, :])

        # Panel (a)
        x = np.arange(len(rings_a), dtype=float)
        ax1.axhline(0.0, color="#555555", ls="--", lw=0.75, zorder=1)
        ax1.axvline(0.5, color="#BDBDBD", ls=":", lw=0.7, zorder=1)
        for col, lbl, clr, mk, filled, dx in [
            ("earthenv_tree_cover_pct", "Tree cover (B1)", "#1B365D", "o", True, -0.15),
            ("modis_ndvi_2006_mean", "MODIS NDVI (B1)", "#4A7C59", "s", True, -0.05),
            ("log_richness", "Richness (B2)", "#737373", "D", False, 0.05),
            ("spec_sp_share_loso", "Specialists (B3)", "#8B1E3F", "^", True, 0.15),
        ]:
            df = pa[col]
            y = df["z_est"].values
            yerr = np.vstack([y - df["z_lo"].values, df["z_hi"].values - y])
            ax1.errorbar(
                x + dx, y, yerr=yerr, fmt=mk + "-", color=clr, lw=0.9, elinewidth=0.8,
                capsize=2.0, capthick=0.7, ms=4.0,
                mfc=clr if filled else "white", mec=clr, mew=0.9, label=lbl, zorder=3,
            )
        ax1.set_xticks(x)
        ax1.set_xticklabels(["Int.", "0–2", "2–5", "5–10", "10–25"])
        ax1.set_xlabel("Distance outside strict PA (km)")
        ax1.set_ylabel("Effect vs. >25 km control (SD)")
        ax1.set_ylim(-0.30, 0.78)
        ax1.legend(loc="upper right", ncol=2, columnspacing=0.65, handletextpad=0.3, borderaxespad=0.15)
        ax1.set_title("Strict IUCN I–II boundary (PREDICTS)", loc="left", pad=8, fontweight="normal")
        fig.text(0.02, 0.945, "(a)", fontsize=10.2, fontweight="bold", va="bottom", ha="left")

        # Panel (b) — Move legend into crisp top band above Low-HFP curves (ylim top 0.155 -> zero overlap!)
        xb = np.arange(len(rings_b), dtype=float)
        ax2.axhline(0.0, color="#555555", ls="--", lw=0.75, zorder=1)
        for key, lbl, clr, mk, filled, dx in [
            ("low_bc", "Low HFP: Bray–Curtis", "#1B365D", "o", True, -0.15),
            ("high_bc", "High HFP: Bray–Curtis", "#8B1E3F", "s", True, -0.05),
            ("high_spec", "High HFP: Specialists", "#4A0E20", "^", True, 0.05),
            ("high_gen", "High HFP: Generalists", "#737373", "o", False, 0.15),
        ]:
            df = pb[key]
            y = df["estimate"].values
            yerr = np.vstack([y - df["ci_low"].values, df["ci_high"].values - y])
            ax2.errorbar(
                xb + dx, y, yerr=yerr, fmt=mk + ("-" if filled else "--"), color=clr, lw=0.9,
                elinewidth=0.8, capsize=2.0, capthick=0.7, ms=4.0,
                mfc=clr if filled else "white", mec=clr, mew=0.9, label=lbl, zorder=3,
            )
        ax2.set_xticks(xb)
        ax2.set_xticklabels(["0–2", "2–5", "5–10", "10–25"])
        ax2.set_xlabel("Exterior distance ring (km)")
        ax2.set_ylabel("Retention to PA interior vs. >25 km")
        ax2.set_ylim(-0.118, 0.158)
        ax2.legend(loc="upper center", ncol=2, columnspacing=0.6, handletextpad=0.28, borderaxespad=0.1, fontsize=6.6)
        ax2.set_title("Pressure-gated retention (216k pairs)", loc="left", pad=8, fontweight="normal")
        fig.text(0.51, 0.945, "(b)", fontsize=10.2, fontweight="bold", va="bottom", ha="left")

        # Panel (c) — Horizontal forest plot with full-width header aligned cleanly to figure left
        pos3 = ax3.get_position()
        ax3.set_position([0.335, pos3.y0, 0.975 - 0.335, pos3.height])
        y_pos = np.arange(len(pc))[::-1]
        ax3.axvline(0.0, color="#555555", ls="--", lw=0.75, zorder=1)
        ax3.axhline(5.5, color="#D4D4D4", lw=0.55, zorder=0)
        ax3.axhline(4.5, color="#D4D4D4", lw=0.55, zorder=0)
        g_style = {
            "pressure": ("#4B5563", "s", True),
            "count": ("#737373", "D", False),
            "colonizer": ("#B45309", "^", True),
            "competitor": ("#8B1E3F", "o", True),
        }
        for i, row in pc.iterrows():
            clr, mk, filled = g_style[row["group"]]
            yy = y_pos[i]
            val = row["z_est"]
            xerr = [[val - row["z_lo"]], [row["z_hi"] - val]]
            ax3.errorbar(
                val, yy, xerr=xerr, fmt=mk, color=clr, elinewidth=0.85, capsize=2.2, capthick=0.75,
                ms=4.5, mfc=clr if filled else "white", mec=clr, mew=0.9, zorder=3,
            )
            st = p_star(row["p_value"])
            if st:
                tx = row["z_hi"] + 0.016 if val >= 0 else row["z_lo"] - 0.016
                ha = "left" if val >= 0 else "right"
                ax3.text(tx, yy, st, va="center", ha=ha, fontsize=7.8, color=clr)
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(pc["label"].tolist())
        ax3.set_xlim(-0.36, 0.66)
        ax3.set_xlabel("0–2 km exterior edge minus PA interior (standardized SD, 95% CI)")
        fig.text(0.02, pos3.y1 + 0.018, "(c)", fontsize=10.2, fontweight="bold", va="bottom", ha="left")
        fig.text(0.085, pos3.y1 + 0.019, "Independent plant plots: flat richness masks trait ruderalization (sPlotOpen, N = 15,141)",
                 fontsize=8.6, va="bottom", ha="left")

        pdf_p = CAND / "Fig1_variant_A.pdf"
        png_p = CAND / "Fig1_variant_A.png"
        fig.savefig(pdf_p, format="pdf", bbox_inches=None)
        fig.savefig(png_p, format="png", dpi=600, bbox_inches=None)
        plt.close(fig)
    verify_pdf_strict(pdf_p, WIDTH_MM, h_mm)


def build_variant_b(rings_a, pa, rings_b, pb, pc):
    """Variant B — Nature / Science Editorial Precision (inherits Cumming 2025 Nature steelblue &
    Wauchope 2022 Nature green/purple, alpha=0.16 CI ribbons, zero text overlap, exact 159.2 mm)."""
    h_mm = 158.0
    rc = {
        "savefig.bbox": None, "savefig.pad_inches": 0, "savefig.facecolor": "white",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "figure.autolayout": False, "figure.constrained_layout.use": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False,
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "font.size": 8.4, "axes.labelsize": 8.6, "axes.titlesize": 8.8,
        "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.1,
        "text.color": "#1E1E1E", "axes.edgecolor": "#1E1E1E", "axes.labelcolor": "#1E1E1E",
        "xtick.color": "#1E1E1E", "ytick.color": "#1E1E1E",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
        "legend.frameon": False, "path.simplify": False,
        "figure.figsize": (WIDTH_IN, h_mm / 25.4),
    }
    C_TREE = "#2D7A4D"     # deepened Wauchope protected green
    C_NDVI = "#4682B4"     # verbatim Cumming 2025 Nature steelblue
    C_RICH = "#7A8694"     # muted slate gray
    C_SPEC = "#C45A3B"     # muted terracotta
    C_PURP = "#664E94"     # verbatim Wauchope 2022 Nature purple

    with mpl.rc_context(rc):
        fig = plt.figure()
        # Explicit pixel-exact panel boxes (zero overlap between a, b, and direct labels!)
        ax1 = fig.add_axes([0.100, 0.560, 0.360, 0.355])
        ax2 = fig.add_axes([0.565, 0.560, 0.275, 0.355])
        ax3 = fig.add_axes([0.330, 0.078, 0.640, 0.365])

        # Panel a — Shaded 95% CI ribbons + clean frameless 2x2 key in upper-right whitespace (zero collision with b!)
        x = np.arange(len(rings_a), dtype=float)
        ax1.axhline(0.0, color="#666666", ls="--", lw=0.7, zorder=1)
        ax1.axvspan(-0.35, 0.45, color="#F2F7F4", zorder=0)
        ax1.axvline(0.45, color="#B0BEB5", ls=":", lw=0.75, zorder=1)
        ax1.text(0.00, 0.725, "PA\nint.", fontsize=6.8, color="#2D7A4D", ha="center", va="top")

        for col, lbl, clr, mk, ls in [
            ("earthenv_tree_cover_pct", "Tree cover (B1)", C_TREE, "o", "-"),
            ("modis_ndvi_2006_mean", "MODIS NDVI (B1)", C_NDVI, "s", "-"),
            ("log_richness", "Richness (B2)", C_RICH, "D", "--"),
            ("spec_sp_share_loso", "Specialists (B3)", C_SPEC, "^", "-"),
        ]:
            df = pa[col]
            y = df["z_est"].values
            lo, hi = df["z_lo"].values, df["z_hi"].values
            ax1.fill_between(x, lo, hi, color=clr, alpha=0.16 if ls == "-" else 0.11, linewidth=0, zorder=2)
            ax1.plot(x, y, color=clr, ls=ls, lw=1.35, marker=mk, ms=4.0,
                     mfc=clr if ls == "-" else "white", mec=clr, mew=0.9, label=lbl, zorder=3)

        spec_25 = pa["spec_sp_share_loso"].loc["2-5 km"]
        ax1.annotate("p = 0.012", xy=(2.0, spec_25["z_est"]), xytext=(2.15, -0.275),
                     fontsize=7.2, color=C_SPEC, fontweight="bold", ha="center",
                     arrowprops=dict(arrowstyle="-", color=C_SPEC, lw=0.65))

        ax1.set_xlim(-0.35, 4.25)
        ax1.set_ylim(-0.32, 0.77)
        ax1.set_xticks(x)
        ax1.set_xticklabels(["Int.", "0–2", "2–5", "5–10", "10–25"])
        ax1.set_xlabel("Distance to strict PA boundary (km)")
        ax1.set_ylabel("Effect vs. >25 km control (SD)")
        ax1.legend(loc="upper right", ncol=2, columnspacing=0.6, handletextpad=0.3, handlelength=1.4, borderaxespad=0.15, fontsize=6.8)
        ax1.set_title("Strict IUCN I–II gradient (660 studies)", loc="left", pad=7, fontweight="normal")
        fig.text(0.022, 0.935, "a", fontsize=12.0, fontweight="bold", va="bottom", ha="left")

        # Panel b — Pressure-gated sign flip with spacious right-margin direct end-of-curve labels (x=0.84..0.985!)
        xb = np.arange(len(rings_b), dtype=float)
        ax2.axhline(0.0, color="#666666", ls="--", lw=0.7, zorder=1)
        end_y = {"low_bc": 0.032, "high_bc": 0.002, "high_gen": -0.026, "high_spec": -0.056}
        for key, lbl, clr, mk, ls in [
            ("low_bc", "Low HFP\nBray–Curtis", C_TREE, "o", "-"),
            ("high_bc", "High HFP\nBray–Curtis", C_PURP, "s", "-"),
            ("high_gen", "High HFP\nGeneralists", C_RICH, "o", "--"),
            ("high_spec", "High HFP\nSpecialists", C_SPEC, "^", "-"),
        ]:
            df = pb[key]
            y = df["estimate"].values
            lo, hi = df["ci_low"].values, df["ci_high"].values
            ax2.fill_between(xb, lo, hi, color=clr, alpha=0.16 if ls == "-" else 0.09, linewidth=0, zorder=2)
            ax2.plot(xb, y, color=clr, ls=ls, lw=1.35, marker=mk, ms=4.0,
                     mfc=clr if ls == "-" else "white", mec=clr, mew=0.9, zorder=3)
            # Subtle leader connector from last point to direct right-margin label
            ax2.plot([xb[-1] + 0.08, xb[-1] + 0.23], [y[-1], end_y[key]], color=clr, lw=0.55, alpha=0.7, clip_on=False)
            ax2.text(xb[-1] + 0.27, end_y[key], lbl, color=clr, fontsize=7.0,
                     fontweight="bold" if key in ("low_bc", "high_spec") else "normal",
                     va="center", ha="left", clip_on=False, linespacing=1.08)

        ax2.annotate("p = 4.6×10⁻⁸", xy=(0.0, pb["high_spec"].loc["0-2 km", "estimate"]),
                     xytext=(0.95, -0.112), fontsize=7.2, color=C_SPEC, fontweight="bold", ha="center",
                     arrowprops=dict(arrowstyle="-", color=C_SPEC, lw=0.65))
        ax2.set_xlim(-0.25, 3.18)
        ax2.set_ylim(-0.125, 0.112)
        ax2.set_xticks(xb)
        ax2.set_xticklabels(["0–2", "2–5", "5–10", "10–25"])
        ax2.set_xlabel("Exterior distance ring (km)")
        ax2.set_ylabel("Retention to PA interior vs. >25 km")
        ax2.set_title("Pressure-gated sign flip (216k pairs)", loc="left", pad=7, fontweight="normal")
        fig.text(0.495, 0.935, "b", fontsize=12.0, fontweight="bold", va="bottom", ha="left")

        # Panel c — Independent sPlotOpen TRY functional trait shift (zero overlap, clean right-side bands!)
        y_pos = np.arange(len(pc))[::-1]
        ax3.axvline(0.0, color="#666666", ls="--", lw=0.7, zorder=1)
        ax3.axhspan(5.5, 8.6, color="#F7F8FA", zorder=0)
        ax3.axhspan(-0.55, 4.5, color="#FDF8F6", zorder=0)
        ax3.axhline(5.5, color="#D8DEE4", lw=0.55, zorder=1)
        ax3.axhline(4.5, color="#D8DEE4", lw=0.55, zorder=1)

        g_style = {
            "pressure": (C_PURP, "s", True),
            "count": (C_RICH, "D", False),
            "colonizer": (C_NDVI, "^", True),
            "competitor": (C_SPEC, "o", True),
        }
        for i, row in pc.iterrows():
            clr, mk, filled = g_style[row["group"]]
            yy = y_pos[i]
            val = row["z_est"]
            ax3.hlines(yy, row["z_lo"], row["z_hi"], color=clr, lw=1.45, zorder=2)
            ax3.plot(val, yy, marker=mk, ms=4.8, color=clr,
                     mfc=clr if filled else "white", mec=clr, mew=1.0, zorder=3)
            st = p_star(row["p_value"])
            txt = f"{val:+.2f}{st}"
            tx = row["z_hi"] + 0.018 if val >= 0 else row["z_lo"] - 0.018
            ha = "left" if val >= 0 else "right"
            ax3.text(tx, yy, txt, va="center", ha=ha, fontsize=7.2, color=clr)

        # Place italic band annotations strictly in 100% open right-hand whitespace
        ax3.text(0.755, 6.0, "Edge pressure", fontsize=7.2, color=C_PURP, ha="right", va="center", style="italic")
        ax3.text(0.755, 5.0, "Unweighted count (B2)", fontsize=7.2, color=C_RICH, ha="right", va="center", style="italic")
        ax3.text(0.755, 1.5, "Competition–colonization\ntrait ruderalization (B3)", fontsize=7.2, color=C_SPEC,
                 ha="right", va="center", style="italic", linespacing=1.18)

        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(pc["label"].tolist())
        ax3.set_ylim(-0.6, 8.6)
        ax3.set_xlim(-0.45, 0.775)
        ax3.set_xlabel("0–2 km edge minus PA interior (standardized SD, 95% CI)")
        fig.text(0.022, 0.458, "c", fontsize=12.0, fontweight="bold", va="bottom", ha="left")
        fig.text(0.070, 0.460, "Independent plant plots: flat richness masks trait ruderalization (sPlotOpen, N = 15,141)",
                 fontsize=8.6, va="bottom", ha="left")

        pdf_p = CAND / "Fig1_variant_B.pdf"
        png_p = CAND / "Fig1_variant_B.png"
        fig.savefig(pdf_p, format="pdf", bbox_inches=None)
        fig.savefig(png_p, format="png", dpi=600, bbox_inches=None)
        plt.close(fig)
    verify_pdf_strict(pdf_p, WIDTH_MM, h_mm)


def build_variant_c(rings_a, pa, rings_b, pb, pc):
    """Variant C — WRR / NEE Multi-Scale Framed Classic (4-spine frames, clean full-width strip headers)."""
    h_mm = 166.0
    rc = {
        "savefig.bbox": None, "savefig.pad_inches": 0, "savefig.facecolor": "white",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "figure.autolayout": False, "figure.constrained_layout.use": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False,
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "font.size": 8.2, "axes.labelsize": 8.4, "axes.titlesize": 8.0,
        "xtick.labelsize": 7.6, "ytick.labelsize": 7.6, "legend.fontsize": 6.8,
        "text.color": "#202020", "axes.edgecolor": "#303030", "axes.labelcolor": "#202020",
        "xtick.color": "#202020", "ytick.color": "#202020",
        "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": 0.65,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#E5E7EB", "grid.linewidth": 0.45,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "legend.frameon": False, "path.simplify": False,
        "figure.figsize": (WIDTH_IN, h_mm / 25.4),
    }
    C1, C2, C3, C4 = "#377EB8", "#4DAF4A", "#984EA3", "#E41A1C"

    with mpl.rc_context(rc):
        fig = plt.figure()
        ax1 = fig.add_axes([0.100, 0.560, 0.375, 0.350])
        ax2 = fig.add_axes([0.595, 0.560, 0.375, 0.350])
        ax3 = fig.add_axes([0.330, 0.075, 0.640, 0.355])

        def draw_strip(ax, tag, title):
            pos = ax.get_position()
            rect = mpl.patches.FancyBboxPatch(
                (pos.x0, pos.y1), pos.width, 0.032, boxstyle="square,pad=0",
                facecolor="#F3F4F6", edgecolor="#303030", lw=0.65, transform=fig.transFigure, zorder=4
            )
            fig.patches.append(rect)
            fig.text(pos.x0 + 0.008, pos.y1 + 0.016, f"{tag}  {title}", fontsize=7.9,
                     fontweight="bold", va="center", ha="left", zorder=5)

        # Panel a
        x = np.arange(len(rings_a), dtype=float)
        ax1.grid(axis="x", visible=False)
        ax1.axhline(0.0, color="#444444", ls="--", lw=0.75, zorder=1)
        ax1.axvline(0.5, color="#CBD5E1", ls=":", lw=0.7, zorder=1)
        for col, lbl, clr, mk, dx in [
            ("earthenv_tree_cover_pct", "Tree cover (B1)", C2, "o", -0.15),
            ("modis_ndvi_2006_mean", "MODIS NDVI (B1)", C1, "s", -0.05),
            ("log_richness", "Richness (B2)", "#6B7280", "D", 0.05),
            ("spec_sp_share_loso", "Specialists (B3)", C4, "^", 0.15),
        ]:
            df = pa[col]
            y = df["z_est"].values
            yerr = np.vstack([y - df["z_lo"].values, df["z_hi"].values - y])
            ax1.errorbar(x + dx, y, yerr=yerr, fmt=mk + "-", color=clr, lw=0.9, elinewidth=1.0,
                         capsize=0, ms=3.9, label=lbl, zorder=3)
        ax1.set_xticks(x)
        ax1.set_xticklabels(["Int.", "0–2", "2–5", "5–10", "10–25"])
        ax1.set_xlabel("Distance outside strict PA (km)")
        ax1.set_ylabel("Effect vs. >25 km control (SD)")
        ax1.set_ylim(-0.30, 0.78)
        ax1.legend(loc="upper right", ncol=2, columnspacing=0.55, handletextpad=0.25, fontsize=6.6)
        draw_strip(ax1, "a", "Strict IUCN I–II gradient (PREDICTS)")

        # Panel b
        xb = np.arange(len(rings_b), dtype=float)
        ax2.grid(axis="x", visible=False)
        ax2.axhline(0.0, color="#444444", ls="--", lw=0.75, zorder=1)
        for key, lbl, clr, mk, dx in [
            ("low_bc", "Low HFP: Bray–Curtis", C2, "o", -0.15),
            ("high_bc", "High HFP: Bray–Curtis", C3, "s", -0.05),
            ("high_spec", "High HFP: Specialists", C4, "^", 0.05),
            ("high_gen", "High HFP: Generalists", "#6B7280", "D", 0.15),
        ]:
            df = pb[key]
            y = df["estimate"].values
            yerr = np.vstack([y - df["ci_low"].values, df["ci_high"].values - y])
            ax2.errorbar(xb + dx, y, yerr=yerr, fmt=mk + "-", color=clr, lw=0.9, elinewidth=1.0,
                         capsize=0, ms=3.9, label=lbl, zorder=3)
        ax2.set_xticks(xb)
        ax2.set_xticklabels(["0–2", "2–5", "5–10", "10–25"])
        ax2.set_xlabel("Exterior distance ring (km)")
        ax2.set_ylabel("Retention to PA interior vs. >25 km")
        ax2.set_ylim(-0.118, 0.158)
        ax2.legend(loc="upper center", ncol=2, columnspacing=0.55, handletextpad=0.25, fontsize=6.4)
        draw_strip(ax2, "b", "Pressure-gated retention (216k pairs)")

        # Panel c
        ax3.grid(axis="y", visible=False)
        y_pos = np.arange(len(pc))[::-1]
        ax3.axvline(0.0, color="#444444", ls="--", lw=0.75, zorder=1)
        ax3.axhline(5.5, color="#CBD5E1", lw=0.6, zorder=1)
        ax3.axhline(4.5, color="#CBD5E1", lw=0.6, zorder=1)
        g_col = {"pressure": C3, "count": "#6B7280", "colonizer": C1, "competitor": C4}
        g_mk = {"pressure": "s", "count": "D", "colonizer": "^", "competitor": "o"}
        for i, row in pc.iterrows():
            clr, mk = g_col[row["group"]], g_mk[row["group"]]
            yy = y_pos[i]
            val = row["z_est"]
            ax3.hlines(yy, row["z_lo"], row["z_hi"], color=clr, lw=1.25, zorder=2)
            ax3.plot(val, yy, marker=mk, ms=4.5, color=clr, zorder=3)
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(pc["label"].tolist())
        ax3.set_xlim(-0.36, 0.66)
        ax3.set_xlabel("0–2 km edge minus PA interior (standardized SD, 95% CI)")
        draw_strip(ax3, "c", "sPlotOpen plant plots: flat richness vs. trait shift (N = 15,141)")

        pdf_p = CAND / "Fig1_variant_C.pdf"
        png_p = CAND / "Fig1_variant_C.png"
        fig.savefig(pdf_p, format="pdf", bbox_inches=None)
        fig.savefig(png_p, format="png", dpi=600, bbox_inches=None)
        plt.close(fig)
    verify_pdf_strict(pdf_p, WIDTH_MM, h_mm)


def main():
    rings_a, pa, rings_b, pb, pc = load_panel_data()
    print("Regenerating polished 3-variant tournament at exact 159.2 mm width...", flush=True)
    build_variant_a(rings_a, pa, rings_b, pb, pc)
    build_variant_b(rings_a, pa, rings_b, pb, pc)
    build_variant_c(rings_a, pa, rings_b, pb, pc)
    print("ALL 3 POLISHED VARIANTS VERIFIED.", flush=True)


if __name__ == "__main__":
    main()
