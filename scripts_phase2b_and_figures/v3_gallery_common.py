"""Shared pure-vector utilities, palettes, basemap builders, and objective PDF hygiene verifier
for the 18-figure User Selection Gallery (figure_gallery_user_selection_v3).

Strict rules:
  - Writes ONLY under the configured project root / figure_gallery_user_selection_v3\
  - READ-ONLY access to frozen Phase 1, Phase 2A, Phase 2B data (0 mutations, 0 numerical drift)
  - Exact print width: 159.20 mm (451.276 pt), pdf.fonttype=42, genuine Arial TrueType, 0 bitmaps
  - Objective technical verification ONLY (zero aesthetic scoring, zero winner selection)
"""
import os
import sys
from pathlib import Path

import pyarrow.parquet as _pq  # Import before GDAL on Windows Conda

if os.name == "nt" and (Path(sys.prefix) / "Library/bin/gdal.dll").exists():
    _lib = Path(sys.prefix) / "Library"
    os.environ["PATH"] = str(_lib / "bin") + os.pathsep + os.environ["PATH"]
    os.add_dll_directory(str(_lib / "bin"))
    os.environ["PROJ_DATA"] = str(_lib / "share/proj")
    os.environ["GDAL_DATA"] = str(_lib / "share/gdal")

import geopandas as gpd
import matplotlib as mpl
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import pyproj
import pymupdf as fitz
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.path import Path as MplPath

ROOT = Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1])
P1_RES = ROOT / "results_verified"
P2A_ROOT = ROOT / "phase2a_longitudinal_baci_and_capad"
P2A_RES = P2A_ROOT / "results"
P2A_DATA = P2A_ROOT / "data_processed"
P2B_ROOT = ROOT / "phase2b_global_30x30_risk_atlas"
P2B_RES = P2B_ROOT / "results"
P2B_DATA = P2B_ROOT / "data_processed"

OUT_DIR = ROOT / "figure_gallery_user_selection_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
V2_SRC_DIR = ROOT / "phase3_nature_manuscript" / "figures_nature_art_v2"

NE_LAND_110M = (Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache") / 'phase2b/natural_earth/ne_110m_land/ne_110m_land.shp')
NE_COUNTRIES_50M = (Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache") / 'phase2b/natural_earth/ne_50m_admin_0_countries/ne_50m_admin_0_countries.shp')
CAPAD_SHP = (Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache") / 'phase2a/cumming_capad/unpacked/CAPAD2020_buff10cmAEE_env_est.shp')

WIDTH_MM = 159.20
WIDTH_IN = WIDTH_MM / 25.4  # Exact 451.276 pt

TF_ROBIN = pyproj.Transformer.from_crs(
    pyproj.CRS.from_epsg(4326),
    pyproj.CRS.from_proj4("+proj=robin +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"),
    always_xy=True,
)

# ------------------------------------------------------------------------------
# Three genuinely distinct publication-native palettes (strictly colorblind-safe)
# ------------------------------------------------------------------------------
# Variant A: Nature London Minimalist Editorial (Mo 2023 / Wauchope 2022 / Cumming 2025)
PAL_A = dict(
    teal="#1B786E", green="#2E8B57", blue="#2B6CB0", crimson="#B83B2E",
    darkred="#7A1C24", amber="#D9822B", plum="#6B4E8E", slate="#64748B",
    land="#E8EAED", coast="#B0B8C1", aoa="#CBD4DE",
)

# Variant B: Science / PNAS Quantitative Structural Synthesis (Okabe-Ito deep navy / vermilion / sky / gold)
PAL_B = dict(
    navy="#004488", sky="#3388CC", vermilion="#D55E00", darkorange="#9E3B00",
    teal="#008877", gold="#E69F00", magenta="#AA3377", grey="#666666",
    land="#E2E6EC", ocean="#F4F8FB", coast="#8C99A8", aoa="#C8D2DC",
)

# Variant C: Econometrics & Conservation Classic (Wolf 2021 / Cazalis 2021 / JEEM-MEE slate-navy / burgundy / forest)
PAL_C = dict(
    navy="#1B365D", forest="#2D6A4F", burgundy="#8B1E3F", wine="#5C1028",
    ochre="#B5832A", slate="#5B6770", steel="#4A6FA5", strip="#EFEFF2",
    strip_text="#1A1A1A", land="#ECEEEB", ocean="#F8FAFC", coast="#8E969E", aoa="#CFD5DC",
)


def make_rc(height_mm: float, style: str = "A") -> dict:
    """Return strict Arial pure-vector rcParams tailored to Variant A, B, or C."""
    base = {
        "savefig.format": "pdf",
        "savefig.bbox": None,
        "savefig.pad_inches": 0,
        "savefig.transparent": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
        "figure.figsize": (WIDTH_IN, height_mm / 25.4),
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.use14corefonts": False,
        "text.usetex": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "regular",
        "font.size": 6.7,
        "axes.labelsize": 6.9,
        "axes.titlesize": 6.9,
        "axes.titleweight": "normal",
        "xtick.labelsize": 6.1,
        "ytick.labelsize": 6.1,
        "legend.fontsize": 5.85,
        "text.color": "#111111",
        "axes.edgecolor": "#111111",
        "axes.labelcolor": "#111111",
        "xtick.color": "#111111",
        "ytick.color": "#111111",
        "legend.frameon": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.axisbelow": True,
        "axes.linewidth": 0.55,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "lines.linewidth": 1.15,
        "lines.markersize": 3.5,
        "lines.markeredgewidth": 0.65,
        "patch.linewidth": 0.55,
        "errorbar.capsize": 0,
        "path.simplify": False,
    }
    if style == "B":
        base["axes.linewidth"] = 0.65
        base["xtick.major.width"] = 0.65
        base["ytick.major.width"] = 0.65
    elif style == "C":
        base["axes.edgecolor"] = "#2C333A"
        base["text.color"] = "#1A1E22"
        base["axes.labelcolor"] = "#1A1E22"
        base["xtick.color"] = "#2C333A"
        base["ytick.color"] = "#2C333A"
        base["axes.linewidth"] = 0.60
        base["errorbar.capsize"] = 2.0
    return base


def add_panel_label(fig, x: float, y: float, letter: str, subtitle: str = "", dx: float = 0.022, style: str = "A"):
    """Variant-specific panel headers:
    - A: Nature lowercase bold 'a' + subtle regular subtitle
    - B: Science/PNAS uppercase bold 'A' + concise bold-dark subtitle
    - C: Econometrics classic bold '(a)' or shaded facet strip header (use add_facet_strip for strip panels)
    """
    if style == "B":
        fig.text(x, y, letter.upper(), fontsize=9.2, fontweight="bold", color="#000000", va="top", ha="left")
        if subtitle:
            fig.text(x + dx, y - 0.002, subtitle, fontsize=6.8, fontweight="bold", color="#1A2634", va="top", ha="left")
    elif style == "C":
        fig.text(x, y, f"({letter.lower()})", fontsize=8.4, fontweight="bold", color="#1B365D", va="top", ha="left")
        if subtitle:
            fig.text(x + dx + 0.010, y - 0.001, subtitle, fontsize=6.7, fontweight="normal", color="#1A1E22", va="top", ha="left")
    else:
        fig.text(x, y, letter.lower(), fontsize=9.2, fontweight="bold", color="#000000", va="top", ha="left")
        if subtitle:
            fig.text(x + dx, y - 0.002, subtitle, fontsize=6.8, fontweight="normal", color="#222222", va="top", ha="left")


def add_facet_strip(fig, ax, letter: str, title: str, height_fig: float = 0.022, pad_fig: float = 0.006):
    """Variant C hallmark: clean light-grey faceted strip header (no harsh black border) aligned to axis width."""
    pos = ax.get_position()
    sx, sy, sw = pos.x0, pos.y1 + pad_fig, pos.width
    strip_ax = fig.add_axes([sx, sy, sw, height_fig])
    strip_ax.set_xlim(0, 1); strip_ax.set_ylim(0, 1); strip_ax.axis("off")
    strip_ax.add_patch(
        mpatches.Rectangle((0, 0), 1, 1, facecolor=PAL_C["strip"], edgecolor="none", zorder=1)
    )
    strip_ax.plot([0, 1], [0, 0], color="#C8CED6", lw=0.6, zorder=2)
    strip_ax.text(0.018, 0.50, f"({letter.lower()})  {title}", va="center", ha="left",
                  fontsize=6.4, fontweight="bold", color="#1B365D", zorder=3)


def get_row(df: pd.DataFrame, **conds):
    m = pd.Series(True, index=df.index)
    for k, v in conds.items():
        m &= df[k] == v
    sub = df[m]
    if len(sub) == 0:
        raise ValueError(f"No row matching {conds}")
    return sub.iloc[0]


def p_stars(p: float) -> str:
    if p is None or np.isnan(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return rf"$\it{{P}} = {mant:.1f} \times 10^{{{exp}}}$"
    if p < 0.001:
        return r"$\it{P} < 0.001$"
    if p < 0.05:
        return rf"$\it{{P}} = {p:.3f}$"
    return rf"$\it{{P}} = {p:.2f}$"


def fmt_signed(val: float, decimals: int = 2) -> str:
    if val < 0:
        return f"\u2212{abs(val):.{decimals}f}"
    return f"+{val:.{decimals}f}"


def draw_bezier_ribbon(ax, x0, y0_lo, y0_hi, x1, y1_lo, y1_hi, color, alpha=0.55, zorder=2):
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_lo), (xm, y0_lo), (xm, y1_lo), (x1, y1_lo),
        (x1, y1_hi), (xm, y1_hi), (xm, y0_hi), (x0, y0_hi), (x0, y0_lo),
    ]
    codes = [
        MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY,
    ]
    ax.add_patch(
        mpatches.PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder, rasterized=False)
    )


def build_robinson_basemap(min_lat: float = -58.0, max_lat: float = 84.0):
    """Return land polygons, outer Robinson frame polygon, graticule lines, and bounding box."""
    gdf = gpd.read_file(NE_LAND_110M)
    land_polys = []
    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        geoms = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        for poly in geoms:
            coords = np.asarray(poly.exterior.coords, dtype=np.float64)
            if np.nanmax(coords[:, 1]) < min_lat:
                continue
            lon = np.clip(coords[:, 0], -179.95, 179.95)
            lat = np.clip(coords[:, 1], min_lat, max_lat)
            x, y = TF_ROBIN.transform(lon, lat)
            pts = np.column_stack([x, y])
            if np.all(np.isfinite(pts)):
                land_polys.append(pts)

    lats_e = np.linspace(min_lat, max_lat, 120)
    lons_e = np.linspace(-180.0, 180.0, 120)
    xl, yl = TF_ROBIN.transform(np.full_like(lats_e, -180.0), lats_e)
    xt, yt = TF_ROBIN.transform(lons_e, np.full_like(lons_e, max_lat))
    xr, yr = TF_ROBIN.transform(np.full_like(lats_e, 180.0), lats_e[::-1])
    xb, yb = TF_ROBIN.transform(lons_e[::-1], np.full_like(lons_e, min_lat))
    frame_poly = np.column_stack([np.concatenate([xl, xt, xr, xb]), np.concatenate([yl, yt, yr, yb])])

    grat_lines = []
    for lat_g in [-30, 0, 30, 60]:
        xg, yg = TF_ROBIN.transform(lons_e, np.full_like(lons_e, lat_g))
        grat_lines.append(np.column_stack([xg, yg]))
    for lon_g in [-120, -60, 0, 60, 120]:
        xg, yg = TF_ROBIN.transform(np.full_like(lats_e, lon_g), lats_e)
        grat_lines.append(np.column_stack([xg, yg]))

    bounds = (float(frame_poly[:, 0].min()), float(frame_poly[:, 0].max()),
              float(frame_poly[:, 1].min()), float(frame_poly[:, 1].max()))
    return land_polys, frame_poly, grat_lines, bounds


def draw_robinson_world(ax, land_polys, frame_poly, grat_lines, bounds, framed=False,
                        land_fc="#E8EAED", ocean_fc="#F4F8FB", coast_ec="#A7B0BA", coast_lw=0.20, grat_col="#DCE4EC"):
    if framed:
        ax.add_patch(
            mpatches.Polygon(frame_poly, closed=True, facecolor=ocean_fc, edgecolor="#94A3B3", lw=0.50, zorder=1, rasterized=False)
        )
        ax.add_collection(
            LineCollection(grat_lines, colors=grat_col, linewidths=0.25, linestyles="-", zorder=2, rasterized=False)
        )
    ax.add_collection(
        PolyCollection(land_polys, facecolors=land_fc, edgecolors=coast_ec, linewidths=coast_lw, zorder=3, rasterized=False)
    )
    xmin, xmax, ymin, ymax = bounds
    ax.set_xlim(xmin * 1.008, xmax * 1.008)
    ax.set_ylim(ymin * 1.012, ymax * 1.012)
    ax.set_aspect("equal")
    ax.axis("off")


def verify_and_render(pdf_path: Path, expected_h_mm: float, dpi: int = 300) -> dict:
    """Objective technical hygiene audit ONLY: width=451.276 pt, 0 bitmaps, Arial TTF, 300-DPI PNG."""
    doc = fitz.open(str(pdf_path))
    assert len(doc) == 1
    page = doc[0]
    rect = page.rect
    imgs = page.get_images(full=True)
    fonts = sorted({f[3] for f in page.get_fonts(full=True)})
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    png_path = pdf_path.with_suffix(".png")
    pix.save(str(png_path))
    doc.close()
    w_pt, h_pt = rect.width, rect.height
    w_mm, h_mm = w_pt * 25.4 / 72.0, h_pt * 25.4 / 72.0
    print(
        f"  [AUDIT OK] {pdf_path.name}: {w_pt:.3f}x{h_pt:.3f} pt ({w_mm:.2f}x{h_mm:.2f} mm) | "
        f"{pdf_path.stat().st_size/1e6:.2f} MB | bitmaps={len(imgs)} | Arial={any('Arial' in f for f in fonts)}",
        flush=True,
    )
    assert abs(w_pt - 451.276) < 0.08, f"Width {w_pt} != 451.276 pt"
    assert abs(h_mm - expected_h_mm) < 0.08, f"Height {h_mm} != {expected_h_mm} mm"
    assert len(imgs) == 0, f"Found {len(imgs)} bitmaps!"
    assert any("Arial" in f for f in fonts), f"Missing Arial font: {fonts}"
    return {
        "file": pdf_path.name,
        "png": png_path.name,
        "width_pt": round(w_pt, 3),
        "height_pt": round(h_pt, 3),
        "width_mm": round(w_mm, 2),
        "height_mm": round(h_mm, 2),
        "size_mb": round(pdf_path.stat().st_size / 1e6, 3),
        "bitmaps": len(imgs),
        "fonts": fonts,
    }
