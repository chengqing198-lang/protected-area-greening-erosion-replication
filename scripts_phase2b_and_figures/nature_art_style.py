"""Shared Nature London Art Department visual styling, pure-vector mapping, and PDF audit helpers.

All figures produced using this module adhere strictly to:
  - Width: 159.20 mm (6.2677165 in = 451.276 pt exact, Nature full double-column width)
  - Font: Genuine Arial TrueType embedded subsets (pdf.fonttype = 42, zero DejaVu fallback)
  - Vector purity: 0 embedded bitmaps (rasterized=False)
  - Typographic hierarchy: lowercase bold 9.0 pt panel letters outside axes, 6.8–7.2 pt axis labels,
    6.0–6.4 pt ticks, italic P and n, true minus (−) and en-dash (–), zero background gridlines.
"""
import os
import sys
from pathlib import Path

import pyarrow.parquet as _pq  # Always import before GDAL on Windows Conda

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
import pyproj
import pymupdf as fitz
from matplotlib.collections import PolyCollection

ROOT = Path(os.environ.get('LINE9_PROJECT_ROOT') or Path(__file__).resolve().parents[1])
P1_RES = ROOT / "results_verified"
P2A_ROOT = ROOT / "phase2a_longitudinal_baci_and_capad"
P2A_RES = P2A_ROOT / "results"
P2A_DATA = P2A_ROOT / "data_processed"
P2B_ROOT = ROOT / "phase2b_global_30x30_risk_atlas"
P2B_RES = P2B_ROOT / "results"
P2B_DATA = P2B_ROOT / "data_processed"
V2_DIR = ROOT / "phase3_nature_manuscript" / "figures_nature_art_v2"
V2_DIR.mkdir(parents=True, exist_ok=True)

NE_LAND_110M = (Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache") / 'phase2b/natural_earth/ne_110m_land/ne_110m_land.shp')
NE_COUNTRIES_50M = (Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache") / 'phase2b/natural_earth/ne_50m_admin_0_countries/ne_50m_admin_0_countries.shp')
CAPAD_SHP = (Path(os.environ.get('LINE9_DATA_CACHE') or Path(__file__).resolve().parents[1] / "data_cache") / 'phase2a/cumming_capad/unpacked/CAPAD2020_buff10cmAEE_env_est.shp')

WIDTH_MM = 159.20
WIDTH_IN = WIDTH_MM / 25.4  # Exact 451.276 pt

# Unified Nature Art Department Editorial Palette (colorblind-safe muted tones)
C_TEAL = "#1B786E"      # Protected interior / verified positive / low-pressure stability
C_GREEN = "#2E8B57"     # Tree cover / canopy / sPlotOpen
C_BLUE = "#2B6CB0"      # Satellite NDVI / PREDICTS / low-HFP contrast
C_CRIMSON = "#B83B2E"   # High-HFP erosion / alien cover / high green-illusion risk
C_DARKRED = "#7A1C24"   # Severe risk / focal annotation
C_AMBER = "#D9822B"     # BioTIME 2.0 / moderate green / cropland frontier / GRIIS invasive
C_PLUM = "#6B4E8E"      # Narrow-range native flora / panel homogenization
C_SLATE = "#64748B"     # Total richness / generalists / neutral control
C_CHARCOAL = "#222222"  # Primary text & axes
C_MUTED = "#555555"     # Secondary annotations
C_LAND = "#E6E8EB"      # Borderless continent fill (Mo 2023 & Wauchope 2022 Nature style)
C_COAST = "#B0B8C1"     # Hairline coastline stroke
C_AOA = "#CBD4DE"       # Outside Area of Applicability

TF_ROBIN = pyproj.Transformer.from_crs(
    pyproj.CRS.from_epsg(4326),
    pyproj.CRS.from_proj4("+proj=robin +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"),
    always_xy=True,
)


def nature_rc(height_mm: float) -> dict:
    """Return strict Nature Art Department Matplotlib rcParams dict."""
    return {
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
        "font.size": 6.8,
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.0,
        "axes.titleweight": "normal",
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "legend.fontsize": 6.0,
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
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
        "lines.linewidth": 1.15,
        "lines.markersize": 3.5,
        "lines.markeredgewidth": 0.65,
        "patch.linewidth": 0.55,
        "errorbar.capsize": 0,
        "path.simplify": False,
    }


def add_panel_label(fig, x: float, y: float, letter: str, subtitle: str = "", dx: float = 0.022):
    """Add authentic Nature lowercase bold panel letter + optional subtle regular subtitle."""
    fig.text(
        x, y, letter, fontsize=9.2, fontweight="bold", color="#000000",
        va="top", ha="left", family="Arial",
    )
    if subtitle:
        fig.text(
            x + dx, y - 0.002, subtitle, fontsize=6.8, fontweight="normal", color="#222222",
            va="top", ha="left", family="Arial",
        )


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
    """Format P-value in Nature italic style (e.g., P = 4.6 x 10^-8, P < 0.001, P = 0.012)."""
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
    """Format signed number using true Unicode minus (−) and plus (+)."""
    if val < 0:
        return f"\u2212{abs(val):.{decimals}f}"
    return f"+{val:.{decimals}f}"


def build_borderless_robinson_land(min_lat: float = -58.0, max_lat: float = 84.0):
    """Build pure-vector Robinson land polygons (no Antarctica below min_lat, Mo 2023 style)."""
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

    # Compute exact projected bounding extents from min_lat..max_lat
    lats_edge = np.linspace(min_lat, max_lat, 120)
    lons_edge = np.linspace(-180.0, 180.0, 120)
    xl, yl = TF_ROBIN.transform(np.full_like(lats_edge, -180.0), lats_edge)
    xr, yr = TF_ROBIN.transform(np.full_like(lats_edge, 180.0), lats_edge)
    _, yt = TF_ROBIN.transform(lons_edge, np.full_like(lons_edge, max_lat))
    _, yb = TF_ROBIN.transform(lons_edge, np.full_like(lons_edge, min_lat))
    bounds = (float(xl.min()), float(xr.max()), float(yb.min()), float(yt.max()))
    return land_polys, bounds


def draw_borderless_world(ax, land_polys, bounds, land_fc=C_LAND, coast_ec=C_COAST, coast_lw=0.22):
    """Draw a clean borderless Mo-2023 / Wauchope-2022 Nature world map (zero box, zero gridlines)."""
    ax.add_collection(
        PolyCollection(
            land_polys, facecolors=land_fc, edgecolors=coast_ec,
            linewidths=coast_lw, zorder=2, rasterized=False,
        )
    )
    xmin, xmax, ymin, ymax = bounds
    ax.set_xlim(xmin * 1.005, xmax * 1.005)
    ax.set_ylim(ymin * 1.01, ymax * 1.01)
    ax.set_aspect("equal")
    ax.axis("off")


def verify_and_render_png(pdf_path: Path, expected_h_mm: float, dpi: int = 300) -> dict:
    """Strictly audit pure-vector PDF dimensions, zero bitmaps, embedded Arial fonts, and render PNG."""
    doc = fitz.open(str(pdf_path))
    assert len(doc) == 1, f"Expected 1 page, got {len(doc)}"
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
    size_mb = pdf_path.stat().st_size / 1e6
    print(
        f"  [NATURE PDF AUDIT] {pdf_path.name}: {w_pt:.3f} x {h_pt:.3f} pt "
        f"({w_mm:.2f} x {h_mm:.2f} mm) | {size_mb:.2f} MB | bitmaps={len(imgs)} | fonts={fonts}",
        flush=True,
    )
    assert abs(w_pt - 451.276) < 0.08, f"Width {w_pt:.3f} pt != 451.276 pt"
    assert abs(h_mm - expected_h_mm) < 0.08, f"Height {h_mm:.2f} mm != {expected_h_mm:.2f} mm"
    assert len(imgs) == 0, f"Found {len(imgs)} embedded bitmap images!"
    assert any("Arial" in f for f in fonts), f"Arial font missing! Found: {fonts}"
    return {
        "file": pdf_path.name,
        "width_pt": round(w_pt, 3),
        "height_pt": round(h_pt, 3),
        "width_mm": round(w_mm, 2),
        "height_mm": round(h_mm, 2),
        "size_mb": round(size_mb, 3),
        "bitmaps": len(imgs),
        "fonts": fonts,
    }
