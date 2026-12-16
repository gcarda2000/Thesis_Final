"""Shared colour palette for every thesis figure.

One named, harmonious set of colors so the same concept -- CCGT, BESS discharge,
the ID market, a co-located/joint asset, etc. -- always reads as the same color
in every figure across all three notebooks. Import the names you need instead
of hardcoding hex values or picking a new matplotlib colormap in a cell:

    from thesis.palette import NAVY, TEAL, TEAL_LIGHT, TEAL_DARK, GOLD, GOLD_LIGHT, RUST, PLUM, \
        SLATE, GREY, INK, MONTH_COLORS, CMAP_TEAL, CMAP_NAVY, CMAP_GREY, apply_style

Each notebook then builds its own small semantic dict on top of these names
(e.g. ``C = {"ccgt": NAVY, "id": GOLD, ...}``) so the mapping from concept to
color stays visible right where it's used, while the actual color values live
here, once.
"""
from matplotlib.colors import LinearSegmentedColormap

# ── Named colors ─────────────────────────────────────────────────────────────
# One cool-to-warm, muted palette: blue/green for the "physical"/"delivered"
# side of the thesis, gold/rust/plum for market layers and secondary assets,
# grey reserved for neutral/reference elements. Same hex values everywhere.
NAVY       = "#1F4E79"   # CCGT / physical (DA) delivery -- the "anchor" asset
TEAL       = "#2E8B57"   # BESS discharge / Intrinsic hedging / favourable outcomes
TEAL_LIGHT = "#7FC8A9"   # lightest battery-duration shade (1h)
TEAL_DARK  = "#1C5F3F"   # darkest battery-duration shade (4h) / emphasis teal
GOLD       = "#E3A82B"   # ID / intraday market layer (peak)
GOLD_LIGHT = "#F0CF8A"   # ID / intraday market layer, off-peak leg -- muted GOLD,
                         # mirrors how SLATE mutes NAVY for the off-peak physical leg
RUST       = "#C1521F"   # co-located/joint asset, unfavourable outcomes, overlay strategy
PLUM       = "#6A4C93"   # connection headroom, Rolling Extrinsic (simple) hedging
SLATE      = "#A6A6A6"   # standalone / off-peak benchmark (light neutral)
GREY       = "#6E6E6E"   # blocked / neutral / zero-reference (dark neutral)
INK        = "#262626"   # marker outlines, strong annotation text/emphasis

# ── Sequential colormaps, built from the same named colors ─────────────────────
# For heatmaps, in place of matplotlib's stock (and mutually inconsistent)
# "Reds" / "YlGn" / "YlOrRd" / "magma_r" / "RdYlGn" colormaps -- every heatmap
# in the thesis is now a shade of a color that already means something elsewhere.
CMAP_TEAL = LinearSegmentedColormap.from_list("cmap_teal", ["#F3FAF6", TEAL_LIGHT, TEAL_DARK])
CMAP_NAVY = LinearSegmentedColormap.from_list("cmap_navy", ["#EEF3F8", "#7FA8C9", NAVY])
CMAP_GREY = LinearSegmentedColormap.from_list("cmap_grey", ["#F5F5F5", SLATE, GREY])

# 12 discrete month colors (Jan -> Dec): a cool-to-warm year cycle interpolated
# NAVY -> TEAL -> GOLD -> RUST, in place of a stock rainbow colormap.
_MONTH_CMAP = LinearSegmentedColormap.from_list("month_cmap", [NAVY, TEAL, GOLD, RUST])
MONTH_COLORS = [_MONTH_CMAP(i / 11) for i in range(12)]


def apply_style(plt):
    """Axis lines kept, no box: left/bottom spines on, top/right spines off."""
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.spines.left"] = True
    plt.rcParams["axes.spines.bottom"] = True
