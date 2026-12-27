"""Render consistently styled Step 6 map plates directly from GIS deliverables."""
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, SymLogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import rasterio

INK = "#132e39"
MUTED = "#4e6570"
PAPER = "#f5f7f6"
PANEL = "#e2ebe8"
MODEL_NOTE = (
    "Guidance only · model estimates asking prices · nested spatial R² 0.156, RMSE 18,977 TL/m² "
    "· 289 listings with provisional pins"
)
CREDIT = (
    "EPSG:32636 · 30 m grid, 150 m predictors · Sentinel-2, VIIRS, SRTM, ESA WorldCover, JRC GHSL "
    "· © OpenStreetMap contributors, ODbL"
)
NAMES = {
    "konut_1500_e015": "Baseline residential",
    "konut_1500_e020": "Matched residential Emsal",
    "konut_1000_e030": "Compact residential",
}


def _palette(name):
    cmap = matplotlib.colormaps[name].copy()
    cmap.set_bad(PANEL)
    return cmap


def _read(path, bands):
    with rasterio.open(path) as src:
        # Display sampling only. Full-resolution numeric checks and GIS exports
        # always read the native 30 m pixels.
        scale = min(1.0, 1350 / src.height)
        shape = (len(bands), round(src.height * scale), round(src.width * scale))
        return src.read(bands, masked=True, out_shape=shape), tuple(src.bounds)


def _extent(bounds):
    left, bottom, right, top = bounds
    return left, right, bottom, top


def _map(ax, data, bounds, district, cmap, norm):
    image = ax.imshow(data, extent=_extent(bounds), cmap=cmap, norm=norm,
                      interpolation="nearest", origin="upper", zorder=2)
    x0, y0, x1, y1 = bounds
    dx, dy = x1 - x0, y1 - y0
    district.boundary.plot(ax=ax, color="#576d6b", linewidth=.62, zorder=3)
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
    ax.set_facecolor(PAPER)
    ax.set_axis_off()
    # Bar is in UTM metres. Arrow is aligned to grid north.
    bx, by = x0 + dx * .055, y0 + dy * .047
    bar = 10000
    ax.add_line(Line2D([bx, bx + bar], [by, by], linewidth=2.8, color=INK, zorder=5))
    for x in (bx, bx + bar):
        ax.add_line(Line2D([x, x], [by - dy * .003, by + dy * .003], linewidth=1.1, color=INK, zorder=5))
    ax.text(bx, by + dy * .010, "0", ha="center", fontsize=7, color=INK)
    ax.text(bx + bar, by + dy * .010, "10 km", ha="center", fontsize=7, color=INK)
    ax.annotate("N", xy=(.92, .92), xytext=(.92, .985), xycoords="axes fraction",
                ha="center", va="top", fontsize=8, fontweight="bold", color=INK,
                arrowprops={"arrowstyle": "<|-", "color": INK, "lw": .85})
    return image


def _plate(title, subtitle, rows, cols, size):
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False)
    fig.patch.set_facecolor(PAPER)
    fig.subplots_adjust(left=.045, right=.955, top=.825, bottom=.220, wspace=.12, hspace=.22)
    fig.text(.055, .957, title, color=INK, fontsize=24, fontweight="bold", va="top")
    fig.text(.055, .921, subtitle, color=MUTED, fontsize=9, va="top")
    return fig, axes


def _footer(fig, method):
    fig.lines.append(Line2D([.055, .945], [.095, .095], transform=fig.transFigure, color="#adbfba", linewidth=.7))
    for y, text in ((.080, method), (.057, MODEL_NOTE), (.034, CREDIT)):
        fig.text(.055, y, text, fontsize=7.1, color=MUTED, va="center")


def _save(fig, path):
    fig.savefig(path, dpi=240, facecolor=PAPER)
    plt.close(fig)


def _bar(fig, artist, label, ticks, bounds=(.26, .154, .48, .018), extend="both"):
    cax = fig.add_axes(bounds)
    cb = fig.colorbar(artist, cax=cax, orientation="horizontal", ticks=ticks, extend=extend)
    cb.minorticks_off()
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:,.0f}" if abs(x) >= 1 else f"{x:g}"))
    cb.ax.tick_params(labelsize=8, colors=INK, length=2)
    cb.outline.set_visible(False)
    cb.set_label(label, fontsize=8, color=INK, labelpad=3)


def _common_ticks(low, high, proposals):
    return sorted({round(low), round(high), *(v for v in proposals if low < v < high)})


def render(run: Path, metadata, figure_directory=None):
    gis = run / "gis"
    out = figure_directory if figure_directory is not None else run / "figures"
    out.mkdir()
    district = gpd.read_file(gis / "valuation_grid.gpkg", layer="district_boundary")
    config = metadata["configuration"]
    scenarios = config["parcel_profiles"]
    stats = metadata["valid_valuation_stats"]
    lows = [stats[s["id"]]["complete"]["p05"] for s in scenarios]
    highs = [stats[s["id"]]["complete"]["p95"] for s in scenarios]
    lo, hi = min(lows), max(highs)
    asking_norm = LogNorm(lo, hi)
    price_ticks = [v for v in (2000, 4000, 8000, 16000, 32000) if lo < v < hi]
    for s in scenarios:
        ident = s["id"]
        s_label = (
            f"Konut · {s['parcel_area_m2']:,} m² · Emsal {s['emsal']:.2f} · Gabari {s['gabari']} m · {s['title_status']}"
        )
        if ident == config["limited_direct_training_support"]:
            s_label += "  |  LIMITED DIRECT TRAINING SUPPORT"
        data, bounds = _read(gis / f"{ident}_valuation.tif", [1, 2])
        fig, axes = _plate(f"Gölbaşı | {NAMES[ident]}", s_label, 1, 2, (11.2, 8.2))
        for i, label in enumerate(("Complete valuation", "Conservative valuation")):
            artist = _map(axes[0, i], data[i], bounds, district, _palette("viridis"), asking_norm)
            axes[0, i].set_title(label, color=INK, fontsize=12, loc="left", pad=4, fontweight="bold")
        _bar(fig, artist, "Predicted asking price (TL/m²) · common logarithmic colour scale", price_ticks)
        _footer(fig, "Pale in-district cells are masked. Conservative requires full raster coverage and no support flags.")
        _save(fig, out / f"{ident}_asking_price.png")

    for bands, title, filename, common_baseline in (
        ([3, 4], "Scenario-normalized price index", "scenario_price_indexes.png", False),
        ([5, 6], "Price index on a fixed baseline", "fixed_baseline_price_indexes.png", True),
    ):
        fig, axes = _plate(f"Gölbaşı | {title}", "Complete valuation above · Conservative support mask below",
                           2, 3, (13.2, 10.0))
        fixed = stats[config["baseline"]]["complete"]["median"]
        joined = [
            (stats[s["id"]]["complete"]["p05"] * 100 / (fixed if common_baseline else stats[s["id"]]["complete"]["median"]),
             stats[s["id"]]["complete"]["p95"] * 100 / (fixed if common_baseline else stats[s["id"]]["complete"]["median"]))
            for s in scenarios
        ]
        span = max(abs(min(x[0] for x in joined) - 100), abs(max(x[1] for x in joined) - 100))
        norm = TwoSlopeNorm(vmin=max(0, 100 - span), vcenter=100, vmax=100 + span)
        ticks = _common_ticks(norm.vmin, norm.vmax, [50, 100, 150, 250, 350])
        for col, s in enumerate(scenarios):
            data, bounds = _read(gis / f"{s['id']}_valuation.tif", bands)
            for row in range(2):
                artist = _map(axes[row, col], data[row], bounds, district, _palette("RdBu_r"), norm)
            name = NAMES[s["id"]]
            if s["id"] == config["limited_direct_training_support"]:
                name += "\nLimited direct training support"
            axes[0, col].set_title(f"{name}\n{s['zoning']} · {s['parcel_area_m2']:,} m² · Emsal {s['emsal']:.2f}",
                                   fontsize=9.3, loc="center", color=INK, pad=2)
        _bar(fig, artist, "Price index (100 = baseline district median)" if common_baseline
             else "Price index (100 = each scenario's complete district median)", ticks)
        message = f"All panels use the baseline median of {fixed:,.2f} TL/m²." if common_baseline else (
            "Conservative panels retain the complete district denominators.")
        _footer(fig, message + " All profiles use Gabari 6.50 m and Müstakil Tapulu.")
        _save(fig, out / filename)

    data, bounds = _read(gis / "matched_emsal_response.tif", [1, 2, 3, 4])
    fig, axes = _plate("Gölbaşı | Matched Emsal model response",
                       "Konut · 1,500 m² · Gabari 6.50 m · Müstakil Tapulu · Emsal 0.15 → 0.20",
                       2, 2, (11.8, 10.2))
    for col, unit in enumerate(("TL/m²", "%")):
        values = data[col * 2].compressed()
        span = max(1.0, float(np.quantile(np.abs(values), .98)))
        gap = 50 if unit == "TL/m²" else 1
        norm = SymLogNorm(gap, linscale=.7, vmin=-span, vmax=span)
        for row in range(2):
            artist = _map(axes[row, col], data[col * 2 + row], bounds, district, _palette("PRGn"),
                          norm)
            axes[row, col].set_title(f"{'Complete' if row == 0 else 'Conservative'} · {unit}",
                                     fontsize=11, color=INK, loc="left")
        ticks = [-span, -gap, 0, gap, span]
        _bar(fig, artist, f"Matched minus baseline ({unit})", ticks, bounds=(.09 + .50 * col, .154, .31, .018))
    _footer(fig, "Model-input comparison · symmetric logarithmic colours · percentages use the local baseline estimate.")
    _save(fig, out / "matched_emsal_response.png")

    flags, bounds = _read(gis / "support_flags.tif", [1, 2, 3, 4, 5, 7, 8])
    district_mask = flags[0].filled(0) == 1
    eligible = flags[1].filled(0) == 1
    conservative = flags[6].filled(0) == 1
    result = np.ma.array(np.where(conservative, 1, np.where(eligible, 2, 3)), mask=~district_mask)
    fig, axes = _plate("Gölbaşı | Coverage and model support",
                       "Support flags describe training-data coverage and input availability.", 1, 2, (11.2, 8.2))
    coverage_colors = ["#238372", "#d39239", "#9f4053"]
    _map(axes[0, 0], result, bounds, district, ListedColormap(coverage_colors),
         BoundaryNorm([.5, 1.5, 2.5, 3.5], 3))
    combo = ((flags[2].filled(0) == 1).astype(int) + 2 * (flags[3].filled(0) == 1))
    overlap_colors = ["#e2ebe8", "#339b90", "#d39239", "#7666a5"]
    _map(axes[0, 1], np.ma.array(combo, mask=~district_mask), bounds, district,
         ListedColormap(overlap_colors), BoundaryNorm(np.arange(-.5, 4.5), 4))
    for ax, title in zip(axes[0], ["Prediction eligibility", "Spatial training-support flags"]):
        ax.set_title(title, color=INK, fontsize=12, loc="left", fontweight="bold")
    for handles, center in (
        ([Patch(color=color, label=label) for color, label in zip(
            coverage_colors, ("Conservative", "Complete only", "NoData"))], .29),
        ([Patch(color=color, label=label) for color, label in zip(
            overlap_colors, ("Neither", "Range", "Distance", "Both"))], .73),
    ):
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(center, .155), frameon=False,
                   ncol=len(handles), fontsize=7.5)
    _footer(fig, "Range uses observed min/max. Distance uses the sampled-site 95th percentile. OSM and coverage flags are separate GIS bands.")
    _save(fig, out / "coverage_and_training_support.png")
