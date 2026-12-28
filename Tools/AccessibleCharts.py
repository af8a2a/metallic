"""Shared WCAG 2.2 accessible Matplotlib plotting and HTML figure helpers.

Centralizes:
- A verified 6-color Okabe-Ito-derived palette meeting WCAG 2.2 SC 1.4.11
  (>= 4.5:1 solid and > 3.7:1 at alpha=0.85 against #f8fafc and #ffffff).
- Deterministic non-color style cycles (markers, line styles, bar hatches)
  for WCAG 2.2 SC 1.4.1 (Technique G111).
- Semantic HTML figure and collapsible data-table rendering for WCAG 2.2
  SC 1.1.1 (Techniques H37, G94, G95, G74, G92, G14).
"""

from __future__ import annotations

import html
from typing import Iterable, Sequence

PALETTE: tuple[str, ...] = (
    "#0072b2",  # Blue (Okabe-Ito)
    "#c2410c",  # Burnt orange (high-contrast Okabe-Ito vermilion/orange)
    "#007f5f",  # Teal green
    "#882255",  # Wine purple
    "#475569",  # Slate gray
    "#991b1b",  # Crimson red
)

MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P")
LINESTYLES: tuple[str, ...] = ("-", "--", "-.", ":")
HATCHES: tuple[str, ...] = ("", "//", "xx", "..")

AXES_FACECOLOR = "#f8fafc"
FIGURE_FACECOLOR = "#ffffff"
TEXT_COLOR = "#17243a"
MUTED_TEXT_COLOR = "#475569"
GRID_COLOR = "#cbd5e1"
EDGE_COLOR = "#17243a"

PASS_COLOR = PALETTE[2]    # #007f5f
FAIL_COLOR = PALETTE[5]    # #991b1b
BUDGET_COLOR = PALETTE[5]  # #991b1b


def hex_to_rgb(color: str) -> tuple[float, float, float]:
    """Convert a #RRGGBB or #RGB hex string into normalized [0, 1] sRGB channels."""
    value = color.strip().lstrip("#")
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    if len(value) != 6:
        raise ValueError(f"Expected 3- or 6-digit hex color, got {color!r}")
    return (
        int(value[0:2], 16) / 255.0,
        int(value[2:4], 16) / 255.0,
        int(value[4:6], 16) / 255.0,
    )


def blend_alpha(fg_hex: str, bg_hex: str, alpha: float) -> tuple[float, float, float]:
    """Alpha-composite a foreground hex color over an opaque background hex color."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"Alpha must be within [0, 1], got {alpha!r}")
    fg = hex_to_rgb(fg_hex)
    bg = hex_to_rgb(bg_hex)
    return tuple(alpha * f + (1.0 - alpha) * b for f, b in zip(fg, bg))


def relative_luminance(rgb: tuple[float, float, float]) -> float:
    """Compute WCAG 2.2 relative luminance from normalized sRGB channels."""
    def _linearize(channel: float) -> float:
        return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4

    r, g, b = (_linearize(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(fg_hex: str, bg_hex: str, alpha: float = 1.0) -> float:
    """Compute WCAG 2.2 contrast ratio between fg_hex (at alpha) and opaque bg_hex."""
    fg_rgb = blend_alpha(fg_hex, bg_hex, alpha)
    bg_rgb = hex_to_rgb(bg_hex)
    l1 = relative_luminance(fg_rgb)
    l2 = relative_luminance(bg_rgb)
    lighter, darker = (l1, l2) if l1 >= l2 else (l2, l1)
    return (lighter + 0.05) / (darker + 0.05)


def verify_palette_contrast(
    palette: Sequence[str] = PALETTE,
    backgrounds: Sequence[str] = (AXES_FACECOLOR, FIGURE_FACECOLOR),
    *,
    min_solid: float = 4.5,
    min_alpha: float = 3.7,
    alpha: float = 0.85,
) -> dict[str, dict[str, dict[str, float]]]:
    """Verify every color meets solid and alpha-composited WCAG contrast thresholds."""
    results: dict[str, dict[str, dict[str, float]]] = {}
    for color in palette:
        results[color] = {}
        for bg in backgrounds:
            solid = contrast_ratio(color, bg, 1.0)
            blended = contrast_ratio(color, bg, alpha)
            results[color][bg] = {"solid": solid, "alpha": blended}
            if solid < min_solid:
                raise ValueError(
                    f"Palette color {color} has solid contrast {solid:.2f}:1 on {bg} (< {min_solid:.2f}:1)"
                )
            if blended < min_alpha:
                raise ValueError(
                    f"Palette color {color} at alpha={alpha} has contrast {blended:.2f}:1 on {bg} (< {min_alpha:.2f}:1)"
                )
    return results


def series_color(index: int) -> str:
    return PALETTE[index % len(PALETTE)]


def series_marker(index: int) -> str:
    return MARKERS[index % len(MARKERS)]


def series_linestyle(index: int) -> str:
    return LINESTYLES[index % len(LINESTYLES)]


def series_hatch(index: int) -> str:
    return HATCHES[index % len(HATCHES)]


def series_style(index: int) -> dict[str, str]:
    """Return a deterministic color + non-color encoding bundle for series index."""
    return {
        "color": series_color(index),
        "marker": series_marker(index),
        "linestyle": series_linestyle(index),
        "hatch": series_hatch(index),
    }


def pass_fail_style(passed: bool) -> dict[str, str]:
    """Return high-contrast color, hatch, edge, and text label for pass/fail bars."""
    if passed:
        return {
            "color": PASS_COLOR,
            "hatch": HATCHES[0],
            "edgecolor": EDGE_COLOR,
            "label": "PASS",
        }
    return {
        "color": FAIL_COLOR,
        "hatch": HATCHES[1],
        "edgecolor": EDGE_COLOR,
        "label": "FAIL",
    }


def apply_accessible_style(plt_module) -> None:
    """Apply consistent high-contrast Matplotlib rcParams."""
    plt_module.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "text.color": TEXT_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "figure.facecolor": FIGURE_FACECOLOR,
        "axes.facecolor": AXES_FACECOLOR,
        "axes.edgecolor": MUTED_TEXT_COLOR,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID_COLOR,
        "grid.alpha": 0.75,
        "savefig.facecolor": FIGURE_FACECOLOR,
    })


def accessible_report_css() -> str:
    """Return shared accessible CSS for report figures, collapsible tables, and print."""
    return (
        "figure{margin:0 0 12px 0}"
        "figcaption,.note{color:#475569;font-size:14px}"
        "details.chart-data{margin:8px 0 24px 0;border:1px solid #cbd5e1;border-radius:6px;padding:8px 12px;background:#f8fafc}"
        "details.chart-data summary{cursor:pointer;font-weight:600;color:#17243a;padding:4px 0}"
        "details.chart-data summary:focus-visible,a:focus-visible{outline:2px solid #0072b2;outline-offset:2px}"
        "details.chart-data table{margin:10px 0 4px 0;background:#ffffff}"
        "table{border-collapse:collapse;font-size:14px;width:100%;margin:16px 0}"
        "thead th{background:#f1f5f9;color:#17243a;font-weight:600}"
        "td,th{text-align:left;border-bottom:1px solid #cbd5e1;padding:8px;vertical-align:top;overflow-wrap:anywhere}"
        "a{color:#005a8d}"
        "@media print{"
        "details.chart-data{border:1px solid #475569;background:#ffffff;break-inside:avoid}"
        "details.chart-data:not([open])::after{content:' (Expand in browser to print full data table)';font-size:12px;color:#475569}"
        "}"
    )


def render_data_table(
    headings: Sequence[str],
    rows: Iterable[Sequence[object]],
    *,
    caption: str | None = None,
) -> str:
    """Render a semantic HTML data table with <thead> and <th scope='col'> headers."""
    if not headings:
        raise ValueError("Accessible data table requires at least one column heading")
    head_cells = "".join(f"<th scope=\"col\">{html.escape(str(h))}</th>" for h in headings)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row)
        body_rows.append(f"<tr>{cells}</tr>")
    if not body_rows:
        body_rows.append(
            f"<tr><td colspan=\"{len(headings)}\">No observations recorded.</td></tr>"
        )
    caption_html = f"<caption>{html.escape(caption)}</caption>" if caption else ""
    return (
        f"<table>{caption_html}"
        f"<thead><tr>{head_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )


def render_accessible_figure(
    src: str,
    alt_text: str,
    caption: str,
    table_headings: Sequence[str],
    table_rows: Iterable[Sequence[object]],
    *,
    summary_label: str | None = None,
) -> str:
    """Render an accessible <figure> paired with a collapsible <details> data table."""
    cleaned_alt = alt_text.strip()
    if not cleaned_alt:
        raise ValueError(f"Figure {src!r} requires non-empty data-driven alt text")
    if cleaned_alt == src.strip():
        raise ValueError(f"Figure {src!r} alt text must not equal the image filename")
    disclosure_label = summary_label or f"View data table for {src}"
    table_html = render_data_table(table_headings, table_rows)
    return (
        "<figure>"
        f"<img src=\"{html.escape(src)}\" alt=\"{html.escape(cleaned_alt)}\">"
        f"<figcaption>{html.escape(caption)}</figcaption>"
        "</figure>"
        "<details class=\"chart-data\">"
        f"<summary>{html.escape(disclosure_label)}</summary>"
        f"{table_html}"
        "</details>"
    )
