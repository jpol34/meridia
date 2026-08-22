from __future__ import annotations

import altair as alt
import streamlit as st

# Restrained, consistent status palette -- reused across every page. Not a decorative theme,
# just enough color/typography consistency that "champion/promoted" vs. "rejected" vs.
# "crashed/error" reads the same way everywhere in the app.
COLOR_CHAMPION = "#2E7D32"  # green -- promoted / current champion
COLOR_NEUTRAL = "#616161"  # gray -- rejected, not promoted
COLOR_WARNING = "#C62828"  # red -- crashed / error / llm_invalid_output
COLOR_ACCENT = "#1565C0"  # blue -- baseline reference lines, secondary emphasis

STATUS_COLOR_DOMAIN = [
    "stage3",
    "rejected_at_stage0",
    "rejected_at_stage1",
    "rejected_at_stage2",
    "rejected_at_stage3",
    "llm_invalid_output",
    "skipped_duplicate",
]
STATUS_COLOR_RANGE = [
    COLOR_CHAMPION,
    COLOR_NEUTRAL,
    COLOR_NEUTRAL,
    COLOR_NEUTRAL,
    COLOR_NEUTRAL,
    COLOR_WARNING,
    COLOR_NEUTRAL,
]


def register_altair_theme() -> None:
    def _theme():
        return {
            "config": {
                "background": "transparent",
                "axis": {
                    "labelFontSize": 11,
                    "titleFontSize": 12,
                    "grid": True,
                    "gridOpacity": 0.15,
                },
                "legend": {"labelFontSize": 11, "titleFontSize": 12},
                "range": {"category": [COLOR_CHAMPION, COLOR_ACCENT, COLOR_WARNING, COLOR_NEUTRAL]},
            }
        }

    alt.themes.register("transitforge", _theme)
    alt.themes.enable("transitforge")


def configure_page(title: str) -> None:
    st.set_page_config(page_title=f"TransitForge — {title}", layout="wide")
    register_altair_theme()


def format_usd(value: float | None) -> str:
    return f"${value:,.2f}" if value is not None else "n/a"


def format_pct(value: float | None) -> str:
    return f"{value * 100:.1f}%" if value is not None else "n/a"


def format_seconds(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value < 120:
        return f"{value:.1f}s"
    return f"{value / 60:.1f}min"


def format_bytes(value: int | None) -> str:
    if not value:
        return "0 B"
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024:
            return f"{value:.0f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"
