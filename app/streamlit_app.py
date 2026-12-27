"""CMAM Child Nutrition Retention & Trust Terminal.

Offline-safe 4-tab editorial Streamlit dashboard using Warm Humanitarian Cartography:
  Tab 1: District & Clinic Frailty Triage (offline vector GeoJSON + ranked clinic cards + sparklines)
  Tab 2: Deep Trajectory & Attention Lab (weekly MUAC/WHZ + Bi-GRU attention + MC Dropout fan curves)
  Tab 3: Caregiver Psychology & Mediation Lab (ACME/ADE path diagram + sensitivity + live CHW note scorer)
  Tab 4: Conformal & CVaR Outreach Allocator (live CHW visit + transport voucher portfolio optimizer)
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import DATA_PROCESSED_DIR, DATA_RAW_DIR, SPHERE_CURE_TARGET, SPHERE_DEFAULT_MAX
from src.caregiver_nlp import LiveCaregiverNoteScorer
from src.ml_conformal_triage import optimize_cvar_retention

# ---------------------------------------------------------------------------
# Warm Humanitarian Cartography Design Tokens
# ---------------------------------------------------------------------------
BG_ALABASTER = "#F6F4EF"
PLOT_PAPER = "#FAF8F5"
CARD_WHITE = "#FFFFFF"
BORDER_WARM = "#E5E0D5"
GRID_WARM = "#EAE5DC"

INK_PRIMARY = "#182026"
INK_SECONDARY = "#5A6570"

TERRACOTTA = "#C84B31"
TERRACOTTA_SOFT = "#FDF2EF"
TERRACOTTA_BORDER = "#F2C6BC"

OCHRE = "#D97706"
OCHRE_SOFT = "#FEF7EC"
OCHRE_BORDER = "#F6D9A6"

SAVANNAH_TEAL = "#0F766E"
SAVANNAH_SOFT = "#EEF8F6"
SAVANNAH_BORDER = "#BBE2DC"

BLUE_ACCENT = "#3B82A6"
SLATE = "#475569"

FONT_SERIF = "'Instrument Serif', Georgia, 'Times New Roman', serif"
FONT_SANS = "'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

# Consistent 1.8px inline SVG icons (zero emoji in UI chrome)
_ICON_CLINIC = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#0F766E" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0">'
    '<path d="M3 21h18"/><path d="M5 21V7l7-4 7 4v14"/><path d="M9 12h6"/><path d="M12 9v6"/></svg>'
)
_ICON_ALERT = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#C84B31" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0">'
    '<path d="M12 9v4"/><path d="M12 17h.01"/><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/></svg>'
)


def _inject_css() -> None:
    """Inject editorial CSS tokens, 20px dot-grid texture, and crisp component rules."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            --bg-alabaster: #F6F4EF;
            --bg-sidebar: #EFECE4;
            --card-white: #FFFFFF;
            --border-warm: #E5E0D5;
            --ink-primary: #182026;
            --ink-secondary: #5A6570;
            --terracotta: #C84B31;
            --ochre: #D97706;
            --teal: #0F766E;
            --font-serif: 'Instrument Serif', Georgia, 'Times New Roman', serif;
            --font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
        }

        html, body, [class*="css"], .stApp {
            font-family: var(--font-sans);
            color: var(--ink-primary);
            background-color: var(--bg-alabaster);
            -webkit-font-smoothing: antialiased;
        }
        .stApp {
            background-color: #F6F4EF;
            background-image: radial-gradient(#DCD7CC 1px, transparent 1px);
            background-size: 20px 20px;
        }

        #MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"],
        [data-testid="stToolbarActions"], .stAppDeployButton {
            display: none !important;
            visibility: hidden !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 1.5rem !important;
            pointer-events: none;
        }
        header[data-testid="stHeader"] button,
        [data-testid="collapsedControl"],
        [data-testid="stExpandSidebarButton"] {
            pointer-events: auto !important;
            color: #182026 !important;
            background: rgba(255, 255, 255, 0.94) !important;
            border: 1px solid #E5E0D5 !important;
            border-radius: 8px !important;
        }

        .block-container {
            padding-top: 1.05rem !important;
            padding-bottom: 2.2rem !important;
            padding-left: 1.9rem !important;
            padding-right: 1.9rem !important;
            max-width: 1440px !important;
        }
        ::selection { background: #EEF8F6; color: #0F766E; }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #EFECE4 !important;
            border-right: 1px solid #DCD7CC !important;
        }
        section[data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem !important; }
        .sb-title {
            font-family: var(--font-serif) !important;
            font-size: 1.62rem !important;
            line-height: 1.08 !important;
            color: #182026 !important;
            margin: 0 0 0.45rem 0 !important;
        }
        .sb-copy {
            font-size: 0.79rem;
            line-height: 1.48;
            color: #5A6570;
            margin: 0 0 0.95rem 0;
        }
        .sb-rule {
            border-top: 1px solid #DCD7CC;
            margin: 0.9rem 0;
        }
        .sb-kv {
            display: flex;
            justify-content: space-between;
            font-size: 0.76rem;
            padding: 0.24rem 0;
            border-bottom: 1px solid rgba(220, 215, 204, 0.6);
            color: #5A6570;
        }
        .sb-kv strong {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            color: #182026;
            font-weight: 600;
        }

        /* Editorial page header */
        .masthead {
            background: #FFFFFF;
            border: 1px solid #E5E0D5;
            border-radius: 12px;
            padding: 1.25rem 1.55rem 1.1rem 1.55rem;
            margin-bottom: 0.95rem;
        }
        .masthead h1 {
            font-family: var(--font-serif) !important;
            font-size: 2.3rem !important;
            font-weight: 400 !important;
            line-height: 1.08 !important;
            color: #182026 !important;
            margin: 0 0 0.35rem 0 !important;
            letter-spacing: -0.015em;
        }
        .masthead p {
            font-size: 0.92rem;
            line-height: 1.5;
            color: #5A6570;
            margin: 0;
            max-width: 90ch;
        }
        .ribbon {
            display: flex;
            flex-wrap: wrap;
            gap: 1.5rem;
            margin-top: 0.9rem;
            padding-top: 0.8rem;
            border-top: 1px solid #EAE5DC;
        }
        .ribbon-item {
            display: flex;
            flex-direction: column;
            gap: 0.1rem;
        }
        .ribbon-label {
            font-size: 0.69rem;
            color: #5A6570;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            font-weight: 600;
        }
        .ribbon-val {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: 1.08rem;
            font-weight: 600;
            color: #182026;
        }
        .ribbon-val.risk { color: #C84B31; }
        .ribbon-val.watch { color: #B45309; }
        .ribbon-val.safe { color: #0F766E; }

        /* Surface cards (single level, full border, no side stripe) */
        .panel-card,
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E5E0D5 !important;
            border-radius: 12px !important;
            padding: 1.0rem 1.15rem !important;
            margin-bottom: 0.72rem !important;
            box-shadow: none !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] > div {
            border: none !important;
            background: transparent !important;
            padding: 0 !important;
        }
        .panel-heading {
            font-family: var(--font-serif) !important;
            font-size: 1.38rem !important;
            line-height: 1.15 !important;
            color: #182026 !important;
            margin: 0 0 0.25rem 0 !important;
            font-weight: 400 !important;
        }
        .panel-sub {
            font-size: 0.80rem;
            color: #5A6570;
            margin: 0 0 0.6rem 0;
            line-height: 1.45;
        }

        /* Compact metric strip inside single card */
        .stat-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.8rem;
            margin-bottom: 0.85rem;
        }
        .stat-box {
            background: #FFFFFF;
            border: 1px solid #E5E0D5;
            border-radius: 12px;
            padding: 0.85rem 1.0rem;
        }
        .stat-lbl {
            font-size: 0.72rem;
            color: #5A6570;
            font-weight: 600;
            margin-bottom: 0.2rem;
        }
        .stat-num {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: 1.32rem;
            font-weight: 600;
            color: #182026;
            line-height: 1.2;
        }
        .stat-note {
            font-size: 0.71rem;
            color: #5A6570;
            margin-top: 0.16rem;
        }

        /* Status pills */
        .pill {
            display: inline-block;
            font-size: 0.69rem;
            font-weight: 600;
            padding: 0.16rem 0.52rem;
            border-radius: 999px;
            white-space: nowrap;
            border: 1px solid transparent;
        }
        .pill-risk { background: #FDF2EF; color: #A93822; border-color: #F2C6BC; }
        .pill-watch { background: #FEF7EC; color: #9A4E04; border-color: #F6D9A6; }
        .pill-safe { background: #EEF8F6; color: #0B5E58; border-color: #BBE2DC; }

        /* Horizontal ranked clinic frailty row */
        .clinic-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 0.58rem 0.78rem;
            border-bottom: 1px solid #EAE5DC;
        }
        .clinic-row:last-child { border-bottom: none; }
        .clinic-meta { min-width: 0; flex: 1; }
        .clinic-name {
            font-size: 0.84rem;
            font-weight: 600;
            color: #182026;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .clinic-sub {
            font-size: 0.72rem;
            color: #5A6570;
        }
        .clinic-nums {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: 0.78rem;
            color: #182026;
            text-align: right;
            white-space: nowrap;
        }

        /* Note analyzer result row */
        .bar-wrap { margin: 0.42rem 0; }
        .bar-head {
            display: flex;
            justify-content: space-between;
            font-size: 0.79rem;
            color: #182026;
            margin-bottom: 0.16rem;
        }
        .bar-head span.mono {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            color: #5A6570;
        }
        .bar-track {
            height: 8px;
            background: #EAE5DC;
            border-radius: 999px;
            overflow: hidden;
        }
        .bar-fill { height: 100%; border-radius: 999px; }

        /* Tabs */
        button[data-baseweb="tab"] {
            font-family: var(--font-sans) !important;
            font-size: 0.85rem !important;
            font-weight: 600 !important;
            color: #5A6570 !important;
            padding: 0.58rem 1.05rem !important;
            border-radius: 8px 8px 0 0 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #182026 !important;
            border-bottom: 2px solid #C84B31 !important;
            background: rgba(255, 255, 255, 0.75) !important;
        }
        div[data-testid="stTabs"] > div:first-child {
            border-bottom: 1px solid #DCD7CC !important;
            margin-bottom: 0.85rem !important;
        }

        /* Buttons & inputs */
        .stButton > button {
            background: #FFFFFF !important;
            color: #182026 !important;
            border: 1px solid #D6CFC1 !important;
            border-radius: 8px !important;
            font-size: 0.79rem !important;
            font-weight: 600 !important;
            transition: background 160ms ease, border-color 160ms ease !important;
        }
        .stButton > button:hover {
            border-color: #C84B31 !important;
            background: #FDF2EF !important;
            color: #A93822 !important;
        }
        .stDownloadButton > button {
            background: #0F766E !important;
            color: #FFFFFF !important;
            border: 1px solid #0F766E !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }
        .mono-val {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
        }
        .footer-note {
            margin-top: 1.4rem;
            padding-top: 0.75rem;
            border-top: 1px solid #DCD7CC;
            font-size: 0.74rem;
            color: #5A6570;
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _load_all_artifacts() -> dict[str, Any]:
    summary = json.loads((DATA_PROCESSED_DIR / "pipeline_summary.json").read_text(encoding="utf-8"))
    geojson = json.loads((DATA_PROCESSED_DIR / "districts_cmam.geojson").read_text(encoding="utf-8"))
    district_df = pd.read_csv(DATA_PROCESSED_DIR / "district_summary.csv")
    clinic_df = pd.read_csv(DATA_PROCESSED_DIR / "clinic_frailty_posteriors.csv")
    seasonal_df = pd.read_csv(DATA_RAW_DIR / "cmam_seasonal_wasting.csv")
    frailty_npz = np.load(DATA_PROCESSED_DIR / "clinic_frailty_draws.npz")
    frailty_draws = frailty_npz["frailty_mult_draws"].astype(np.float64)
    hr_df = pd.read_csv(DATA_PROCESSED_DIR / "hazard_ratios_hdi.csv")
    mediation = json.loads((DATA_PROCESSED_DIR / "causal_mediation_summary.json").read_text(encoding="utf-8"))
    cases = json.loads((DATA_PROCESSED_DIR / "deep_trajectory_cases.json").read_text(encoding="utf-8"))
    bench_df = pd.read_csv(DATA_PROCESSED_DIR / "model_benchmark.csv")
    subgroup_df = pd.read_csv(DATA_PROCESSED_DIR / "conformal_subgroup_audit.csv")
    frontier_df = pd.read_csv(DATA_PROCESSED_DIR / "cvar_capacity_frontier.csv")
    nlp_scores = pd.read_csv(DATA_PROCESSED_DIR / "caregiver_nlp_scores.csv.gz")
    children_meta = pd.read_csv(DATA_RAW_DIR / "cmam_children.csv.gz", usecols=["child_idx", "event_type", "country", "far_clinic"])
    return {
        "summary": summary,
        "geojson": geojson,
        "district_df": district_df,
        "clinic_df": clinic_df,
        "seasonal_df": seasonal_df,
        "frailty_draws": frailty_draws,
        "hr_df": hr_df,
        "mediation": mediation,
        "cases": cases,
        "bench_df": bench_df,
        "subgroup_df": subgroup_df,
        "frontier_df": frontier_df,
        "nlp_merged": children_meta.merge(nlp_scores, on=["child_idx", "country"], how="left"),
    }


@st.cache_resource(show_spinner=False)
def _load_live_scorer() -> LiveCaregiverNoteScorer:
    return LiveCaregiverNoteScorer()


def _base_plotly_layout(title: str = "", height: int = 340) -> dict[str, Any]:
    return {
        "title": {"text": title, "font": {"family": FONT_SERIF, "size": 19, "color": INK_PRIMARY}, "x": 0.01, "xanchor": "left"},
        "paper_bgcolor": CARD_WHITE,
        "plot_bgcolor": PLOT_PAPER,
        "font": {"family": FONT_SANS, "size": 11.5, "color": INK_PRIMARY},
        "height": height,
        "margin": {"l": 44, "r": 22, "t": 44, "b": 42},
        "hoverlabel": {"bgcolor": INK_PRIMARY, "font": {"color": "#FFFFFF", "family": FONT_MONO, "size": 11}},
    }


def _hazard_to_hex(val: float, vmin: float, vmax: float) -> str:
    t = float(np.clip((val - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0))
    stops = [
        (0.00, (216, 236, 231)),
        (0.35, (236, 228, 210)),
        (0.65, (241, 196, 123)),
        (0.85, (217, 116, 69)),
        (1.00, (181, 52, 31)),
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            f = (t - t0) / max(t1 - t0, 1e-6)
            r = int(round(c0[0] + f * (c1[0] - c0[0])))
            g = int(round(c0[1] + f * (c1[1] - c0[1])))
            b = int(round(c0[2] + f * (c1[2] - c0[2])))
            return f"#{r:02x}{g:02x}{b:02x}"
    return "#b5341f"


def _build_offline_choropleth(geojson: dict[str, Any], district_df: pd.DataFrame, country_filter: str) -> go.Figure:
    """Two-panel offline vector choropleth via go.Scatter(fill='toself'). Zero CDN tiles."""
    vals = district_df["composite_hazard"].to_numpy(dtype=float)
    vmin, vmax = float(vals.min()) - 0.01, float(vals.max()) + 0.01
    lookup = district_df.set_index("district_id")

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.63, 0.37],
        horizontal_spacing=0.06,
        subplot_titles=("Horn of Africa (11 districts, 33 clinics)", "Southern Malawi (3 districts, 9 clinics)"),
    )
    for feat in geojson["features"]:
        p = feat["properties"]
        did = p["district_id"]
        if did not in lookup.index:
            continue
        r = lookup.loc[did]
        col_idx = 1 if p["region_panel"] == "HORN" else 2
        ring = feat["geometry"]["coordinates"][0]
        lons = [pt[0] for pt in ring]
        lats = [pt[1] for pt in ring]
        haz = float(r["composite_hazard"])
        dimmed = country_filter != "All Countries" and p["country"] != country_filter
        fill_hex = "#E5E0D5" if dimmed else _hazard_to_hex(haz, vmin, vmax)
        opacity = 0.45 if dimmed else 0.96

        hover = (
            f"<b>{html.escape(p['district_name'])}</b> ({p['country']})<br>"
            f"Enrolled: {int(r['enrolled']):,}<br>"
            f"Composite Hazard: {haz*100:.1f}%<br>"
            f"Default Rate: {float(r['default_rate'])*100:.1f}%<br>"
            f"Relapse Rate: {float(r['relapse_rate'])*100:.1f}%<br>"
            f"Cure Rate: {float(r['cure_rate'])*100:.1f}%<br>"
            f"Frailty exp(u_c): {float(r['mean_frailty_mult']):.2f}x<br>"
            f"Status: {r['sphere_status']}"
        )
        fig.add_trace(
            go.Scatter(
                x=lons, y=lats, mode="lines", fill="toself",
                fillcolor=fill_hex, opacity=opacity,
                line={"color": "#FFFFFF", "width": 1.6},
                text=hover, hoverinfo="text", showlegend=False,
            ),
            row=1, col=col_idx,
        )
        short = p["district_name"].split("(")[0].strip()
        short = short.replace("Afar Zone 1", "Afar Z1").replace("Middle Shabelle", "Mid.<br>Shabelle")
        is_dark = (not dimmed) and ((haz - vmin) / max(vmax - vmin, 1e-6) > 0.62)
        t_col = "#FFFFFF" if is_dark else INK_PRIMARY
        fig.add_trace(
            go.Scatter(
                x=[p["centroid_lon"]], y=[p["centroid_lat"]],
                mode="text",
                text=[f"<b>{short}</b><br>{haz*100:.1f}%"],
                textfont={"family": FONT_SANS, "size": 9.8 if col_idx == 1 else 10.2, "color": t_col},
                hoverinfo="skip", showlegend=False,
            ),
            row=1, col=col_idx,
        )

    fig.update_xaxes(range=[33.9, 47.0], showgrid=True, gridcolor=GRID_WARM, ticksuffix="°E", zeroline=False, row=1, col=1)
    fig.update_yaxes(range=[-2.3, 13.0], showgrid=True, gridcolor=GRID_WARM, scaleanchor="x", scaleratio=1, zeroline=False, row=1, col=1)
    fig.update_xaxes(range=[33.8, 36.4], showgrid=True, gridcolor=GRID_WARM, ticksuffix="°E", zeroline=False, row=1, col=2)
    fig.update_yaxes(range=[-17.8, -13.1], showgrid=True, gridcolor=GRID_WARM, scaleanchor="x2", scaleratio=1, zeroline=False, row=1, col=2)
    fig.update_annotations(font={"family": FONT_SANS, "size": 11.5, "color": INK_SECONDARY})

    fig.update_layout(
        paper_bgcolor=CARD_WHITE,
        plot_bgcolor="#F2EFE8",
        height=405,
        margin={"l": 36, "r": 16, "t": 36, "b": 34},
        hoverlabel={"bgcolor": INK_PRIMARY, "font": {"color": "#FFFFFF", "family": FONT_MONO, "size": 11}},
    )
    return fig


def _build_mediation_diagram(med: dict[str, Any]) -> go.Figure:
    """Clean SVG-style Plotly path diagram for Bayesian Causal Mediation."""
    acme_pp = med["acme"]["mean"] * 100.0
    ade_pp = med["ade"]["mean"] * 100.0
    pct_m = med["pct_mediated"]["mean"]

    fig = go.Figure()
    # Connecting directed segments (exact box-edge to box-edge coordinates)
    edges = [
        (0.20, 0.35, 0.40, 0.63, OCHRE, 3.0),      # T top -> M left-bottom
        (0.60, 0.63, 0.80, 0.35, TERRACOTTA, 3.0), # M right-bottom -> Y top
        (0.275, 0.22, 0.725, 0.22, SLATE, 2.4),    # T right edge -> Y left edge direct
    ]
    for x0, y0, x1, y1, col, lw in edges:
        fig.add_annotation(
            x=x1, y=y1, ax=x0, ay=y0,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowsize=1.25, arrowwidth=lw, arrowcolor=col,
        )

    # Nodes
    nodes = [
        (0.14, 0.22, "Travel Distance\n> 10 km (T)", "#FAF8F5", INK_PRIMARY, BORDER_WARM),
        (0.50, 0.76, "Maternal Distress\nScore (M, NLP)", OCHRE_SOFT, "#9A4E04", OCHRE_BORDER),
        (0.86, 0.22, "Default /\nDropout (Y)", TERRACOTTA_SOFT, "#A93822", TERRACOTTA_BORDER),
    ]
    for nx, ny, label, bg, fg, bd in nodes:
        fig.add_shape(
            type="rect", x0=nx - 0.135, x1=nx + 0.135, y0=ny - 0.13, y1=ny + 0.13,
            fillcolor=bg, line={"color": bd, "width": 1.6}, layer="above",
        )
        fig.add_annotation(
            x=nx, y=ny, text=f"<b>{label.replace(chr(10), '<br>')}</b>",
            showarrow=False, font={"family": FONT_SANS, "size": 11.2, "color": fg},
        )

    # Edge labels
    fig.add_annotation(
        x=0.25, y=0.58, text=f"<b>Path a</b><br>+{med['path_a_dist_to_distress']:.3f} score",
        showarrow=False, font={"family": FONT_MONO, "size": 10.2, "color": "#9A4E04"},
        bgcolor=CARD_WHITE, bordercolor=BORDER_WARM, borderpad=4,
    )
    fig.add_annotation(
        x=0.75, y=0.58, text=f"<b>Path b</b><br>log-OR +{med['path_b_distress_to_default_logodds']:.2f}",
        showarrow=False, font={"family": FONT_MONO, "size": 10.2, "color": "#A93822"},
        bgcolor=CARD_WHITE, bordercolor=BORDER_WARM, borderpad=4,
    )
    fig.add_annotation(
        x=0.50, y=0.10,
        text=f"<b>ADE (direct)</b>: +{ade_pp:.2f} pp  |  <b>ACME (via distress)</b>: +{acme_pp:.2f} pp  ({pct_m:.1f}% mediated)",
        showarrow=False, font={"family": FONT_MONO, "size": 10.4, "color": INK_PRIMARY},
        bgcolor=SAVANNAH_SOFT, bordercolor=SAVANNAH_BORDER, borderpad=5,
    )
    fig.update_xaxes(range=[0, 1], visible=False)
    fig.update_yaxes(range=[0, 0.98], visible=False)
    fig.update_layout(
        paper_bgcolor=CARD_WHITE, plot_bgcolor=CARD_WHITE,
        height=295, margin={"l": 6, "r": 6, "t": 12, "b": 6},
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="CMAM Nutrition Retention Terminal",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()
    data = _load_all_artifacts()
    summary = data["summary"]
    cohort = summary["cohort"]
    m1 = summary["module_1_caregiver_nlp"]
    m2 = summary["module_2_deep_trajectory"]
    m3 = summary["module_3_bayesian_frailty"]
    med = data["mediation"]
    m4 = summary["module_4_ml_conformal"]
    cvar_def = summary["module_4_cvar_router"]

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.markdown('<div class="sb-title">CMAM Retention<br>& Trust Terminal</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="sb-copy">Operational decision terminal combining longitudinal deep learning, '
            'Bayesian shared-frailty survival, caregiver distress NLP, and conformal CVaR routing '
            'across 42 East African clinics.</p>',
            unsafe_allow_html=True,
        )
        country_filter = st.selectbox(
            "Filter country view",
            ["All Countries", "Kenya", "Ethiopia", "Somalia", "Malawi"],
            index=0,
        )
        st.markdown('<div class="sb-rule"></div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="sb-kv"><span>Children enrolled</span><strong>{cohort['n_children']:,}</strong></div>
            <div class="sb-kv"><span>Weekly clinic visits</span><strong>{cohort['n_visits']:,}</strong></div>
            <div class="sb-kv"><span>Districts / clinics</span><strong>{cohort['n_districts']} / {cohort['n_clinics']}</strong></div>
            <div class="sb-kv"><span>DHS/WB provenance</span><strong>{summary['baseline_provenance']}</strong></div>
            <div class="sb-kv"><span>Sphere cure target</span><strong>&ge; {int(SPHERE_CURE_TARGET*100)}%</strong></div>
            <div class="sb-kv"><span>Sphere default cap</span><strong>&le; {int(SPHERE_DEFAULT_MAX*100)}%</strong></div>
            <div class="sb-kv"><span>Pipeline runtime</span><strong>{summary['runtime_seconds']:.1f}s CPU</strong></div>
            <div class="sb-kv"><span>Random seed</span><strong>{summary['random_seed']}</strong></div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sb-rule"></div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="sb-copy">Built by Tanveer (B.A. Psychology, SFU; B.S. Data Science, USIU). '
            'Data are synthetic longitudinal cohorts calibrated on live DHS Program and World Bank baselines.</p>',
            unsafe_allow_html=True,
        )

    # ---------------- Masthead ----------------
    st.markdown(
        f"""
        <div class="masthead">
            <h1>CMAM Malnutrition Relapse &amp; Retention Early Warning</h1>
            <p>Longitudinal anthropometric trajectories, bilingual caregiver distress scoring, Bayesian clinic frailty,
            and finite-sample conformal outreach routing across Kenya, Ethiopia, Somalia, and Malawi.</p>
            <div class="ribbon">
                <div class="ribbon-item">
                    <span class="ribbon-label">Cohort Cure Rate</span>
                    <span class="ribbon-val {'safe' if cohort['cure_rate_pct'] >= 75 else 'watch'}">{cohort['cure_rate_pct']:.1f}%</span>
                </div>
                <div class="ribbon-item">
                    <span class="ribbon-label">Default / Relapse</span>
                    <span class="ribbon-val risk">{cohort['default_rate_pct']:.1f}% / {cohort['relapse_rate_pct']:.1f}%</span>
                </div>
                <div class="ribbon-item">
                    <span class="ribbon-label">H=8w Ensemble AUROC</span>
                    <span class="ribbon-val safe">{m4['ensemble_auroc_def_h8']:.3f}</span>
                </div>
                <div class="ribbon-item">
                    <span class="ribbon-label">Clinic Frailty ICC</span>
                    <span class="ribbon-val">{m3['clinic_icc_pct']:.1f}%</span>
                </div>
                <div class="ribbon-item">
                    <span class="ribbon-label">Distress Mediated</span>
                    <span class="ribbon-val watch">{med['pct_mediated']['mean']:.1f}%</span>
                </div>
                <div class="ribbon-item">
                    <span class="ribbon-label">Conformal 90% Cov</span>
                    <span class="ribbon-val safe">{m4['conformal_coverage_90_pct']:.1f}%</span>
                </div>
                <div class="ribbon-item">
                    <span class="ribbon-label">CVaR Lift vs Queue</span>
                    <span class="ribbon-val safe">+{cvar_def['lift_vs_unweighted_pct']:.1f}%</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "District & Clinic Frailty Triage",
        "Deep Trajectory & Attention Lab",
        "Caregiver Psychology & Mediation Lab",
        "Conformal & CVaR Outreach Allocator",
    ])

    # =========================================================================
    # TAB 1: District & Clinic Frailty Triage
    # =========================================================================
    with tab1:
        district_df = data["district_df"]
        clinic_df = data["clinic_df"]
        if country_filter != "All Countries":
            c_view = clinic_df[clinic_df["country"] == country_filter].copy()
            d_view = district_df[district_df["country"] == country_filter].copy()
        else:
            c_view = clinic_df.copy()
            d_view = district_df.copy()

        col_map, col_rank = st.columns([1.48, 1.0], gap="medium")
        with col_map:
            with st.container(border=True):
                st.markdown(
                    '<h2 class="panel-heading">Regional composite hazard map</h2>'
                    '<p class="panel-sub">Offline vector GeoJSON polygons showing weighted default and relapse hazard '
                    'across 14 districts. Hover any district for clinic frailty and Sphere compliance status.</p>',
                    unsafe_allow_html=True,
                )
                st.plotly_chart(_build_offline_choropleth(data["geojson"], district_df, country_filter), use_container_width=True, config={"displayModeBar": False})

            # Seasonal wasting sparklines
            with st.container(border=True):
                st.markdown(
                    '<h2 class="panel-heading">Seasonal GAM wasting trajectories</h2>'
                    '<p class="panel-sub">24-month calibrated Global Acute Malnutrition prevalence (%) tracking lean-season peaks.</p>',
                    unsafe_allow_html=True,
                )
                s_df = data["seasonal_df"]
                if country_filter != "All Countries":
                    s_df = s_df[s_df["country"] == country_filter]
                top_dids = d_view.head(6)["district_id"].tolist()
                palette_sp = [TERRACOTTA, OCHRE, BLUE_ACCENT, SAVANNAH_TEAL, SLATE, "#9A3412"]
                fig_sp = go.Figure()
                for idx_d, did in enumerate(top_dids):
                    sub_s = s_df[s_df["district_id"] == did].sort_values("month")
                    d_name = district_df.loc[district_df["district_id"] == did, "district_name"].iloc[0].split("(")[0].strip()
                    fig_sp.add_trace(
                        go.Scatter(
                            x=sub_s["month"], y=sub_s["gam_prevalence_pct"], mode="lines",
                            name=d_name, line={"color": palette_sp[idx_d % len(palette_sp)], "width": 2.0},
                        )
                    )
                fig_sp.add_hline(y=15.0, line_dash="dash", line_color=TERRACOTTA, line_width=1.1, annotation_text="Emergency GAM 15%", annotation_position="top right", annotation_font={"size": 10, "color": TERRACOTTA})
                fig_sp.update_layout(**_base_plotly_layout("", height=255))
                fig_sp.update_layout(margin={"l": 42, "r": 16, "t": 14, "b": 38}, legend={"orientation": "h", "y": 1.15, "x": 0.0, "font": {"size": 10.5}})
                fig_sp.update_yaxes(title_text="GAM (%)", gridcolor=GRID_WARM)
                fig_sp.update_xaxes(showgrid=False, nticks=8)
                st.plotly_chart(fig_sp, use_container_width=True, config={"displayModeBar": False})

        with col_rank:
            sphere_n = int(c_view["sphere_compliant"].sum())
            rows_html = []
            for _, cr in c_view.head(14).iterrows():
                fm = float(cr["frailty_mult_mean"])
                if cr["sphere_compliant"] == 1:
                    pill = '<span class="pill pill-safe">Sphere Met</span>'
                    icon = _ICON_CLINIC
                elif fm >= 1.25:
                    pill = '<span class="pill pill-risk">High Frailty</span>'
                    icon = _ICON_ALERT
                else:
                    pill = '<span class="pill pill-watch">Watch</span>'
                    icon = _ICON_ALERT
                rows_html.append(
                    f'<div class="clinic-row">'
                    f'{icon}'
                    f'<div class="clinic-meta">'
                    f'<div class="clinic-name">{html.escape(str(cr["clinic_id"]))} &middot; {html.escape(str(cr["clinic_name"]))}</div>'
                    f'<div class="clinic-sub">{html.escape(str(cr["country"]))} &middot; Cure {float(cr["cure_rate"])*100:.1f}% &middot; Def {float(cr["default_rate"])*100:.1f}% &middot; Rel {float(cr["relapse_rate"])*100:.1f}%</div>'
                    f'</div>'
                    f'<div class="clinic-nums">{fm:.2f}x<br><span style="font-size:0.66rem;color:#5A6570">[{float(cr["frailty_mult_hdi_lo"]):.2f}, {float(cr["frailty_mult_hdi_hi"]):.2f}]</span></div>'
                    f'{pill}'
                    f'</div>'
                )
            with st.container(border=True):
                st.markdown(
                    f'<h2 class="panel-heading">Ranked clinic frailty watch list</h2>'
                    f'<p class="panel-sub">Posterior frailty multiplier exp(u_c) with 95% HDI across {len(c_view)} clinics '
                    f'({sphere_n} Sphere compliant). Clinic ICC = {m3["clinic_icc_pct"]:.1f}% (SIR ESS {m3["sir_ess"]:.0f}).</p>'
                    + "".join(rows_html),
                    unsafe_allow_html=True,
                )

            # Hazard ratio forest summary
            with st.container(border=True):
                st.markdown(
                    '<h2 class="panel-heading">Recurrent survival hazard ratios</h2>'
                    '<p class="panel-sub">Discrete-time cloglog model with 95% Highest Density Intervals.</p>',
                    unsafe_allow_html=True,
                )
                hr_df = data["hr_df"].sort_values("hr_mean", ascending=True)
                hr_labels = {
                    "far_clinic": "Far Clinic (>10 km)",
                    "maternal_distress_z": "Maternal Distress (+1 SD)",
                    "rutf_sharing_z": "RUTF Sharing (+1 SD)",
                    "treatment_mistrust_z": "Treatment Mistrust (+1 SD)",
                    "is_sam": "SAM at Admission",
                    "lean_season_z": "Lean Season (+1 SD)",
                    "stockout_z": "Clinic Stockout (+1 SD)",
                    "relapse_episode_flag": "Relapse Episode (Ep. 2)",
                }
                fig_hr = go.Figure()
                fig_hr.add_vline(x=1.0, line_dash="dash", line_color=INK_SECONDARY, line_width=1.0)
                for _, hr in hr_df.iterrows():
                    col = TERRACOTTA if hr["hr_hdi_95_lo"] > 1.0 else (SAVANNAH_TEAL if hr["hr_hdi_95_hi"] < 1.0 else SLATE)
                    lbl = hr_labels.get(hr["covariate"], hr["covariate"])
                    fig_hr.add_trace(
                        go.Scatter(
                            x=[hr["hr_hdi_95_lo"], hr["hr_hdi_95_hi"]], y=[lbl, lbl],
                            mode="lines", line={"color": col, "width": 3.0}, hoverinfo="skip", showlegend=False,
                        )
                    )
                    fig_hr.add_trace(
                        go.Scatter(
                            x=[hr["hr_mean"]], y=[lbl], mode="markers",
                            marker={"color": col, "size": 9},
                            hovertemplate=f"{lbl}: {hr['hr_mean']:.2f} [{hr['hr_hdi_95_lo']:.2f}, {hr['hr_hdi_95_hi']:.2f}]<extra></extra>",
                            showlegend=False,
                        )
                    )
                fig_hr.update_layout(**_base_plotly_layout("", height=255))
                fig_hr.update_layout(margin={"l": 152, "r": 16, "t": 12, "b": 34})
                fig_hr.update_xaxes(title_text="Hazard Ratio (95% HDI)", gridcolor=GRID_WARM)
                fig_hr.update_yaxes(showgrid=False, tickfont={"size": 10.2})
                st.plotly_chart(fig_hr, use_container_width=True, config={"displayModeBar": False})

    # =========================================================================
    # TAB 2: Deep Trajectory & Attention Lab
    # =========================================================================
    with tab2:
        cases = data["cases"]
        if country_filter != "All Countries":
            cases_f = [c for c in cases if c["country"] == country_filter]
            if not cases_f:
                cases_f = cases
        else:
            cases_f = cases

        f_col1, f_col2 = st.columns([1.0, 2.0])
        with f_col1:
            outcome_pick = st.selectbox(
                "Filter outcome trajectory",
                ["All Outcomes", "Default / Dropout", "Post-Discharge Relapse", "Sustained Recovery"],
                index=0,
            )
        filtered = [c for c in cases_f if outcome_pick == "All Outcomes" or c["outcome_label"] == outcome_pick]
        with f_col2:
            opt_labels = [
                f"{c['child_id']}  |  {c['clinic_id']} ({c['country']})  |  {c['outcome_label']}  |  8w Default Risk {c['peak_default_risk_8w']*100:.1f}%"
                for c in filtered
            ]
            chosen_idx = st.selectbox("Select enrolled child case", range(len(filtered)), format_func=lambda i: opt_labels[i], index=0)
        case = filtered[chosen_idx]

        pill_cls = "pill-risk" if case["event_type"] == 1 else ("pill-watch" if case["event_type"] == 2 else "pill-safe")
        st.markdown(
            f"""
            <div class="stat-grid">
                <div class="stat-box">
                    <div class="stat-lbl">Case &amp; Outcome</div>
                    <div class="stat-num">{html.escape(case['child_id'])}</div>
                    <div class="stat-note"><span class="pill {pill_cls}">{html.escape(case['outcome_label'])}</span> &nbsp;Wk {case['event_week']}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-lbl">Clinical Profile</div>
                    <div class="stat-num">{case['muac_mm'][-1]:.0f} mm</div>
                    <div class="stat-note">{'SAM' if case['is_sam'] else 'MAM'} admission &middot; Age {case['age_months']:.0f} mo</div>
                </div>
                <div class="stat-box">
                    <div class="stat-lbl">8-Week Default CIF</div>
                    <div class="stat-num" style="color:{TERRACOTTA}">{case['default_mean'][2]*100:.1f}%</div>
                    <div class="stat-note">90% MC CI [{case['default_q05'][2]*100:.1f}%, {case['default_q95'][2]*100:.1f}%]</div>
                </div>
                <div class="stat-box">
                    <div class="stat-lbl">Barrier Signals (NLP)</div>
                    <div class="stat-num">{case['maternal_distress_score']:.2f} / {case['rutf_sharing_pressure']:.2f}</div>
                    <div class="stat-note">Distress / RUTF sharing &middot; {case['travel_distance_km']:.1f} km</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c_left, c_right = st.columns([1.35, 1.0], gap="medium")
        with c_left:
            with st.container(border=True):
                st.markdown(
                    '<h2 class="panel-heading">Weekly MUAC trajectory &amp; Bi-GRU attention</h2>'
                    '<p class="panel-sub">Top panel plots full weekly MUAC (mm) against SAM and discharge cutoffs. '
                    'Bottom bars show normalized Bahdanau attention weights over the first 4-week landmark window.</p>',
                    unsafe_allow_html=True,
                )
                fig_tr = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.66, 0.34], vertical_spacing=0.08)
                fig_tr.add_hrect(y0=88, y1=115, fillcolor=TERRACOTTA, opacity=0.08, line_width=0, row=1, col=1)
                fig_tr.add_hline(y=125, line_dash="dash", line_color=SAVANNAH_TEAL, line_width=1.3, annotation_text="Discharge 125 mm", annotation_position="top left", row=1, col=1)
                line_col = TERRACOTTA if case["event_type"] == 1 else (OCHRE if case["event_type"] == 2 else SAVANNAH_TEAL)
                fig_tr.add_trace(
                    go.Scatter(
                        x=case["weeks"], y=case["muac_mm"], mode="lines+markers",
                        name="MUAC (mm)", line={"color": line_col, "width": 2.6},
                        marker={"size": 8, "color": line_col},
                        hovertemplate="Week %{x}: %{y:.1f} mm<extra></extra>",
                    ),
                    row=1, col=1,
                )
                fig_tr.add_trace(
                    go.Bar(
                        x=case["weeks"], y=[a * 100 for a in case["attention_weights"]],
                        name="Attention (%)", marker_color=BLUE_ACCENT, opacity=0.85,
                        hovertemplate="Week %{x}: %{y:.1f}% attention<extra></extra>",
                    ),
                    row=2, col=1,
                )
                fig_tr.update_yaxes(title_text="MUAC (mm)", range=[92, 140], gridcolor=GRID_WARM, row=1, col=1)
                fig_tr.update_yaxes(title_text="Attn (%)", gridcolor=GRID_WARM, row=2, col=1)
                fig_tr.update_xaxes(title_text="Program Week", tickmode="array", tickvals=case["weeks"], row=2, col=1)
                fig_tr.update_layout(
                    paper_bgcolor=CARD_WHITE, plot_bgcolor=PLOT_PAPER, height=385,
                    margin={"l": 50, "r": 18, "t": 14, "b": 40}, showlegend=False,
                )
                st.plotly_chart(fig_tr, use_container_width=True, config={"displayModeBar": False})

        with c_right:
            with st.container(border=True):
                st.markdown(
                    f'<h2 class="panel-heading">MC Dropout competing-risks fan</h2>'
                    f'<p class="panel-sub">Posterior predictive mean with 50% and 90% credible bands across '
                    f'T={m2["mc_dropout_passes"]} stochastic passes (H=2, 4, 8 weeks post-stabilization).</p>',
                    unsafe_allow_html=True,
                )
                hs = case["horizons"]
                fig_fan = go.Figure()
                fig_fan.add_trace(go.Scatter(x=hs + hs[::-1], y=[v * 100 for v in case["default_q95"]] + [v * 100 for v in case["default_q05"][::-1]], fill="toself", fillcolor="rgba(200,75,49,0.14)", line={"width": 0}, name="Default 90% CI", hoverinfo="skip"))
                fig_fan.add_trace(go.Scatter(x=hs + hs[::-1], y=[v * 100 for v in case["default_q75"]] + [v * 100 for v in case["default_q25"][::-1]], fill="toself", fillcolor="rgba(200,75,49,0.28)", line={"width": 0}, name="Default 50% CI", hoverinfo="skip"))
                fig_fan.add_trace(go.Scatter(x=hs, y=[v * 100 for v in case["default_mean"]], mode="lines+markers", line={"color": TERRACOTTA, "width": 2.6}, name="Default CIF"))
                fig_fan.add_trace(go.Scatter(x=hs + hs[::-1], y=[v * 100 for v in case["relapse_q95"]] + [v * 100 for v in case["relapse_q05"][::-1]], fill="toself", fillcolor="rgba(217,119,6,0.16)", line={"width": 0}, name="Relapse 90% CI", hoverinfo="skip"))
                fig_fan.add_trace(go.Scatter(x=hs, y=[v * 100 for v in case["relapse_mean"]], mode="lines+markers", line={"color": OCHRE, "width": 2.2}, name="Relapse CIF"))
                fig_fan.update_layout(**_base_plotly_layout("", height=265))
                fig_fan.update_layout(margin={"l": 44, "r": 14, "t": 14, "b": 38}, legend={"orientation": "h", "y": 1.18, "x": 0.0, "font": {"size": 10.0}})
                fig_fan.update_xaxes(title_text="Horizon (weeks)", tickvals=hs, ticktext=[f"H={h}w" for h in hs])
                fig_fan.update_yaxes(title_text="Cum. Incidence (%)", gridcolor=GRID_WARM)
                st.plotly_chart(fig_fan, use_container_width=True, config={"displayModeBar": False})

            with st.container(border=True):
                st.markdown(
                    f'<h2 class="panel-heading">CHW intake field note</h2>'
                    f'<p style="font-size:0.84rem;line-height:1.55;color:{INK_PRIMARY};background:{PLOT_PAPER};'
                    f'border:1px solid {BORDER_WARM};border-radius:8px;padding:0.75rem 0.85rem;margin:0.35rem 0 0.45rem 0">'
                    f'&ldquo;{html.escape(case["chw_note"])}&rdquo;</p>'
                    f'<p class="panel-sub" style="margin:0">Predicted time to default: '
                    f'<span class="mono-val"><b>{case["pred_time_mean"]:.1f} &plusmn; {case["pred_time_std"]:.1f} wk</b></span> '
                    f'&middot; Clinic: <span class="mono-val">{html.escape(case["clinic_id"])}</span></p>',
                    unsafe_allow_html=True,
                )

    # =========================================================================
    # TAB 3: Caregiver Psychology & Mediation Lab
    # =========================================================================
    with tab3:
        m_left, m_right = st.columns([1.22, 1.0], gap="medium")
        with m_left:
            with st.container(border=True):
                st.markdown(
                    f'<h2 class="panel-heading">Bayesian causal mediation pathway</h2>'
                    f'<p class="panel-sub">Imai, Keele &amp; Tingley decomposition (S={med["n_posterior_draws"]} draws) '
                    f'showing how clinic travel distance (&gt;10 km) raises dropout both directly and via maternal distress.</p>',
                    unsafe_allow_html=True,
                )
                st.plotly_chart(_build_mediation_diagram(med), use_container_width=True, config={"displayModeBar": False})
                st.markdown(
                    f"""
                    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.6rem;margin-top:0.35rem">
                        <div style="background:{PLOT_PAPER};border:1px solid {BORDER_WARM};border-radius:8px;padding:0.55rem 0.7rem">
                            <div class="stat-lbl">ACME (Indirect)</div>
                            <div class="mono-val" style="font-size:1.05rem;font-weight:600;color:{TERRACOTTA}">+{med['acme']['mean']*100:.2f} pp</div>
                            <div class="stat-note">[{med['acme']['ci_95_lo']*100:.2f}, {med['acme']['ci_95_hi']*100:.2f}] pp</div>
                        </div>
                        <div style="background:{PLOT_PAPER};border:1px solid {BORDER_WARM};border-radius:8px;padding:0.55rem 0.7rem">
                            <div class="stat-lbl">ADE (Direct)</div>
                            <div class="mono-val" style="font-size:1.05rem;font-weight:600;color:{INK_PRIMARY}">+{med['ade']['mean']*100:.2f} pp</div>
                            <div class="stat-note">[{med['ade']['ci_95_lo']*100:.2f}, {med['ade']['ci_95_hi']*100:.2f}] pp</div>
                        </div>
                        <div style="background:{PLOT_PAPER};border:1px solid {BORDER_WARM};border-radius:8px;padding:0.55rem 0.7rem">
                            <div class="stat-lbl">Share Mediated</div>
                            <div class="mono-val" style="font-size:1.05rem;font-weight:600;color:{SAVANNAH_TEAL}">{med['pct_mediated']['mean']:.1f}%</div>
                            <div class="stat-note">Zero cross &rho;* = {med['rho_sensitivity_zero_crossing']:.2f}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Behavioral barrier comparison by outcome
            nlp_m = data["nlp_merged"]
            if country_filter != "All Countries":
                nlp_m = nlp_m[nlp_m["country"] == country_filter]
            with st.container(border=True):
                st.markdown(
                    '<h2 class="panel-heading">Behavioral barriers by clinical outcome</h2>'
                    '<p class="panel-sub">Cohort mean posterior scores (0 to 1) across 18,000 English and Swahili CHW notes.</p>',
                    unsafe_allow_html=True,
                )
                dims_plot = [
                    ("maternal_distress_score", "Maternal Distress"),
                    ("rutf_sharing_pressure", "RUTF Sharing"),
                    ("travel_fatigue_barrier", "Travel Fatigue"),
                    ("treatment_mistrust_score", "Treatment Mistrust"),
                ]
                fig_bar = go.Figure()
                for ev_code, ev_lbl, col in [
                    (0, "Sustained Recovery", SAVANNAH_TEAL),
                    (1, "Default / Dropout", TERRACOTTA),
                    (2, "Post-Discharge Relapse", OCHRE),
                ]:
                    sub_ev = nlp_m[nlp_m["event_type"] == ev_code]
                    fig_bar.add_trace(
                        go.Bar(
                            name=ev_lbl,
                            x=[d[1] for d in dims_plot],
                            y=[float(sub_ev[d[0]].mean()) for d in dims_plot],
                            marker_color=col,
                        )
                    )
                fig_bar.update_layout(**_base_plotly_layout("", height=250))
                fig_bar.update_layout(barmode="group", margin={"l": 42, "r": 14, "t": 12, "b": 38}, legend={"orientation": "h", "y": 1.16, "x": 0.0, "font": {"size": 10.2}})
                fig_bar.update_yaxes(title_text="Mean Score", range=[0, 0.72], gridcolor=GRID_WARM)
                st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

        with m_right:
            with st.container(border=True):
                st.markdown(
                    f'<h2 class="panel-heading">Live CHW visit note analyzer</h2>'
                    f'<p class="panel-sub">Paste an English or Swahili code-switched note to score all four behavioral barriers '
                    f'with 200-draw Beta-Binomial uncertainty and automated HITL escalation '
                    f'(corpus idiom recall: {m1["ambiguous_idiom_hitl_recall_pct"]:.1f}%).</p>',
                    unsafe_allow_html=True,
                )
                presets = {
                    "Distress + Travel": "Visit intake MUAC 111mm. mama amechoka sana, feels hopeless and cries after sleepless nights caring alone. walked 4 hours on foot, njia imekatika na mafuriko, missed previous session.",
                    "RUTF Sharing": "MUAC 114mm. four younger siblings share Plumpy'Nut sachets at home, chakula hakitoshi kabisa. household food stocks depleted early this week.",
                    "Ambiguous Idiom": "MUAC 116mm. mama anasema nyumbani ni mzito sana leo, roho imelala kidogo, tutarudi siku nzuri.",
                    "High Trust": "Visit intake MUAC 122mm. caregiver calm and engaged, mama ana matumaini. exclusive RUTF feeding confirmed, empty wrappers returned intact.",
                }
                if "live_note_text" not in st.session_state:
                    st.session_state["live_note_text"] = presets["Distress + Travel"]
                preset_items = list(presets.items())
                p_row1 = st.columns(2)
                for pc, (pname, ptxt) in zip(p_row1, preset_items[:2]):
                    if pc.button(pname, use_container_width=True):
                        st.session_state["live_note_text"] = ptxt
                p_row2 = st.columns(2)
                for pc, (pname, ptxt) in zip(p_row2, preset_items[2:]):
                    if pc.button(pname, use_container_width=True):
                        st.session_state["live_note_text"] = ptxt

                note_input = st.text_area("CHW clinical note", key="live_note_text", height=108, label_visibility="collapsed")
                scorer = _load_live_scorer()
                res = scorer.score_note(note_input)

                dim_meta = [
                    ("maternal_distress_score", "Maternal Distress (EPDS cues)", TERRACOTTA),
                    ("rutf_sharing_pressure", "Intra-Household RUTF Sharing", OCHRE),
                    ("travel_fatigue_barrier", "Travel & Wage Fatigue", BLUE_ACCENT),
                    ("treatment_mistrust_score", "Clinic Stigma / Mistrust", "#7C3AED"),
                ]
                bars_html = []
                for key, label, col in dim_meta:
                    sc = res["scores"][key]
                    pct = int(round(sc["mean"] * 100))
                    bars_html.append(
                        f'<div class="bar-wrap">'
                        f'<div class="bar-head"><span>{label}</span>'
                        f'<span class="mono">{sc["mean"]:.2f} [{sc["ci_lo"]:.2f}, {sc["ci_hi"]:.2f}]</span></div>'
                        f'<div class="bar-track"><div class="bar-fill" style="width:{pct}%;background:{col}"></div></div>'
                        f'</div>'
                    )
                st.markdown("".join(bars_html), unsafe_allow_html=True)

                rec = res["recommendation"]
                badge_cls = "pill-watch" if res["hitl_review_flag"] else ("pill-risk" if rec["priority"] == "Urgent" else "pill-safe")
                hitl_txt = "Human Review Required (HITL)" if res["hitl_review_flag"] else f"Priority: {rec['priority']}"
                st.markdown(
                    f"""
                    <div style="margin-top:0.85rem;background:{PLOT_PAPER};border:1px solid {BORDER_WARM};border-radius:10px;padding:0.8rem 0.95rem">
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem">
                            <strong style="font-size:0.82rem;color:{INK_PRIMARY}">{html.escape(rec['primary_driver'])}</strong>
                            <span class="pill {badge_cls}">{html.escape(hitl_txt)}</span>
                        </div>
                        <p style="font-size:0.80rem;line-height:1.48;color:{INK_SECONDARY};margin:0 0 0.45rem 0">{html.escape(rec['action'])}</p>
                        <div style="font-family:{FONT_MONO};font-size:0.72rem;color:{INK_SECONDARY}">
                            Epistemic SD: {res['epistemic_uncertainty']:.4f} &middot; Swahili ratio: {res['swahili_code_switch_ratio']:.2f} &middot; Idiom cue: {res['idiom_cue_score']:.2f}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Sensitivity curve
            sc_df = pd.DataFrame(med["sensitivity_curve"])
            with st.container(border=True):
                st.markdown(
                    '<h2 class="panel-heading">Mediation confounding sensitivity</h2>'
                    '<p class="panel-sub">ACME remains positive until unmeasured correlation reaches '
                    f'<span class="mono-val">&rho;* = {med["rho_sensitivity_zero_crossing"]:.2f}</span>.</p>',
                    unsafe_allow_html=True,
                )
                fig_sn = go.Figure()
                fig_sn.add_hline(y=0.0, line_dash="dash", line_color=INK_SECONDARY, line_width=1.0)
                fig_sn.add_trace(go.Scatter(x=list(sc_df["rho"]) + list(sc_df["rho"][::-1]), y=list(sc_df["ci_hi"] * 100) + list(sc_df["ci_lo"][::-1] * 100), fill="toself", fillcolor="rgba(217,119,6,0.18)", line={"width": 0}, name="95% CI", hoverinfo="skip"))
                fig_sn.add_trace(go.Scatter(x=sc_df["rho"], y=sc_df["acme"] * 100, mode="lines", line={"color": TERRACOTTA, "width": 2.3}, name="ACME (pp)"))
                fig_sn.add_trace(go.Scatter(x=[med["rho_sensitivity_zero_crossing"]], y=[0.0], mode="markers", marker={"color": INK_PRIMARY, "size": 9}, name="Zero cross"))
                fig_sn.update_layout(**_base_plotly_layout("", height=195))
                fig_sn.update_layout(margin={"l": 44, "r": 14, "t": 10, "b": 34}, showlegend=False)
                fig_sn.update_xaxes(title_text="Residual correlation rho", gridcolor=GRID_WARM)
                fig_sn.update_yaxes(title_text="ACME (pp)", gridcolor=GRID_WARM)
                st.plotly_chart(fig_sn, use_container_width=True, config={"displayModeBar": False})

    # =========================================================================
    # TAB 4: Conformal & CVaR Outreach Allocator
    # =========================================================================
    with tab4:
        with st.container(border=True):
            st.markdown(
                '<h2 class="panel-heading">Monthly outreach capacity simulator</h2>'
                '<p class="panel-sub">Tune CHW psychosocial home visits, transport-voucher budget, and tail-risk aversion '
                'to compare Unweighted Clinic Queue, Distance-Only Vouchers, and Conformal-Calibrated Bayesian CVaR_90 routing.</p>',
                unsafe_allow_html=True,
            )
            s1, s2, s3 = st.columns(3, gap="medium")
            with s1:
                cap_chw = st.slider("CHW home-visit capacity / month", min_value=400, max_value=2400, value=1200, step=100)
            with s2:
                bud_usd = st.slider("Transport voucher budget (USD)", min_value=6000, max_value=36000, value=18000, step=1500)
            with s3:
                cvar_w = st.slider("CVaR_90 tail-risk weight (lambda)", min_value=0.0, max_value=0.80, value=0.35, step=0.05)

        alloc_df, sim = optimize_cvar_retention(
            clinic_post_df=data["clinic_df"],
            frailty_mult_draws=data["frailty_draws"],
            chw_visit_capacity=int(cap_chw),
            voucher_budget_usd=float(bud_usd),
            cvar_weight=float(cvar_w),
        )
        s_opt = sim["bayesian_cvar_router"]
        s_eq = sim["unweighted_queue"]
        s_dist = sim["distance_only"]

        st.markdown(
            f"""
            <div class="stat-grid">
                <div class="stat-box">
                    <div class="stat-lbl">Bayesian CVaR Retained</div>
                    <div class="stat-num" style="color:{SAVANNAH_TEAL}">{s_opt['mean_retained']:.1f}</div>
                    <div class="stat-note">95% CI [{s_opt['ci_95_lo']:.0f}, {s_opt['ci_95_hi']:.0f}] children</div>
                </div>
                <div class="stat-box">
                    <div class="stat-lbl">Lift vs. Unweighted Queue</div>
                    <div class="stat-num" style="color:{SAVANNAH_TEAL}">+{sim['lift_vs_unweighted_pct']:.1f}%</div>
                    <div class="stat-note">+{s_opt['mean_retained'] - s_eq['mean_retained']:.1f} children over queue</div>
                </div>
                <div class="stat-box">
                    <div class="stat-lbl">Split Conformal 90% Coverage</div>
                    <div class="stat-num">{m4['conformal_coverage_90_pct']:.2f}%</div>
                    <div class="stat-note">Mean width {m4['conformal_mean_width_90_weeks']:.2f} wk (n={m4['n_test']:,})</div>
                </div>
                <div class="stat-box">
                    <div class="stat-lbl">Clinics Meeting Sphere</div>
                    <div class="stat-num">{sim['projected_sphere_compliant']} / {cohort['n_clinics']}</div>
                    <div class="stat-note">+{sim['clinics_lifted_to_sphere']} lifted from {sim['baseline_sphere_compliant']} baseline</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        g_col1, g_col2 = st.columns([1.15, 1.0], gap="medium")
        with g_col1:
            with st.container(border=True):
                st.markdown(
                    '<h2 class="panel-heading">Policy comparison &amp; capacity frontier</h2>'
                    '<p class="panel-sub">Retained cured children across capacities (lines) with current simulator operating point highlighted.</p>',
                    unsafe_allow_html=True,
                )
                f_df = data["frontier_df"]
                fig_f = go.Figure()
                fig_f.add_trace(go.Scatter(x=list(f_df["chw_visit_capacity"]) + list(f_df["chw_visit_capacity"][::-1]), y=list(f_df["cvar_ci_hi"]) + list(f_df["cvar_ci_lo"][::-1]), fill="toself", fillcolor="rgba(15,118,110,0.14)", line={"width": 0}, name="CVaR 95% CI", hoverinfo="skip"))
                fig_f.add_trace(go.Scatter(x=f_df["chw_visit_capacity"], y=f_df["cvar_retained"], mode="lines+markers", line={"color": SAVANNAH_TEAL, "width": 2.6}, name="Bayesian CVaR Router"))
                fig_f.add_trace(go.Scatter(x=f_df["chw_visit_capacity"], y=f_df["distance_only_retained"], mode="lines+markers", line={"color": OCHRE, "width": 2.0, "dash": "dash"}, name="Distance-Only Vouchers"))
                fig_f.add_trace(go.Scatter(x=f_df["chw_visit_capacity"], y=f_df["unweighted_retained"], mode="lines+markers", line={"color": SLATE, "width": 1.8, "dash": "dot"}, name="Unweighted Queue"))
                fig_f.add_trace(go.Scatter(x=[cap_chw], y=[s_opt["mean_retained"]], mode="markers", marker={"color": TERRACOTTA, "size": 12, "line": {"color": "#FFFFFF", "width": 2}}, name="Current setting"))
                fig_f.update_layout(**_base_plotly_layout("", height=295))
                fig_f.update_layout(margin={"l": 46, "r": 14, "t": 12, "b": 40}, legend={"orientation": "h", "y": 1.16, "x": 0.0, "font": {"size": 10.0}})
                fig_f.update_xaxes(title_text="Monthly CHW Home-Visit Capacity", gridcolor=GRID_WARM)
                fig_f.update_yaxes(title_text="Expected Retained Children", gridcolor=GRID_WARM)
                st.plotly_chart(fig_f, use_container_width=True, config={"displayModeBar": False})

        with g_col2:
            with st.container(border=True):
                st.markdown(
                    '<h2 class="panel-heading">Conformal subgroup coverage parity</h2>'
                    '<p class="panel-sub">Held-out test coverage (%) audited across countries and maternal distress tertiles.</p>',
                    unsafe_allow_html=True,
                )
                sg = data["subgroup_df"].copy()
                fig_sg = go.Figure()
                fig_sg.add_vline(x=90.0, line_dash="dash", line_color=TERRACOTTA, line_width=1.4, annotation_text="90% target", annotation_position="top")
                fig_sg.add_trace(
                    go.Bar(
                        y=sg["subgroup"], x=sg["coverage_90_pct"], orientation="h",
                        marker_color=[SAVANNAH_TEAL if v >= 90.0 else OCHRE for v in sg["coverage_90_pct"]],
                        text=[f"{v:.1f}%" for v in sg["coverage_90_pct"]], textposition="outside",
                        hovertemplate="%{y}: %{x:.2f}% coverage<extra></extra>",
                    )
                )
                fig_sg.update_layout(**_base_plotly_layout("", height=295))
                fig_sg.update_layout(margin={"l": 126, "r": 36, "t": 18, "b": 38}, showlegend=False)
                fig_sg.update_xaxes(range=[80, 99], title_text="Empirical 90% Coverage (%)", gridcolor=GRID_WARM)
                fig_sg.update_yaxes(autorange="reversed", showgrid=False)
                st.plotly_chart(fig_sg, use_container_width=True, config={"displayModeBar": False})

        with st.container(border=True):
            st.markdown(
                '<h2 class="panel-heading">Clinic-level allocation plan</h2>'
                '<p class="panel-sub">Top prioritized clinics under current CHW capacity and voucher budget. '
                'Projected cure rate reflects concave diminishing returns and bundle synergy.</p>',
                unsafe_allow_html=True,
            )
            disp = alloc_df[
                [
                    "clinic_id", "clinic_name", "country", "enrolled", "frailty_mult_mean",
                    "chw_visits_assigned", "vouchers_assigned", "expected_retained_children",
                    "projected_cure_rate", "projected_default_rate", "projected_sphere_compliant",
                ]
            ].copy()
            disp.columns = [
                "Clinic ID", "Clinic Name", "Country", "Enrolled", "Frailty",
                "CHW Visits", "Vouchers", "Retained", "Proj. Cure", "Proj. Default", "Sphere",
            ]
            disp["Proj. Cure"] = (disp["Proj. Cure"] * 100).round(1).astype(str) + "%"
            disp["Proj. Default"] = (disp["Proj. Default"] * 100).round(1).astype(str) + "%"
            disp["Sphere"] = disp["Sphere"].map({1: "Met", 0: "Below"})
            st.dataframe(disp.head(15), use_container_width=True, hide_index=True)
            st.download_button(
                "Download full 42-clinic allocation CSV",
                data=alloc_df.to_csv(index=False).encode("utf-8"),
                file_name=f"cmam_cvar_allocation_chw{cap_chw}_usd{bud_usd}.csv",
                mime="text/csv",
            )

    st.markdown(
        '<div class="footer-note">'
        '<span>CMAM Malnutrition Relapse &amp; Retention Early Warning &middot; Offline Vector Analytics</span>'
        '<span>Research decision-support tool &middot; Not a medical device</span>'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
