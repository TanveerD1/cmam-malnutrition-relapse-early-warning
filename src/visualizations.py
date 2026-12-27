"""High-resolution 300-DPI publication figures for README and mastery notebook.

Follows the Warm Humanitarian Cartography palette:
  - Canvas: Warm Alabaster (#F6F4EF)
  - Axes:   Warm Paper (#FFFFFF) with border (#E5E0D5)
  - Ink:    Deep Charcoal (#182026) and Slate (#5A6570)
  - Risk:   Terracotta (#C84B31) for high default/relapse risk
  - Watch:  Ochre (#D97706) for caregiver distress / epistemic uncertainty
  - Safe:   Savannah Teal (#0F766E) for sustained recovery / Sphere compliant
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

from src import ASSETS_DIR, ensure_directories

BG_ALABASTER = "#F6F4EF"
CARD_WHITE = "#FFFFFF"
BORDER_WARM = "#E5E0D5"
GRID_WARM = "#EAE5DC"
INK_PRIMARY = "#182026"
INK_SECONDARY = "#5A6570"
TERRACOTTA = "#C84B31"
OCHRE = "#D97706"
SAVANNAH_TEAL = "#0F766E"
SLATE = "#475569"

HAZARD_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "warm_cmam_hazard",
    ["#D8ECE7", "#ECE4D2", "#F1C47B", "#D97445", "#B5341F"],
)


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_ALABASTER,
            "axes.facecolor": CARD_WHITE,
            "axes.edgecolor": BORDER_WARM,
            "axes.linewidth": 0.9,
            "axes.labelcolor": INK_PRIMARY,
            "axes.titlecolor": INK_PRIMARY,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "text.color": INK_PRIMARY,
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "legend.frameon": True,
            "legend.facecolor": CARD_WHITE,
            "legend.edgecolor": BORDER_WARM,
            "legend.fontsize": 8.0,
            "savefig.facecolor": BG_ALABASTER,
            "savefig.dpi": 300,
        }
    )


def plot_east_africa_cmam_map(
    enriched_geojson: dict[str, Any],
    district_df: pd.DataFrame,
    out_path: Path | None = None,
) -> Path:
    """Two-panel offline vector choropleth of composite Default+Relapse hazard."""
    _apply_style()
    ensure_directories()
    out = out_path or (ASSETS_DIR / "east_africa_cmam_map.png")

    vals_all = district_df["composite_hazard"].to_numpy(dtype=float)
    norm = mcolors.Normalize(vmin=float(vals_all.min()) - 0.01, vmax=float(vals_all.max()) + 0.01)
    lookup = district_df.set_index("district_id")

    fig = plt.figure(figsize=(13.2, 6.2))
    gs = GridSpec(1, 2, width_ratios=[1.65, 1.0], wspace=0.16, left=0.05, right=0.91, top=0.83, bottom=0.10)

    def _draw_panel(ax: plt.Axes, panel_key: str, title: str, xlim: tuple[float, float], ylim: tuple[float, float]) -> PatchCollection:
        ax.set_facecolor("#F2EFE8")
        patches, vals = [], []
        for feat in enriched_geojson["features"]:
            p = feat["properties"]
            if p["region_panel"] != panel_key:
                continue
            ring = np.asarray(feat["geometry"]["coordinates"][0], dtype=float)
            patches.append(mpatches.Polygon(ring, closed=True))
            vals.append(float(lookup.loc[p["district_id"], "composite_hazard"]))

        pc = PatchCollection(patches, cmap=HAZARD_CMAP, norm=norm, edgecolor="#FFFFFF", linewidths=1.5, zorder=2)
        pc.set_array(np.asarray(vals))
        ax.add_collection(pc)

        for feat in enriched_geojson["features"]:
            p = feat["properties"]
            if p["region_panel"] != panel_key:
                continue
            did = p["district_id"]
            lon, lat = float(p["centroid_lon"]), float(p["centroid_lat"])
            haz = float(lookup.loc[did, "composite_hazard"]) * 100.0
            f_mult = float(lookup.loc[did, "mean_frailty_mult"])
            short = p["district_name"].split("(")[0].strip()
            short = short.replace("Afar Zone 1", "Afar Z1").replace("Middle Shabelle", "Mid.\nShabelle")
            sub_txt = f"{haz:.1f}%\n{f_mult:.2f}x" if did in ("ET-AFA", "SO-MSH", "KE-WAJ", "KE-GAR") else f"{haz:.1f}% | {f_mult:.2f}x"
            dark_bg = norm(haz / 100.0) > 0.62
            tc = "#FFFFFF" if dark_bg else INK_PRIMARY
            ax.text(
                lon, lat + 0.14 if panel_key == "HORN" else lat + 0.06,
                short, ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=tc, zorder=4, linespacing=1.02,
            )
            ax.text(
                lon, lat - 0.10 if panel_key == "HORN" else lat - 0.08,
                sub_txt, ha="center", va="top", fontsize=6.0, color=tc, zorder=4, linespacing=1.05,
            )

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=8)
        ax.set_xlabel("Longitude (°E)", fontsize=8.5, color=INK_SECONDARY)
        ax.set_ylabel("Latitude (°N/S)", fontsize=8.5, color=INK_SECONDARY)
        ax.grid(True, color=GRID_WARM, linewidth=0.5, linestyle="--", zorder=1)
        return pc

    ax1 = fig.add_subplot(gs[0, 0])
    pc1 = _draw_panel(ax1, "HORN", "Horn of Africa: Kenya, Ethiopia & Somalia (11 districts, 33 clinics)", (33.8, 47.0), (-2.3, 13.0))
    ax2 = fig.add_subplot(gs[0, 1])
    _draw_panel(ax2, "MALAWI", "Southern Malawi: Shire Valley (3 districts, 9 clinics)", (33.7, 36.5), (-17.8, -13.1))

    cax = fig.add_axes([0.925, 0.18, 0.015, 0.56])
    cbar = fig.colorbar(pc1, cax=cax)
    cbar.set_label("Composite Default + Relapse Hazard", fontsize=8.5, color=INK_PRIMARY)
    cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x*100:.0f}%"))
    cbar.outline.set_edgecolor(BORDER_WARM)

    fig.suptitle(
        "CMAM Default and Post-Discharge Relapse Hazard Across 14 East African Districts",
        fontsize=13.5, fontweight="bold", x=0.05, ha="left", y=0.955,
    )
    fig.text(
        0.05, 0.91,
        "Labels report composite hazard (%) and mean posterior clinic frailty multiplier exp(u_c). Vector polygons rendered offline.",
        fontsize=9.2, color=INK_SECONDARY,
    )
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_caregiver_nlp_drivers(
    children_df: pd.DataFrame,
    nlp_scores_df: pd.DataFrame,
    nlp_metrics: dict[str, Any],
    out_path: Path | None = None,
) -> Path:
    """3-panel diagnostic figure for Module 1 Caregiver Distress NLP."""
    _apply_style()
    ensure_directories()
    out = out_path or (ASSETS_DIR / "caregiver_nlp_drivers.png")

    merged = children_df[["child_idx", "event_type"]].merge(nlp_scores_df, on="child_idx", how="left")
    ev_map = {0: "Sustained Recovery", 1: "Default / Dropout", 2: "Post-Discharge Relapse"}
    merged["outcome"] = merged["event_type"].map(ev_map)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.9), gridspec_kw={"wspace": 0.28, "left": 0.06, "right": 0.97, "top": 0.79, "bottom": 0.16})

    # Panel A: Mean barrier scores by clinical outcome
    dims = [
        ("maternal_distress_score", "Maternal\nDistress"),
        ("rutf_sharing_pressure", "RUTF\nSharing"),
        ("travel_fatigue_barrier", "Travel\nFatigue"),
        ("treatment_mistrust_score", "Treatment\nMistrust"),
    ]
    x = np.arange(len(dims))
    w = 0.25
    colors = [SAVANNAH_TEAL, TERRACOTTA, OCHRE]
    for i, (label, col) in enumerate(zip(["Sustained Recovery", "Default / Dropout", "Post-Discharge Relapse"], colors)):
        sub = merged[merged["outcome"] == label]
        means = [float(sub[d[0]].mean()) for d in dims]
        axes[0].bar(x + (i - 1) * w, means, width=w, color=col, alpha=0.92, label=label, edgecolor="#FFFFFF", linewidth=0.6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([d[1] for d in dims], fontsize=8.3)
    axes[0].set_ylabel("Mean Posterior Barrier Score (0–1)")
    axes[0].set_title("Behavioral Barriers by Outcome", fontsize=10.5, fontweight="bold", loc="left")
    axes[0].set_ylim(0, 0.72)
    axes[0].grid(axis="y", color=GRID_WARM, linewidth=0.6)
    axes[0].legend(loc="upper right", fontsize=7.2)

    # Panel B: Epistemic uncertainty distribution (Clear vs Ambiguous Swahili Idioms)
    clear = nlp_scores_df.loc[nlp_scores_df["is_ambiguous_idiom"] == 0, "epistemic_uncertainty"]
    idiom = nlp_scores_df.loc[nlp_scores_df["is_ambiguous_idiom"] == 1, "epistemic_uncertainty"]
    bins = np.linspace(0.05, 0.24, 30)
    axes[1].hist(clear, bins=bins, density=True, color=SAVANNAH_TEAL, alpha=0.65, label="Direct English/Swahili notes", edgecolor="#FFFFFF", lw=0.4)
    axes[1].hist(idiom, bins=bins, density=True, color=OCHRE, alpha=0.72, label="Ambiguous local idioms", edgecolor="#FFFFFF", lw=0.4)
    thr = float(nlp_metrics["epistemic_unc_threshold"])
    axes[1].axvline(thr, color=TERRACOTTA, linestyle="--", linewidth=1.6, label=f"HITL threshold ({thr:.3f})")
    axes[1].set_xlabel("Beta–Binomial Epistemic SD (200 draws)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Epistemic Uncertainty & HITL Gate", fontsize=10.5, fontweight="bold", loc="left")
    axes[1].grid(axis="y", color=GRID_WARM, linewidth=0.6)
    axes[1].legend(loc="upper left", fontsize=7.1)

    # Panel C: Validation R2 by behavioral dimension
    r2_dict = nlp_metrics["val_r2_by_dimension"]
    labels_c = ["Maternal Distress", "RUTF Sharing", "Travel Fatigue", "Treatment Mistrust"]
    vals_c = [
        r2_dict["maternal_distress_score"],
        r2_dict["rutf_sharing_pressure"],
        r2_dict["travel_fatigue_barrier"],
        r2_dict["treatment_mistrust_score"],
    ]
    y_pos = np.arange(len(labels_c))
    axes[2].barh(y_pos, vals_c, height=0.56, color=[TERRACOTTA, OCHRE, "#3B82A6", SAVANNAH_TEAL], alpha=0.92)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(labels_c, fontsize=8.5)
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, 1.02)
    axes[2].set_xlabel("Held-Out Validation R²")
    axes[2].set_title("CaregiverDistressNet Calibration", fontsize=10.5, fontweight="bold", loc="left")
    axes[2].grid(axis="x", color=GRID_WARM, linewidth=0.6)
    for yp, v in zip(y_pos, vals_c):
        axes[2].text(min(v + 0.02, 0.90), yp, f"{v:.3f}", va="center", fontsize=8.4, fontweight="bold", color=INK_PRIMARY)

    fig.suptitle("Caregiver Distress NLP: Bilingual Behavioral Extraction & Epistemic Safeguard", fontsize=13, fontweight="bold", x=0.06, ha="left", y=0.945)
    fig.text(
        0.06, 0.89,
        f"N = {nlp_metrics['n_notes_scored']:,} CHW notes (English + Swahili) | Mean val R² = {nlp_metrics['mean_val_r2']:.3f} | "
        f"HITL review = {nlp_metrics['hitl_flagged_pct']:.1f}% | Idiom recall = {nlp_metrics['ambiguous_idiom_hitl_recall_pct']:.1f}%",
        fontsize=9.0, color=INK_SECONDARY,
    )
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_deep_trajectory_attention(
    showcase_cases: list[dict[str, Any]],
    deep_metrics: dict[str, Any],
    out_path: Path | None = None,
) -> Path:
    """3-panel diagnostic figure for Module 2 DynamicCMAMNet (Bi-GRU + Attention + MC Dropout)."""
    _apply_style()
    ensure_directories()
    out = out_path or (ASSETS_DIR / "deep_trajectory_attention.png")

    def_case = next(
        (
            c for c in showcase_cases
            if c["event_type"] == 1 and c["is_sam"] == 1 and c["default_mean"][2] > c["relapse_mean"][2] and len(c["weeks"]) >= 5
        ),
        next((c for c in showcase_cases if c["event_type"] == 1 and len(c["weeks"]) >= 5), showcase_cases[0]),
    )
    rec_case = next(
        (c for c in showcase_cases if c["event_type"] == 0 and max(c["muac_mm"]) >= 125.0 and len(c["weeks"]) >= 6),
        next((c for c in showcase_cases if c["event_type"] == 0 and len(c["weeks"]) >= 6), showcase_cases[-1]),
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 5.0), gridspec_kw={"wspace": 0.28, "left": 0.06, "right": 0.97, "top": 0.78, "bottom": 0.16})

    # Panel A: MUAC Trajectory Comparison
    axes[0].axhspan(88, 115, color=TERRACOTTA, alpha=0.08, label="SAM (<115 mm)")
    axes[0].axhline(125, color=SAVANNAH_TEAL, linestyle="--", linewidth=1.2, label="Discharge (125 mm)")
    axes[0].plot(def_case["weeks"], def_case["muac_mm"], marker="o", ms=5, lw=2.2, color=TERRACOTTA, label=f"Default case ({def_case['child_id']})")
    axes[0].plot(rec_case["weeks"], rec_case["muac_mm"], marker="s", ms=4.5, lw=2.2, color=SAVANNAH_TEAL, label=f"Recovery case ({rec_case['child_id']})")
    axes[0].set_xlabel("Program Week")
    axes[0].set_ylabel("MUAC (mm)")
    axes[0].set_ylim(95, 138)
    axes[0].set_title("Weekly MUAC Trajectories", fontsize=10.5, fontweight="bold", loc="left")
    axes[0].grid(True, color=GRID_WARM, linewidth=0.6)
    axes[0].legend(loc="lower right", fontsize=7.0)

    # Panel B: Cohort-Averaged Bi-GRU Temporal Attention Weights (4-week landmark)
    a_def = np.asarray(deep_metrics["mean_attn_default_landmark"])
    a_rec = np.asarray(deep_metrics["mean_attn_recovery_landmark"])
    wks = np.arange(1, len(a_def) + 1)
    axes[1].bar(wks - 0.18, a_def, width=0.35, color=TERRACOTTA, alpha=0.9, label="Eventual Default")
    axes[1].bar(wks + 0.18, a_rec, width=0.35, color=SAVANNAH_TEAL, alpha=0.85, label="Sustained Recovery")
    axes[1].set_xticks(wks)
    axes[1].set_xticklabels([f"W{w}" for w in wks], fontsize=8.5)
    axes[1].set_ylabel("Mean Attention Weight")
    axes[1].set_ylim(0, 1.15)
    axes[1].set_title("Bi-GRU Landmark Attention Profile", fontsize=10.5, fontweight="bold", loc="left")
    axes[1].grid(axis="y", color=GRID_WARM, linewidth=0.6)
    axes[1].legend(loc="upper left", fontsize=7.4)

    # Panel C: MC Dropout (T=30) Risk Fan Curve for High-Risk Default Case
    hs = np.asarray(def_case["horizons"])
    d_m = np.asarray(def_case["default_mean"]) * 100
    d_q05, d_q95 = np.asarray(def_case["default_q05"]) * 100, np.asarray(def_case["default_q95"]) * 100
    d_q25, d_q75 = np.asarray(def_case["default_q25"]) * 100, np.asarray(def_case["default_q75"]) * 100
    r_m = np.asarray(def_case["relapse_mean"]) * 100
    r_q05, r_q95 = np.asarray(def_case["relapse_q05"]) * 100, np.asarray(def_case["relapse_q95"]) * 100

    axes[2].fill_between(hs, d_q05, d_q95, color=TERRACOTTA, alpha=0.14, label="Default 90% MC CI")
    axes[2].fill_between(hs, d_q25, d_q75, color=TERRACOTTA, alpha=0.28, label="Default 50% MC CI")
    axes[2].plot(hs, d_m, marker="o", lw=2.3, color=TERRACOTTA, label="Default mean CIF")
    axes[2].fill_between(hs, r_q05, r_q95, color=OCHRE, alpha=0.16, label="Relapse 90% MC CI")
    axes[2].plot(hs, r_m, marker="s", lw=2.0, color=OCHRE, label="Relapse mean CIF")
    axes[2].set_xticks(hs)
    axes[2].set_xticklabels([f"H={h}w" for h in hs], fontsize=8.5)
    axes[2].set_ylabel("Cumulative Incidence (%)")
    axes[2].set_ylim(0, max(65, float(d_q95.max()) + 12))
    axes[2].set_title(f"MC Dropout Risk Fan ({def_case['child_id']})", fontsize=10.5, fontweight="bold", loc="left")
    axes[2].grid(True, color=GRID_WARM, linewidth=0.6)
    axes[2].legend(loc="upper left", fontsize=6.9)

    fig.suptitle("DynamicCMAMNet: Longitudinal Bi-GRU Attention & Competing-Risks Uncertainty", fontsize=13, fontweight="bold", x=0.06, ha="left", y=0.945)
    fig.text(
        0.06, 0.89,
        f"Test n = {deep_metrics['test_n']:,} | H=8w AUROC Default = {deep_metrics['auroc_default']['h8w']:.3f}, "
        f"Relapse = {deep_metrics['auroc_relapse']['h8w']:.3f} | IBS = {deep_metrics['ibs_combined']:.4f} | T = {deep_metrics['mc_dropout_passes']} MC passes",
        fontsize=9.0, color=INK_SECONDARY,
    )
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_bayesian_frailty_mediation(
    clinic_post_df: pd.DataFrame,
    hr_df: pd.DataFrame,
    mediation: dict[str, Any],
    frailty_stats: dict[str, Any],
    out_path: Path | None = None,
) -> Path:
    """3-panel figure: Hazard Ratio HDIs, Clinic Frailty Rank, and Causal Mediation sensitivity."""
    _apply_style()
    ensure_directories()
    out = out_path or (ASSETS_DIR / "bayesian_frailty_mediation.png")

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.2), gridspec_kw={"wspace": 0.34, "left": 0.11, "right": 0.97, "top": 0.78, "bottom": 0.16})

    # Panel A: Hazard Ratios Forest Plot (95% HDI)
    label_map = {
        "far_clinic": "Far Clinic (>10 km)",
        "maternal_distress_z": "Maternal Distress (+1 SD)",
        "rutf_sharing_z": "RUTF Sharing (+1 SD)",
        "treatment_mistrust_z": "Treatment Mistrust (+1 SD)",
        "is_sam": "SAM at Admission",
        "lean_season_z": "Lean Season (+1 SD)",
        "stockout_z": "Clinic Stockout (+1 SD)",
        "relapse_episode_flag": "Relapse Episode (Ep. 2)",
    }
    hr_s = hr_df.sort_values("hr_mean", ascending=True).reset_index(drop=True)
    y_p = np.arange(len(hr_s))
    axes[0].axvline(1.0, color=INK_SECONDARY, linestyle="--", linewidth=1.1)
    for i, r in hr_s.iterrows():
        col = TERRACOTTA if r["hr_hdi_95_lo"] > 1.0 else (SAVANNAH_TEAL if r["hr_hdi_95_hi"] < 1.0 else SLATE)
        axes[0].plot([r["hr_hdi_95_lo"], r["hr_hdi_95_hi"]], [i, i], color=col, lw=2.3)
        axes[0].scatter([r["hr_mean"]], [i], color=col, s=36, zorder=3)
    axes[0].set_yticks(y_p)
    axes[0].set_yticklabels([label_map.get(c, c) for c in hr_s["covariate"]], fontsize=7.9)
    axes[0].set_xlabel("Hazard Ratio (95% HDI)")
    axes[0].set_title("Shared-Frailty Hazard Ratios", fontsize=10.5, fontweight="bold", loc="left")
    axes[0].grid(axis="x", color=GRID_WARM, linewidth=0.6)

    # Panel B: Top 6 & Bottom 6 Clinic Frailty Multipliers
    top6 = clinic_post_df.head(6)
    bot6 = clinic_post_df.tail(6)
    sub_c = pd.concat([top6, bot6], ignore_index=True)
    yc = np.arange(len(sub_c))
    axes[1].axvline(1.0, color=INK_SECONDARY, linestyle="--", linewidth=1.1, label="Regional average (1.0x)")
    for i, r in sub_c.iterrows():
        col = TERRACOTTA if r["frailty_mult_mean"] > 1.15 else (SAVANNAH_TEAL if r["frailty_mult_mean"] < 0.88 else OCHRE)
        axes[1].plot([r["frailty_mult_hdi_lo"], r["frailty_mult_hdi_hi"]], [i, i], color=col, lw=2.0)
        axes[1].scatter([r["frailty_mult_mean"]], [i], color=col, s=28, zorder=3)
    axes[1].set_yticks(yc)
    axes[1].set_yticklabels(sub_c["clinic_id"], fontsize=7.6)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Posterior Frailty Multiplier exp(u_c)")
    axes[1].set_title("Extreme Clinic Frailties (Top/Bottom 6)", fontsize=10.5, fontweight="bold", loc="left")
    axes[1].grid(axis="x", color=GRID_WARM, linewidth=0.6)

    # Panel C: Causal Mediation rho-Sensitivity Curve
    sc = pd.DataFrame(mediation["sensitivity_curve"])
    axes[2].axhline(0.0, color=INK_SECONDARY, linestyle="--", linewidth=1.0)
    axes[2].axvline(0.0, color=GRID_WARM, linestyle=":", linewidth=1.0)
    axes[2].fill_between(sc["rho"], sc["ci_lo"] * 100, sc["ci_hi"] * 100, color=OCHRE, alpha=0.22, label="95% Credible Band")
    axes[2].plot(sc["rho"], sc["acme"] * 100, color=TERRACOTTA, lw=2.3, label="ACME (pp default risk)")
    rs = float(mediation["rho_sensitivity_zero_crossing"])
    axes[2].scatter([rs], [0.0], color=INK_PRIMARY, s=42, zorder=4, label=f"Zero crossing ρ* = {rs:.2f}")
    axes[2].set_xlabel("Residual Correlation ρ (Unmeasured Confounding)")
    axes[2].set_ylabel("ACME on Default Prob (pct points)")
    axes[2].set_title("Mediation Sensitivity (Dist. → Distress)", fontsize=10.5, fontweight="bold", loc="left")
    axes[2].grid(True, color=GRID_WARM, linewidth=0.6)
    axes[2].legend(loc="upper right", fontsize=7.0)

    fig.suptitle("Bayesian Hierarchical Shared-Frailty Survival & Causal Mediation Analysis", fontsize=13, fontweight="bold", x=0.06, ha="left", y=0.945)
    fig.text(
        0.06, 0.89,
        f"42 clinics, SIR ESS = {frailty_stats['sir_ess']:.1f} | Clinic ICC = {frailty_stats['clinic_icc_pct']:.1f}% | "
        f"ACME = +{mediation['acme']['mean']*100:.2f} pp, ADE = +{mediation['ade']['mean']*100:.2f} pp "
        f"({mediation['pct_mediated']['mean']:.1f}% mediated via maternal distress)",
        fontsize=8.9, color=INK_SECONDARY,
    )
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_conformal_cvar_retention(
    bench_df: pd.DataFrame,
    subgroup_df: pd.DataFrame,
    frontier_df: pd.DataFrame,
    ml_metrics: dict[str, Any],
    out_path: Path | None = None,
) -> Path:
    """3-panel figure: Model AUROC Benchmark, Split Conformal Coverage, CVaR Capacity Frontier."""
    _apply_style()
    ensure_directories()
    out = out_path or (ASSETS_DIR / "conformal_cvar_retention.png")

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 5.0), gridspec_kw={"wspace": 0.30, "left": 0.06, "right": 0.97, "top": 0.78, "bottom": 0.17})

    # Panel A: Default AUROC across horizons
    xh = np.arange(len(bench_df))
    bw = 0.25
    axes[0].bar(xh - bw, bench_df["deep_auroc_default"], width=bw, color=TERRACOTTA, label="DynamicCMAMNet")
    axes[0].bar(xh, bench_df["lgb_auroc_default"], width=bw, color="#3B82A6", label="LightGBM")
    axes[0].bar(xh + bw, bench_df["ensemble_auroc_default"], width=bw, color=SAVANNAH_TEAL, label="Blended Ensemble")
    axes[0].set_xticks(xh)
    axes[0].set_xticklabels([f"H={int(h)}w" for h in bench_df["horizon_weeks"]], fontsize=8.5)
    axes[0].set_ylim(0.60, 1.01)
    axes[0].set_ylabel("Test AUROC (Default / Dropout)")
    axes[0].set_title("Competing-Risks AUROC Benchmark", fontsize=10.5, fontweight="bold", loc="left")
    axes[0].grid(axis="y", color=GRID_WARM, linewidth=0.6)
    axes[0].legend(loc="lower right", fontsize=7.2)

    # Panel B: Split Conformal 90% Subgroup Coverage Audit
    sg = subgroup_df.copy().reset_index(drop=True)
    ys = np.arange(len(sg))
    axes[1].axvline(90.0, color=TERRACOTTA, linestyle="--", linewidth=1.3, label="Nominal 90.0% target")
    cols_sg = [SAVANNAH_TEAL if v >= 90.0 else OCHRE for v in sg["coverage_90_pct"]]
    axes[1].barh(ys, sg["coverage_90_pct"], height=0.58, color=cols_sg, alpha=0.90)
    axes[1].set_yticks(ys)
    axes[1].set_yticklabels(sg["subgroup"], fontsize=8.0)
    axes[1].invert_yaxis()
    axes[1].set_xlim(80, 99)
    axes[1].set_xlabel("Empirical 90% Coverage (%)")
    axes[1].set_title("Split Conformal Subgroup Parity", fontsize=10.5, fontweight="bold", loc="left")
    axes[1].grid(axis="x", color=GRID_WARM, linewidth=0.6)
    for y_i, v in zip(ys, sg["coverage_90_pct"]):
        axes[1].text(v + 0.35, y_i, f"{v:.1f}%", va="center", fontsize=7.8, fontweight="bold")
    axes[1].legend(loc="lower left", fontsize=7.0)

    # Panel C: CVaR_90 Capacity Frontier
    cap = frontier_df["chw_visit_capacity"].to_numpy()
    axes[2].fill_between(cap, frontier_df["cvar_ci_lo"], frontier_df["cvar_ci_hi"], color=SAVANNAH_TEAL, alpha=0.16, label="CVaR_90 95% CI")
    axes[2].plot(cap, frontier_df["cvar_retained"], marker="o", lw=2.3, color=SAVANNAH_TEAL, label="Bayesian CVaR Router")
    axes[2].plot(cap, frontier_df["distance_only_retained"], marker="^", lw=1.8, linestyle="--", color=OCHRE, label="Distance-Only Vouchers")
    axes[2].plot(cap, frontier_df["unweighted_retained"], marker="s", lw=1.8, linestyle=":", color=SLATE, label="Unweighted Clinic Queue")
    axes[2].set_xlabel("Monthly CHW Home-Visit Capacity")
    axes[2].set_ylabel("Expected Retained Children")
    axes[2].set_title("CVaR_90 Outreach Capacity Frontier", fontsize=10.5, fontweight="bold", loc="left")
    axes[2].grid(True, color=GRID_WARM, linewidth=0.6)
    axes[2].legend(loc="upper left", fontsize=7.2)

    fig.suptitle("ML Benchmark, Split Conformal Guarantees & CVaR CHW Outreach Optimization", fontsize=13, fontweight="bold", x=0.06, ha="left", y=0.945)
    fig.text(
        0.06, 0.89,
        f"Test n = {ml_metrics['n_test']:,} | Conformal 90% coverage = {ml_metrics['conformal_coverage_90_pct']:.2f}% "
        f"(mean width = {ml_metrics['conformal_mean_width_90_weeks']:.2f} wk) | Ensemble H=8w AUROC = {ml_metrics['ensemble_auroc_def_h8']:.3f}",
        fontsize=9.0, color=INK_SECONDARY,
    )
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out
