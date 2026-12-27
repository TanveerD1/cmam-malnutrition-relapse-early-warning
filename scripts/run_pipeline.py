"""One-command end-to-end pipeline orchestrator for CMAM Relapse Early Warning.

Runs all four modeling modules, generates 300-DPI publication figures, checks key
statistical invariants, and writes data/processed/pipeline_summary.json.

Usage:
    python scripts/run_pipeline.py --offline
    python scripts/run_pipeline.py          # attempts live DHS/World Bank API fetch first
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Pin thread counts before importing BLAS/OpenMP/PyTorch libraries to avoid spin-wait overhead
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import torch

torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import DATA_PROCESSED_DIR, RANDOM_SEED, ensure_directories
from src.bayesian_frailty_survival import (
    aggregate_district_geo,
    fit_bayesian_causal_mediation,
    fit_bayesian_shared_frailty,
)
from src.caregiver_nlp import train_and_score_caregiver_nlp
from src.data_loader import load_raw_cmam_data
from src.deep_joint_trajectory import train_and_evaluate_deep_trajectory
from src.ml_conformal_triage import build_capacity_frontier, run_lightgbm_and_conformal
from src.visualizations import (
    plot_bayesian_frailty_mediation,
    plot_caregiver_nlp_drivers,
    plot_conformal_cvar_retention,
    plot_deep_trajectory_attention,
    plot_east_africa_cmam_map,
)


def run_pipeline(offline: bool = True) -> dict[str, Any]:
    ensure_directories()
    t0 = time.perf_counter()
    timings: dict[str, float] = {}

    print("[1/6] Loading DHS/UNICEF baselines and 18,000-child CMAM longitudinal cohort...")
    ts = time.perf_counter()
    children_df, visits_df, clinics_df, seasonal_df, geojson, baselines = load_raw_cmam_data(offline=offline)
    timings["data_loader_s"] = round(time.perf_counter() - ts, 2)
    print(f"      -> {len(children_df):,} children | {len(visits_df):,} weekly visits | {len(clinics_df)} clinics | provenance={baselines['provenance']} ({timings['data_loader_s']:.2f}s)")

    print("[2/6] Running Module 1: Caregiver Distress NLP (English + Swahili + 200-draw Beta-Binomial)...")
    ts = time.perf_counter()
    nlp_scores_df, nlp_embeddings, nlp_metrics = train_and_score_caregiver_nlp(children_df, seed=RANDOM_SEED)
    timings["module_1_nlp_s"] = round(time.perf_counter() - ts, 2)
    print(f"      -> Mean val R2={nlp_metrics['mean_val_r2']:.3f} | HITL={nlp_metrics['hitl_flagged_pct']:.1f}% | Idiom recall={nlp_metrics['ambiguous_idiom_hitl_recall_pct']:.1f}% ({timings['module_1_nlp_s']:.2f}s)")

    print("[3/6] Running Module 2: PyTorch DynamicCMAMNet (Bi-GRU + Attention + MC Dropout T=30)...")
    ts = time.perf_counter()
    deep_cal_df, deep_test_df, splits, deep_metrics = train_and_evaluate_deep_trajectory(
        children_df, visits_df, nlp_embeddings, nlp_scores_df, epochs=12, batch_size=512, mc_passes=30, seed=RANDOM_SEED
    )
    timings["module_2_deep_s"] = round(time.perf_counter() - ts, 2)
    print(
        f"      -> H=8w AUROC Default={deep_metrics['auroc_default']['h8w']:.3f}, "
        f"Relapse={deep_metrics['auroc_relapse']['h8w']:.3f} | IBS={deep_metrics['ibs_combined']:.4f} ({timings['module_2_deep_s']:.2f}s)"
    )

    print("[4/6] Running Module 3: Bayesian Shared-Frailty Survival (SIR 400) & Causal Mediation...")
    ts = time.perf_counter()
    clinic_post_df, hr_df, frailty_draws, frailty_stats = fit_bayesian_shared_frailty(
        children_df, clinics_df, nlp_scores_df, n_candidates=800, n_draws=400, seed=RANDOM_SEED
    )
    mediation = fit_bayesian_causal_mediation(children_df, nlp_scores_df, n_draws=400, seed=RANDOM_SEED)
    district_df, enriched_geojson = aggregate_district_geo(children_df, clinic_post_df, nlp_scores_df, geojson)
    timings["module_3_bayesian_s"] = round(time.perf_counter() - ts, 2)
    print(
        f"      -> SIR ESS={frailty_stats['sir_ess']:.1f} | Clinic ICC={frailty_stats['clinic_icc_pct']:.1f}% | "
        f"Mediated={mediation['pct_mediated']['mean']:.1f}% (ACME=+{mediation['acme']['mean']*100:.2f} pp) ({timings['module_3_bayesian_s']:.2f}s)"
    )

    print("[5/6] Running Module 4: LightGBM Benchmark, Split Conformal Prediction & CVaR_90 Router...")
    ts = time.perf_counter()
    bench_df, conf_df, subgroup_df, ml_metrics = run_lightgbm_and_conformal(
        children_df, visits_df, nlp_scores_df, nlp_embeddings, splits, deep_cal_df, deep_test_df, seed=RANDOM_SEED
    )
    alloc_df, frontier_df, cvar_summary = build_capacity_frontier(clinic_post_df, frailty_draws)
    timings["module_4_ml_cvar_s"] = round(time.perf_counter() - ts, 2)
    print(
        f"      -> Conformal 90% cov={ml_metrics['conformal_coverage_90_pct']:.2f}% (width={ml_metrics['conformal_mean_width_90_weeks']:.2f} wk) | "
        f"CVaR retained={cvar_summary['bayesian_cvar_router']['mean_retained']:.1f} vs unweighted={cvar_summary['unweighted_queue']['mean_retained']:.1f} "
        f"({cvar_summary['lift_vs_unweighted_pct']:+.1f}%) ({timings['module_4_ml_cvar_s']:.2f}s)"
    )

    print("[6/6] Rendering 300-DPI Warm Humanitarian Cartography publication figures...")
    ts = time.perf_counter()
    showcase_cases = json.loads((DATA_PROCESSED_DIR / "deep_trajectory_cases.json").read_text(encoding="utf-8"))
    plot_east_africa_cmam_map(enriched_geojson, district_df)
    plot_caregiver_nlp_drivers(children_df, nlp_scores_df, nlp_metrics)
    plot_deep_trajectory_attention(showcase_cases, deep_metrics)
    plot_bayesian_frailty_mediation(clinic_post_df, hr_df, mediation, frailty_stats)
    plot_conformal_cvar_retention(bench_df, subgroup_df, frontier_df, ml_metrics)
    timings["visualizations_s"] = round(time.perf_counter() - ts, 2)

    total_s = round(time.perf_counter() - t0, 2)
    timings["total_s"] = total_s

    # Statistical sanity assertions
    assert ml_metrics["conformal_coverage_90_pct"] >= 90.0, f"Conformal 90% coverage {ml_metrics['conformal_coverage_90_pct']} < 90%"
    assert frailty_stats["sir_ess"] > 100.0, f"SIR ESS {frailty_stats['sir_ess']} <= 100"
    assert mediation["acme"]["mean"] > 0.0, "Causal mediation ACME must be positive"
    assert cvar_summary["bayesian_cvar_router"]["mean_retained"] > cvar_summary["unweighted_queue"]["mean_retained"], (
        "CVaR router must outperform unweighted clinic queue"
    )

    summary: dict[str, Any] = {
        "project": "cmam-malnutrition-relapse-early-warning",
        "subtitle": "Deep Longitudinal Trajectories, Bayesian Shared-Frailty Recurrent Survival, and Caregiver Distress NLP for Child Malnutrition Retention",
        "random_seed": RANDOM_SEED,
        "runtime_seconds": total_s,
        "timings": timings,
        "baseline_provenance": baselines["provenance"],
        "cohort": {
            "n_children": int(len(children_df)),
            "n_visits": int(len(visits_df)),
            "mean_visits_per_child": round(float(len(visits_df) / len(children_df)), 2),
            "n_districts": int(len(district_df)),
            "n_clinics": int(len(clinics_df)),
            "countries": ["Kenya", "Ethiopia", "Somalia", "Malawi"],
            "cure_rate_pct": round(100.0 * float(children_df["sustained_recovery"].mean()), 2),
            "default_rate_pct": round(100.0 * float(children_df["default_dropout"].mean()), 2),
            "relapse_rate_pct": round(100.0 * float(children_df["post_discharge_relapse"].mean()), 2),
            "sam_share_pct": round(100.0 * float(children_df["is_sam"].mean()), 2),
            "sphere_compliant_clinics_baseline": int(clinics_df["sphere_compliant"].sum()),
        },
        "module_1_caregiver_nlp": nlp_metrics,
        "module_2_deep_trajectory": deep_metrics,
        "module_3_bayesian_frailty": frailty_stats,
        "module_3_causal_mediation": {
            k: v for k, v in mediation.items() if k != "sensitivity_curve"
        },
        "module_4_ml_conformal": ml_metrics,
        "module_4_cvar_router": cvar_summary,
    }
    summary_path = DATA_PROCESSED_DIR / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE in {total_s:.2f}s -> {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CMAM Malnutrition Relapse Early Warning pipeline.")
    parser.add_argument("--offline", action="store_true", help="Use cached/offline DHS & World Bank baselines.")
    args = parser.parse_args()
    run_pipeline(offline=args.offline)


if __name__ == "__main__":
    main()
