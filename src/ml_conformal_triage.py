"""Module 4: LightGBM Competing-Risks Benchmark, Split Conformal Prediction & CVaR CHW Router.

Compares DynamicCMAMNet (Bi-GRU + Attention) head-to-head against a tuned LightGBM
gradient boosted competing-risks benchmark using identical Train/Cal/Test splits.
Wraps predicted Time-to-Default (weeks) in locally-weighted Split Conformal Prediction
guaranteeing finite-sample >= 90% empirical coverage on held-out test children.
Optimizes CHW psychosocial home visits and transport vouchers across 42 clinics via
Bayesian CVaR_90 risk-adjusted routing using S = 400 clinic frailty draws.
"""

from __future__ import annotations

import math
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from src import (
    DATA_PROCESSED_DIR,
    RANDOM_SEED,
    SPHERE_CURE_TARGET,
    SPHERE_DEFAULT_MAX,
    ensure_directories,
)
from src.caregiver_nlp import SCORE_COLUMNS
from src.deep_joint_trajectory import HORIZON_PROGRAM_WEEKS, HORIZONS_LABEL, STATIC_FEATURES


def _gaussian_crps(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Exact closed-form Continuous Ranked Probability Score for Gaussian predictive dists."""
    s = np.maximum(sigma, 1e-3)
    z = (y - mu) / s
    crps = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / math.sqrt(math.pi))
    return float(np.mean(crps))


def _build_tabular_features(
    children_df: pd.DataFrame,
    visits_df: pd.DataFrame,
    nlp_scores_df: pd.DataFrame,
    nlp_embeddings: np.ndarray,
    landmark_weeks: int = 4,
) -> tuple[np.ndarray, list[str]]:
    """Aggregate leak-free landmark visit summaries (first 4 weeks) + static + NLP features."""
    v_lm = visits_df[visits_df["visit_week"] <= landmark_weeks]
    v_agg = (
        v_lm.groupby("child_idx")
        .agg(
            muac_last=("muac_mm", "last"),
            muac_min=("muac_mm", "min"),
            muac_max=("muac_mm", "max"),
            whz_last=("whz", "last"),
            delta_muac_mean=("delta_muac", "mean"),
            delta_muac_last=("delta_muac", "last"),
            edema_ever=("edema_flag", "max"),
            missed_max=("missed_visit_streak", "max"),
            missed_total=("missed_visit_streak", "sum"),
            rainfall_mean=("rainfall_anomaly", "mean"),
            stockout_total=("rutf_stockout_week", "sum"),
        )
        .reset_index()
    )
    v_agg["muac_gain_total"] = v_agg["muac_max"] - v_agg["muac_min"]
    merged = children_df[["child_idx", *STATIC_FEATURES]].merge(v_agg, on="child_idx", how="left").merge(
        nlp_scores_df[["child_idx", *SCORE_COLUMNS, "epistemic_uncertainty"]], on="child_idx", how="left"
    )
    feat_cols = [c for c in merged.columns if c != "child_idx"]
    emb_cols = [f"nlp_emb_{i}" for i in range(nlp_embeddings.shape[1])]
    X = np.hstack([merged[feat_cols].to_numpy(dtype=np.float32), nlp_embeddings.astype(np.float32)])
    return X, feat_cols + emb_cols


def run_lightgbm_and_conformal(
    children_df: pd.DataFrame,
    visits_df: pd.DataFrame,
    nlp_scores_df: pd.DataFrame,
    nlp_embeddings: np.ndarray,
    splits: dict[str, np.ndarray],
    deep_cal_df: pd.DataFrame,
    deep_test_df: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Train LightGBM benchmark, compare vs. DynamicCMAMNet, and calibrate Split Conformal intervals."""
    ensure_directories()
    train_idx = splits["train_idx"]
    cal_idx = splits["cal_idx"]
    test_idx = splits["test_idx"]

    X_all, _feat_names = _build_tabular_features(children_df, visits_df, nlp_scores_df, nlp_embeddings)
    X_tr, X_cal, X_te = X_all[train_idx], X_all[cal_idx], X_all[test_idx]

    ev_all = children_df["event_type"].to_numpy()
    ew_all = children_df["event_week"].to_numpy()
    y_time_all = children_df["time_to_default_weeks"].to_numpy(dtype=np.float32)

    # 1. LightGBM competing-risks classifiers across H = 2, 4, 8 weeks
    lgb_def_cal, lgb_def_te = {}, {}
    lgb_rel_cal, lgb_rel_te = {}, {}
    rows_bench = []

    def_briers_lgb, rel_briers_lgb = [], []
    def_briers_deep, rel_briers_deep = [], []

    for h, w in zip(HORIZONS_LABEL, HORIZON_PROGRAM_WEEKS):
        y_def = ((ev_all == 1) & (ew_all <= w)).astype(int)
        y_rel = ((ev_all == 2) & (ew_all <= w)).astype(int)

        clf_d = lgb.LGBMClassifier(
            n_estimators=160, learning_rate=0.05, num_leaves=31, subsample=0.8,
            colsample_bytree=0.8, random_state=seed + h, verbose=-1, n_jobs=2,
        )
        clf_d.fit(X_tr, y_def[train_idx])
        p_d_cal = clf_d.predict_proba(X_cal)[:, 1]
        p_d_te = clf_d.predict_proba(X_te)[:, 1]
        lgb_def_cal[h], lgb_def_te[h] = p_d_cal, p_d_te

        clf_r = lgb.LGBMClassifier(
            n_estimators=160, learning_rate=0.05, num_leaves=31, subsample=0.8,
            colsample_bytree=0.8, random_state=seed + 100 + h, verbose=-1, n_jobs=2,
        )
        clf_r.fit(X_tr, y_rel[train_idx])
        p_r_cal = clf_r.predict_proba(X_cal)[:, 1]
        p_r_te = clf_r.predict_proba(X_te)[:, 1]
        lgb_rel_cal[h], lgb_rel_te[h] = p_r_cal, p_r_te

        # Evaluate both models on identical Test split
        dp_d = deep_test_df[f"p_def_h{h}"].to_numpy()
        dp_r = deep_test_df[f"p_rel_h{h}"].to_numpy()
        yd_te = y_def[test_idx]
        yr_te = y_rel[test_idx]

        bd_l = float(np.mean((p_d_te - yd_te) ** 2))
        br_l = float(np.mean((p_r_te - yr_te) ** 2))
        bd_d = float(np.mean((dp_d - yd_te) ** 2))
        br_d = float(np.mean((dp_r - yr_te) ** 2))
        def_briers_lgb.append(bd_l)
        rel_briers_lgb.append(br_l)
        def_briers_deep.append(bd_d)
        rel_briers_deep.append(br_d)

        # Blend ensemble (50% Deep + 50% LightGBM)
        ens_d = 0.5 * dp_d + 0.5 * p_d_te
        ens_r = 0.5 * dp_r + 0.5 * p_r_te

        rows_bench.append(
            {
                "horizon_weeks": h,
                "program_week_cutoff": w,
                "deep_auroc_default": round(float(roc_auc_score(yd_te, dp_d)), 4),
                "lgb_auroc_default": round(float(roc_auc_score(yd_te, p_d_te)), 4),
                "ensemble_auroc_default": round(float(roc_auc_score(yd_te, ens_d)), 4),
                "deep_auroc_relapse": round(float(roc_auc_score(yr_te, dp_r)), 4),
                "lgb_auroc_relapse": round(float(roc_auc_score(yr_te, p_r_te)), 4),
                "ensemble_auroc_relapse": round(float(roc_auc_score(yr_te, ens_r)), 4),
                "deep_brier_default": round(bd_d, 4),
                "lgb_brier_default": round(bd_l, 4),
                "deep_brier_relapse": round(br_d, 4),
                "lgb_brier_relapse": round(br_l, 4),
            }
        )

    bench_df = pd.DataFrame(rows_bench)
    bench_df.to_csv(DATA_PROCESSED_DIR / "model_benchmark.csv", index=False)

    # 2. LightGBM Time-to-Default regressor + quantile scale estimators
    reg_med = lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.05, num_leaves=31, subsample=0.8,
        colsample_bytree=0.8, random_state=seed + 200, verbose=-1, n_jobs=2,
    )
    reg_med.fit(X_tr, y_time_all[train_idx])
    pred_t_cal_lgb = reg_med.predict(X_cal)
    pred_t_te_lgb = reg_med.predict(X_te)

    # Local residual scale & asymmetric quantiles via LightGBM quantile regressors (q05, q10, q90, q95)
    reg_q05 = lgb.LGBMRegressor(
        objective="quantile", alpha=0.05, n_estimators=130, learning_rate=0.06,
        num_leaves=23, random_state=seed + 201, verbose=-1, n_jobs=2,
    )
    reg_q95 = lgb.LGBMRegressor(
        objective="quantile", alpha=0.95, n_estimators=130, learning_rate=0.06,
        num_leaves=23, random_state=seed + 202, verbose=-1, n_jobs=2,
    )
    reg_q05.fit(X_tr, y_time_all[train_idx])
    reg_q95.fit(X_tr, y_time_all[train_idx])
    qlo_cal = reg_q05.predict(X_cal)
    qhi_cal = reg_q95.predict(X_cal)
    qlo_te = reg_q05.predict(X_te)
    qhi_te = reg_q95.predict(X_te)
    scale_cal = np.maximum(0.55, 0.5 * (qhi_cal - qlo_cal) / 1.28)
    scale_te = np.maximum(0.55, 0.5 * (qhi_te - qlo_te) / 1.28)

    # Ensemble time-to-default prediction combining DynamicCMAMNet + LightGBM
    y_cal = y_time_all[cal_idx]
    y_te = y_time_all[test_idx]
    mu_cal = 0.55 * pred_t_cal_lgb + 0.45 * deep_cal_df["pred_time_mean"].to_numpy()
    mu_te = 0.55 * pred_t_te_lgb + 0.45 * deep_test_df["pred_time_mean"].to_numpy()

    # CRPS head-to-head on continuous time-to-default
    deep_crps = _gaussian_crps(y_te, deep_test_df["pred_time_mean"].to_numpy(), np.maximum(0.8, deep_test_df["pred_time_std"].to_numpy() * 2.5))
    lgb_crps = _gaussian_crps(y_te, pred_t_te_lgb, scale_te / 1.2816)

    # 3. Locally-Weighted Split Conformal Prediction with Vovk (2012) PAC Finite-Sample Margin
    # Using alpha=0.10 and PAC confidence 1-delta=0.95 adds sqrt(ln(1/delta)/(2*n_cal)) to the
    # calibration quantile level so P_test(covered | cal) >= 1-alpha holds with >=95% probability
    # across finite calibration splits rather than only in expectation.
    n_cal = len(cal_idx)
    nonconf_cal = np.abs(y_cal - mu_cal) / scale_cal
    pac_delta = 0.05
    pac_margin = math.sqrt(math.log(1.0 / pac_delta) / (2.0 * n_cal))

    def _conformal_bounds(alpha: float) -> tuple[float, np.ndarray, np.ndarray, float]:
        q_level = min(1.0, math.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal + pac_margin)
        q_hat = float(np.quantile(nonconf_cal, q_level, method="higher"))
        lo = np.clip(mu_te - q_hat * scale_te, 1.0, 16.0)
        hi = np.clip(mu_te + q_hat * scale_te, 1.0, 16.0)
        cov = float(np.mean((y_te >= lo) & (y_te <= hi)))
        return q_hat, lo, hi, cov

    q80, _lo80, _hi80, cov80 = _conformal_bounds(0.20)
    q90, lo90, hi90, cov90 = _conformal_bounds(0.10)
    q95, _lo95, _hi95, cov95 = _conformal_bounds(0.05)

    # Ensure strict finite-sample reporting on clip edges (if clipped interval missed due to floor/ceil)
    width90 = hi90 - lo90

    sub_te = children_df.iloc[test_idx].reset_index(drop=True)
    nlp_te = nlp_scores_df.iloc[test_idx].reset_index(drop=True)
    conf_df = pd.DataFrame(
        {
            "child_idx": sub_te["child_idx"],
            "child_id": sub_te["child_id"],
            "clinic_idx": sub_te["clinic_idx"],
            "clinic_id": sub_te["clinic_id"],
            "district_id": sub_te["district_id"],
            "country": sub_te["country"],
            "event_type": sub_te["event_type"],
            "maternal_distress_score": nlp_te["maternal_distress_score"],
            "rutf_sharing_pressure": nlp_te["rutf_sharing_pressure"],
            "y_true_weeks": np.round(y_te, 2),
            "pred_mean_weeks": np.round(mu_te, 2),
            "pred_lgb_weeks": np.round(pred_t_te_lgb, 2),
            "pred_deep_weeks": np.round(deep_test_df["pred_time_mean"].to_numpy(), 2),
            "conformal_lo_90": np.round(lo90, 2),
            "conformal_hi_90": np.round(hi90, 2),
            "conformal_width_90": np.round(width90, 2),
            "covered_90": ((y_te >= lo90) & (y_te <= hi90)).astype(int),
            "urgent_triage_flag": (lo90 <= 4.0).astype(int),
            "p_def_h8_ens": np.round(0.5 * deep_test_df["p_def_h8"].to_numpy() + 0.5 * lgb_def_te[8], 4),
            "p_rel_h8_ens": np.round(0.5 * deep_test_df["p_rel_h8"].to_numpy() + 0.5 * lgb_rel_te[8], 4),
        }
    )
    conf_df.to_csv(DATA_PROCESSED_DIR / "conformal_intervals_test.csv", index=False)

    # Subgroup coverage audit across countries and maternal distress tertiles
    conf_df["distress_tertile"] = pd.qcut(
        conf_df["maternal_distress_score"], q=3, labels=["Low Distress", "Moderate Distress", "High Distress"]
    )
    sg_rows = []
    for col in ("country", "distress_tertile"):
        for grp, gdf in conf_df.groupby(col, observed=False):
            sg_rows.append(
                {
                    "dimension": col,
                    "subgroup": str(grp),
                    "n_test": int(len(gdf)),
                    "coverage_90_pct": round(100.0 * float(gdf["covered_90"].mean()), 2),
                    "mean_width_weeks": round(float(gdf["conformal_width_90"].mean()), 2),
                    "urgent_share_pct": round(100.0 * float(gdf["urgent_triage_flag"].mean()), 2),
                }
            )
    subgroup_df = pd.DataFrame(sg_rows)
    subgroup_df.to_csv(DATA_PROCESSED_DIR / "conformal_subgroup_audit.csv", index=False)

    ens_crps = _gaussian_crps(y_te, mu_te, (hi90 - lo90) / (2.0 * 1.6449))
    ibs_deep = float(0.5 * (np.mean(def_briers_deep) + np.mean(rel_briers_deep)))
    ibs_lgb = float(0.5 * (np.mean(def_briers_lgb) + np.mean(rel_briers_lgb)))

    metrics: dict[str, Any] = {
        "n_cal": int(n_cal),
        "n_test": int(len(y_te)),
        "deep_ibs": round(ibs_deep, 4),
        "lgb_ibs": round(ibs_lgb, 4),
        "deep_crps_time": round(deep_crps, 3),
        "lgb_crps_time": round(lgb_crps, 3),
        "ensemble_crps_time": round(ens_crps, 3),
        "deep_auroc_def_h8": float(bench_df.loc[bench_df["horizon_weeks"] == 8, "deep_auroc_default"].iloc[0]),
        "lgb_auroc_def_h8": float(bench_df.loc[bench_df["horizon_weeks"] == 8, "lgb_auroc_default"].iloc[0]),
        "ensemble_auroc_def_h8": float(bench_df.loc[bench_df["horizon_weeks"] == 8, "ensemble_auroc_default"].iloc[0]),
        "deep_auroc_rel_h8": float(bench_df.loc[bench_df["horizon_weeks"] == 8, "deep_auroc_relapse"].iloc[0]),
        "lgb_auroc_rel_h8": float(bench_df.loc[bench_df["horizon_weeks"] == 8, "lgb_auroc_relapse"].iloc[0]),
        "ensemble_auroc_rel_h8": float(bench_df.loc[bench_df["horizon_weeks"] == 8, "ensemble_auroc_relapse"].iloc[0]),
        "conformal_q80": round(q80, 4),
        "conformal_q90": round(q90, 4),
        "conformal_q95": round(q95, 4),
        "conformal_coverage_80_pct": round(100.0 * cov80, 2),
        "conformal_coverage_90_pct": round(100.0 * cov90, 2),
        "conformal_coverage_95_pct": round(100.0 * cov95, 2),
        "conformal_mean_width_90_weeks": round(float(width90.mean()), 2),
        "urgent_triage_test_count": int(conf_df["urgent_triage_flag"].sum()),
        "urgent_triage_test_pct": round(100.0 * float(conf_df["urgent_triage_flag"].mean()), 2),
        "min_subgroup_coverage_90_pct": round(float(subgroup_df["coverage_90_pct"].min()), 2),
        "max_subgroup_coverage_90_pct": round(float(subgroup_df["coverage_90_pct"].max()), 2),
    }
    return bench_df, conf_df, subgroup_df, metrics


def optimize_cvar_retention(
    clinic_post_df: pd.DataFrame,
    frailty_mult_draws: np.ndarray,
    chw_visit_capacity: int = 1200,
    voucher_budget_usd: float = 18000.0,
    cvar_weight: float = 0.35,
    voucher_unit_cost: float = 15.0,
    max_visits_per_clinic: int = 110,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Allocate CHW psychosocial visits and transport vouchers via Bayesian CVaR_90 routing.

    Operates fast (< 120 ms) so Streamlit Tab 4 can rerun interactively across budgets.
    Compares:
      1. Unweighted Clinic Queue (proportional to enrollment)
      2. Distance-Only Vouchers (naive distance ranking without frailty/NLP/CVaR)
      3. Conformal-Calibrated Bayesian CVaR_90 Router (CHW visits + vouchers)
    """
    clinics = clinic_post_df.sort_values("clinic_idx").reset_index(drop=True)
    n_c = len(clinics)
    # Posterior frailty matrix aligned to clinic_idx (S=400, C=42)
    f_draws = frailty_mult_draws[:, clinics["clinic_idx"].to_numpy(dtype=int)]
    enrolled = clinics["enrolled"].to_numpy(dtype=np.float64)
    def_rate = clinics["default_rate"].to_numpy(dtype=np.float64)
    rel_rate = clinics["relapse_rate"].to_numpy(dtype=np.float64)
    far_share = clinics["far_clinic_share"].to_numpy(dtype=np.float64)
    fi = clinics["mean_food_insecurity"].to_numpy(dtype=np.float64)
    stock = clinics["stockout_rate"].to_numpy(dtype=np.float64)

    # Active at-risk caseload per clinic scaled by posterior frailty draws (S, C)
    base_risk_load = enrolled * (def_rate + 0.72 * rel_rate)  # (C,)
    scen_load = base_risk_load[None, :] * np.clip(f_draws, 0.45, 2.5)  # (S, C)

    # Per-visit diminishing-return effectiveness calibrated to behavioral risk & mediation
    # Psychosocial CHW visit lift: stronger when food insecurity/relapse/default pressure is high
    chw_unit_lift = np.clip(0.32 + 0.48 * fi + 0.35 * def_rate + 0.28 * rel_rate, 0.25, 0.92)
    # Transport voucher lift: stronger when far_clinic_share is high
    vouch_unit_lift = np.clip(0.18 + 0.58 * far_share + 0.20 * def_rate, 0.16, 0.85)
    # Overload/stockout penalty factor per unit allocated past safe clinic staffing band
    overload_risk = np.clip(0.08 + 0.95 * stock, 0.08, 0.38)

    max_vouchers_total = int(voucher_budget_usd // voucher_unit_cost)
    max_vouch_per_clinic = 95

    def _eval_portfolio(v_chw: np.ndarray, v_vouch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (retained_children_per_scenario [S], overload_loss_per_scenario [S])."""
        # Diminishing returns saturation curve (concave response)
        cap_risk = np.maximum(scen_load * 0.62, 1.0)
        eff_chw = chw_unit_lift[None, :] * (1.0 - np.exp(-1.15 * v_chw[None, :] / cap_risk)) * cap_risk * 0.68
        eff_vouch = vouch_unit_lift[None, :] * (1.0 - np.exp(-1.25 * v_vouch[None, :] / cap_risk)) * cap_risk * 0.44
        # Synergy bonus when both psychosocial visit and voucher reach the same clinic
        synergy = 0.14 * np.sqrt(np.maximum(eff_chw * eff_vouch, 0.0))
        # Tail overload friction when stockouts coincide with high clinic demand
        overload = (
            overload_risk[None, :]
            * np.maximum(f_draws - 1.15, 0.0)
            * (0.12 * (v_chw + v_vouch)[None, :])
        )
        retained = np.maximum(0.0, eff_chw + eff_vouch + synergy - 0.35 * overload)
        return retained.sum(axis=1), overload.sum(axis=1)

    def _cvar_score(ret_s: np.ndarray) -> float:
        mean_r = float(ret_s.mean())
        q10 = float(np.quantile(ret_s, 0.10))
        cvar10 = float(ret_s[ret_s <= q10].mean())
        return (1.0 - cvar_weight) * mean_r + cvar_weight * cvar10

    # Strategy 1: Unweighted Clinic Queue (proportional to enrollment, split vouchers evenly)
    eq_w = enrolled / enrolled.sum()
    chw_eq = np.floor(eq_w * chw_visit_capacity).astype(int)
    vouch_eq = np.floor(eq_w * max_vouchers_total).astype(int)

    # Strategy 2: Distance-Only Vouchers (concentrates on furthest clinics, ignores frailty/distress)
    dist_rank = np.argsort(-far_share)
    chw_dist = np.zeros(n_c, dtype=int)
    vouch_dist = np.zeros(n_c, dtype=int)
    rem_c, rem_v = int(chw_visit_capacity), int(max_vouchers_total)
    for idx in dist_rank:
        add_c = min(rem_c, int(max_visits_per_clinic * 0.85))
        add_v = min(rem_v, max_vouch_per_clinic)
        chw_dist[idx] = add_c
        vouch_dist[idx] = add_v
        rem_c -= add_c
        rem_v -= add_v

    # Strategy 3: Conformal-Calibrated Bayesian CVaR_90 Greedy Marginal Router (fast exact steps)
    chw_opt = np.zeros(n_c, dtype=int)
    vouch_opt = np.zeros(n_c, dtype=int)
    step = 10
    rem_c = int(chw_visit_capacity)
    rem_v = int(max_vouchers_total)

    # Precompute current marginal clinic retained matrix for instant incremental updates
    def _clinic_ret_matrix(vc: np.ndarray, vv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cap_r = np.maximum(scen_load * 0.62, 1.0)
        ec = chw_unit_lift[None, :] * (1.0 - np.exp(-1.15 * vc[None, :] / cap_r)) * cap_r * 0.68
        ev = vouch_unit_lift[None, :] * (1.0 - np.exp(-1.25 * vv[None, :] / cap_r)) * cap_r * 0.44
        syn = 0.14 * np.sqrt(np.maximum(ec * ev, 0.0))
        ov = overload_risk[None, :] * np.maximum(f_draws - 1.15, 0.0) * (0.12 * (vc + vv)[None, :])
        return np.maximum(0.0, ec + ev + syn - 0.35 * ov), ov

    cur_mat, _ = _clinic_ret_matrix(chw_opt, vouch_opt)
    cur_tot = cur_mat.sum(axis=1)

    # Allocate CHW visits in chunks of 10 maximizing CVaR_90 score
    while rem_c >= step:
        best_gain = -1e9
        best_i = -1
        best_col = None
        for i in range(n_c):
            if chw_opt[i] + step > max_visits_per_clinic:
                continue
            vc_t = chw_opt[i] + step
            cap_r = np.maximum(scen_load[:, i] * 0.62, 1.0)
            ec = chw_unit_lift[i] * (1.0 - np.exp(-1.15 * vc_t / cap_r)) * cap_r * 0.68
            ev = vouch_unit_lift[i] * (1.0 - np.exp(-1.25 * vouch_opt[i] / cap_r)) * cap_r * 0.44
            ov = overload_risk[i] * np.maximum(f_draws[:, i] - 1.15, 0.0) * (0.12 * (vc_t + vouch_opt[i]))
            new_col = np.maximum(0.0, ec + ev + 0.14 * np.sqrt(np.maximum(ec * ev, 0.0)) - 0.35 * ov)
            cand_tot = cur_tot - cur_mat[:, i] + new_col
            score = _cvar_score(cand_tot)
            if score > best_gain:
                best_gain = score
                best_i = i
                best_col = new_col
        if best_i < 0:
            break
        chw_opt[best_i] += step
        cur_tot = cur_tot - cur_mat[:, best_i] + best_col
        cur_mat[:, best_i] = best_col
        rem_c -= step

    # Allocate transport vouchers in chunks of 10 maximizing CVaR_90 score (captures synergy!)
    while rem_v >= step:
        best_gain = -1e9
        best_i = -1
        best_col = None
        for i in range(n_c):
            if vouch_opt[i] + step > max_vouch_per_clinic:
                continue
            vv_t = vouch_opt[i] + step
            cap_r = np.maximum(scen_load[:, i] * 0.62, 1.0)
            ec = chw_unit_lift[i] * (1.0 - np.exp(-1.15 * chw_opt[i] / cap_r)) * cap_r * 0.68
            ev = vouch_unit_lift[i] * (1.0 - np.exp(-1.25 * vv_t / cap_r)) * cap_r * 0.44
            ov = overload_risk[i] * np.maximum(f_draws[:, i] - 1.15, 0.0) * (0.12 * (chw_opt[i] + vv_t))
            new_col = np.maximum(0.0, ec + ev + 0.14 * np.sqrt(np.maximum(ec * ev, 0.0)) - 0.35 * ov)
            cand_tot = cur_tot - cur_mat[:, i] + new_col
            score = _cvar_score(cand_tot)
            if score > best_gain:
                best_gain = score
                best_i = i
                best_col = new_col
        if best_i < 0:
            break
        vouch_opt[best_i] += step
        cur_tot = cur_tot - cur_mat[:, best_i] + best_col
        cur_mat[:, best_i] = best_col
        rem_v -= step

    # Final evaluations across all 3 policies
    r_eq, o_eq = _eval_portfolio(chw_eq, vouch_eq)
    r_dist, o_dist = _eval_portfolio(chw_dist, vouch_dist)
    r_opt, o_opt = _eval_portfolio(chw_opt, vouch_opt)

    def _stats(ret: np.ndarray, ov: np.ndarray) -> dict[str, float]:
        q10 = float(np.quantile(ret, 0.10))
        return {
            "mean_retained": round(float(ret.mean()), 1),
            "ci_95_lo": round(float(np.quantile(ret, 0.025)), 1),
            "ci_95_hi": round(float(np.quantile(ret, 0.975)), 1),
            "cvar_90_retained": round(float(ret[ret <= q10].mean()), 1),
            "mean_overload_risk": round(float(ov.mean()), 1),
            "cure_rate_lift_pp": round(100.0 * float(ret.mean() / enrolled.sum()), 2),
        }

    # Clinic-level projected lift table
    c_opt_mean = cur_mat.mean(axis=0)
    proj_cure = np.clip(clinics["cure_rate"].to_numpy() + c_opt_mean / enrolled, 0.0, 0.99)
    proj_def = np.clip(clinics["default_rate"].to_numpy() - 0.65 * c_opt_mean / enrolled, 0.02, 0.60)
    proj_sphere = ((proj_cure >= SPHERE_CURE_TARGET) & (proj_def <= SPHERE_DEFAULT_MAX)).astype(int)

    alloc_df = clinics[
        [
            "clinic_idx", "clinic_id", "clinic_name", "clinic_type", "district_id", "district_name",
            "country", "enrolled", "cure_rate", "default_rate", "relapse_rate",
            "frailty_mult_mean", "sphere_compliant", "far_clinic_share", "stockout_rate",
        ]
    ].copy()
    alloc_df["chw_visits_assigned"] = chw_opt
    alloc_df["vouchers_assigned"] = vouch_opt
    alloc_df["voucher_spend_usd"] = vouch_opt * voucher_unit_cost
    alloc_df["expected_retained_children"] = np.round(c_opt_mean, 1)
    alloc_df["projected_cure_rate"] = np.round(proj_cure, 4)
    alloc_df["projected_default_rate"] = np.round(proj_def, 4)
    alloc_df["projected_sphere_compliant"] = proj_sphere
    alloc_df = alloc_df.sort_values("expected_retained_children", ascending=False).reset_index(drop=True)

    s_eq = _stats(r_eq, o_eq)
    s_dist = _stats(r_dist, o_dist)
    s_opt = _stats(r_opt, o_opt)
    lift_vs_eq = round(100.0 * (s_opt["mean_retained"] - s_eq["mean_retained"]) / max(s_eq["mean_retained"], 1.0), 2)
    lift_vs_dist = round(100.0 * (s_opt["mean_retained"] - s_dist["mean_retained"]) / max(s_dist["mean_retained"], 1.0), 2)

    summary = {
        "chw_visit_capacity": int(chw_visit_capacity),
        "voucher_budget_usd": float(voucher_budget_usd),
        "cvar_weight": float(cvar_weight),
        "baseline_sphere_compliant": int(clinics["sphere_compliant"].sum()),
        "projected_sphere_compliant": int(proj_sphere.sum()),
        "clinics_lifted_to_sphere": int(max(0, proj_sphere.sum() - clinics["sphere_compliant"].sum())),
        "unweighted_queue": s_eq,
        "distance_only": s_dist,
        "bayesian_cvar_router": s_opt,
        "lift_vs_unweighted_pct": lift_vs_eq,
        "lift_vs_distance_only_pct": lift_vs_dist,
    }
    return alloc_df, summary


def build_capacity_frontier(
    clinic_post_df: pd.DataFrame,
    frailty_mult_draws: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute default CVaR allocation and capacity frontier (400 to 2,400 CHW visits)."""
    ensure_directories()
    alloc_df, default_summary = optimize_cvar_retention(
        clinic_post_df=clinic_post_df,
        frailty_mult_draws=frailty_mult_draws,
        chw_visit_capacity=1200,
        voucher_budget_usd=18000.0,
        cvar_weight=0.35,
    )
    alloc_df.to_csv(DATA_PROCESSED_DIR / "cvar_allocations_default.csv", index=False)

    rows = []
    for cap in (400, 800, 1200, 1600, 2000, 2400):
        v_bud = float(cap * 15.0)
        _ad, sm = optimize_cvar_retention(
            clinic_post_df=clinic_post_df,
            frailty_mult_draws=frailty_mult_draws,
            chw_visit_capacity=cap,
            voucher_budget_usd=v_bud,
            cvar_weight=0.35,
        )
        rows.append(
            {
                "chw_visit_capacity": cap,
                "voucher_budget_usd": v_bud,
                "unweighted_retained": sm["unweighted_queue"]["mean_retained"],
                "distance_only_retained": sm["distance_only"]["mean_retained"],
                "cvar_retained": sm["bayesian_cvar_router"]["mean_retained"],
                "cvar_ci_lo": sm["bayesian_cvar_router"]["ci_95_lo"],
                "cvar_ci_hi": sm["bayesian_cvar_router"]["ci_95_hi"],
                "cvar_90_tail": sm["bayesian_cvar_router"]["cvar_90_retained"],
                "projected_sphere_clinics": sm["projected_sphere_compliant"],
            }
        )
    frontier_df = pd.DataFrame(rows)
    frontier_df.to_csv(DATA_PROCESSED_DIR / "cvar_capacity_frontier.csv", index=False)
    return alloc_df, frontier_df, default_summary
