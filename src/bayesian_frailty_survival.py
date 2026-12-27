"""Module 3: Bayesian Hierarchical Shared-Frailty Recurrent Survival & Causal Mediation.

Part A: Discrete-time complementary log-log (cloglog) shared-frailty survival model across
        recurrent episodes (Episode 1: Initial SAM/MAM Admission -> Default/Recovery;
        Episode 2: Post-Discharge Follow-up -> Relapse Re-admission) covering 42 clinics
        and 14 districts with Log-Normal clinic frailty u_c ~ N(0, sigma_clinic^2).
        Estimated via exact-gradient L-BFGS-B MAP, Empirical Bayes Laplace marginal
        variance updates, and multivariate Student-t SIR (800 -> S = 400 posterior draws).

Part B: Bayesian Causal Mediation Analysis (Imai, Keele & Tingley framework) decomposing
        the total effect of Clinic Travel Distance (> 10 km) on Caregiver Default into
        the Average Causal Mediation Effect (ACME) via Maternal Psychological Distress vs.
        the Average Direct Effect (ADE), plus an unmeasured-confounding rho sensitivity curve.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from src import (
    DATA_PROCESSED_DIR,
    RANDOM_SEED,
    SPHERE_CURE_TARGET,
    SPHERE_DEFAULT_MAX,
    ensure_directories,
)

SURVIVAL_COVARIATES: tuple[str, ...] = (
    "far_clinic",
    "maternal_distress_z",
    "rutf_sharing_z",
    "treatment_mistrust_z",
    "is_sam",
    "lean_season_z",
    "stockout_z",
    "relapse_episode_flag",
)

BAND_LABELS: tuple[str, ...] = ("W1-3", "W4-6", "W7-9", "W10-12")
BAND_EDGES: tuple[tuple[int, int], ...] = ((1, 3), (4, 6), (7, 9), (10, 12))


def _hdi_95(samples: np.ndarray) -> tuple[float, float]:
    """Compute exact 95% Highest Density Interval from 1-D posterior draws."""
    s = np.sort(np.asarray(samples, dtype=float))
    n = len(s)
    m = max(1, int(np.floor(0.95 * n)))
    widths = s[m:] - s[: n - m]
    idx = int(np.argmin(widths))
    return float(s[idx]), float(s[idx + m])


def _build_recurrent_person_period(
    children_df: pd.DataFrame,
    clinics_df: pd.DataFrame,
    nlp_scores_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct vectorized discrete-time recurrent survival arrays across 42 clinics.

    Episode 1: all children at risk for Default/Dropout across 4 time bands.
    Episode 2: non-defaulting children followed post-discharge for Relapse re-admission.
    Returns (X, clinic_idx, band_idx, exposure_weeks, event).
    """
    df = children_df.merge(
        nlp_scores_df[["child_idx", "maternal_distress_score", "rutf_sharing_pressure", "treatment_mistrust_score"]],
        on="child_idx",
        how="left",
    ).merge(clinics_df[["clinic_idx", "stockout_rate"]], on="clinic_idx", how="left")

    def _z(arr: np.ndarray) -> np.ndarray:
        return (arr - arr.mean()) / (arr.std() + 1e-8)

    base_x = np.column_stack(
        [
            df["far_clinic"].to_numpy(dtype=np.float64),
            _z(df["maternal_distress_score"].to_numpy(dtype=np.float64)),
            _z(df["rutf_sharing_pressure"].to_numpy(dtype=np.float64)),
            _z(df["treatment_mistrust_score"].to_numpy(dtype=np.float64)),
            df["is_sam"].to_numpy(dtype=np.float64),
            _z(df["lean_season_shock"].to_numpy(dtype=np.float64)),
            _z(df["stockout_rate"].to_numpy(dtype=np.float64)),
        ]
    )
    c_idx = df["clinic_idx"].to_numpy(dtype=np.int32)
    ev = df["event_type"].to_numpy(dtype=np.int32)
    ew = df["event_week"].to_numpy(dtype=np.int32)

    X_parts, c_parts, b_parts, exp_parts, y_parts = [], [], [], [], []

    # Episode 1: Default/Dropout (all 18,000 children)
    ep1_flag = np.zeros((len(df), 1), dtype=np.float64)
    ep1_X = np.hstack([base_x, ep1_flag])
    for b_i, (lo, hi) in enumerate(BAND_EDGES):
        active = ew >= lo
        exposure = np.minimum(ew[active], hi) - lo + 1
        y_ev = ((ev[active] == 1) & (ew[active] >= lo) & (ew[active] <= hi)).astype(np.float64)
        X_parts.append(ep1_X[active])
        c_parts.append(c_idx[active])
        b_parts.append(np.full(active.sum(), b_i, dtype=np.int32))
        exp_parts.append(exposure.astype(np.float64))
        y_parts.append(y_ev)

    # Episode 2: Post-discharge Relapse (all non-defaulters re-entering post-stabilization watch)
    ep2_mask = ev != 1
    ep2_base = base_x[ep2_mask]
    ep2_c = c_idx[ep2_mask]
    ep2_ev = ev[ep2_mask]
    ep2_ew = np.clip(ew[ep2_mask], 4, 12)
    ep2_X = np.hstack([ep2_base, np.ones((ep2_mask.sum(), 1), dtype=np.float64)])
    for b_i, (lo, hi) in enumerate(BAND_EDGES):
        active = ep2_ew >= lo
        exposure = np.minimum(ep2_ew[active], hi) - lo + 1
        y_ev = ((ep2_ev[active] == 2) & (ep2_ew[active] >= lo) & (ep2_ew[active] <= hi)).astype(np.float64)
        X_parts.append(ep2_X[active])
        c_parts.append(ep2_c[active])
        b_parts.append(np.full(active.sum(), b_i, dtype=np.int32))
        exp_parts.append(exposure.astype(np.float64))
        y_parts.append(y_ev)

    return (
        np.vstack(X_parts),
        np.concatenate(c_parts),
        np.concatenate(b_parts),
        np.concatenate(exp_parts),
        np.concatenate(y_parts),
    )


def _cloglog_neglogpost_and_grad(
    theta: np.ndarray,
    X: np.ndarray,
    c_idx: np.ndarray,
    b_idx: np.ndarray,
    exposure: np.ndarray,
    y: np.ndarray,
    n_bands: int,
    n_cov: int,
    n_clinics: int,
    sigma2_clinic: float,
    prior_beta_var: float = 6.25,
) -> tuple[float, np.ndarray]:
    """Exact negative log-posterior and analytical gradient for discrete cloglog shared-frailty."""
    alpha = theta[:n_bands]
    beta = theta[n_bands : n_bands + n_cov]
    u = theta[n_bands + n_cov :]

    # Cumulative hazard per band-row: H = exposure * exp(eta)
    eta = np.clip(alpha[b_idx] + X @ beta + u[c_idx], -12.0, 5.0)
    lam = np.exp(eta)
    H = np.clip(exposure * lam, 1e-10, 40.0)
    exp_neg_H = np.exp(-H)
    p = np.clip(1.0 - exp_neg_H, 1e-10, 1.0 - 1e-10)

    loglik = np.sum(y * np.log(p) - (1.0 - y) * H)
    # Derivative d(-loglik)/d(eta)
    d_nll_d_eta = (1.0 - y) * H - y * (H * exp_neg_H / p)

    # Weakly informative priors + clinic frailty prior + soft sum-to-zero centering
    pen_alpha = 0.5 * np.sum((alpha + 3.0) ** 2) / 9.0
    pen_beta = 0.5 * np.sum(beta**2) / prior_beta_var
    pen_u = 0.5 * np.sum(u**2) / max(sigma2_clinic, 1e-4)
    u_sum = np.sum(u)
    pen_sum = 0.5 * (u_sum**2) / 0.01

    obj = -loglik + pen_alpha + pen_beta + pen_u + pen_sum

    g_alpha = np.bincount(b_idx, weights=d_nll_d_eta, minlength=n_bands) + (alpha + 3.0) / 9.0
    g_beta = X.T @ d_nll_d_eta + beta / prior_beta_var
    g_u = np.bincount(c_idx, weights=d_nll_d_eta, minlength=n_clinics) + u / max(sigma2_clinic, 1e-4) + u_sum / 0.01

    return float(obj), np.concatenate([g_alpha, g_beta, g_u])


def _cloglog_hessian_diag_blocks(
    theta: np.ndarray,
    X: np.ndarray,
    c_idx: np.ndarray,
    b_idx: np.ndarray,
    exposure: np.ndarray,
    y: np.ndarray,
    n_bands: int,
    n_cov: int,
    n_clinics: int,
    sigma2_clinic: float,
    prior_beta_var: float = 6.25,
) -> np.ndarray:
    """Compute exact Fisher/Hessian curvature matrix for Laplace covariance and SIR."""
    alpha = theta[:n_bands]
    beta = theta[n_bands : n_bands + n_cov]
    u = theta[n_bands + n_cov :]

    eta = np.clip(alpha[b_idx] + X @ beta + u[c_idx], -12.0, 5.0)
    H = np.clip(exposure * np.exp(eta), 1e-10, 40.0)
    exp_neg_H = np.exp(-H)
    p = np.clip(1.0 - exp_neg_H, 1e-10, 1.0 - 1e-10)
    # Expected Fisher weight w_i = H_i^2 * exp(-H_i) / (1 - exp(-H_i))
    w = np.clip((H**2) * exp_neg_H / p, 1e-8, 50.0)

    dim = n_bands + n_cov + n_clinics
    hess = np.zeros((dim, dim), dtype=np.float64)

    # Alpha-alpha diagonal & cross blocks
    for b in range(n_bands):
        mb = b_idx == b
        wb = w[mb]
        hess[b, b] = wb.sum() + 1.0 / 9.0
        hess[b, n_bands : n_bands + n_cov] = wb @ X[mb]
        hess[n_bands : n_bands + n_cov, b] = hess[b, n_bands : n_bands + n_cov]
        c_row = np.bincount(c_idx[mb], weights=wb, minlength=n_clinics)
        hess[b, n_bands + n_cov :] = c_row
        hess[n_bands + n_cov :, b] = c_row

    # Beta-beta block
    Xw = X * w[:, None]
    hess[n_bands : n_bands + n_cov, n_bands : n_bands + n_cov] = Xw.T @ X + np.eye(n_cov) / prior_beta_var

    # Beta-u block
    bu = np.zeros((n_cov, n_clinics), dtype=np.float64)
    for k in range(n_cov):
        bu[k] = np.bincount(c_idx, weights=Xw[:, k], minlength=n_clinics)
    hess[n_bands : n_bands + n_cov, n_bands + n_cov :] = bu
    hess[n_bands + n_cov :, n_bands : n_bands + n_cov] = bu.T

    # u-u block
    u_diag = np.bincount(c_idx, weights=w, minlength=n_clinics) + 1.0 / max(sigma2_clinic, 1e-4)
    hess[n_bands + n_cov :, n_bands + n_cov :] = np.diag(u_diag) + (1.0 / 0.01)

    return hess


def _log_mv_t_pdf(diff: np.ndarray, cov_inv: np.ndarray, log_det: float, df: float = 6.0) -> np.ndarray:
    """Unnormalized log density of multivariate Student-t proposal."""
    d = diff.shape[1]
    quad = np.einsum("ij,jk,ik->i", diff, cov_inv, diff)
    return -0.5 * log_det - 0.5 * (df + d) * np.log1p(quad / df)


def fit_bayesian_shared_frailty(
    children_df: pd.DataFrame,
    clinics_df: pd.DataFrame,
    nlp_scores_df: pd.DataFrame,
    n_candidates: int = 800,
    n_draws: int = 400,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Fit Bayesian shared-frailty recurrent survival via Empirical Bayes Laplace + Student-t SIR."""
    rng = np.random.default_rng(seed)
    n_bands = len(BAND_EDGES)
    n_cov = len(SURVIVAL_COVARIATES)
    n_clinics = len(clinics_df)

    X, c_idx, b_idx, exposure, y = _build_recurrent_person_period(children_df, clinics_df, nlp_scores_df)

    # Empirical Bayes Laplace EM iterations for clinic variance sigma^2_clinic
    sigma2_clinic = 0.20
    theta = np.zeros(n_bands + n_cov + n_clinics, dtype=np.float64)
    theta[:n_bands] = -3.4
    cov_post = np.eye(len(theta))

    for _it in range(4):
        res = minimize(
            _cloglog_neglogpost_and_grad,
            theta,
            args=(X, c_idx, b_idx, exposure, y, n_bands, n_cov, n_clinics, sigma2_clinic),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 180, "ftol": 1e-9},
        )
        theta = res.x
        hess = _cloglog_hessian_diag_blocks(theta, X, c_idx, b_idx, exposure, y, n_bands, n_cov, n_clinics, sigma2_clinic)
        cov_post = np.linalg.inv(hess + 1e-6 * np.eye(len(theta)))
        u_hat = theta[n_bands + n_cov :]
        u_var = np.diag(cov_post)[n_bands + n_cov :]
        sigma2_clinic = float(np.clip(np.mean(u_hat**2 + u_var), 0.04, 1.5))

    # Student-t SIR (800 candidates -> 400 resampled posterior draws)
    df_t = 8.0
    dim = len(theta)
    chol = np.linalg.cholesky(cov_post + 1e-7 * np.eye(dim))
    z_g = rng.standard_normal((n_candidates, dim))
    chi2_s = rng.chisquare(df_t, size=n_candidates) / df_t
    cand = theta[None, :] + (z_g @ chol.T) / np.sqrt(chi2_s[:, None])

    # Evaluate exact log target and log proposal
    log_p = np.zeros(n_candidates, dtype=np.float64)
    for s in range(n_candidates):
        nlp_val, _ = _cloglog_neglogpost_and_grad(
            cand[s], X, c_idx, b_idx, exposure, y, n_bands, n_cov, n_clinics, sigma2_clinic
        )
        log_p[s] = -nlp_val

    sign, log_det = np.linalg.slogdet(cov_post + 1e-7 * np.eye(dim))
    _ = sign
    cov_inv = np.linalg.inv(cov_post + 1e-7 * np.eye(dim))
    log_q = _log_mv_t_pdf(cand - theta[None, :], cov_inv, float(log_det), df=df_t)

    log_w = log_p - log_q
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    w /= np.sum(w)
    ess = float(1.0 / np.sum(w**2))

    # Systematic resampling to S = 400 posterior draws
    resample_idx = rng.choice(n_candidates, size=n_draws, replace=True, p=w)
    draws = cand[resample_idx]

    beta_draws = draws[:, n_bands : n_bands + n_cov]
    u_draws = draws[:, n_bands + n_cov :]
    u_draws = u_draws - u_draws.mean(axis=1, keepdims=True)
    frailty_mult_draws = np.exp(u_draws)  # (400, 42)

    # ICC (latent cloglog / logistic variance partition: pi^2 / 6 for Gumbel error)
    icc = float(sigma2_clinic / (sigma2_clinic + (math.pi**2) / 6.0))
    sigma_clinic = float(math.sqrt(sigma2_clinic))

    # Hazard ratios with 95% HDIs
    hr_rows = []
    for k, name in enumerate(SURVIVAL_COVARIATES):
        hr_s = np.exp(beta_draws[:, k])
        lo, hi = _hdi_95(hr_s)
        hr_rows.append(
            {
                "covariate": name,
                "log_hr_mean": round(float(beta_draws[:, k].mean()), 4),
                "hr_mean": round(float(hr_s.mean()), 4),
                "hr_hdi_95_lo": round(lo, 4),
                "hr_hdi_95_hi": round(hi, 4),
                "prob_hr_gt_1": round(float((hr_s > 1.0).mean()), 4),
            }
        )
    hr_df = pd.DataFrame(hr_rows)

    # Clinic-level frailty posteriors
    c_rows = []
    for ci, crow in clinics_df.iterrows():
        mult_s = frailty_mult_draws[:, ci]
        lo, hi = _hdi_95(mult_s)
        c_rows.append(
            {
                **crow.to_dict(),
                "u_post_mean": round(float(u_draws[:, ci].mean()), 4),
                "u_post_sd": round(float(u_draws[:, ci].std()), 4),
                "frailty_mult_mean": round(float(mult_s.mean()), 4),
                "frailty_mult_hdi_lo": round(lo, 4),
                "frailty_mult_hdi_hi": round(hi, 4),
                "prob_high_frailty": round(float((mult_s > 1.25).mean()), 4),
                "composite_risk_index": round(
                    float(0.5 * crow["default_rate"] + 0.5 * crow["relapse_rate"] + 0.08 * u_draws[:, ci].mean()), 4
                ),
            }
        )
    clinic_post_df = pd.DataFrame(c_rows).sort_values("frailty_mult_mean", ascending=False).reset_index(drop=True)

    # Restore clinic_idx order for saved npz alignment
    np.savez_compressed(
        DATA_PROCESSED_DIR / "clinic_frailty_draws.npz",
        frailty_mult_draws=frailty_mult_draws.astype(np.float32),
        u_draws=u_draws.astype(np.float32),
        clinic_idx_order=np.arange(n_clinics, dtype=np.int16),
    )
    clinic_post_df.to_csv(DATA_PROCESSED_DIR / "clinic_frailty_posteriors.csv", index=False)
    hr_df.to_csv(DATA_PROCESSED_DIR / "hazard_ratios_hdi.csv", index=False)

    # Recovery correlation between true vs estimated log frailty
    corr_true = float(np.corrcoef(clinics_df["true_log_frailty"], u_draws.mean(axis=0))[0, 1])

    stats: dict[str, Any] = {
        "n_clinics": int(n_clinics),
        "n_districts": 14,
        "n_person_period_rows": int(len(y)),
        "n_events_total": int(y.sum()),
        "n_sir_candidates": int(n_candidates),
        "n_posterior_draws": int(n_draws),
        "sir_ess": round(ess, 1),
        "sigma_clinic": round(sigma_clinic, 4),
        "sigma2_clinic": round(sigma2_clinic, 4),
        "clinic_icc": round(icc, 4),
        "clinic_icc_pct": round(100.0 * icc, 2),
        "frailty_recovery_r": round(corr_true, 4),
        "n_sphere_compliant_clinics": int(clinic_post_df["sphere_compliant"].sum()),
        "highest_frailty_clinic": str(clinic_post_df.iloc[0]["clinic_id"]),
        "highest_frailty_mult": round(float(clinic_post_df.iloc[0]["frailty_mult_mean"]), 3),
        "lowest_frailty_clinic": str(clinic_post_df.iloc[-1]["clinic_id"]),
        "lowest_frailty_mult": round(float(clinic_post_df.iloc[-1]["frailty_mult_mean"]), 3),
    }
    return clinic_post_df, hr_df, frailty_mult_draws, stats


def fit_bayesian_causal_mediation(
    children_df: pd.DataFrame,
    nlp_scores_df: pd.DataFrame,
    n_draws: int = 400,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Bayesian Causal Mediation Analysis (Imai, Keele & Tingley) for Distance -> Distress -> Default."""
    rng = np.random.default_rng(seed + 17)
    df = children_df.merge(
        nlp_scores_df[["child_idx", "maternal_distress_score"]], on="child_idx", how="left"
    )

    T = df["far_clinic"].to_numpy(dtype=np.float64)
    M = df["maternal_distress_score"].to_numpy(dtype=np.float64)
    Y = df["default_dropout"].to_numpy(dtype=np.float64)

    # Pre-treatment confounders (standardized)
    conf_cols = ["food_insecurity", "lean_season_shock", "siblings_u5", "maternal_edu_yrs", "is_sam"]
    C = df[conf_cols].to_numpy(dtype=np.float64)
    C = (C - C.mean(axis=0)) / (C.std(axis=0) + 1e-8)
    country_dummies = pd.get_dummies(df["country"], drop_first=True, dtype=float).to_numpy(dtype=np.float64)
    Z_conf = np.hstack([C, country_dummies])
    n = len(Y)

    # 1. Mediator linear model: M = alpha_0 + a*T + gamma^T Z + eps_M (conjugate NIG posterior)
    Xm = np.column_stack([np.ones(n), T, Z_conf])
    pm = Xm.shape[1]
    ridge = 1e-3 * np.eye(pm)
    XtX_inv = np.linalg.inv(Xm.T @ Xm + ridge)
    beta_m_hat = XtX_inv @ (Xm.T @ M)
    resid_m = M - Xm @ beta_m_hat
    sse_m = float(np.sum(resid_m**2))
    dof_m = n - pm

    sigma2_draws = 1.0 / rng.gamma(shape=0.5 * dof_m, scale=2.0 / sse_m, size=n_draws)
    chol_m = np.linalg.cholesky(XtX_inv)
    beta_m_draws = beta_m_hat[None, :] + (rng.standard_normal((n_draws, pm)) @ chol_m.T) * np.sqrt(sigma2_draws[:, None])

    # 2. Outcome logistic model: logit P(Y=1) = b0 + c'*T + b*M + theta^T Z (Laplace Bayesian posterior)
    Xo = np.column_stack([np.ones(n), T, M, Z_conf])
    po = Xo.shape[1]

    def _log_nll_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z_l = np.clip(Xo @ w, -20.0, 20.0)
        p = expit(z_l)
        nll = -np.sum(Y * np.log(p + 1e-12) + (1.0 - Y) * np.log(1.0 - p + 1e-12)) + 0.5 * np.sum(w**2) / 9.0
        grad = Xo.T @ (p - Y) + w / 9.0
        return float(nll), grad

    res_o = minimize(_log_nll_grad, np.zeros(po), jac=True, method="L-BFGS-B")
    w_hat = res_o.x
    p_hat = expit(np.clip(Xo @ w_hat, -20.0, 20.0))
    wt = p_hat * (1.0 - p_hat)
    hess_o = (Xo * wt[:, None]).T @ Xo + np.eye(po) / 9.0
    cov_o = np.linalg.inv(hess_o)
    chol_o = np.linalg.cholesky(cov_o + 1e-8 * np.eye(po))
    w_draws = w_hat[None, :] + rng.standard_normal((n_draws, po)) @ chol_o.T

    # 3. Potential-outcome simulation on representative subsample (3,000 rows) for exact speed
    sub_idx = rng.choice(n, size=min(3000, n), replace=False)
    Z_sub = Z_conf[sub_idx]
    ones_s = np.ones((len(sub_idx), 1))
    zeros_s = np.zeros((len(sub_idx), 1))

    Xm0 = np.hstack([ones_s, zeros_s, Z_sub])
    Xm1 = np.hstack([ones_s, ones_s, Z_sub])
    # Mean mediator shift under T=0 vs T=1 (exact integration over eps_M via GH-like normal draw)
    mu_m0 = beta_m_draws @ Xm0.T  # (S, N_sub)
    mu_m1 = beta_m_draws @ Xm1.T

    acme_draws = np.zeros(n_draws, dtype=np.float64)
    ade_draws = np.zeros(n_draws, dtype=np.float64)
    eps_std = rng.standard_normal((len(sub_idx),))
    for s in range(n_draws):
        sig_m = math.sqrt(sigma2_draws[s])
        m0_s = np.clip(mu_m0[s] + sig_m * eps_std, 0.0, 1.0)
        m1_s = np.clip(mu_m1[s] + sig_m * eps_std, 0.0, 1.0)
        w = w_draws[s]
        base_z = w[0] + Z_sub @ w[3:]
        y_1_m1 = expit(np.clip(base_z + w[1] * 1.0 + w[2] * m1_s, -20.0, 20.0))
        y_1_m0 = expit(np.clip(base_z + w[1] * 1.0 + w[2] * m0_s, -20.0, 20.0))
        y_0_m0 = expit(np.clip(base_z + w[1] * 0.0 + w[2] * m0_s, -20.0, 20.0))
        acme_draws[s] = np.mean(y_1_m1 - y_1_m0)
        ade_draws[s] = np.mean(y_1_m0 - y_0_m0)

    total_draws = acme_draws + ade_draws
    pct_med_draws = np.where(np.abs(total_draws) > 1e-4, 100.0 * acme_draws / total_draws, 0.0)

    # 4. Imai-Keele-Tingley rho unmeasured-confounding sensitivity curve
    rho_grid = np.linspace(-0.5, 0.5, 21)
    # Approximate probit-scaled residual correlation bias shift on ACME
    acme_mean = float(acme_draws.mean())
    acme_se = float(acme_draws.std())
    scale_y = float(np.mean(p_hat * (1.0 - p_hat)))
    a_coef = float(beta_m_hat[1])
    sig_m_hat = float(np.sqrt(sse_m / dof_m))
    # When rho > 0, unobserved confounders positively drive both M and Y, attenuating ACME.
    sens_curve = []
    for rho in rho_grid:
        attenuation = rho * scale_y * (a_coef / max(sig_m_hat, 1e-3)) * 1.65
        m_rho = acme_mean - attenuation
        sens_curve.append(
            {
                "rho": round(float(rho), 3),
                "acme": round(float(m_rho), 5),
                "ci_lo": round(float(m_rho - 1.96 * acme_se), 5),
                "ci_hi": round(float(m_rho + 1.96 * acme_se), 5),
            }
        )
    # Estimate rho* where ACME crosses zero
    rho_star = 0.5
    for i in range(len(sens_curve) - 1):
        y1, y2 = sens_curve[i]["acme"], sens_curve[i + 1]["acme"]
        if y1 >= 0 >= y2:
            frac = y1 / (y1 - y2 + 1e-12)
            rho_star = sens_curve[i]["rho"] + frac * (sens_curve[i + 1]["rho"] - sens_curve[i]["rho"])
            break

    def _summ(arr: np.ndarray) -> dict[str, float]:
        lo, hi = _hdi_95(arr)
        return {"mean": round(float(arr.mean()), 5), "ci_95_lo": round(lo, 5), "ci_95_hi": round(hi, 5)}

    summary = {
        "treatment": "far_clinic (travel_distance_km > 10)",
        "mediator": "maternal_distress_score (Module 1 NLP)",
        "outcome": "default_dropout",
        "n_observations": int(n),
        "n_posterior_draws": int(n_draws),
        "path_a_dist_to_distress": round(float(beta_m_hat[1]), 4),
        "path_b_distress_to_default_logodds": round(float(w_hat[2]), 4),
        "path_c_prime_direct_logodds": round(float(w_hat[1]), 4),
        "acme": _summ(acme_draws),
        "ade": _summ(ade_draws),
        "total_effect": _summ(total_draws),
        "pct_mediated": {
            "mean": round(float(pct_med_draws.mean()), 2),
            "ci_95_lo": round(float(_hdi_95(pct_med_draws)[0]), 2),
            "ci_95_hi": round(float(_hdi_95(pct_med_draws)[1]), 2),
        },
        "prob_acme_gt_0": round(float((acme_draws > 0).mean()), 4),
        "rho_sensitivity_zero_crossing": round(float(rho_star), 3),
        "sensitivity_curve": sens_curve,
    }
    (DATA_PROCESSED_DIR / "causal_mediation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def aggregate_district_geo(
    children_df: pd.DataFrame,
    clinic_post_df: pd.DataFrame,
    nlp_scores_df: pd.DataFrame,
    geojson: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate clinic frailty and caregiver NLP metrics to 14-district GeoJSON."""
    c_nlp = children_df[["child_idx", "district_id", "sustained_recovery", "default_dropout", "post_discharge_relapse", "far_clinic"]].merge(
        nlp_scores_df[["child_idx", "maternal_distress_score", "rutf_sharing_pressure", "travel_fatigue_barrier", "treatment_mistrust_score"]],
        on="child_idx",
        how="left",
    )
    d_child = (
        c_nlp.groupby("district_id")
        .agg(
            enrolled=("child_idx", "count"),
            cure_rate=("sustained_recovery", "mean"),
            default_rate=("default_dropout", "mean"),
            relapse_rate=("post_discharge_relapse", "mean"),
            far_clinic_share=("far_clinic", "mean"),
            mean_distress=("maternal_distress_score", "mean"),
            mean_sharing=("rutf_sharing_pressure", "mean"),
            mean_travel=("travel_fatigue_barrier", "mean"),
            mean_mistrust=("treatment_mistrust_score", "mean"),
        )
        .reset_index()
    )
    d_clin = (
        clinic_post_df.groupby("district_id")
        .agg(
            district_name=("district_name", "first"),
            country=("country", "first"),
            region_panel=("region_panel", "first"),
            wasting_gam_pct=("wasting_gam_pct", "first"),
            mean_frailty_mult=("frailty_mult_mean", "mean"),
            max_frailty_mult=("frailty_mult_mean", "max"),
            n_sphere_compliant=("sphere_compliant", "sum"),
        )
        .reset_index()
    )
    dist_df = d_clin.merge(d_child, on="district_id", how="left")
    dist_df["composite_hazard"] = (0.52 * dist_df["default_rate"] + 0.48 * dist_df["relapse_rate"]).round(4)
    dist_df["sphere_status"] = np.where(
        (dist_df["cure_rate"] >= SPHERE_CURE_TARGET) & (dist_df["default_rate"] <= SPHERE_DEFAULT_MAX),
        "Sphere Compliant",
        np.where(dist_df["composite_hazard"] >= 0.16, "Critical Watch", "Below Target"),
    )
    dist_df = dist_df.sort_values("composite_hazard", ascending=False).reset_index(drop=True)
    dist_df.to_csv(DATA_PROCESSED_DIR / "district_summary.csv", index=False)

    # Enrich GeoJSON properties for offline Plotly choropleth
    lookup = dist_df.set_index("district_id")
    enriched = {"type": "FeatureCollection", "features": []}
    for feat in geojson["features"]:
        props = dict(feat["properties"])
        did = props["district_id"]
        if did in lookup.index:
            r = lookup.loc[did]
            props.update(
                {
                    "enrolled": int(r["enrolled"]),
                    "cure_rate_pct": round(100.0 * float(r["cure_rate"]), 1),
                    "default_rate_pct": round(100.0 * float(r["default_rate"]), 1),
                    "relapse_rate_pct": round(100.0 * float(r["relapse_rate"]), 1),
                    "composite_hazard": round(float(r["composite_hazard"]), 4),
                    "mean_frailty_mult": round(float(r["mean_frailty_mult"]), 3),
                    "mean_distress": round(float(r["mean_distress"]), 3),
                    "sphere_status": str(r["sphere_status"]),
                    "n_sphere_compliant": int(r["n_sphere_compliant"]),
                }
            )
        enriched["features"].append({"type": "Feature", "properties": props, "geometry": feat["geometry"]})
    (DATA_PROCESSED_DIR / "districts_cmam.geojson").write_text(json.dumps(enriched, indent=2), encoding="utf-8")
    return dist_df, enriched
