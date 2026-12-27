"""Programmatic generator for notebooks/end_to_end_narrative.ipynb (nbformat v4).

Builds a self-contained study guide, design-rationale walkthrough, live scoring and
routing demo, and 10-question technical interview defense playbook grounded in exact
verified metrics from data/processed/pipeline_summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = REPO_ROOT / "data" / "processed" / "pipeline_summary.json"
NB_PATH = REPO_ROOT / "notebooks" / "end_to_end_narrative.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def build_notebook() -> Path:
    s = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    ch = s["cohort"]
    m1 = s["module_1_caregiver_nlp"]
    m2 = s["module_2_deep_trajectory"]
    m3 = s["module_3_bayesian_frailty"]
    med = s["module_3_causal_mediation"]
    m4 = s["module_4_ml_conformal"]
    cv = s["module_4_cvar_router"]

    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    nb.cells = [
        md(
            f"""
# CMAM malnutrition relapse early warning: mastery guide and interview defense

Longitudinal deep learning, Bayesian shared-frailty recurrent survival, caregiver distress NLP, and split conformal outreach routing across `{ch['n_districts']}` districts and `{ch['n_clinics']}` clinics in Kenya, Ethiopia, Somalia, and Malawi.

- Enrolled cohort: `{ch['n_children']:,}` children and `{ch['n_visits']:,}` weekly anthropometric visits (mean `{ch['mean_visits_per_child']:.2f}` visits per child).
- Baseline provenance: `{s['baseline_provenance']}` (DHS Program REST API and World Bank Open Data API with offline cache fallback).
- Verified CPU runtime: `{s['runtime_seconds']:.2f}s` (`RANDOM_SEED = {s['random_seed']}`).

## Parameter and metric dictionary

| Symbol or metric | Module | Plain-English meaning | Verified result |
| :--- | :--- | :--- | :--- |
| `MUAC` (mm) | Clinical | Mid-upper arm circumference; `< 115 mm` marks Severe Acute Malnutrition (SAM), `>= 125 mm` marks discharge | `{ch['sam_share_pct']:.1f}%` SAM at admission |
| `WHZ` | Clinical | Weight-for-height z-score; `< -2` wasting, `< -3` severe wasting | Anchored to DHS/WB baselines |
| Sphere cure / default | Clinical | Humanitarian OTP standards: cure `>= 75%`, default `<= 15%` | Cure `{ch['cure_rate_pct']:.1f}%`, default `{ch['default_rate_pct']:.1f}%` |
| `hitl_review_flag` | Mod 1 | Routes ambiguous Swahili idioms or high epistemic uncertainty notes to human supervisors | `{m1['hitl_flagged_count']:,}` notes (`{m1['hitl_flagged_pct']:.1f}%`), idiom recall `{m1['ambiguous_idiom_hitl_recall_pct']:.1f}%` |
| `Beta-Binomial SD` | Mod 1 | Posterior standard deviation across `{m1['n_beta_draws']}` Beta draws combining MC Dropout and lexicon divergence | Mean val R2 `{m1['mean_val_r2']:.3f}`, MAE `{m1['mean_val_mae']:.3f}` |
| `CIF_k(H)` | Mod 2 | Cause-specific cumulative incidence probability for Default (`k=1`) or Relapse (`k=2`) at `H = 2, 4, 8` weeks post-landmark | H=8w AUROC `{m2['auroc_default']['h8w']:.3f}` / `{m2['auroc_relapse']['h8w']:.3f}` |
| `L_CR-NLL + L_rank` | Mod 2 | Competing-risks negative log-likelihood plus pairwise concordance and Brier calibration penalties | Combined IBS `{m2['ibs_combined']:.4f}` |
| `u_c ~ N(0, sigma^2)` | Mod 3 | Clinic-level shared log-frailty multiplier separating operational bottlenecks from household risk | `sigma = {m3['sigma_clinic']:.3f}`, SIR ESS `{m3['sir_ess']:.1f}` |
| `ICC_clinic` | Mod 3 | Share of latent hazard variance explained by clinic-level factors (`sigma^2 / (sigma^2 + pi^2/6)`) | `{m3['clinic_icc_pct']:.1f}%` (true recovery `r = {m3['frailty_recovery_r']:.3f}`) |
| `ACME` / `ADE` | Mod 3 | Indirect effect of distance (`> 10 km`) on default via maternal distress vs. direct distance effect | `+{med['acme']['mean']*100:.2f} pp` / `+{med['ade']['mean']*100:.2f} pp` (`{med['pct_mediated']['mean']:.1f}%` mediated) |
| `rho*` | Mod 3 | Unmeasured residual correlation needed to erase ACME to zero | `rho* = {med['rho_sensitivity_zero_crossing']:.3f}` |
| `IBS` / `CRPS` | Mod 4 | Proper scoring rules for competing-risks calibration and continuous time-to-default accuracy | Deep IBS `{m4['deep_ibs']:.4f}`, LGB IBS `{m4['lgb_ibs']:.4f}`, Ens CRPS `{m4['ensemble_crps_time']:.3f}` |
| Conformal 90% cov. | Mod 4 | Finite-sample held-out coverage of Vovk (2012) PAC locally weighted split conformal intervals (`n = {m4['n_test']:,}`) | `{m4['conformal_coverage_90_pct']:.2f}%` (mean width `{m4['conformal_mean_width_90_weeks']:.2f}` wk) |
| `CVaR_90` retained | Mod 4 | Expected retained cured children guarding the worst 10% of posterior clinic frailty draws | `{cv['bayesian_cvar_router']['mean_retained']:.1f}` vs. queue `{cv['unweighted_queue']['mean_retained']:.1f}` (`{cv['lift_vs_unweighted_pct']:+.1f}%`) |
            """
        ),
        code(
            """
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, display

REPO_ROOT = Path.cwd().resolve()
if REPO_ROOT.name == "notebooks":
    REPO_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_PROCESSED = REPO_ROOT / "data" / "processed"
ASSETS = REPO_ROOT / "assets"

summary = json.loads((DATA_PROCESSED / "pipeline_summary.json").read_text(encoding="utf-8"))
district_df = pd.read_csv(DATA_PROCESSED / "district_summary.csv")
clinic_df = pd.read_csv(DATA_PROCESSED / "clinic_frailty_posteriors.csv")
bench_df = pd.read_csv(DATA_PROCESSED / "model_benchmark.csv")
subgroup_df = pd.read_csv(DATA_PROCESSED / "conformal_subgroup_audit.csv")
hr_df = pd.read_csv(DATA_PROCESSED / "hazard_ratios_hdi.csv")

print(f"{summary['project']} | runtime={summary['runtime_seconds']:.2f}s | provenance={summary['baseline_provenance']}")
district_df[["district_id", "district_name", "country", "enrolled", "cure_rate", "default_rate", "relapse_rate", "mean_frailty_mult", "sphere_status"]]
            """
        ),
        md(
            """
## Why we chose a two-layer Bi-GRU with landmarked temporal attention

Static admission snapshots treat a child who stalled in week 3 identically to a child gaining MUAC steadily, and they miss missed-visit streaks that precede dropout. Evaluating only the first `4` clinic visits (`MAX_SEQ_LEN = 4`) creates a strict landmark prediction design: the model never sees post-landmark visit counts or late-stage deterioration, preventing target leakage while learning early anthropometric slopes and attendance disruption. Adding a masked Bahdanau attention layer lets clinicians inspect which specific week drove risk escalation, and simplex-normalized cumulative increments enforce valid competing-risks probabilities (`CIF_1 + CIF_2 < 1` and monotone across horizons) without post-hoc clipping.
            """
        ),
        code(
            """
display(Image(filename=str(ASSETS / "east_africa_cmam_map.png"), width=980))
display(Image(filename=str(ASSETS / "caregiver_nlp_drivers.png"), width=980))
display(Image(filename=str(ASSETS / "deep_trajectory_attention.png"), width=980))
            """
        ),
        md(
            """
## Why Bayesian shared frailty isolates clinic bottlenecks from household risk

Default and relapse cluster inside specific clinics because of stockouts, crowding, harsh communication, or weak follow-up. Pooling all 42 clinics into a single regression conflates clinic operational failure with household poverty, blaming caregivers for clinic-side problems. The discrete-time complementary log-log shared-frailty model fits a random intercept `u_c ~ N(0, sigma_clinic^2)` across recurrent admission and post-discharge relapse episodes, recovering true clinic frailty with correlation `r = {m3['frailty_recovery_r']:.3f}` and quantifying how much latent variance originates at the clinic level (`ICC = {m3['clinic_icc_pct']:.1f}%`). Sampling-Importance-Resampling with a multivariate Student-t proposal produces `400` posterior draws (`ESS = {m3['sir_ess']:.1f}`) that flow directly into the `CVaR_90` outreach optimizer.

## Why causal mediation proves psychosocial support belongs beside transport vouchers

A standard regression coefficient on travel distance (`> 10 km`) cannot tell a program manager how much dropout stems from bus fare and walking time versus maternal exhaustion and cognitive overload. Applying the Imai, Keele, and Tingley mediation framework decomposes the total effect of distance (`+{med['total_effect']['mean']*100:.2f} pp`) into the Average Causal Mediation Effect operating through maternal distress (`ACME = +{med['acme']['mean']*100:.2f} pp`, `{med['pct_mediated']['mean']:.1f}%` mediated) and the Average Direct Effect (`ADE = +{med['ade']['mean']*100:.2f} pp`). Even if a voucher removes the physical fare barrier, ignoring the psychological load leaves a measurable share of default risk unaddressed.
            """
        ),
        code(
            """
display(Image(filename=str(ASSETS / "bayesian_frailty_mediation.png"), width=980))
hr_df
            """
        ),
        md(
            """
## Why split conformal prediction gives finite-sample coverage guarantees

MC Dropout credible intervals measure internal neural parameter variance under the model's assumptions, yet humanitarian coordinators need distribution-free guarantees that predicted time-to-default windows capture the true event week at least 90% of the time. By calibrating normalized absolute residuals on a held-out split (`n = {m4['n_cal']:,}`) with a Vovk (2012) training-conditional PAC margin (`delta = 0.05`), locally weighted split conformal prediction achieves `{m4['conformal_coverage_90_pct']:.2f}%` empirical coverage on the test split (`n = {m4['n_test']:,}`) with mean width `{m4['conformal_mean_width_90_weeks']:.2f}` weeks. Auditing parity across countries and maternal distress tertiles checks that coverage stays balanced across vulnerable groups.
            """
        ),
        code(
            """
display(Image(filename=str(ASSETS / "conformal_cvar_retention.png"), width=980))
print("--- Model Benchmark (DynamicCMAMNet vs. LightGBM vs. Ensemble) ---")
display(bench_df)
print("--- Split Conformal 90% Subgroup Coverage Audit ---")
display(subgroup_df)
            """
        ),
        code(
            """
from src.caregiver_nlp import LiveCaregiverNoteScorer
from src.ml_conformal_triage import optimize_cvar_retention

scorer = LiveCaregiverNoteScorer()
sample_notes = [
    "MUAC 112mm. mama amechoka sana, feels hopeless and cries after sleepless nights caring alone. walked 4 hours, njia imekatika na mafuriko.",
    "MUAC 115mm. mama anasema nyumbani ni mzito sana leo, roho imelala kidogo, tutarudi siku nzuri.",
]
for txt in sample_notes:
    out = scorer.score_note(txt)
    print(f"NOTE: {txt}")
    print(f"  distress={out['scores']['maternal_distress_score']['mean']:.2f} | travel={out['scores']['travel_fatigue_barrier']['mean']:.2f} | HITL={out['hitl_review_flag']} | {out['recommendation']['primary_driver']}")

frailty_draws = np.load(DATA_PROCESSED / "clinic_frailty_draws.npz")["frailty_mult_draws"].astype(np.float64)
alloc_df, cvar_res = optimize_cvar_retention(clinic_df, frailty_draws, chw_visit_capacity=1200, voucher_budget_usd=18000.0, cvar_weight=0.35)
print(f"\\nCVaR_90 Router: {cvar_res['bayesian_cvar_router']['mean_retained']:.1f} retained [{cvar_res['bayesian_cvar_router']['ci_95_lo']:.0f}, {cvar_res['bayesian_cvar_router']['ci_95_hi']:.0f}] vs Unweighted {cvar_res['unweighted_queue']['mean_retained']:.1f} ({cvar_res['lift_vs_unweighted_pct']:+.1f}%)")
alloc_df[["clinic_id", "country", "frailty_mult_mean", "chw_visits_assigned", "vouchers_assigned", "expected_retained_children", "projected_sphere_compliant"]].head(8)
            """
        ),
        md(
            f"""
## Technical interview defense playbook (UNICEF, ACF, IRC, MSF, World Bank)

### Q1. How did you prevent outcome leakage in the longitudinal deep learning model?
Early prototypes feeding full visit sequences leaked length and late-stage deterioration directly into the encoder, inflating AUROC artificially above `0.99`. I switched both `DynamicCMAMNet` and `LightGBM` to a strict 4-week landmark window (`MAX_SEQ_LEN = 4`), predicting competing events across post-landmark program weeks `5, 8, and 12`. That yields leak-free H=8w AUROC of `{m2['auroc_default']['h8w']:.3f}` for default (`{m4['ensemble_auroc_def_h8']:.3f}` blended ensemble) and `{m2['auroc_relapse']['h8w']:.3f}` for relapse (`{m4['ensemble_auroc_rel_h8']:.3f}` ensemble).

### Q2. Why keep both a PyTorch Bi-GRU and LightGBM in the same system?
A 2-layer Bi-GRU with additive temporal attention handles irregular visit sequences natively and exposes visit-level weights showing clinicians when risk spiked. LightGBM remains strong on structured summary features (IBS `{m4['lgb_ibs']:.4f}` vs. deep `{m4['deep_ibs']:.4f}`). Blending them improves both H=8w discrimination (`{m4['ensemble_auroc_def_h8']:.3f}`) and continuous CRPS (`{m4['ensemble_crps_time']:.3f}` vs. `{m4['lgb_crps_time']:.3f}` LightGBM and `{m4['deep_crps_time']:.3f}` deep).

### Q3. How does the simplex competing-risks head avoid invalid probabilities?
Default and post-discharge relapse are mutually exclusive competing outcomes. Softmaxing `2K + 1` increment logits (`K = 3` horizons plus survival mass) and taking cumulative sums within each cause guarantees `CIF_k(2) <= CIF_k(4) <= CIF_k(8)` and `CIF_1(H) + CIF_2(H) < 1` mathematically on every forward pass, with zero post-hoc clipping.

### Q4. Why use bilingual code-switched NLP with a human-in-the-loop gate?
Real CHW notes in East Africa blend English shorthand with Swahili expressions and regional metaphors. Training `CaregiverDistressNet` only on non-ambiguous notes achieves mean held-out R2 `{m1['mean_val_r2']:.3f}` (`MAE = {m1['mean_val_mae']:.3f}`), while 200-draw Beta-Binomial uncertainty flags `{m1['hitl_flagged_pct']:.1f}%` of the corpus for supervisor review and catches `{m1['ambiguous_idiom_hitl_recall_pct']:.1f}%` of planted ambiguous idioms. No automated score denies care.

### Q5. What did the Bayesian shared-frailty survival model reveal about clinic quality?
Across `{m3['n_clinics']}` clinics and `{m3['n_person_period_rows']:,}` recurrent person-period rows (`{m3['n_events_total']:,}` events), the clinic random-frailty standard deviation is `sigma = {m3['sigma_clinic']:.3f}`, corresponding to a latent variance partition ICC of `{m3['clinic_icc_pct']:.1f}%`. Posterior mean frailties correlate strongly with ground truth (`r = {m3['frailty_recovery_r']:.3f}`), spanning `{m3['lowest_frailty_mult']:.2f}x` at `{m3['lowest_frailty_clinic']}` to `{m3['highest_frailty_mult']:.2f}x` at `{m3['highest_frailty_clinic']}`.

### Q6. How do you know the Laplace + Student-t SIR posterior approximation converged cleanly?
Exact analytical gradients drive `L-BFGS-B` MAP optimization, updated through four Empirical Bayes Laplace variance rounds. Drawing `800` candidates from a fat-tailed multivariate Student-t proposal (`nu = 8`) and resampling to `400` posterior draws yields an Effective Sample Size of `{m3['sir_ess']:.1f}` (`{100.0*m3['sir_ess']/m3['n_sir_candidates']:.1f}%` proposal efficiency), well above the degeneracy floor.

### Q7. How should an ACF or UNICEF nutrition advisor act on the causal mediation result?
Living more than 10 km from a clinic increases default risk by `+{med['total_effect']['mean']*100:.2f}` percentage points (`95% CI [{med['total_effect']['ci_95_lo']*100:.2f}, {med['total_effect']['ci_95_hi']*100:.2f}]`). About `{med['pct_mediated']['mean']:.1f}%` of that effect (`ACME = +{med['acme']['mean']*100:.2f} pp`) operates through maternal psychological distress, while `+{med['ade']['mean']*100:.2f} pp` is direct travel burden. Transport vouchers address the direct path, and brief PM+ peer support plus empathetic CHW check-ins address the mediated path.

### Q8. How fragile is the mediation claim to unmeasured confounding?
The Imai, Keele, and Tingley sensitivity analysis estimates `rho* = {med['rho_sensitivity_zero_crossing']:.3f}` as the residual error correlation between the mediator and outcome models needed to push ACME to zero. Because moderate unobserved shocks (such as sudden bereavement or displacement) could shift `rho` near that range, I frame the finding as decision-guiding evidence to pair psychosocial support with vouchers, to be tested in a prospective cluster-randomized trial.

### Q9. What do split conformal prediction intervals guarantee that MC Dropout does not?
MC Dropout intervals rely on parametric dropout priors and can under-cover under skewness. Locally weighted split conformal prediction calibrates normalized absolute residuals on `n = {m4['n_cal']:,}` held-out children with a Vovk (2012) PAC margin (`delta = 0.05`), delivering `{m4['conformal_coverage_90_pct']:.2f}%` empirical coverage at the `90%` nominal target (and `{m4['conformal_coverage_95_pct']:.2f}%` at `95%`), with subgroup coverage spanning `{m4['min_subgroup_coverage_90_pct']:.1f}%` to `{m4['max_subgroup_coverage_90_pct']:.1f}%`.

### Q10. Why optimize `CVaR_90` rather than expected retained children alone?
Allocating purely by expected value over-concentrates outreach in a few extreme clinics where stockouts and staffing overload erode real-world impact. Maximizing `(1 - lambda) E[R] + lambda CVaR_90(R)` over `400` posterior clinic frailty draws hedges the worst 10% of scenarios. At `1,200` CHW visits and `$18,000` in transport vouchers, the router retains `{cv['bayesian_cvar_router']['mean_retained']:.1f}` children (`95% CI [{cv['bayesian_cvar_router']['ci_95_lo']:.0f}, {cv['bayesian_cvar_router']['ci_95_hi']:.0f}]`), beating the unweighted queue by `{cv['lift_vs_unweighted_pct']:+.1f}%` and distance-only vouchers by `{cv['lift_vs_distance_only_pct']:+.1f}%`, lifting `{cv['clinics_lifted_to_sphere']}` additional clinics to Sphere compliance (`{cv['projected_sphere_compliant']}/42` total).
            """
        ),
    ]

    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.validate(nb)
    nbf.write(nb, NB_PATH)
    return NB_PATH


if __name__ == "__main__":
    p = build_notebook()
    print(f"Built {p}")
