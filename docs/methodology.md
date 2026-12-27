# Methodology and mathematical derivations

This document specifies the four statistical and machine learning modules inside `cmam-malnutrition-relapse-early-warning`, their data-generating anchor points, and exact inference routines implemented in `src/`.

## 1. Real-world baseline calibration and longitudinal cohort (`src/data_loader.py`)

Subnational wasting (`WHZ < -2`), stunting (`HAZ < -2`), underweight, and maternal antenatal care indicators are fetched from the DHS Program REST API (`CN_NUTS_C_WH2`, `CN_NUTS_C_HA2`, `RH_ANCP_W_SKP`) and the World Bank Open Data API (`SH.STA.MALN.ZS`, Joint Malnutrition Estimates mirror), with automatic caching to `data/raw/dhs_unicef_baselines.json`. An embedded empirical snapshot covers Kenya (KDHS 2022), Ethiopia (EMDHS 2019), Somalia (SHDS 2020 / FSNAU SMART), and Malawi (MDHS/MICS).

A plug-and-play parser (`parse_dhs_kr_file`) accepts raw DHS Children's Recode (`KR`) `.csv` or `.dta` files, removes missing sentinel codes (`>= 9990`), converts implied-decimal anthropometric z-scores (`hw70`, `hw72`), and standardizes covariates (`v024`, `v106`, `v190`, `b19`/`hw1`, `v467d`).

Using those country baselines, the cohort generator constructs `N = 18,000` enrolled children (`~115,000` weekly follow-up visits) across `14` districts and `42` clinics (1 Stabilization Center and 2 Outpatient Therapeutic Programs per district). Clinic-level latent random log-frailty follows $u_c \sim \mathcal{N}(0, 0.42^2)$, centered to zero mean. Behavioral drivers encode three public health theories:

- Under maternal mental health and cognitive load theory, travel distance (`> 10 km`), household food insecurity, and lean-season shocks elevate maternal distress, raising default hazard.
- Under the Health Belief Model, long travel times, flood-cut paths, and lost daily wages raise travel fatigue and missed clinic visits.
- Under intra-household resource allocation norms, additional siblings under five and food scarcity drive RUTF sachet sharing, reducing MUAC velocity and elevating post-discharge relapse hazard.

## 2. Module 1: Bilingual caregiver distress NLP (`src/caregiver_nlp.py`)

Each CHW intake note $d_i$ ($i = 1, \dots, 18{,}000$) mixes English and Swahili clinical phrases. Feature extraction concatenates:

1. A 12-dimensional bilingual psycholinguistic vector (domain cue densities across four barrier axes, Swahili code-switch ratio, negation markers, idiomatic ambiguity cue density, note length, and MUAC notation indicator).
2. A 48-dimensional semantic projection from sublinear TF-IDF (`1,200` unigrams and bigrams) reduced with `TruncatedSVD`.

The PyTorch multi-task encoder `CaregiverDistressNet` maps $\mathbf{x}_i \in \mathbb{R}^{60}$ through:

$$\mathbf{h}_i = \mathrm{GELU}\bigl(\mathrm{LayerNorm}(W_1 \mathbf{x}_i + \mathbf{b}_1)\bigr) \in \mathbb{R}^{64}, \quad \mathbf{e}_i = \mathrm{GELU}\bigl(\mathrm{LayerNorm}(W_2 \mathbf{h}_i + \mathbf{b}_2)\bigr) \in \mathbb{R}^{16}$$

$$\hat{\boldsymbol{\mu}}_i = \sigma(W_3 \tilde{\mathbf{e}}_i + \mathbf{b}_3) \in (0, 1)^4$$

Training uses Smooth L1 loss on non-ambiguous training notes so metaphorical Swahili idioms remain uncorrupted by overconfident label fitting. The dense 16-dimensional embedding $\mathbf{e}_i$ feeds directly into Modules 2 and 4.

### Beta-Binomial epistemic uncertainty and human-in-the-loop gate

Let $\hat{\sigma}_{i,j}^{\text{MC}}$ denote the standard deviation across $T = 12$ MC Dropout forward passes, $\Delta_{i,j} = |\hat{\mu}_{i,j} - \ell_{i,j}|$ the divergence from the bilingual lexicon prior $\ell_{i,j}$, and $a_i$ the idiomatic ambiguity cue count. Effective posterior precision shrinks as uncertainty cues rise:

$$\kappa_{i,j} = \mathrm{clip}\!\left(\frac{38}{1 + 18 \hat{\sigma}_{i,j}^{\text{MC}} + 4.5 \Delta_{i,j} + 4.2 a_i},\; 3.2,\; 42.0\right)$$

$$p_{i,j}^{(s)} \sim \mathrm{Beta}\!\bigl(\kappa_{i,j} \hat{\mu}_{i,j},\; \kappa_{i,j}(1 - \hat{\mu}_{i,j})\bigr), \quad s = 1, \dots, 200$$

Notes whose mean posterior standard deviation crosses the 90th-percentile threshold or whose idiomatic cue density triggers (`a_i >= 0.5`) receive `hitl_review_flag = 1`, routing them to bilingual CHW supervisors before automated intervention assignment.

## 3. Module 2: Dynamic longitudinal trajectory network (`src/deep_joint_trajectory.py`)

Let $\mathbf{X}_i = (\mathbf{x}_{i,1}, \dots, \mathbf{x}_{i,L_i})$ be child $i$'s early landmark sequence of weekly clinical measurements (`MUAC_mm`, `WHZ`, `delta_MUAC`, `edema_flag`, `missed_visit_streak`, `rainfall_anomaly`), restricted to the first $T_{\max} = 4$ clinic visits with boolean validity mask $m_{i,t} \in \{0, 1\}$. Landmarking at week 4 prevents future observation-length or post-event leakage when predicting forward default and relapse incidence.

### Two-layer Bi-GRU with masked Bahdanau temporal attention

A 2-layer bidirectional GRU (`hidden_size = 32` per direction) produces hidden states $\mathbf{h}_{i,t} \in \mathbb{R}^{64}$. Masked additive attention computes visit-level escalation weights:

$$e_{i,t} = \mathbf{v}^\top \tanh(W_h \mathbf{h}_{i,t} + \mathbf{b}_a), \qquad \alpha_{i,t} = \frac{\exp(e_{i,t}) \, m_{i,t}}{\sum_{\tau=1}^{T_{\max}} \exp(e_{i,\tau}) \, m_{i,\tau}}, \qquad \mathbf{c}_i = \sum_{t=1}^{T_{\max}} \alpha_{i,t} \mathbf{h}_{i,t}$$

### Gated residual fusion and competing-risks cumulative incidence head

Static household covariates (10 dimensions) and Module 1 NLP embeddings (16 dimensions) are projected to $\mathbf{s}_i \in \mathbb{R}^{64}$ and combined with $\mathbf{c}_i$ via a gated residual block:

$$\mathbf{g}_i = \sigma\bigl(W_g [\mathbf{c}_i; \mathbf{s}_i] + \mathbf{b}_g\bigr), \qquad \mathbf{z}_i = \mathrm{LayerNorm}\bigl(\mathbf{c}_i + \mathbf{g}_i \odot \mathbf{s}_i\bigr)$$

To enforce exact competing-risks validity across horizons $H \in \{2, 4, 8\}$ weeks post-stabilization (program weeks 5, 8, and 12), the output head maps logits onto a $(2K + 1)$-simplex via softmax:

$$(\delta_{i,1}^{(1)}, \dots, \delta_{i,K}^{(1)},\; \delta_{i,1}^{(2)}, \dots, \delta_{i,K}^{(2)},\; \pi_{i,\text{surv}}) = \mathrm{softmax}(W_o \mathbf{u}_i + \mathbf{b}_o)$$

$$\mathrm{CIF}_{i,k}(H_j) = \sum_{m=1}^{j} \delta_{i,m}^{(k)}, \quad k \in \{1\text{ (Default)},\; 2\text{ (Relapse)}\}$$

This parameterization guarantees $\mathrm{CIF}_{i,k}(H_1) \le \mathrm{CIF}_{i,k}(H_2) \le \mathrm{CIF}_{i,k}(H_3)$ and $\mathrm{CIF}_{i,1}(H_j) + \mathrm{CIF}_{i,2}(H_j) < 1$ identically without post-hoc clipping.

### Composite training loss and MC Dropout uncertainty

The network minimizes:

$$\mathcal{L} = \mathcal{L}_{\text{CR-NLL}} + 0.35\,\mathcal{L}_{\text{Brier}} + 0.25\,\mathcal{L}_{\text{rank}}(H_3) + 0.14\,\mathcal{L}_{\text{Huber}}(t_i)$$

where $\mathcal{L}_{\text{CR-NLL}}$ is the multi-horizon competing-risks categorical negative log-likelihood, $\mathcal{L}_{\text{rank}}$ is a differentiable pairwise logistic concordance loss on 8-week risk, and $\mathcal{L}_{\text{Huber}}$ supervises the continuous time-to-default head. At inference, $T = 30$ stochastic MC Dropout forward passes produce posterior predictive means, 50% and 90% credible bands, and averaged temporal attention weights.

## 4. Module 3: Bayesian shared-frailty survival and causal mediation (`src/bayesian_frailty_survival.py`)

### Discrete-time cloglog shared-frailty recurrent survival

Children enter Episode 1 (initial admission to default or recovery) and non-defaulters enter Episode 2 (post-discharge watch for relapse re-admission). Discretizing follow-up into four time bands $b \in \{1,\dots,4\}$ with exposure $\Delta_{i,b}$ weeks yields the complementary log-log hazard:

$$h_{i,c,b} = 1 - \exp\!\bigl(-\Delta_{i,b} \exp(\alpha_b + \mathbf{x}_i^\top \boldsymbol{\beta} + u_c)\bigr)$$

with weakly informative priors $\boldsymbol{\beta} \sim \mathcal{N}(0, 2.5^2 I)$ and clinic-level shared log-frailty $u_c \sim \mathcal{N}(0, \sigma_{\text{clinic}}^2)$ across $C = 42$ clinics. Exact analytical gradients drive `L-BFGS-B` MAP estimation, followed by Empirical Bayes Laplace variance updates:

$$\hat{\sigma}_{\text{clinic}}^{2\,(r+1)} = \frac{1}{C} \sum_{c=1}^{C} \bigl(\hat{u}_c^2 + \Sigma_{u_c, u_c}\bigr)$$

Posterior uncertainty is propagated with multivariate Student-$t$ ($\nu = 8$) Sampling-Importance-Resampling (`800` candidates resampled to `S = 400` posterior draws). The latent clinic-level intraclass correlation (variance partition coefficient) follows the extreme-value error variance $\pi^2 / 6$:

$$\mathrm{ICC}_{\text{clinic}} = \frac{\hat{\sigma}_{\text{clinic}}^2}{\hat{\sigma}_{\text{clinic}}^2 + \pi^2 / 6}$$

### Bayesian causal mediation (Imai, Keele and Tingley)

To separate psychological pathways from pure physical access barriers, we specify:

- Treatment $T$: living more than 10 km from the clinic (`far_clinic`).
- Mediator $M$: `maternal_distress_score` estimated by Module 1 NLP.
- Outcome $Y$: `default_dropout`.
- Pre-treatment confounders $Z$: food insecurity, lean-season shock, siblings under five, maternal education years, baseline SAM status, and country indicators.

Drawing $S = 400$ parameters from the conjugate Normal-Inverse-Gamma posterior of the linear mediator model $M \mid T, Z$ and the Laplace Gaussian posterior of the logistic outcome model $Y \mid T, M, Z$, we simulate potential outcomes $Y_i(t, M_i(t'))^{(s)}$ to obtain:

$$\mathrm{ACME} = \mathbb{E}[Y(1, M(1)) - Y(1, M(0))], \qquad \mathrm{ADE} = \mathbb{E}[Y(1, M(0)) - Y(0, M(0))]$$

$$\mathrm{Total\ Effect} = \mathrm{ACME} + \mathrm{ADE}, \qquad \%\text{ Mediated} = 100 \times \frac{\mathrm{ACME}}{\mathrm{Total\ Effect}}$$

Sensitivity analysis varies the unmeasured residual error correlation $\rho \in [-0.5, 0.5]$ to identify $\rho^*$, the confounding strength required to push ACME to zero.

## 5. Module 4: Benchmark, split conformal prediction, and CVaR routing (`src/ml_conformal_triage.py`)

### LightGBM benchmark and CRPS

Using identical Train (`10,800`), Calibration (`3,600`), and Test (`3,600`) splits from `cohort_splits.npz`, LightGBM binary classifiers predict Default and Relapse at $H = 2, 4, 8$ weeks from aggregated trajectory summaries, static covariates, NLP barrier scores, and 16-d embeddings. Head-to-head metrics report Time-Dependent AUROC, Integrated Brier Score (IBS), and Gaussian Continuous Ranked Probability Score (CRPS) on continuous time-to-default predictions.

### Locally weighted split conformal prediction (PAC finite-sample guarantee)

For continuous time-to-default prediction $\hat{\mu}(x)$ blending LightGBM (`0.55`) and `DynamicCMAMNet` (`0.45`), local residual scale $\hat{\sigma}(x)$ is estimated from LightGBM quantile regressors ($\alpha = 0.05, 0.95$): $\hat{\sigma}(x) = \max(0.55, \frac{1}{2}(\hat{q}_{0.95}(x) - \hat{q}_{0.05}(x)) / 1.28)$. On the held-out calibration split ($n_{\text{cal}} = 3{,}600$), normalized nonconformity scores $s_i = |y_i - \hat{\mu}(x_i)| / \hat{\sigma}(x_i)$ are calibrated with a Vovk (2012) training-conditional PAC margin ($\delta = 0.05$):

$$q_{\text{level}} = \min\!\left(1,\; \frac{\lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil}{n_{\text{cal}}} + \sqrt{\frac{\ln(1/\delta)}{2 n_{\text{cal}}}}\right)$$

$$\hat{q}_{1-\alpha} = \mathrm{Quantile}\bigl(\{s_i\}_{i=1}^{n_{\text{cal}}};\; q_{\text{level}}\bigr), \qquad C(x) = \bigl[\hat{\mu}(x) - \hat{q}_{1-\alpha}\hat{\sigma}(x),\; \hat{\mu}(x) + \hat{q}_{1-\alpha}\hat{\sigma}(x)\bigr]$$

This guarantees conditional coverage $\ge 1 - \alpha$ with probability at least $1 - \delta = 0.95$ over finite calibration draws, rather than only marginally in expectation. We also audit empirical coverage parity across all four countries and across maternal distress tertiles.

### Bayesian $\mathrm{CVaR}_{90}$ CHW outreach and voucher router

For clinic $c \in \{1, \dots, 42\}$ and posterior frailty draw $s \in \{1, \dots, 400\}$, effective at-risk caseload is $L_{s,c} = N_c(d_c + 0.72 r_c)\exp(u_c^{(s)})$. Given CHW psychosocial home visits $v_c$ and transport vouchers $w_c$, retained cured children follow concave diminishing returns with a bundle synergy term minus a stockout-amplified overload term $O_{s,c}$. The router maximizes the risk-adjusted objective:

$$J(\mathbf{v}, \mathbf{w}) = (1 - \lambda)\,\mathbb{E}_s[R_s(\mathbf{v}, \mathbf{w})] + \lambda\,\mathrm{CVaR}_{90}\bigl(R_s(\mathbf{v}, \mathbf{w})\bigr)$$

where $\mathrm{CVaR}_{90}$ averages the worst 10% of posterior frailty scenarios, subject to total CHW visit capacity, voucher budget (`$15` per voucher), and per-clinic safety caps.
