# cmam-malnutrition-relapse-early-warning

*Deep longitudinal trajectories, Bayesian shared-frailty recurrent survival, and caregiver distress NLP for child malnutrition retention*

[![Python 3.12](https://img.shields.io/badge/Python-3.12-182026?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch Bi-GRU](https://img.shields.io/badge/Deep%20Learning-Bi--GRU%20%2B%20Attention-C84B31?style=flat-square)](src/deep_joint_trajectory.py)
[![Bayesian Frailty](https://img.shields.io/badge/Survival-Shared--Frailty%20SIR-D97706?style=flat-square)](src/bayesian_frailty_survival.py)
[![Conformal + CVaR](https://img.shields.io/badge/Triage-Split%20Conformal%20%2B%20CVaR__90-0F766E?style=flat-square)](src/ml_conformal_triage.py)
[![Streamlit Dashboard](https://img.shields.io/badge/Dashboard-4--Tab%20Editorial%20UI-5A6570?style=flat-square)](app/streamlit_app.py)

Ready-to-use therapeutic food (RUTF) cures Severe and Moderate Acute Malnutrition (SAM/MAM), yet caregiver dropout during treatment and post-discharge relapse keep many Outpatient Therapeutic Programs (OTPs) below Sphere humanitarian standards (`>= 75%` cure rate, `<= 15%` default rate).

This repository models both sides of that retention failure across 14 districts and 42 Stabilization/OTP clinics in Kenya, Ethiopia, Somalia, and Malawi. Three behavioral frameworks shape its features and interventions: maternal mental health and cognitive load theory (chronic scarcity and depression erode weekly follow-through), the Health Belief Model (travel time, flood-cut paths, and lost daily wages weigh against perceived vulnerability), and intra-household resource allocation norms (siblings sharing RUTF sachets during hunger gaps).

All longitudinal child records are synthetic cohorts calibrated on live aggregate baselines fetched from the DHS Program REST API (`99` rows) and World Bank Open Data API (`12` rows), cached under `data/raw/dhs_unicef_baselines.json` with an offline fallback snapshot. The full pipeline runs on CPU in `27.18s`.

## Verified headline metrics (`data/processed/pipeline_summary.json`)

| Module | Metric | Result | Operational meaning |
| :--- | :--- | :--- | :--- |
| Cohort and data | Children / weekly visits | `18,000` / `113,678` | `6.32` mean weekly visits across `14` districts and `42` clinics |
| Cohort and data | Baseline cure / default / relapse | `72.2%` / `13.9%` / `13.8%` | `18` of `42` clinics meet Sphere targets at baseline |
| 1. Caregiver NLP | Held-out validation R2 / MAE | `0.788` / `0.069` | Scores distress, RUTF sharing, travel fatigue, and mistrust |
| 1. Caregiver NLP | HITL review / idiom recall | `11.0%` / `100.0%` | Routes all `1,973` ambiguous Swahili idioms to supervisors |
| 2. DynamicCMAMNet | H=8w AUROC (default / relapse) | `0.930` / `0.777` | Strict 4-week landmark window prevents outcome leakage |
| 2. DynamicCMAMNet | Combined IBS / time MAE | `0.0445` / `1.39 wk` | Calibrated competing-risks CIF with `T = 30` MC Dropout passes |
| 3. Shared frailty | SIR ESS / clinic ICC | `313.9` / `4.3%` | Separates clinic bottlenecks from household risk (`r = 0.918`) |
| 3. Causal mediation | Distance (>10 km) via distress | `36.3%` mediated | `ACME = +5.73 pp`, `ADE = +10.07 pp` (`rho* = 0.124`) |
| 4. ML benchmark | H=8w ensemble AUROC / CRPS | `0.940` / `1.051` | Beats LightGBM (`0.935`, `1.137`) and Bi-GRU (`0.930`, `1.106`) |
| 4. Split conformal | Test 90% coverage / width | `90.94%` / `6.35 wk` | Every country and distress tertile sits at `90.0%` to `93.5%` |
| 4. CVaR_90 router | Retained children (`1,200` visits) | `869.9` (`[864, 876]`) | `+9.0%` over unweighted queue (`797.9`), `+10` Sphere clinics |

## System architecture

```mermaid
flowchart TB
    subgraph Data["Data layer (src/data_loader.py)"]
        D1["DHS Program REST API & World Bank Open Data"]
        D2["14-District Non-Overlapping GeoJSON (42 clinics)"]
        D3["18,000 Children · 113,678 Weekly Visits · 18,000 CHW Notes"]
    end

    subgraph M1["Module 1: Caregiver NLP (src/caregiver_nlp.py)"]
        N1["Bilingual Lexicon + TF-IDF/SVD + PyTorch Encoder"]
        N2["200-Draw Beta-Binomial Uncertainty + 16-d Embeddings"]
    end

    subgraph M2["Module 2: Deep Trajectory (src/deep_joint_trajectory.py)"]
        T1["2-Layer Bi-GRU + Bahdanau Attention (4-wk landmark)"]
        T2["Competing-Risks Simplex Head + MC Dropout (T=30)"]
    end

    subgraph M3["Module 3: Bayesian Survival & Mediation"]
        B1["Discrete cloglog Shared Frailty (Student-t SIR 400)"]
        B2["Imai-Keele-Tingley Mediation (ACME / ADE / rho*)"]
    end

    subgraph M4["Module 4: Benchmark, Conformal & CVaR"]
        C1["LightGBM Competing-Risks Benchmark"]
        C2["PAC Locally Weighted Split Conformal (delta=0.05)"]
        C3["Bayesian CVaR_90 CHW Visit & Voucher Router"]
    end

    subgraph Out["Outputs"]
        U1["4-Tab Offline Streamlit Terminal"]
        U2["Executed Mastery Notebook + 300-DPI Figures"]
    end

    D1 --> D3
    D2 --> B1
    D3 --> N1 --> N2
    N2 --> T1 --> T2
    N2 --> B1 & B2 & C1
    T2 --> C2
    B1 --> C3
    C1 --> C2 --> C3
    C3 & B2 & T2 --> U1 & U2
```

## Module summaries

### Regional composite hazard map
Offline vector GeoJSON choropleth combining default and post-discharge relapse hazard with posterior clinic frailty multipliers across the Horn of Africa (11 districts, 33 clinics) and Southern Malawi (3 districts, 9 clinics).

![CMAM default and relapse hazard across 14 East African districts](assets/east_africa_cmam_map.png)

### Caregiver distress NLP (`src/caregiver_nlp.py`)
Scores `18,000` English and Swahili code-switched Community Health Worker notes across four behavioral barriers using a bilingual psycholinguistic feature bank, `TfidfVectorizer` + `TruncatedSVD`, and a PyTorch multi-task encoder exporting 16-dimensional embeddings. A 200-draw Beta-Binomial uncertainty layer combines MC Dropout variance, lexicon disagreement, and idiomatic cues to flag `11.0%` of notes for supervisor review while catching `100.0%` of planted ambiguous idioms.

![Caregiver distress NLP drivers and epistemic uncertainty](assets/caregiver_nlp_drivers.png)

### Longitudinal trajectory and attention network (`src/deep_joint_trajectory.py`)
`DynamicCMAMNet` encodes the first four weekly anthropometric visits (`MUAC_mm`, `WHZ`, `delta_MUAC`, `edema_flag`, `missed_visit_streak`, `rainfall_anomaly`) through a 2-layer Bi-GRU with masked Bahdanau temporal attention, fused via a gated residual layer with static covariates and Module 1 embeddings. Landmarking at week 4 eliminates observation-length leakage. Simplex-normalized cumulative increments guarantee valid competing-risks probabilities across `H = 2, 4, 8` weeks post-stabilization, paired with `T = 30` MC Dropout passes for credible bands.

![DynamicCMAMNet trajectories, attention profile, and MC Dropout fan](assets/deep_trajectory_attention.png)

### Bayesian shared-frailty survival and causal mediation (`src/bayesian_frailty_survival.py`)
A discrete-time complementary log-log model fits recurrent episodes (initial admission and post-discharge relapse watch) across `42` clinics (`96,829` person-period rows, `4,998` events) using Empirical Bayes Laplace updates and Student-t Sampling-Importance-Resampling (`800 -> 400` draws, ESS `313.9`). Posterior clinic frailties recover ground truth at `r = 0.918` with latent ICC `4.3%`.

Bayesian causal mediation decomposes living `> 10 km` from a clinic on caregiver default (`+15.79 pp` total effect) into `+5.73 pp` mediated through maternal psychological distress (`36.3%` mediated, 95% CI `[27.4%, 45.8%]`) and `+10.07 pp` direct travel burden, with confounding sensitivity crossing zero at `rho* = 0.124`.

![Bayesian shared-frailty hazard ratios and causal mediation sensitivity](assets/bayesian_frailty_mediation.png)

### LightGBM benchmark, split conformal intervals, and CVaR outreach router (`src/ml_conformal_triage.py`)
Blending LightGBM with `DynamicCMAMNet` on identical `60/20/20` stratified splits reaches H=8w AUROC `0.940` for default and `0.784` for relapse, with CRPS `1.051`. Wrapping time-to-default predictions in locally weighted split conformal prediction with a Vovk (2012) training-conditional PAC margin (`delta = 0.05`) delivers `90.94%` test coverage (`6.35 wk` mean width), maintaining `90.0%` to `93.5%` across every country and distress tertile.

Using `400` posterior clinic frailty draws, the `CVaR_90` router allocates monthly CHW psychosocial home visits and `$15` transport vouchers to maximize retained cured children while hedging worst-10% overload scenarios. At `1,200` visits and `$18,000`, it retains `869.9` children (`+9.0%` over unweighted queue, `+35.4%` over distance-only vouchers) and lifts `10` additional clinics into Sphere compliance (`28/42` total).

![ML benchmark, split conformal subgroup parity, and CVaR capacity frontier](assets/conformal_cvar_retention.png)

## Documentation

- [`docs/methodology.md`](docs/methodology.md): mathematical derivations for every module.
- [`docs/ethics_and_bias.md`](docs/ethics_and_bias.md): maternal stigma risks, clinic selection bias, dialect gaps, privacy, and Do No Harm guardrails.
- [`notebooks/end_to_end_narrative.ipynb`](notebooks/end_to_end_narrative.ipynb): executed mastery notebook with parameter dictionary, design rationale blocks, live note scorer demo, and 10-question interview defense playbook.

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline on CPU (~27s)
python scripts/run_pipeline.py --offline

# 3. Launch the 4-tab Streamlit dashboard
streamlit run app/streamlit_app.py

# 4. Open the executed mastery notebook
jupyter notebook notebooks/end_to_end_narrative.ipynb
```

### Using a raw DHS Children's Recode (`KR`) file

```python
from src.data_loader import parse_dhs_kr_file

df_kr = parse_dhs_kr_file("path/to/KEKR8CFL.DTA")  # supports .dta and .csv
print(df_kr[["haz", "whz", "is_wasted", "is_stunted", "distance_barrier_flag"]].head())
```

## Author

Tanveer (B.A. Psychology, SFU; B.S. Data Science, USIU). Built for data science and research roles in global health, child nutrition, and humanitarian operations at organizations such as UNICEF, Action Against Hunger, IRC, Save the Children, MSF, and the World Bank.
