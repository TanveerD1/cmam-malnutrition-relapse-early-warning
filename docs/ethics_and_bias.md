# Ethics, bias analysis, and Do No Harm guardrails

Predictive systems deployed in nutrition emergencies affect vulnerable infants and mothers facing severe food insecurity. Before any component of `cmam-malnutrition-relapse-early-warning` informs field workflows, program teams must account for five ethical and statistical failure modes.

## 1. Maternal stigma and punitive framing

Caregiver distress scores can be misused if framed as maternal neglect or poor parenting rather than rational responses to poverty, displacement, and clinic access costs. In operational deployments:

- Display barrier profiles strictly as support prompts (PM+ peer group referral, food voucher bundling, transport reimbursement, mentor-mother visit), never as compliance grades or punitive flags.
- Restrict access to individual-level `maternal_distress_score` outputs to trained nurses and psychosocial focal points under confidential case management protocols.
- Require respectful-care audits at clinics displaying elevated `treatment_mistrust_score` or high posterior frailty multipliers, since low retention frequently reflects clinic stockouts, long queues, or harsh staff communication.

## 2. Clinic catchment and surveillance selection bias

Administrative CMAM registers observe only children who reached a screening site at least once. Families living furthest from OTPs, pastoralist households moving with seasonal herds, and caregivers experiencing severe depressive symptoms or household restrictions are underrepresented in clinic admission data.

- Compare enrolled clinic caseloads against periodic SMART household nutrition surveys and mass MUAC screenings to estimate missed-population coverage gaps.
- Treat clinic-level frailty estimates as relative operational indicators inside observed catchments rather than complete district need.
- Re-calibrate split conformal thresholds whenever seasonal shocks, conflict displacement, or new mobile outreach sites break the exchangeability assumption between calibration and test cohorts.

## 3. Code-switching, dialect gaps, and human-in-the-loop review

Community health notes in East Africa combine English clinical shorthand with Swahili, Somali, Oromo, Amharic, Afar, and Chichewa idioms. Automated classifiers trained primarily on English and Swahili phrasing misread indirect metaphors, understatement, and gendered norms around expressing emotional pain.

- The pipeline routes ambiguous or high-uncertainty notes to human supervisors through `hitl_review_flag`, combining Beta-Binomial epistemic variance with idiomatic cue detection.
- Never allow an automated NLP score to deny a child therapeutic food, delay stabilization referral, or trigger unsupervised home visits.
- Before adapting this pipeline outside Kenya, Ethiopia, Somalia, or Malawi, build locally validated lexicons with bilingual community counselors and audit recall separately by language group.

## 4. Subgroup fairness and conformal coverage parity

Marginal 90% split conformal coverage across an entire multi-country cohort can mask under-coverage for specific subgroups. We audit empirical coverage and mean interval width separately by country and by maternal distress tertile in `data/processed/conformal_subgroup_audit.csv`. If any subgroup drops meaningfully below 88% during live deployment, teams should switch to Mondrian (group-conditional) conformal calibration computed within country or distress strata.

## 5. Data privacy, minimization, and humanitarian data governance

This repository ships synthetic longitudinal records calibrated to public aggregate DHS and World Bank statistics. No real child, mother, or clinic beneficiary records are stored or exposed. Any future deployment using real patient registers must enforce:

- Informed caregiver consent covering secondary analytics, with zero loss of treatment access for opting out.
- Strict de-identification separating names, phone numbers, GPS household coordinates, and free-text CHW notes from analytical model tables.
- Short retention limits on raw free-text narratives after supervisor review and local, offline-capable deployment (aligned with this repository's CPU-only, CDN-free map architecture) so sensitive health records do not leave national ministries or authorized NGO servers.

## 6. Do No Harm and model limitations

This system is a decision-support research repository, not a medical device or autonomous clinical triage tool. Model estimates reflect synthetic calibration anchored on aggregate public indicators and should be validated prospectively with IRB/ethics-board approval, local ministry of health oversight, and nutrition cluster review before operational use.
