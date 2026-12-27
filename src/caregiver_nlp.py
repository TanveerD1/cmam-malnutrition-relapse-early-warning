"""Module 1: Caregiver Distress & Behavioral Barrier NLP.

Scores 18,000 English + Swahili code-switched Community Health Worker (CHW) intake
and home-visit clinical notes across four psychologically grounded behavioral dimensions:
  1. maternal_distress_score  (EPDS-aligned hopelessness, exhaustion, social isolation)
  2. rutf_sharing_pressure    (household food scarcity driving sachet sharing with siblings)
  3. travel_fatigue_barrier   (distance, flood-cut paths, lost daily wages)
  4. treatment_mistrust_score (clinic stigma, skepticism, rumors)

Combines bilingual psycholinguistic features, TF-IDF + TruncatedSVD semantics, and a
PyTorch multi-task encoder (CaregiverDistressNet) exporting dense 16-d behavioral
embeddings plus 200-draw Bayesian Beta-Binomial epistemic uncertainty and HITL flags.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src import DATA_PROCESSED_DIR, RANDOM_SEED, ensure_directories

SCORE_COLUMNS: tuple[str, ...] = (
    "maternal_distress_score",
    "rutf_sharing_pressure",
    "travel_fatigue_barrier",
    "treatment_mistrust_score",
)
TRUE_COLUMNS: tuple[str, ...] = (
    "true_maternal_distress",
    "true_rutf_sharing",
    "true_travel_fatigue",
    "true_treatment_mistrust",
)

# Bilingual English + Swahili psycholinguistic lexicons
LEXICON_HIGH: dict[str, set[str]] = {
    "distress": {
        "amechoka", "hopeless", "cries", "sleepless", "exhaustion", "nguvu", "isolated",
        "stress", "kubwa", "mno", "overwhelmed", "drought", "huzuni", "despair", "skips",
    },
    "sharing": {
        "siblings", "share", "plumpy'nut", "plumpy", "hakitoshi", "kabisa", "depleted",
        "wanagawana", "porridge", "mixed", "scarcity", "anagawanya", "ndugu", "wote",
    },
    "travel": {
        "walked", "hours", "imekatika", "mafuriko", "fare", "expensive", "alipoteza",
        "kibarua", "flooded", "skip", "wage", "mwendo", "mrefu", "voucher", "mobile",
    },
    "mistrust": {
        "stigma", "majirani", "aibu", "suspicious", "diarrhea", "opposes", "skeptical",
        "herbalist", "imani", "dawa", "distrust", "stockout", "blamed", "fear",
    },
}

LEXICON_MID: dict[str, set[str]] = {
    "distress": {"tired", "wasiwasi", "mingi", "worried", "anajaribu", "stretched", "strain"},
    "sharing": {"occasional", "sharing", "hunger", "gap", "kidogo", "low", "stocks"},
    "travel": {"long", "walk", "remote", "muddy", "safari", "ndefu", "cost"},
    "mistrust": {"uncertain", "stalled", "hesitation", "side", "effects", "skepticism"},
}

LEXICON_LOW: dict[str, set[str]] = {
    "distress": {"calm", "engaged", "matumaini", "supportive", "morale", "steadily", "grandmother"},
    "sharing": {"exclusive", "confirmed", "wrappers", "intact", "adequate", "adherence"},
    "travel": {"near", "short", "reliable", "boda", "time", "attendance"},
    "mistrust": {"strong", "trust", "appreciates", "proud", "encourages", "progress"},
}

SWAHILI_MARKERS: set[str] = {
    "mama", "amechoka", "sana", "hana", "nguvu", "tena", "kubwa", "mno", "huzuni",
    "wasiwasi", "mingi", "anajaribu", "matumaini", "chakula", "hakitoshi", "kabisa",
    "watoto", "wengine", "wanagawana", "anagawanya", "kwa", "ndugu", "wote", "kidogo",
    "njia", "imekatika", "na", "mafuriko", "alipoteza", "kibarua", "cha", "siku",
    "mwendo", "mrefu", "safari", "ndefu", "majirani", "wanasema", "kliniki", "ina",
    "aibu", "imani", "dawa", "mtoto", "nyumbani", "mzito", "roho", "imelala",
    "kijiji", "maneno", "mengi", "kuhusu", "mzungu", "amani", "bado", "kivuli",
    "tumbo", "limejaa", "hewa", "kesho", "haijulikani", "familia", "mungu", "mfuko",
    "umetoboka", "moyo", "ukungu", "upepo", "umebadilika", "baraka", "wazee",
    "shida", "bahari", "kimya", "hataki", "uso", "unaongea",
}

AMBIGUOUS_IDIOM_MARKERS: set[str] = {
    "mzito", "roho", "imelala", "mzungu", "kivuli", "hewa", "haijulikani", "mungu",
    "umetoboka", "ukungu", "upepo", "umebadilika", "baraka", "wazee", "yanazunguka",
    "mvua", "bahari", "kimya", "unaongea",
}

NEGATION_MARKERS: set[str] = {"no", "not", "without", "never", "hakuna", "hana", "hataki", "bado", "si"}

_TOKEN_RE = re.compile(r"[a-zA-Z']+")


def _extract_psycholinguistic_features(notes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Extract 12 engineered bilingual psycholinguistic features and 4 lexicon priors."""
    n = len(notes)
    feats = np.zeros((n, 12), dtype=np.float32)
    lex_priors = np.zeros((n, 4), dtype=np.float32)
    dims = ("distress", "sharing", "travel", "mistrust")

    for i, raw_text in enumerate(notes):
        tokens = _TOKEN_RE.findall(str(raw_text).lower())
        tok_set = set(tokens)
        n_tok = max(len(tokens), 1)

        hi_counts = [len(tok_set & LEXICON_HIGH[d]) for d in dims]
        md_counts = [len(tok_set & LEXICON_MID[d]) for d in dims]
        lo_counts = [len(tok_set & LEXICON_LOW[d]) for d in dims]

        for j in range(4):
            # Lexicon prior bounded in [0.05, 0.95]
            raw_sig = 0.42 + 0.24 * hi_counts[j] + 0.11 * md_counts[j] - 0.20 * lo_counts[j]
            lex_priors[i, j] = float(np.clip(raw_sig, 0.05, 0.95))
            feats[i, j] = float(np.clip((hi_counts[j] + 0.5 * md_counts[j] - 0.5 * lo_counts[j]) / 3.0, -1.0, 2.0))

        sw_ratio = sum(1 for t in tokens if t in SWAHILI_MARKERS) / n_tok
        neg_count = sum(1 for t in tokens if t in NEGATION_MARKERS)
        idiom_hits = len(tok_set & AMBIGUOUS_IDIOM_MARKERS)
        has_muac = 1.0 if "muac" in tok_set else 0.0
        len_norm = min(n_tok / 60.0, 2.0)

        # Cue density signals
        total_hi = sum(hi_counts)
        total_lo = sum(lo_counts)
        feats[i, 4] = float(sw_ratio)
        feats[i, 5] = float(min(neg_count / 3.0, 2.0))
        feats[i, 6] = float(min(idiom_hits / 2.0, 2.5))
        feats[i, 7] = float(len_norm)
        feats[i, 8] = float(has_muac)
        feats[i, 9] = float(total_hi / 6.0)
        feats[i, 10] = float(total_lo / 4.0)
        feats[i, 11] = float(1.0 if (idiom_hits >= 1 and total_hi == 0) else 0.0)

    return feats, lex_priors


class CaregiverDistressNet(nn.Module):
    """Multi-task neural encoder exporting 16-d behavioral embeddings and 4 barrier scores."""

    def __init__(self, input_dim: int = 60, hidden_dim: int = 64, emb_dim: int = 16, n_out: int = 4) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )
        self.drop_head = nn.Dropout(0.18)
        self.head = nn.Linear(emb_dim, n_out)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.encoder(x)
        preds = torch.sigmoid(self.head(self.drop_head(emb)))
        return preds, emb


def _beta_binomial_posterior_mc(
    mu: np.ndarray,
    mc_std: np.ndarray,
    lex_prior: np.ndarray,
    idiom_cue: np.ndarray,
    n_draws: int = 200,
    seed: int = RANDOM_SEED,
) -> dict[str, np.ndarray]:
    """Compute 200-draw vectorized Beta-Binomial posterior means, 95% CIs, and epistemic SD."""
    rng = np.random.default_rng(seed)
    n, d = mu.shape
    mu_clip = np.clip(mu, 0.03, 0.97)
    disagreement = np.abs(mu_clip - np.clip(lex_prior, 0.03, 0.97))

    # Effective sample precision shrinks sharply when MC-dropout spread, disagreement, or idioms spike.
    kappa = 38.0 / (1.0 + 18.0 * mc_std + 4.5 * disagreement + 4.2 * idiom_cue[:, None])
    kappa = np.clip(kappa, 3.2, 42.0)

    alpha = np.maximum(0.4, mu_clip * kappa)
    beta = np.maximum(0.4, (1.0 - mu_clip) * kappa)

    # Vectorized Gamma-ratio Beta sampling (faster and lower memory for 18k x 4 x 200)
    post_mean = np.zeros((n, d), dtype=np.float32)
    post_lo = np.zeros((n, d), dtype=np.float32)
    post_hi = np.zeros((n, d), dtype=np.float32)
    post_sd = np.zeros((n, d), dtype=np.float32)

    chunk = 4500
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        a_c = alpha[start:end, :, None]
        b_c = beta[start:end, :, None]
        draws = rng.beta(a_c, b_c, size=(end - start, d, n_draws)).astype(np.float32)
        post_mean[start:end] = draws.mean(axis=2)
        post_sd[start:end] = draws.std(axis=2)
        post_lo[start:end] = np.quantile(draws, 0.025, axis=2)
        post_hi[start:end] = np.quantile(draws, 0.975, axis=2)

    return {
        "mean": post_mean,
        "sd": post_sd,
        "lo": post_lo,
        "hi": post_hi,
        "disagreement": disagreement.mean(axis=1),
    }


def recommend_psychosocial_support(
    distress: float,
    sharing: float,
    travel: float,
    mistrust: float,
    hitl_flag: bool,
) -> dict[str, str]:
    """Map behavioral barrier profile to concrete CMAM clinical/psychosocial action."""
    if hitl_flag:
        return {
            "primary_driver": "Ambiguous Idiom / High Uncertainty",
            "priority": "Human Review",
            "action": "Route note to bilingual CHW supervisor for same-week contextual check before automated outreach assignment.",
        }
    scores = {
        "Maternal Psychological Distress": distress,
        "Intra-Household RUTF Sharing": sharing,
        "Travel & Wage Fatigue": travel,
        "Clinic Stigma / Treatment Mistrust": mistrust,
    }
    top = max(scores, key=scores.get)
    top_val = scores[top]
    if top_val < 0.38:
        return {
            "primary_driver": "Low Active Barrier Load",
            "priority": "Routine Care",
            "action": "Continue standard weekly OTP follow-up and positive reinforcement at weighing.",
        }
    actions = {
        "Maternal Psychological Distress": "Enroll caregiver in brief Problem Management Plus (PM+) peer group and biweekly empathetic CHW check-in.",
        "Intra-Household RUTF Sharing": "Pair RUTF ration with household supplementary food voucher and nutrition-counseling demo protecting target child's dose.",
        "Travel & Wage Fatigue": "Issue conditional mobile-money transport voucher or switch child to biweekly OTP / community-site weighing.",
        "Clinic Stigma / Treatment Mistrust": "Deploy female mentor-mother home visit with private MUAC counseling and respectful-care clinic briefing.",
    }
    priority = "Urgent" if top_val >= 0.62 else "Watch"
    return {"primary_driver": top, "priority": priority, "action": actions[top]}


def train_and_score_caregiver_nlp(
    children_df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    n_mc_dropout: int = 12,
    n_beta_draws: int = 200,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Train CaregiverDistressNet, score all 18,000 CHW notes, and export 16-d embeddings."""
    ensure_directories()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    notes = children_df["chw_note"].fillna("").astype(str).tolist()
    y_true = children_df[list(TRUE_COLUMNS)].to_numpy(dtype=np.float32)
    is_idiom = children_df["is_ambiguous_idiom"].to_numpy(dtype=int)

    # 1. Psycholinguistic features + TF-IDF SVD
    psy_feats, lex_priors = _extract_psycholinguistic_features(notes)
    vectorizer = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
    tfidf_mat = vectorizer.fit_transform(notes)
    svd = TruncatedSVD(n_components=48, random_state=seed)
    svd_feats = svd.fit_transform(tfidf_mat).astype(np.float32)

    X_raw = np.hstack([psy_feats, svd_feats]).astype(np.float32)
    scaler = StandardScaler()
    # Fit scaler on 80% non-ambiguous training subset
    idx_all = np.arange(len(notes))
    non_ambig = idx_all[is_idiom == 0]
    rng.shuffle(non_ambig)
    n_train = int(0.80 * len(non_ambig))
    train_idx = non_ambig[:n_train]
    val_idx = non_ambig[n_train:]

    X_scaled = scaler.fit_transform(X_raw).astype(np.float32)
    X_train_t = torch.from_numpy(X_scaled[train_idx])
    y_train_t = torch.from_numpy(y_true[train_idx])
    X_val_t = torch.from_numpy(X_scaled[val_idx])
    y_val_np = y_true[val_idx]

    # 2. Train PyTorch multi-task CaregiverDistressNet
    model = CaregiverDistressNet(input_dim=X_scaled.shape[1], hidden_dim=64, emb_dim=16, n_out=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=2e-4)
    criterion = nn.SmoothL1Loss(beta=0.08)
    loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=512, shuffle=True)

    model.train()
    for _epoch in range(14):
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            pred, _emb = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

    # Deterministic inference for full dataset embeddings and val metrics
    model.eval()
    X_all_t = torch.from_numpy(X_scaled)
    with torch.no_grad():
        mu_det_t, emb_all_t = model(X_all_t)
        val_pred_t, _ = model(X_val_t)
    mu_det = mu_det_t.numpy().astype(np.float32)
    emb_all = emb_all_t.numpy().astype(np.float32)
    val_pred = val_pred_t.numpy()

    val_r2 = {}
    val_mae = {}
    for j, col in enumerate(SCORE_COLUMNS):
        yt = y_val_np[:, j]
        yp = val_pred[:, j]
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - yt.mean()) ** 2)) + 1e-8
        val_r2[col] = round(1.0 - ss_res / ss_tot, 4)
        val_mae[col] = round(float(np.mean(np.abs(yt - yp))), 4)

    # 3. MC Dropout passes for epistemic variance
    model.train()
    mc_preds = np.zeros((n_mc_dropout, len(notes), 4), dtype=np.float32)
    with torch.no_grad():
        for t in range(n_mc_dropout):
            p_t, _ = model(X_all_t)
            mc_preds[t] = p_t.numpy()
    mc_std = mc_preds.std(axis=0)
    mc_mean = mc_preds.mean(axis=0)
    model.eval()

    # 4. 200-draw Beta-Binomial epistemic uncertainty
    idiom_cue = psy_feats[:, 6]  # ambiguous Swahili/metaphor density
    post = _beta_binomial_posterior_mc(
        mu=0.55 * mu_det + 0.45 * mc_mean,
        mc_std=mc_std,
        lex_prior=lex_priors,
        idiom_cue=idiom_cue,
        n_draws=n_beta_draws,
        seed=seed,
    )
    epistemic_unc = post["sd"].mean(axis=1)
    # HITL flag triggers on high epistemic uncertainty OR strong idiomatic ambiguity signal
    unc_threshold = float(np.quantile(epistemic_unc, 0.90))
    hitl_flag = ((epistemic_unc >= unc_threshold) | (idiom_cue >= 0.5)).astype(int)

    idiom_mask = is_idiom == 1
    idiom_recall = float(hitl_flag[idiom_mask].mean()) if idiom_mask.any() else 0.0
    hitl_rate = float(hitl_flag.mean())

    # Assemble output table
    scores_df = pd.DataFrame(
        {
            "child_idx": children_df["child_idx"].to_numpy(),
            "child_id": children_df["child_id"].to_numpy(),
            "clinic_id": children_df["clinic_id"].to_numpy(),
            "district_id": children_df["district_id"].to_numpy(),
            "country": children_df["country"].to_numpy(),
            "is_ambiguous_idiom": is_idiom,
            "swahili_code_switch_ratio": np.round(psy_feats[:, 4], 4),
            "idiom_cue_score": np.round(idiom_cue, 4),
            "epistemic_uncertainty": np.round(epistemic_unc, 4),
            "lex_neural_disagreement": np.round(post["disagreement"], 4),
            "hitl_review_flag": hitl_flag,
        }
    )
    for j, col in enumerate(SCORE_COLUMNS):
        base = col.replace("_score", "")
        scores_df[col] = np.round(post["mean"][:, j], 4)
        scores_df[f"{base}_ci_lo"] = np.round(post["lo"][:, j], 4)
        scores_df[f"{base}_ci_hi"] = np.round(post["hi"][:, j], 4)

    # Save artifacts & outputs
    scores_df.to_csv(DATA_PROCESSED_DIR / "caregiver_nlp_scores.csv.gz", index=False, compression="gzip")
    np.savez_compressed(DATA_PROCESSED_DIR / "caregiver_nlp_embeddings.npz", embeddings=emb_all)
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "svd": svd,
            "scaler": scaler,
            "unc_threshold": unc_threshold,
            "input_dim": int(X_scaled.shape[1]),
        },
        DATA_PROCESSED_DIR / "caregiver_nlp_artifacts.joblib",
    )
    torch.save(model.state_dict(), DATA_PROCESSED_DIR / "caregiver_nlp_weights.pt")

    metrics: dict[str, Any] = {
        "n_notes_scored": int(len(notes)),
        "embedding_dim": 16,
        "n_beta_draws": int(n_beta_draws),
        "n_mc_dropout_passes": int(n_mc_dropout),
        "val_r2_by_dimension": val_r2,
        "val_mae_by_dimension": val_mae,
        "mean_val_r2": round(float(np.mean(list(val_r2.values()))), 4),
        "mean_val_mae": round(float(np.mean(list(val_mae.values()))), 4),
        "hitl_flagged_count": int(hitl_flag.sum()),
        "hitl_flagged_pct": round(100.0 * hitl_rate, 2),
        "ambiguous_idiom_count": int(idiom_mask.sum()),
        "ambiguous_idiom_hitl_recall_pct": round(100.0 * idiom_recall, 2),
        "epistemic_unc_threshold": round(unc_threshold, 4),
        "mean_distress_score": round(float(scores_df["maternal_distress_score"].mean()), 4),
        "mean_sharing_score": round(float(scores_df["rutf_sharing_pressure"].mean()), 4),
        "mean_travel_score": round(float(scores_df["travel_fatigue_barrier"].mean()), 4),
        "mean_mistrust_score": round(float(scores_df["treatment_mistrust_score"].mean()), 4),
        "mean_swahili_ratio": round(float(scores_df["swahili_code_switch_ratio"].mean()), 4),
    }
    return scores_df, emb_all, metrics


class LiveCaregiverNoteScorer:
    """Reloadable inference scorer for real-time CHW visit note analysis in Streamlit."""

    def __init__(
        self,
        artifacts_path: Path | None = None,
        weights_path: Path | None = None,
    ) -> None:
        self.artifacts_path = artifacts_path or (DATA_PROCESSED_DIR / "caregiver_nlp_artifacts.joblib")
        self.weights_path = weights_path or (DATA_PROCESSED_DIR / "caregiver_nlp_weights.pt")
        bundle = joblib.load(self.artifacts_path)
        self.vectorizer: TfidfVectorizer = bundle["vectorizer"]
        self.svd: TruncatedSVD = bundle["svd"]
        self.scaler: StandardScaler = bundle["scaler"]
        self.unc_threshold: float = float(bundle["unc_threshold"])
        self.model = CaregiverDistressNet(input_dim=int(bundle["input_dim"]), hidden_dim=64, emb_dim=16, n_out=4)
        state = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    def score_note(self, text: str, n_beta_draws: int = 200, seed: int = RANDOM_SEED) -> dict[str, Any]:
        """Score a single free-text English/Swahili CHW note with uncertainty and recommendation."""
        cleaned = str(text or "").strip()
        if not cleaned:
            cleaned = "Routine follow-up check."
        psy_f, lex_prior = _extract_psycholinguistic_features([cleaned])
        tfidf_v = self.vectorizer.transform([cleaned])
        svd_f = self.svd.transform(tfidf_v).astype(np.float32)
        X_scaled = self.scaler.transform(np.hstack([psy_f, svd_f]).astype(np.float32)).astype(np.float32)
        X_t = torch.from_numpy(X_scaled)

        self.model.eval()
        with torch.no_grad():
            mu_det_t, _ = self.model(X_t)
        self.model.train()
        mc = []
        with torch.no_grad():
            for _ in range(16):
                p_t, _ = self.model(X_t)
                mc.append(p_t.numpy()[0])
        self.model.eval()
        mc_arr = np.asarray(mc, dtype=np.float32)
        mc_std = mc_arr.std(axis=0, keepdims=True)
        mu_blend = (0.55 * mu_det_t.numpy() + 0.45 * mc_arr.mean(axis=0, keepdims=True))

        idiom_cue = psy_f[:, 6]
        post = _beta_binomial_posterior_mc(
            mu=mu_blend,
            mc_std=mc_std,
            lex_prior=lex_prior,
            idiom_cue=idiom_cue,
            n_draws=n_beta_draws,
            seed=seed,
        )
        epi_unc = float(post["sd"][0].mean())
        hitl = bool((epi_unc >= self.unc_threshold) or (float(idiom_cue[0]) >= 0.5))
        d, s, t, m = [float(x) for x in post["mean"][0]]
        rec = recommend_psychosocial_support(d, s, t, m, hitl)

        scores_out = {}
        for j, col in enumerate(SCORE_COLUMNS):
            scores_out[col] = {
                "mean": round(float(post["mean"][0, j]), 3),
                "ci_lo": round(float(post["lo"][0, j]), 3),
                "ci_hi": round(float(post["hi"][0, j]), 3),
            }
        return {
            "scores": scores_out,
            "epistemic_uncertainty": round(epi_unc, 4),
            "swahili_code_switch_ratio": round(float(psy_f[0, 4]), 3),
            "idiom_cue_score": round(float(idiom_cue[0]), 3),
            "hitl_review_flag": hitl,
            "recommendation": rec,
        }
