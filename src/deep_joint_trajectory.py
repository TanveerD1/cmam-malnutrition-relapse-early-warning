"""Module 2: Deep Learning Longitudinal Trajectory & Dynamic Hazard Network.

Implements DynamicCMAMNet in PyTorch:
  - 2-layer Bidirectional GRU over padded weekly anthropometric sequences
    (MUAC_mm, WHZ, delta_MUAC, edema_flag, missed_visit_streak, rainfall_anomaly)
  - Masked Bahdanau additive temporal attention highlighting escalation visits
  - Gated residual fusion with static household covariates and Module 1 16-d NLP embeddings
  - Multi-horizon competing-risks cumulative incidence head for Default/Dropout and
    Post-Discharge Relapse across H = 2, 4, 8 weeks post-stabilization
    (corresponding to cumulative program weeks 5, 8, and 12)
  - Custom loss: competing-risks NLL + differentiable pairwise ranking + Brier + time Huber
  - MC Dropout (T = 30 stochastic forward passes) for 50% / 90% credible intervals
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src import DATA_PROCESSED_DIR, RANDOM_SEED, ensure_directories

MAX_SEQ_LEN = 4  # Strict landmark window (first 4 weekly visits) to prevent future outcome leakage
SEQ_FEATURES: tuple[str, ...] = (
    "muac_mm",
    "whz",
    "delta_muac",
    "edema_flag",
    "missed_visit_streak",
    "rainfall_anomaly",
)
STATIC_FEATURES: tuple[str, ...] = (
    "age_months",
    "female",
    "maternal_edu_yrs",
    "siblings_u5",
    "food_insecurity",
    "lean_season_shock",
    "travel_distance_km",
    "is_sam",
    "edema_baseline",
    "muac_baseline",
)
HORIZONS_LABEL: tuple[int, ...] = (2, 4, 8)
HORIZON_PROGRAM_WEEKS: tuple[int, ...] = (5, 8, 12)


class DynamicCMAMNet(nn.Module):
    """2-layer Bi-GRU + Additive Temporal Attention competing-risks dynamic hazard network."""

    def __init__(
        self,
        seq_dim: int = 6,
        static_dim: int = 26,
        hidden_dim: int = 48,
        n_horizons: int = 3,
        dropout: float = 0.22,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_horizons = n_horizons
        enc_dim = hidden_dim * 2

        self.gru = nn.GRU(
            input_size=seq_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        # Additive (Bahdanau) temporal attention
        self.attn_w = nn.Linear(enc_dim, 48)
        self.attn_v = nn.Linear(48, 1, bias=False)

        # Static + NLP gated residual fusion
        self.static_proj = nn.Sequential(
            nn.Linear(static_dim, enc_dim),
            nn.LayerNorm(enc_dim),
            nn.GELU(),
        )
        self.gate = nn.Linear(enc_dim * 2, enc_dim)
        self.fusion_norm = nn.LayerNorm(enc_dim)
        self.fusion_drop = nn.Dropout(dropout)

        self.shared_mlp = nn.Sequential(
            nn.Linear(enc_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Monotonic competing-risks increment logits: [def_h0..2, rel_h0..2, survive_mass]
        self.cif_logits = nn.Linear(64, n_horizons * 2 + 1)
        # Auxiliary continuous time-to-default head
        self.time_head = nn.Linear(64, 1)

    def forward(
        self,
        x_seq: torch.Tensor,
        x_mask: torch.Tensor,
        x_static: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (cif_default, cif_relapse, pred_time_weeks, attn_weights)."""
        h_seq, _ = self.gru(x_seq)  # (B, T, 96)
        energy = self.attn_v(torch.tanh(self.attn_w(h_seq))).squeeze(-1)  # (B, T)
        energy = energy.masked_fill(~x_mask, -1e4)
        attn_w = torch.softmax(energy, dim=-1)  # (B, T)
        context = torch.bmm(attn_w.unsqueeze(1), h_seq).squeeze(1)  # (B, 96)

        s_emb = self.static_proj(x_static)
        g = torch.sigmoid(self.gate(torch.cat([context, s_emb], dim=-1)))
        fused = self.fusion_drop(self.fusion_norm(context + g * s_emb))
        z = self.shared_mlp(fused)

        # Simplex parameterization guarantees CIF1(H)+CIF2(H) < 1 and strict monotonicity across H
        inc_probs = torch.softmax(self.cif_logits(z), dim=-1)  # (B, 2*H + 1)
        def_inc = inc_probs[:, : self.n_horizons]
        rel_inc = inc_probs[:, self.n_horizons : 2 * self.n_horizons]
        cif_default = torch.cumsum(def_inc, dim=-1)
        cif_relapse = torch.cumsum(rel_inc, dim=-1)

        pred_time = 1.0 + F.softplus(self.time_head(z).squeeze(-1))
        return cif_default, cif_relapse, pred_time, attn_w


def _competing_risks_loss(
    cif_def: torch.Tensor,
    cif_rel: torch.Tensor,
    pred_time: torch.Tensor,
    y_def: torch.Tensor,
    y_rel: torch.Tensor,
    y_time: torch.Tensor,
) -> torch.Tensor:
    """Competing-risks NLL + differentiable pairwise concordance + Brier + time Huber."""
    eps = 1e-6
    # Categorical-like multi-horizon competing-risks NLL
    p_def = torch.clamp(cif_def, eps, 1.0 - eps)
    p_rel = torch.clamp(cif_rel, eps, 1.0 - eps)
    p_surv = torch.clamp(1.0 - cif_def - cif_rel, eps, 1.0 - eps)
    y_surv = torch.clamp(1.0 - y_def - y_rel, 0.0, 1.0)
    nll = -(y_def * torch.log(p_def) + y_rel * torch.log(p_rel) + y_surv * torch.log(p_surv)).mean()

    # Brier calibration penalty across horizons
    brier = ((cif_def - y_def) ** 2 + (cif_rel - y_rel) ** 2).mean()

    # Differentiable pairwise ranking loss on H=8 week horizon (index 2)
    def _rank_loss(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pos = scores[targets > 0.5]
        neg = scores[targets < 0.5]
        if pos.numel() == 0 or neg.numel() == 0:
            return scores.new_tensor(0.0)
        # Subsample pairs for speed
        pos_s = pos[:64].unsqueeze(1)
        neg_s = neg[:64].unsqueeze(0)
        return F.softplus(-(pos_s - neg_s) * 4.5).mean()

    rank = 0.25 * (_rank_loss(cif_def[:, 2], y_def[:, 2]) + _rank_loss(cif_rel[:, 2], y_rel[:, 2]))
    time_loss = 0.14 * F.smooth_l1_loss(pred_time, y_time, beta=1.0)
    return nll + 0.35 * brier + rank + time_loss


def build_sequence_tensors(
    visits_df: pd.DataFrame,
    n_children: int,
    max_len: int = MAX_SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack weekly visit rows into padded (N, T_max, 6) array and boolean mask."""
    seq = np.zeros((n_children, max_len, len(SEQ_FEATURES)), dtype=np.float32)
    mask = np.zeros((n_children, max_len), dtype=bool)
    c_idx = visits_df["child_idx"].to_numpy(dtype=np.int32)
    w_idx = visits_df["visit_week"].to_numpy(dtype=np.int32) - 1
    valid = (w_idx >= 0) & (w_idx < max_len)
    c_v = c_idx[valid]
    w_v = w_idx[valid]
    vals = visits_df[list(SEQ_FEATURES)].to_numpy(dtype=np.float32)[valid]
    seq[c_v, w_v, :] = vals
    mask[c_v, w_v] = True
    return seq, mask


def _create_or_load_splits(children_df: pd.DataFrame, seed: int = RANDOM_SEED) -> dict[str, np.ndarray]:
    """Create deterministic stratified Train (60%) / Cal (20%) / Test (20%) indices."""
    split_path = DATA_PROCESSED_DIR / "cohort_splits.npz"
    y_strat = children_df["event_type"].to_numpy()
    idx_all = np.arange(len(children_df), dtype=np.int32)

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=seed)
    train_idx, temp_idx = next(sss1.split(idx_all, y_strat))

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    cal_rel, test_rel = next(sss2.split(temp_idx, y_strat[temp_idx]))
    cal_idx = temp_idx[cal_rel]
    test_idx = temp_idx[test_rel]

    np.savez_compressed(split_path, train_idx=train_idx, cal_idx=cal_idx, test_idx=test_idx)
    return {"train_idx": train_idx, "cal_idx": cal_idx, "test_idx": test_idx}


def _mc_dropout_predict(
    model: DynamicCMAMNet,
    x_seq: np.ndarray,
    x_mask: np.ndarray,
    x_static: np.ndarray,
    n_passes: int = 30,
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    """Run T stochastic MC Dropout passes returning predictive means, 50/90% CIs, and attention."""
    n = len(x_seq)
    def_samples = np.zeros((n_passes, n, 3), dtype=np.float32)
    rel_samples = np.zeros((n_passes, n, 3), dtype=np.float32)
    time_samples = np.zeros((n_passes, n), dtype=np.float32)
    attn_acc = np.zeros((n, MAX_SEQ_LEN), dtype=np.float32)

    seq_t = torch.from_numpy(x_seq)
    mask_t = torch.from_numpy(x_mask)
    stat_t = torch.from_numpy(x_static)

    model.train()  # keep Dropout stochastic
    with torch.no_grad():
        for t in range(n_passes):
            for s in range(0, n, batch_size):
                e = min(s + batch_size, n)
                cd, cr, pt, aw = model(seq_t[s:e], mask_t[s:e], stat_t[s:e])
                def_samples[t, s:e] = cd.numpy()
                rel_samples[t, s:e] = cr.numpy()
                time_samples[t, s:e] = pt.numpy()
                attn_acc[s:e] += aw.numpy()
    model.eval()
    attn_mean = attn_acc / float(n_passes)

    return {
        "def_mean": def_samples.mean(axis=0),
        "def_std": def_samples.std(axis=0),
        "def_q05": np.quantile(def_samples, 0.05, axis=0),
        "def_q25": np.quantile(def_samples, 0.25, axis=0),
        "def_q75": np.quantile(def_samples, 0.75, axis=0),
        "def_q95": np.quantile(def_samples, 0.95, axis=0),
        "rel_mean": rel_samples.mean(axis=0),
        "rel_std": rel_samples.std(axis=0),
        "rel_q05": np.quantile(rel_samples, 0.05, axis=0),
        "rel_q25": np.quantile(rel_samples, 0.25, axis=0),
        "rel_q75": np.quantile(rel_samples, 0.75, axis=0),
        "rel_q95": np.quantile(rel_samples, 0.95, axis=0),
        "time_mean": time_samples.mean(axis=0),
        "time_std": time_samples.std(axis=0),
        "attn_weights": attn_mean,
    }


def _pack_pred_df(
    children_df: pd.DataFrame,
    indices: np.ndarray,
    preds: dict[str, np.ndarray],
) -> pd.DataFrame:
    sub = children_df.iloc[indices].reset_index(drop=True)
    out = pd.DataFrame(
        {
            "child_idx": sub["child_idx"],
            "child_id": sub["child_id"],
            "clinic_id": sub["clinic_id"],
            "district_id": sub["district_id"],
            "country": sub["country"],
            "event_type": sub["event_type"],
            "event_week": sub["event_week"],
            "time_to_default_weeks": sub["time_to_default_weeks"],
            "pred_time_mean": np.round(preds["time_mean"], 3),
            "pred_time_std": np.round(preds["time_std"], 3),
        }
    )
    for k, h in enumerate(HORIZONS_LABEL):
        w = HORIZON_PROGRAM_WEEKS[k]
        out[f"y_def_h{h}"] = ((sub["event_type"] == 1) & (sub["event_week"] <= w)).astype(int)
        out[f"y_rel_h{h}"] = ((sub["event_type"] == 2) & (sub["event_week"] <= w)).astype(int)
        out[f"p_def_h{h}"] = np.round(preds["def_mean"][:, k], 4)
        out[f"p_def_h{h}_q05"] = np.round(preds["def_q05"][:, k], 4)
        out[f"p_def_h{h}_q25"] = np.round(preds["def_q25"][:, k], 4)
        out[f"p_def_h{h}_q75"] = np.round(preds["def_q75"][:, k], 4)
        out[f"p_def_h{h}_q95"] = np.round(preds["def_q95"][:, k], 4)
        out[f"p_rel_h{h}"] = np.round(preds["rel_mean"][:, k], 4)
        out[f"p_rel_h{h}_q05"] = np.round(preds["rel_q05"][:, k], 4)
        out[f"p_rel_h{h}_q95"] = np.round(preds["rel_q95"][:, k], 4)
    return out


def _select_showcase_cases(
    children_df: pd.DataFrame,
    visits_df: pd.DataFrame,
    nlp_scores_df: pd.DataFrame,
    test_idx: np.ndarray,
    test_preds: dict[str, np.ndarray],
    n_cases: int = 300,
    seed: int = RANDOM_SEED,
) -> list[dict[str, Any]]:
    """Build 300 diverse showcase child cases for Streamlit Tab 2 and publication charts."""
    rng = np.random.default_rng(seed)
    test_sub = children_df.iloc[test_idx].reset_index(drop=True)
    nlp_sub = nlp_scores_df.iloc[test_idx].reset_index(drop=True)

    chosen_local: list[int] = []
    # Balance 100 Default, 100 Relapse, 100 Sustained Recovery
    for ev in (1, 2, 0):
        pool = np.where((test_sub["event_type"].to_numpy() == ev) & (test_sub["n_visits"].to_numpy() >= 4))[0]
        if len(pool) >= n_cases // 3:
            sel = rng.choice(pool, size=n_cases // 3, replace=False)
        else:
            sel = pool
        chosen_local.extend(sel.tolist())

    selected_child_idxs = set(test_sub.iloc[chosen_local]["child_idx"].tolist())
    v_sub = visits_df[visits_df["child_idx"].isin(selected_child_idxs)].sort_values(["child_idx", "visit_week"])
    v_groups = {int(k): g for k, g in v_sub.groupby("child_idx")}

    outcome_map = {0: "Sustained Recovery", 1: "Default / Dropout", 2: "Post-Discharge Relapse"}
    cases: list[dict[str, Any]] = []
    for loc in chosen_local:
        row = test_sub.iloc[loc]
        nlp_r = nlp_sub.iloc[loc]
        cidx = int(row["child_idx"])
        vg = v_groups[cidx]
        n_v = len(vg)
        # Only pass landmark-window attention weights if available; pad rest with 0
        raw_attn = test_preds["attn_weights"][loc]
        attn = np.zeros(n_v, dtype=np.float32)
        k_fill = min(n_v, len(raw_attn))
        attn[:k_fill] = raw_attn[:k_fill]
        attn = attn / (attn.sum() + 1e-8)

        cases.append(
            {
                "child_id": str(row["child_id"]),
                "clinic_id": str(row["clinic_id"]),
                "district_id": str(row["district_id"]),
                "district_name": str(row["district_name"]),
                "country": str(row["country"]),
                "outcome_label": outcome_map[int(row["event_type"])],
                "event_type": int(row["event_type"]),
                "event_week": int(row["event_week"]),
                "is_sam": int(row["is_sam"]),
                "age_months": round(float(row["age_months"]), 1),
                "travel_distance_km": round(float(row["travel_distance_km"]), 1),
                "maternal_distress_score": round(float(nlp_r["maternal_distress_score"]), 3),
                "rutf_sharing_pressure": round(float(nlp_r["rutf_sharing_pressure"]), 3),
                "chw_note": str(row["chw_note"]),
                "weeks": [int(w) for w in vg["visit_week"].tolist()],
                "muac_mm": [round(float(v), 1) for v in vg["muac_mm"].tolist()],
                "whz": [round(float(v), 2) for v in vg["whz"].tolist()],
                "missed_streak": [int(v) for v in vg["missed_visit_streak"].tolist()],
                "edema_flag": [int(v) for v in vg["edema_flag"].tolist()],
                "attention_weights": [round(float(a), 4) for a in attn.tolist()],
                "horizons": list(HORIZONS_LABEL),
                "default_mean": [round(float(x), 4) for x in test_preds["def_mean"][loc]],
                "default_q05": [round(float(x), 4) for x in test_preds["def_q05"][loc]],
                "default_q25": [round(float(x), 4) for x in test_preds["def_q25"][loc]],
                "default_q75": [round(float(x), 4) for x in test_preds["def_q75"][loc]],
                "default_q95": [round(float(x), 4) for x in test_preds["def_q95"][loc]],
                "relapse_mean": [round(float(x), 4) for x in test_preds["rel_mean"][loc]],
                "relapse_q05": [round(float(x), 4) for x in test_preds["rel_q05"][loc]],
                "relapse_q25": [round(float(x), 4) for x in test_preds["rel_q25"][loc]],
                "relapse_q75": [round(float(x), 4) for x in test_preds["rel_q75"][loc]],
                "relapse_q95": [round(float(x), 4) for x in test_preds["rel_q95"][loc]],
                "pred_time_mean": round(float(test_preds["time_mean"][loc]), 2),
                "pred_time_std": round(float(test_preds["time_std"][loc]), 2),
                "peak_default_risk_8w": round(float(test_preds["def_mean"][loc, 2]), 4),
            }
        )
    cases.sort(key=lambda c: c["peak_default_risk_8w"], reverse=True)
    return cases


def train_and_evaluate_deep_trajectory(
    children_df: pd.DataFrame,
    visits_df: pd.DataFrame,
    nlp_embeddings: np.ndarray,
    nlp_scores_df: pd.DataFrame,
    epochs: int = 12,
    batch_size: int = 256,
    mc_passes: int = 30,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    """Train DynamicCMAMNet and run MC Dropout inference on Calibration and Test splits."""
    ensure_directories()
    torch.manual_seed(seed)
    np.random.seed(seed)

    splits = _create_or_load_splits(children_df, seed=seed)
    train_idx = splits["train_idx"]
    cal_idx = splits["cal_idx"]
    test_idx = splits["test_idx"]

    n_children = len(children_df)
    seq_raw, mask_all = build_sequence_tensors(visits_df, n_children=n_children, max_len=MAX_SEQ_LEN)

    # Standardize sequence features on valid positions in train split
    train_seq = seq_raw[train_idx]
    train_mask = mask_all[train_idx]
    valid_vals = train_seq[train_mask]
    seq_mean = valid_vals.mean(axis=0, keepdims=True)
    seq_std = valid_vals.std(axis=0, keepdims=True) + 1e-6
    seq_norm = np.where(mask_all[:, :, None], (seq_raw - seq_mean) / seq_std, 0.0).astype(np.float32)

    static_raw = children_df[list(STATIC_FEATURES)].to_numpy(dtype=np.float32)
    static_scaler = StandardScaler()
    static_scaled = np.zeros_like(static_raw, dtype=np.float32)
    static_scaled[train_idx] = static_scaler.fit_transform(static_raw[train_idx])
    static_scaled[cal_idx] = static_scaler.transform(static_raw[cal_idx])
    static_scaled[test_idx] = static_scaler.transform(static_raw[test_idx])

    x_fused_all = np.hstack([static_scaled, nlp_embeddings.astype(np.float32)]).astype(np.float32)

    # Multi-horizon binary targets
    ev = children_df["event_type"].to_numpy()
    ew = children_df["event_week"].to_numpy()
    y_def_all = np.stack([(ev == 1) & (ew <= w) for w in HORIZON_PROGRAM_WEEKS], axis=1).astype(np.float32)
    y_rel_all = np.stack([(ev == 2) & (ew <= w) for w in HORIZON_PROGRAM_WEEKS], axis=1).astype(np.float32)
    y_time_all = children_df["time_to_default_weeks"].to_numpy(dtype=np.float32)

    train_ds = TensorDataset(
        torch.from_numpy(seq_norm[train_idx]),
        torch.from_numpy(mask_all[train_idx]),
        torch.from_numpy(x_fused_all[train_idx]),
        torch.from_numpy(y_def_all[train_idx]),
        torch.from_numpy(y_rel_all[train_idx]),
        torch.from_numpy(y_time_all[train_idx]),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = DynamicCMAMNet(seq_dim=len(SEQ_FEATURES), static_dim=x_fused_all.shape[1], hidden_dim=32, n_horizons=3, dropout=0.22)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    epoch_losses: list[float] = []
    model.train()
    for _ep in range(epochs):
        tot_loss = 0.0
        n_b = 0
        for xs, xm, xst, yd, yr, yt in train_loader:
            optimizer.zero_grad(set_to_none=True)
            cd, cr, pt, _aw = model(xs, xm, xst)
            loss = _competing_risks_loss(cd, cr, pt, yd, yr, yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tot_loss += float(loss.item())
            n_b += 1
        scheduler.step()
        epoch_losses.append(round(tot_loss / max(n_b, 1), 4))

    cal_preds = _mc_dropout_predict(model, seq_norm[cal_idx], mask_all[cal_idx], x_fused_all[cal_idx], n_passes=mc_passes)
    test_preds = _mc_dropout_predict(model, seq_norm[test_idx], mask_all[test_idx], x_fused_all[test_idx], n_passes=mc_passes)

    cal_df = _pack_pred_df(children_df, cal_idx, cal_preds)
    test_df = _pack_pred_df(children_df, test_idx, test_preds)

    # Metrics on Test split
    auroc_def = {}
    auroc_rel = {}
    brier_def = []
    brier_rel = []
    for k, h in enumerate(HORIZONS_LABEL):
        yd = test_df[f"y_def_h{h}"].to_numpy()
        yr = test_df[f"y_rel_h{h}"].to_numpy()
        pd_h = test_df[f"p_def_h{h}"].to_numpy()
        pr_h = test_df[f"p_rel_h{h}"].to_numpy()
        auroc_def[f"h{h}w"] = round(float(roc_auc_score(yd, pd_h)), 4)
        auroc_rel[f"h{h}w"] = round(float(roc_auc_score(yr, pr_h)), 4)
        brier_def.append(float(np.mean((pd_h - yd) ** 2)))
        brier_rel.append(float(np.mean((pr_h - yr) ** 2)))

    ibs_def = float(np.mean(brier_def))
    ibs_rel = float(np.mean(brier_rel))
    ibs_combined = float(0.5 * (ibs_def + ibs_rel))

    # Mean attention peak across landmark weeks 1..MAX_SEQ_LEN
    test_ev = test_df["event_type"].to_numpy()
    mean_attn_default = test_preds["attn_weights"][test_ev == 1, :MAX_SEQ_LEN].mean(axis=0)
    mean_attn_recovery = test_preds["attn_weights"][test_ev == 0, :MAX_SEQ_LEN].mean(axis=0)

    showcase_cases = _select_showcase_cases(children_df, visits_df, nlp_scores_df, test_idx, test_preds, n_cases=300, seed=seed)

    # Save artifacts
    cal_df.to_csv(DATA_PROCESSED_DIR / "deep_cal_predictions.csv", index=False)
    test_df.to_csv(DATA_PROCESSED_DIR / "deep_test_predictions.csv", index=False)
    (DATA_PROCESSED_DIR / "deep_trajectory_cases.json").write_text(json.dumps(showcase_cases), encoding="utf-8")
    torch.save(model.state_dict(), DATA_PROCESSED_DIR / "dynamic_cmam_net.pt")

    metrics: dict[str, Any] = {
        "architecture": "2-Layer Bi-GRU (hidden=32x2) + Bahdanau Temporal Attention + Gated Residual Fusion (4-wk landmark)",
        "landmark_weeks": int(MAX_SEQ_LEN),
        "epochs": int(epochs),
        "mc_dropout_passes": int(mc_passes),
        "train_n": int(len(train_idx)),
        "cal_n": int(len(cal_idx)),
        "test_n": int(len(test_idx)),
        "horizon_program_weeks": list(HORIZON_PROGRAM_WEEKS),
        "initial_loss": epoch_losses[0],
        "final_loss": epoch_losses[-1],
        "epoch_losses": epoch_losses,
        "auroc_default": auroc_def,
        "auroc_relapse": auroc_rel,
        "ibs_default": round(ibs_def, 4),
        "ibs_relapse": round(ibs_rel, 4),
        "ibs_combined": round(ibs_combined, 4),
        "time_mae_weeks": round(float(np.mean(np.abs(test_df["pred_time_mean"] - test_df["time_to_default_weeks"]))), 3),
        "mean_mc_epistemic_sd_h8": round(float(test_preds["def_std"][:, 2].mean()), 4),
        "mean_attn_default_landmark": [round(float(x), 4) for x in mean_attn_default],
        "mean_attn_recovery_landmark": [round(float(x), 4) for x in mean_attn_recovery],
        "n_showcase_cases": int(len(showcase_cases)),
    }
    return cal_df, test_df, splits, metrics
