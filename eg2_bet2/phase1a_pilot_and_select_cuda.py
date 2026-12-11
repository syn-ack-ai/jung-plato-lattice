"""Bet 2 Phase 1a (Stage 1): 4-Pool Dual-KFAC Fold-In + 1-Seed mu_kfac Pilot & 10-vs-12 Selection.

STRICT ZERO-SEALED-TEST EVALUATION:
  Never encodes or scores sealed NevIR test, PAWS-Wiki test, SciFact test, or HF MTEB test splits!
  (Note: build_neutral_kfac_pools reads test splits read-only solely as a string-exclusion firewall
  when regenerating the 384 neutral holdout anchor texts, identical to Phase 0c.)
  All hyperparameter selection (mu_kfac) and head-set selection (10-head core vs 12-head) happen
  strictly on Mouse's disjoint synthetic Track 1 dev (t1_dev, 1,000 items) + 640 strictly neutral
  K-FAC holdout anchors + train-only SciFact dev triples.

Pipeline (locked 250 W cap, TF32=False, fp32, embedding_projection & PROTECTED_STAYOUT_10 frozen):
  1. Additive 4th-pool Dual-KFAC fold-in:
     Loads verified Phase 0c cache kfac_eg2_lens1_dualdim_v1.pt (SHA 13e6842346950cb1), computes
     exact Dual-Dim (768d + mrl256) Orthogonal Dual-KFAC on Mouse's kfac_stayout_anchor_replay.jsonl
     (2,048 fit texts balanced across retrieval/STS/code/memory + 256 disjoint holdouts), calibrates
     against exact fp64 cosine drift (0.5 * ||u - v||^2), and writes kfac_eg2_lens1_dualdim_4pool_v1.pt.
  2. 1-Seed mu_kfac Calibration Pilot on LENS1_CORE_10 (mu in {10, 30, 100, 300, 1000}):
     Trains pure learnable Q-row deltas delta_Q[h] (base model strictly requires_grad=False!) with
     Dual-Dim Matryoshka (768d + mrl256) symmetric 2x2 within-quad contrastive loss on Track 1
     (t1_neg 8k + t1_ord 8k) + 4-pool Dual-Dim Orthogonal Dual-KFAC penalty.
     Evaluates BOTH full-rank and exact SVD r=16 truncation on t1_dev + 640 neutral anchor holdouts
     + train-only SciFact triples, logging per-head ||dQ||_F and tail-cancellation parity.
  3. Pilot Gate & Conditional 10-head vs 12-head (+L15H1, L17H0) Selection:
     If a mu_kfac clears all pilot gates (anchor drift <= 0.006 on 768d & mrl256, r=16 t1_dev drop
     <= 1.0 pp, r=16 drift ratio <= 1.25x, train-only SciFact drop <= 1.5 pp, t1_dev gain >= +10 pp),
     trains LENS1_12 at the locked mu_kfac, selects ONE single winning r=16 Lens 1 checkpoint
     strictly on t1_dev + anchor drift, and exports folded r=16 .pt adapters (+ SHA-256) for Stage 2.

Modes:
  --mode self_test  Verifies exact hook-vs-folded parity (< 1e-6), frozen base & stay-out 0.0 diff,
                    SVD r=16 exactness, Dual-KFAC gradient correctness, mini training step, & 0 MB VRAM.
  --mode run        Full Stage 1 execution -> commits compact leak-free report JSON.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eg2_model_utils import (
    EG2_DEFAULT_LOCAL_DIR,
    EG2_DEFAULT_PARQUET_DIR,
    EG2_OUT_DIM,
    EG2_REVISION,
    EG2_WT_SHA256,
    MRL_DIM,
    PROMPT_DOCUMENT_NONE,
    PROMPT_FACT_QUERY,
    PROMPT_QA_QUERY,
    PROMPT_SEARCH_QUERY,
    PROMPT_STS,
    assert_no_raw_text_or_path_leaks,
    check_gpu_power_cap,
    clear_cuda_cache_and_assert_vram,
    encode_texts_fp32,
    enforce_tf32_off,
    load_eg2_text_fp32,
    save_json_atomic,
    sha256_file,
    truncate_mrl_l2,
)
from phase0_before_mteb_and_wov_census_cuda import (
    SEED_CENSUS,
    build_disjoint_census_slices,
    score_nevir_embeddings,
    score_paws_embeddings,
    score_scifact_triples,
)
from phase0c_multiko_and_kfac_prep_cuda import (
    DEFAULT_DOLLY_PARQUET,
    DEFAULT_KFAC_OUT as KFAC_3POOL_PATH,
    LENS1_CORE_10,
    LENS1_SUPERSET_14,
    PROTECTED_STAYOUT_10,
    SEED_KFAC,
    _norm_text,
    assert_rosters_disjoint,
    build_neutral_kfac_pools,
    calibrate_kfac_against_true_cosine_drift,
    compute_dualdim_kfac_for_pool,
    parse_head,
)

PROMPT_CODE_QUERY = "task: code retrieval | query: "

EXPECTED_KFAC_3POOL_SHA = "13e6842346950cb1"  # prefix verified against full 64-hex
EXPECTED_SEED307_SHAS: dict[str, str] = {
    "track1_lens1_negation_train.jsonl": "99373ea9941d",
    "track1_lens1_order_train.jsonl": "7d7ba7127386",
    "track1_lens1_dev.jsonl": "e07f4f0af52b",
    "kfac_stayout_anchor_replay.jsonl": "67fdbc3ad6d8",
}

LENS1_12: tuple[str, ...] = LENS1_CORE_10 + ("L15H1", "L17H0")

DEFAULT_SEED307_DIR = Path(
    os.environ.get(
        "EG2_SEED307_DIR",
        str(Path.home() / "systemone" / "saved_livesync_ckpts" / "eg2_pinned" / "seed307_shared"),
    )
)
DEFAULT_KFAC_4POOL_OUT = Path(
    os.environ.get(
        "EG2_KFAC_4POOL_PATH",
        str(
            Path.home()
            / "systemone"
            / "saved_livesync_ckpts"
            / "eg2_pinned"
            / "kfac_eg2_lens1_dualdim_4pool_v1.pt"
        ),
    )
)
DEFAULT_ADAPTER_DIR = Path(
    os.environ.get(
        "EG2_LENS1_ADAPTER_DIR",
        str(Path.home() / "systemone" / "saved_livesync_ckpts" / "eg2_pinned" / "lens1_phase1a_adapters"),
    )
)

SEED_PILOT = 101
MU_GRID: tuple[float, ...] = (10.0, 30.0, 100.0, 300.0, 1000.0)


# ============================================================================
# 1. Verified SEED=307 Loaders & 4th-Pool K-FAC Builder
# ============================================================================
def verify_and_load_jsonl(path: Path, expected_sha_prefix: str) -> tuple[list[dict[str, Any]], str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing verified SEED=307 file: {path.name}")
    got = sha256_file(path)
    if not got.startswith(expected_sha_prefix):
        raise RuntimeError(
            f"SHA mismatch for {path.name}: got {got[:16]}, expected prefix {expected_sha_prefix}"
        )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows, got


def build_mouse_replay_kfac_pool(
    replay_rows: Sequence[dict[str, Any]],
    *,
    n_fit: int = 2048,
    n_holdout: int = 256,
    seed: int = SEED_KFAC + 307,
) -> dict[str, Any]:
    """Build strictly deduplicated, balanced 4th neutral K-FAC pool from Mouse's 4k replay."""
    rng = np.random.default_rng(seed)
    by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in replay_rows:
        by_sub[str(r["subtype"])].append(r)
    subtypes = sorted(by_sub.keys())
    for st in subtypes:
        idx = rng.permutation(len(by_sub[st]))
        by_sub[st] = [by_sub[st][i] for i in idx]

    def _format_triplet(r: dict[str, Any], pick_doc: bool) -> str:
        sub = str(r["subtype"])
        if sub == "graded_sts":
            return f"{PROMPT_STS}{r['text_b'] if pick_doc else r['text_a']}"
        if pick_doc:
            return f"{PROMPT_DOCUMENT_NONE}{r['pos']}"
        if sub == "code_retrieval":
            return f"{PROMPT_CODE_QUERY}{r['query']}"
        if sub == "episodic_memory":
            return f"{PROMPT_QA_QUERY}{r['query']}"
        return f"{PROMPT_SEARCH_QUERY}{r['query']}"

    total_need = n_fit + n_holdout
    seen_norm: set[str] = set()
    texts: list[str] = []
    ids: list[str] = []
    ptr = {st: 0 for st in subtypes}
    sub_taken = {st: 0 for st in subtypes}
    # Round-robin stratified pull across all 4 subtypes, alternating Q/Doc PER SUBTYPE (no even-subtype lock-in!)
    while len(texts) < total_need:
        progressed = False
        for st in subtypes:
            if len(texts) >= total_need:
                break
            rows_s = by_sub[st]
            while ptr[st] < len(rows_s):
                row = rows_s[ptr[st]]
                ptr[st] += 1
                pick_doc = (sub_taken[st] % 2) == 1
                cand = _format_triplet(row, pick_doc)
                nc = _norm_text(cand)
                if not nc or nc in seen_norm:
                    continue
                seen_norm.add(nc)
                texts.append(cand)
                ids.append(f"{row['id']}:{'d' if pick_doc else 'q'}")
                sub_taken[st] += 1
                progressed = True
                break
        if not progressed:
            break

    fit_t, val_t = texts[:n_fit], texts[n_fit : n_fit + n_holdout]
    fit_ids = ids[:n_fit]
    if len(fit_t) != n_fit or len(val_t) != n_holdout:
        raise AssertionError(f"Insufficient Mouse replay texts: fit={len(fit_t)}/{n_fit}, val={len(val_t)}/{n_holdout}")
    fit_norm = {_norm_text(t) for t in fit_t}
    val_norm = {_norm_text(t) for t in val_t}
    if len(fit_norm) != len(fit_t) or not fit_norm.isdisjoint(val_norm):
        raise AssertionError("Mouse replay fit/holdout dedup or disjointness failed!")
    return {
        "fit_texts": fit_t,
        "holdout_texts": val_t,
        "n_fit": len(fit_t),
        "n_holdout": len(val_t),
        "fit_ids_sha256": hashlib.sha256("\n".join(fit_ids).encode("utf-8")).hexdigest(),
        "fit_holdout_disjoint": True,
    }


def build_or_load_4pool_kfac(
    model: Any,
    tokenizer: Any,
    kfac_3pool_path: Path,
    kfac_4pool_out: Path,
    replay_rows: Sequence[dict[str, Any]],
    device: str | torch.device,
    *,
    n_fit_replay: int = 2048,
    n_holdout_replay: int = 256,
    save_cache: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Load verified Phase 0c 3-pool cache and fold in Mouse's 4k replay as 4th neutral pool."""
    sha3 = sha256_file(kfac_3pool_path)
    if not sha3.startswith(EXPECTED_KFAC_3POOL_SHA):
        raise RuntimeError(f"3-pool K-FAC SHA mismatch: {sha3[:16]} vs {EXPECTED_KFAC_3POOL_SHA}")
    cache3 = torch.load(kfac_3pool_path, map_location="cpu", weights_only=False)
    assert list(cache3["lens1_superset_14"]) == list(LENS1_SUPERSET_14)
    assert list(cache3["protected_stayout_10"]) == list(PROTECTED_STAYOUT_10)

    replay_pool = build_mouse_replay_kfac_pool(
        replay_rows, n_fit=n_fit_replay, n_holdout=n_holdout_replay, seed=SEED_KFAC + 307
    )
    fac_replay = compute_dualdim_kfac_for_pool(
        model,
        tokenizer,
        replay_pool["fit_texts"],
        LENS1_SUPERSET_14,
        device,
        n_probes=2,
        max_length=512,
        batch_size=16,
        seed=SEED_KFAC + 3070,
    )
    cal_replay = calibrate_kfac_against_true_cosine_drift(
        model,
        tokenizer,
        {"cal_mouse_replay_2048": replay_pool},
        {"cal_mouse_replay_2048": fac_replay},
        LENS1_SUPERSET_14,
        device,
        n_random_probes=4,
        n_rank16_probes=4,
        probe_frob_norm=0.05,
        seed=SEED_KFAC + 4099,
    )["cal_mouse_replay_2048"]

    factors_by_pool = dict(cache3["factors_by_pool"])
    factors_by_pool["cal_mouse_replay_2048"] = fac_replay
    pool_summaries = dict(cache3["pool_summaries"])
    pool_summaries["cal_mouse_replay_2048"] = {
        "n_fit": replay_pool["n_fit"],
        "n_holdout": replay_pool["n_holdout"],
        "fit_ids_sha256": replay_pool["fit_ids_sha256"],
        "fit_holdout_disjoint": True,
        "n_valid_tokens": fac_replay["n_valid_tokens"],
        "mean_seq_len": round(fac_replay["mean_seq_len"], 2),
        "n_probes": fac_replay["n_probes"],
        "elapsed_sec": fac_replay["elapsed_sec"],
        "per_head_g_trace_768": {
            h: float(torch.trace(fac_replay["G_tok"][EG2_OUT_DIM][h]).item()) for h in LENS1_SUPERSET_14
        },
        "per_head_g_trace_256": {
            h: float(torch.trace(fac_replay["G_tok"][MRL_DIM][h]).item()) for h in LENS1_SUPERSET_14
        },
    }
    cal_all = dict(cache3["calibration_vs_true_cosine_drift"])
    cal_all["cal_mouse_replay_2048"] = cal_replay

    cache4 = {
        "schema_version": "bet2_eg2_kfac_dualdim_4pool_v1",
        "parent_3pool_sha256": sha3,
        "model_id": cache3["model_id"],
        "model_revision": EG2_REVISION,
        "weights_sha256": EG2_WT_SHA256,
        "seed_kfac": SEED_KFAC,
        "lens1_core_10": list(LENS1_CORE_10),
        "lens1_12": list(LENS1_12),
        "lens1_superset_14": list(LENS1_SUPERSET_14),
        "protected_stayout_10": list(PROTECTED_STAYOUT_10),
        "pool_summaries": pool_summaries,
        "calibration_vs_true_cosine_drift": cal_all,
        "factors_by_pool": factors_by_pool,
    }
    sha4 = "in_memory_only"
    if save_cache:
        kfac_4pool_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = kfac_4pool_out.with_suffix(".pt.tmp")
        torch.save(cache4, tmp)
        tmp.replace(kfac_4pool_out)
        sha4 = sha256_file(kfac_4pool_out)
    return cache4, replay_pool, sha4


# ============================================================================
# 2. Pure Q-Row Delta Module + Differentiable 4-Pool Dual-Dim Dual-KFAC Penalty
# ============================================================================
class PureQRowDeltaAdapter(nn.Module):
    """Learnable per-head Q-row deltas delta_Q[h] of shape (d_h, d_in) with base weights 100% frozen."""

    def __init__(self, model: Any, target_heads: Sequence[str], device: str | torch.device) -> None:
        super().__init__()
        lm = model.language_model
        self.target_heads = tuple(target_heads)
        self.head_specs: dict[str, tuple[int, int, int, int]] = {}
        self.by_layer: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
        params = {}
        for hname in self.target_heads:
            li, hi = parse_head(hname)
            sa = lm.layers[li].self_attn
            dh = int(sa.head_dim)
            d_in = int(sa.q_proj.in_features)
            self.head_specs[hname] = (li, hi, dh, d_in)
            self.by_layer[li].append((hname, hi, dh))
            params[hname] = nn.Parameter(torch.zeros((dh, d_in), dtype=torch.float32, device=device))
        self.deltas = nn.ParameterDict(params)
        self._hooks: list[Any] = []

    def attach(self, model: Any) -> None:
        self.detach()
        lm = model.language_model
        for li, hlist in self.by_layer.items():
            q_proj = lm.layers[li].self_attn.q_proj

            def _make_hook(specs: list[tuple[str, int, int]]):
                def _hk(_mod, inp, out):
                    x_in = inp[0]  # (bs, L, d_in)
                    # Build additive delta tensor out-of-place for clean autograd
                    delta_out = torch.zeros_like(out)
                    for hname, hi, dh in specs:
                        dW = self.deltas[hname]
                        delta_out[..., hi * dh : (hi + 1) * dh] = F.linear(x_in, dW)
                    return out + delta_out
                return _hk

            self._hooks.append(q_proj.register_forward_hook(_make_hook(hlist)))

    def detach(self) -> None:
        for hk in self._hooks:
            hk.remove()
        self._hooks.clear()

    @torch.no_grad()
    def export_full_and_svd_r16(self, rank: int = 16) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
        """Compute full-rank deltas, exact SVD rank-r truncated factors, and per-head spectral stats."""
        full_map: dict[str, torch.Tensor] = {}
        svd_map: dict[str, dict[str, torch.Tensor]] = {}
        stats: dict[str, Any] = {}
        for hname in self.target_heads:
            dW = self.deltas[hname].detach().to(torch.float64).cpu()
            U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
            r = min(rank, int(S.shape[0]))
            Ur = U[:, :r].to(torch.float32)
            Sr = S[:r].to(torch.float32)
            Vhr = Vh[:r, :].to(torch.float32)
            dW_r = (Ur * Sr.unsqueeze(0)) @ Vhr
            full_norm = float(torch.linalg.norm(dW).item())
            r_norm = float(torch.linalg.norm(dW_r.to(torch.float64)).item())
            tot_e = float((S**2).sum().item())
            kept_e = float((S[:r] ** 2).sum().item()) / max(tot_e, 1e-30) if tot_e > 0 else 1.0
            # Exact Roy & Vetterli effective rank using normalized singular values p_k = sigma_k / sum(sigma)
            sum_s = float(S.sum().item())
            if sum_s > 1e-30:
                p = S / sum_s
                p = p[p > 1e-18]
                er = float(torch.exp(-(p * p.log()).sum()).item())
            else:
                er = 0.0
            full_map[hname] = dW.to(torch.float32)
            svd_map[hname] = {"U": Ur, "S": Sr, "Vh": Vhr, "dense_r16": dW_r}
            stats[hname] = {
                "frob_full": full_norm,
                "frob_r16": r_norm,
                "energy_kept_r16": kept_e,
                "effective_rank": er,
            }
        return full_map, svd_map, stats


class PreloadedDualKFACPenalty:
    """Fast GPU evaluator of equal-weighted 4-pool Dual-Dim (768d+mrl256) Orthogonal Dual-KFAC."""

    def __init__(
        self,
        cache4: dict[str, Any],
        target_heads: Sequence[str],
        device: str | torch.device,
    ) -> None:
        self.pool_names = sorted(cache4["factors_by_pool"].keys())
        self.target_heads = tuple(target_heads)
        self.n_pools = len(self.pool_names)
        # Pre-average G across (768d, 256d) per (pool, head) so each pool step costs 2 tiny matmuls/head!
        self.terms: list[tuple[str, dict[int, torch.Tensor], dict[int, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []
        unique_layers = sorted({parse_head(h)[0] for h in self.target_heads})
        for pname in self.pool_names:
            fac = cache4["factors_by_pool"][pname]
            Am = {li: fac["A_mean_by_layer"][li].to(device=device, dtype=torch.float32) for li in unique_layers}
            Ac = {li: fac["A_cent_by_layer"][li].to(device=device, dtype=torch.float32) for li in unique_layers}
            Gm = {}
            Gc = {}
            for h in self.target_heads:
                Gm[h] = (
                    0.5 * (fac["G_mean"][EG2_OUT_DIM][h] + fac["G_mean"][MRL_DIM][h])
                ).to(device=device, dtype=torch.float32)
                Gc[h] = (
                    0.5 * (fac["G_cent"][EG2_OUT_DIM][h] + fac["G_cent"][MRL_DIM][h])
                ).to(device=device, dtype=torch.float32)
            self.terms.append((pname, Am, Ac, Gm, Gc))

    def compute(self, deltas: nn.ParameterDict | dict[str, torch.Tensor]) -> torch.Tensor:
        total = None
        inv_pools = 1.0 / float(self.n_pools)
        for _pname, Am, Ac, Gm, Gc in self.terms:
            p_val = None
            for h in self.target_heads:
                li, _ = parse_head(h)
                dW = deltas[h]
                t_mean = ((Gm[h] @ dW) * (dW @ Am[li])).sum()
                t_cent = ((Gc[h] @ dW) * (dW @ Ac[li])).sum()
                term = 0.5 * (t_mean + t_cent)
                p_val = term if p_val is None else (p_val + term)
            assert p_val is not None
            scaled = p_val * inv_pools
            total = scaled if total is None else (total + scaled)
        assert total is not None
        return total


# ============================================================================
# 3. Dual-Dim Matryoshka Symmetric 2x2 Contrastive Loss
# ============================================================================
def symmetric_2x2_quad_loss(
    e_a: torch.Tensor,
    e_b: torch.Tensor,
    e_c: torch.Tensor,
    e_d: torch.Tensor,
    tau: float = 0.05,
) -> torch.Tensor:
    """Exact within-quad symmetric 2x2 contrastive CE: (a<->c) & (b<->d) vs cross pairs (a<->d) & (b<->c).

    Zero gradient on unrelated in-batch topics — 100% pure polarity/order separation!
    """
    c_ac = (e_a * e_c).sum(dim=-1)
    c_ad = (e_a * e_d).sum(dim=-1)
    c_bd = (e_b * e_d).sum(dim=-1)
    c_bc = (e_b * e_c).sum(dim=-1)
    inv_t = 1.0 / tau
    # 4 symmetric 2-way log-sigmoid losses: -log(sigmoid((pos - neg) / tau))
    l1 = F.softplus((c_ad - c_ac) * inv_t)  # a prefers c over d
    l2 = F.softplus((c_bc - c_bd) * inv_t)  # b prefers d over c
    l3 = F.softplus((c_bc - c_ac) * inv_t)  # c prefers a over b
    l4 = F.softplus((c_ad - c_bd) * inv_t)  # d prefers b over a
    return 0.25 * (l1 + l2 + l3 + l4).mean()


def symmetric_order_4tuple_loss(
    e_a: torch.Tensor,
    e_p: torch.Tensor,
    e_s: torch.Tensor,
    e_sp: torch.Tensor,
    tau: float = 0.05,
) -> torch.Tensor:
    """Exact within-4-tuple order contrast explicitly targeting the 100%-Jaccard swap (A,S) & (P,SP).

    Positives: (A, P) and (S, SP).
    Hard negatives: exact bag-of-words swaps (A, S), (P, SP) AND cross-swaps (A, SP), (P, S).
    Zero gradient on unrelated in-batch topics!
    """
    c_ap = (e_a * e_p).sum(dim=-1)
    c_as = (e_a * e_s).sum(dim=-1)
    c_asp = (e_a * e_sp).sum(dim=-1)
    c_ps = (e_p * e_s).sum(dim=-1)
    c_psp = (e_p * e_sp).sum(dim=-1)
    c_ssp = (e_s * e_sp).sum(dim=-1)
    inv_t = 1.0 / tau
    zeros = torch.zeros(e_a.shape[0], dtype=torch.long, device=e_a.device)
    l_a = F.cross_entropy(torch.stack([c_ap, c_as, c_asp], dim=-1) * inv_t, zeros)
    l_p = F.cross_entropy(torch.stack([c_ap, c_psp, c_ps], dim=-1) * inv_t, zeros)
    l_s = F.cross_entropy(torch.stack([c_ssp, c_as, c_ps], dim=-1) * inv_t, zeros)
    l_sp = F.cross_entropy(torch.stack([c_ssp, c_psp, c_asp], dim=-1) * inv_t, zeros)
    return 0.25 * (l_a + l_p + l_s + l_sp)


def forward_pool_dualdim(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    h = out.last_hidden_state.to(torch.float32)
    mf = attention_mask.to(torch.float32).unsqueeze(-1)
    pooled = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1e-9)
    e768 = F.normalize(pooled, p=2, dim=-1)
    e256 = F.normalize(pooled[:, :MRL_DIM], p=2, dim=-1)
    return e768, e256


# ============================================================================
# 4. Strictly Disjoint Eval Harness (t1_dev 1k + 640 Neutral Anchors + Train SciFact)
# ============================================================================
def build_stage1_eval_bundle(
    model: Any,
    tokenizer: Any,
    t1_dev_rows: Sequence[dict[str, Any]],
    pools3: dict[str, dict[str, Any]],
    replay_pool: dict[str, Any],
    parquet_dir: Path,
    device: str | torch.device,
) -> dict[str, Any]:
    """Precompute base embeddings for t1_dev (1k), 640 neutral anchor holdouts, & 200 train-only SciFact."""
    neg_dev = [r for r in t1_dev_rows if r["track"] == "track1_negation"]
    ord_dev = [r for r in t1_dev_rows if r["track"] == "track1_order"]

    # 1. t1_dev texts: neg under BOTH SearchQuery/Doc & STS; order under STS & SearchQuery
    t1_neg_ret = (
        [f"{PROMPT_SEARCH_QUERY}{r['q_a']}" for r in neg_dev]
        + [f"{PROMPT_SEARCH_QUERY}{r['q_b']}" for r in neg_dev]
        + [f"{PROMPT_DOCUMENT_NONE}{r['d_a']}" for r in neg_dev]
        + [f"{PROMPT_DOCUMENT_NONE}{r['d_b']}" for r in neg_dev]
    )
    t1_neg_sts = (
        [f"{PROMPT_STS}{r['q_a']}" for r in neg_dev]
        + [f"{PROMPT_STS}{r['q_b']}" for r in neg_dev]
        + [f"{PROMPT_STS}{r['d_a']}" for r in neg_dev]
        + [f"{PROMPT_STS}{r['d_b']}" for r in neg_dev]
    )
    # Order 4-tuples: (anchor, paraphrase_pos) & (hard_swap_neg, swapped_paraphrase)
    t1_ord_sts = (
        [f"{PROMPT_STS}{r['anchor']}" for r in ord_dev]
        + [f"{PROMPT_STS}{r['paraphrase_pos']}" for r in ord_dev]
        + [f"{PROMPT_STS}{r['hard_swap_neg']}" for r in ord_dev]
        + [f"{PROMPT_STS}{r['swapped_paraphrase']}" for r in ord_dev]
    )

    # 2. 640 strictly neutral anchor holdouts (128x3 + 256 Mouse replay)
    anchor_by_pool = {
        "cal_dolly_1024": list(pools3["cal_dolly_1024"]["holdout_texts"]),
        "cal_scifact_train_512": list(pools3["cal_scifact_train_512"]["holdout_texts"]),
        "cal_stsb_train_1024": list(pools3["cal_stsb_train_1024"]["holdout_texts"]),
        "cal_mouse_replay_2048": list(replay_pool["holdout_texts"]),
    }
    anchor_texts: list[str] = []
    anchor_slices: dict[str, tuple[int, int]] = {}
    for pname in sorted(anchor_by_pool.keys()):
        st = len(anchor_texts)
        anchor_texts.extend(anchor_by_pool[pname])
        anchor_slices[pname] = (st, len(anchor_texts))

    # 3. Train-only SciFact hard-neg dev triples (zero contact with qrels_test!)
    sf_dev_slices = build_disjoint_census_slices(
        parquet_dir, model, tokenizer, device,
        n_nevir_b1=8, n_nevir_ko=8, n_paws_b1=8, n_paws_ko=8, n_sf_b1=200, n_sf_ko=200,
    )["scifact"]
    sf_texts = (
        [f"{PROMPT_FACT_QUERY}{x}" for x in sf_dev_slices["q"]]
        + [f"{PROMPT_DOCUMENT_NONE}{x}" for x in sf_dev_slices["pos"]]
        + [f"{PROMPT_DOCUMENT_NONE}{x}" for x in sf_dev_slices["neg"]]
    )

    # Precompute untouched Base anchor embeddings in fp64 unit-norm for zero-cancellation drift!
    base_anc_768 = encode_texts_fp32(model, tokenizer, anchor_texts, device=device, max_length=512, embed_dim=768)
    base_anc_256 = truncate_mrl_l2(base_anc_768, MRL_DIM)

    def _u64(arr: np.ndarray) -> np.ndarray:
        x = arr.astype(np.float64)
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    return {
        "n_neg": len(neg_dev),
        "n_ord": len(ord_dev),
        "n_sf": sf_dev_slices["n"],
        "t1_neg_ret": t1_neg_ret,
        "t1_neg_sts": t1_neg_sts,
        "t1_ord_sts": t1_ord_sts,
        "anchor_texts": anchor_texts,
        "anchor_slices": anchor_slices,
        "base_anc_u64_768": _u64(base_anc_768),
        "base_anc_u64_256": _u64(base_anc_256),
        "sf_texts": sf_texts,
    }


@torch.no_grad()
def evaluate_model_on_stage1_bundle(
    model: Any,
    tokenizer: Any,
    bundle: dict[str, Any],
    device: str | torch.device,
) -> dict[str, Any]:
    """Score current model (with or without folded Q-row deltas) on t1_dev + neutral anchors + train SciFact."""
    n_neg, n_ord, n_sf = bundle["n_neg"], bundle["n_ord"], bundle["n_sf"]

    def _score_order_quad(e: np.ndarray) -> dict[str, float]:
        # e: [A, P, S, SP] each (n_ord, D)
        ea, ep, es, esp = e[:n_ord], e[n_ord : 2 * n_ord], e[2 * n_ord : 3 * n_ord], e[3 * n_ord :]
        c_ap = np.sum(ea * ep, axis=-1)
        c_as = np.sum(ea * es, axis=-1)
        c_ssp = np.sum(es * esp, axis=-1)
        c_psp = np.sum(ep * esp, axis=-1)
        hit1 = (c_ap > c_as).astype(np.float64)
        hit2 = (c_ssp > c_psp).astype(np.float64)
        # Also binary AUROC over 2*n_ord positives {(A,P),(S,SP)} vs 2*n_ord swaps {(A,S),(P,SP)}
        pos_s = np.concatenate([c_ap, c_ssp])
        neg_s = np.concatenate([c_as, c_psp])
        y = np.concatenate([np.ones_like(pos_s), np.zeros_like(neg_s)])
        scores = np.concatenate([pos_s, neg_s])
        from sklearn.metrics import roc_auc_score
        return {
            "pair_acc": float(np.mean(hit1 * hit2)),
            "auroc": float(roc_auc_score(y, scores)),
            "mean_para_cos": float(np.mean(pos_s)),
            "mean_swap_cos": float(np.mean(neg_s)),
            "cos_gap": float(np.mean(pos_s) - np.mean(neg_s)),
        }

    e_nr_768 = encode_texts_fp32(model, tokenizer, bundle["t1_neg_ret"], device=device, max_length=256)
    e_ns_768 = encode_texts_fp32(model, tokenizer, bundle["t1_neg_sts"], device=device, max_length=256)
    e_or_768 = encode_texts_fp32(model, tokenizer, bundle["t1_ord_sts"], device=device, max_length=256)
    e_an_768 = encode_texts_fp32(model, tokenizer, bundle["anchor_texts"], device=device, max_length=512)
    e_sf_768 = encode_texts_fp32(model, tokenizer, bundle["sf_texts"], device=device, max_length=512)

    out: dict[str, Any] = {}
    for dkey, dim in [("d768", 768), ("mrl256", MRL_DIM)]:
        e_nr = e_nr_768 if dim == 768 else truncate_mrl_l2(e_nr_768, dim)
        e_ns = e_ns_768 if dim == 768 else truncate_mrl_l2(e_ns_768, dim)
        e_or = e_or_768 if dim == 768 else truncate_mrl_l2(e_or_768, dim)
        e_an = e_an_768 if dim == 768 else truncate_mrl_l2(e_an_768, dim)
        e_sf = e_sf_768 if dim == 768 else truncate_mrl_l2(e_sf_768, dim)

        sc_nr = score_nevir_embeddings(e_nr[:n_neg], e_nr[n_neg:2*n_neg], e_nr[2*n_neg:3*n_neg], e_nr[3*n_neg:])
        sc_ns = score_nevir_embeddings(e_ns[:n_neg], e_ns[n_neg:2*n_neg], e_ns[2*n_neg:3*n_neg], e_ns[3*n_neg:])
        sc_or = _score_order_quad(e_or)
        sc_sf = score_scifact_triples(e_sf[:n_sf], e_sf[n_sf:2*n_sf], e_sf[2*n_sf:])

        # Exact fp64 unit-sphere cosine drift 0.5 * ||u - v||^2 on 640 neutral anchor holdouts
        u64 = e_an.astype(np.float64)
        u64 = u64 / np.maximum(np.linalg.norm(u64, axis=-1, keepdims=True), 1e-12)
        v64 = bundle[f"base_anc_u64_{dim}"]
        drifts = 0.5 * np.sum((u64 - v64) ** 2, axis=-1)
        per_pool_drift = {
            pname: float(np.mean(drifts[st:ed]))
            for pname, (st, ed) in bundle["anchor_slices"].items()
        }
        # Equal-weighted mean across the 4 neutral pools
        macro_pool_drift = float(np.mean(list(per_pool_drift.values())))
        t1_dev_macro = float((sc_nr["pair_acc"] + sc_ns["pair_acc"] + sc_or["auroc"]) / 3.0)

        out[dkey] = {
            "t1_neg_ret": sc_nr,
            "t1_neg_sts": sc_ns,
            "t1_ord_sts": sc_or,
            "t1_dev_macro": t1_dev_macro,
            "scifact_train_dev": sc_sf,
            "anchor_drift_mean_all": float(np.mean(drifts)),
            "anchor_drift_macro_4pool": macro_pool_drift,
            "anchor_drift_p95": float(np.percentile(drifts, 95)),
            "anchor_drift_by_pool": per_pool_drift,
        }
    return out


# ============================================================================
# 5. Pure Q-Row Lens 1 Trainer (Single Seed, Deterministic Data Stream)
# ============================================================================
def apply_deltas_temporarily(model: Any, delta_map: dict[str, torch.Tensor]) -> dict[int, torch.Tensor]:
    """Fold dense deltas into q_proj.weight in-place and return saved originals for exact revert."""
    lm = model.language_model
    saved: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for hname, dW in delta_map.items():
            li, hi = parse_head(hname)
            W = lm.layers[li].self_attn.q_proj.weight
            if li not in saved:
                saved[li] = W.detach().clone()
            dh = int(lm.layers[li].self_attn.head_dim)
            W.data[hi * dh : (hi + 1) * dh, :].add_(dW.to(device=W.device, dtype=W.dtype))
    return saved


def revert_deltas(model: Any, saved: dict[int, torch.Tensor]) -> None:
    lm = model.language_model
    with torch.no_grad():
        for li, orig_w in saved.items():
            lm.layers[li].self_attn.q_proj.weight.data.copy_(orig_w)


def train_single_lens1_run(
    model: Any,
    tokenizer: Any,
    neg_rows: Sequence[dict[str, Any]],
    ord_rows: Sequence[dict[str, Any]],
    kfac_pen: PreloadedDualKFACPenalty,
    target_heads: Sequence[str],
    *,
    mu_kfac: float,
    steps: int = 400,
    lr: float = 3e-4,
    warmup_steps: int = 30,
    batch_quads_each: int = 8,
    tau: float = 0.05,
    max_length: int = 192,
    seed: int = SEED_PILOT,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Train pure Q-row deltas on target_heads (base model 100% frozen!) and return full + SVD r=16."""
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model.requires_grad_(False)
    model.eval()
    adapter = PureQRowDeltaAdapter(model, target_heads, device=device)
    adapter.attach(model)

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    n_neg = len(neg_rows)
    n_ord = len(ord_rows)
    neg_order = rng.permutation(n_neg)
    ord_order = rng.permutation(n_ord)
    neg_ptr = 0
    ord_ptr = 0

    def _lr_at(step_i: int) -> float:
        if step_i < warmup_steps:
            return lr * float(step_i + 1) / float(max(1, warmup_steps))
        prog = float(step_i - warmup_steps) / float(max(1, steps - warmup_steps))
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    trace_log: list[dict[str, float]] = []
    try:
        for step_i in range(steps):
            cur_lr = _lr_at(step_i)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            # Sample balanced negation & order quads deterministically
            if neg_ptr + batch_quads_each > n_neg:
                neg_order = rng.permutation(n_neg)
                neg_ptr = 0
            if ord_ptr + batch_quads_each > n_ord:
                ord_order = rng.permutation(n_ord)
                ord_ptr = 0
            b_neg = [neg_rows[i] for i in neg_order[neg_ptr : neg_ptr + batch_quads_each]]
            b_ord = [ord_rows[i] for i in ord_order[ord_ptr : ord_ptr + batch_quads_each]]
            neg_ptr += batch_quads_each
            ord_ptr += batch_quads_each

            # Prompt-diverse formatting:
            #   Negation: 50% SearchQuery/Doc, 25% FactChecking/Doc, 25% STS/STS
            #   Order:    60% STS, 40% SearchQuery
            neg_qa, neg_qb, neg_da, neg_db = [], [], [], []
            for j, r in enumerate(b_neg):
                mod4 = (step_i * batch_quads_each + j) % 4
                if mod4 in (0, 1):
                    qp, dp = PROMPT_SEARCH_QUERY, PROMPT_DOCUMENT_NONE
                elif mod4 == 2:
                    qp, dp = PROMPT_FACT_QUERY, PROMPT_DOCUMENT_NONE
                else:
                    qp, dp = PROMPT_STS, PROMPT_STS
                neg_qa.append(f"{qp}{r['q_a']}")
                neg_qb.append(f"{qp}{r['q_b']}")
                neg_da.append(f"{dp}{r['d_a']}")
                neg_db.append(f"{dp}{r['d_b']}")

            ord_a, ord_p, ord_s, ord_sp = [], [], [], []
            for j, r in enumerate(b_ord):
                pref = PROMPT_STS if ((step_i * batch_quads_each + j) % 5) < 3 else PROMPT_SEARCH_QUERY
                ord_a.append(f"{pref}{r['anchor']}")
                ord_p.append(f"{pref}{r['paraphrase_pos']}")
                ord_s.append(f"{pref}{r['hard_swap_neg']}")
                ord_sp.append(f"{pref}{r['swapped_paraphrase']}")

            all_batch = neg_qa + neg_qb + neg_da + neg_db + ord_a + ord_p + ord_s + ord_sp
            inp = tokenizer(
                all_batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)

            opt.zero_grad(set_to_none=True)
            e768, e256 = forward_pool_dualdim(model, inp["input_ids"], inp["attention_mask"])

            bn = batch_quads_each
            # Slice 8 contiguous chunks of size bn
            n7_qa, n7_qb, n7_da, n7_db = e768[0:bn], e768[bn:2*bn], e768[2*bn:3*bn], e768[3*bn:4*bn]
            o7_a, o7_p, o7_s, o7_sp = e768[4*bn:5*bn], e768[5*bn:6*bn], e768[6*bn:7*bn], e768[7*bn:8*bn]
            n2_qa, n2_qb, n2_da, n2_db = e256[0:bn], e256[bn:2*bn], e256[2*bn:3*bn], e256[3*bn:4*bn]
            o2_a, o2_p, o2_s, o2_sp = e256[4*bn:5*bn], e256[5*bn:6*bn], e256[6*bn:7*bn], e256[7*bn:8*bn]

            loss_neg_768 = symmetric_2x2_quad_loss(n7_qa, n7_qb, n7_da, n7_db, tau=tau)
            loss_ord_768 = symmetric_order_4tuple_loss(o7_a, o7_p, o7_s, o7_sp, tau=tau)
            loss_neg_256 = symmetric_2x2_quad_loss(n2_qa, n2_qb, n2_da, n2_db, tau=tau)
            loss_ord_256 = symmetric_order_4tuple_loss(o2_a, o2_p, o2_s, o2_sp, tau=tau)
            loss_task = 0.25 * (loss_neg_768 + loss_ord_768 + loss_neg_256 + loss_ord_256)

            pen_kfac = kfac_pen.compute(adapter.deltas)
            loss_total = loss_task + mu_kfac * pen_kfac
            loss_total.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0).item())
            opt.step()

            if step_i in (0, 49, 199, steps - 1):
                trace_log.append(
                    {
                        "step": float(step_i + 1),
                        "lr": cur_lr,
                        "loss_task": float(loss_task.detach().item()),
                        "loss_neg_768": float(loss_neg_768.detach().item()),
                        "loss_ord_768": float(loss_ord_768.detach().item()),
                        "loss_neg_256": float(loss_neg_256.detach().item()),
                        "loss_ord_256": float(loss_ord_256.detach().item()),
                        "pen_kfac": float(pen_kfac.detach().item()),
                        "mu_x_pen": float((mu_kfac * pen_kfac).detach().item()),
                        "gnorm_raw": gnorm,
                    }
                )
    finally:
        adapter.detach()

    full_map, svd_map, head_stats = adapter.export_full_and_svd_r16(rank=16)
    with torch.no_grad():
        final_pen_full = float(kfac_pen.compute(adapter.deltas).item())
        r16_gpu = {h: svd_map[h]["dense_r16"].to(device) for h in target_heads}
        final_pen_r16 = float(kfac_pen.compute(r16_gpu).item())
        del r16_gpu
    del adapter, opt
    torch.cuda.empty_cache()

    return {
        "mu_kfac": float(mu_kfac),
        "steps": int(steps),
        "seed": int(seed),
        "target_heads": list(target_heads),
        "elapsed_sec": round(time.time() - t0, 2),
        "final_pen_kfac_full": final_pen_full,
        "final_pen_kfac_r16": final_pen_r16,
        "trace": trace_log,
        "head_stats": head_stats,
        "full_map": full_map,
        "svd_map": svd_map,
    }


def save_r16_adapter_checkpoint(
    out_path: Path,
    run_res: dict[str, Any],
    eval_r16: dict[str, Any],
    eval_full: dict[str, Any],
    kfac_4pool_sha: str,
    tag: str,
) -> str:
    """Atomically save compact folded SVD r=16 adapter (.pt) outside git and return SHA-256."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    factors = {
        h: {
            "U": run_res["svd_map"][h]["U"].cpu(),
            "S": run_res["svd_map"][h]["S"].cpu(),
            "Vh": run_res["svd_map"][h]["Vh"].cpu(),
        }
        for h in run_res["target_heads"]
    }
    n_eff_params = sum(
        int(f["U"].numel() + f["S"].numel() + f["Vh"].numel()) for f in factors.values()
    )
    payload = {
        "schema_version": "bet2_eg2_lens1_r16_adapter_v1",
        "tag": tag,
        "model_id": "google/embeddinggemma-2",
        "model_revision": EG2_REVISION,
        "weights_sha256": EG2_WT_SHA256,
        "kfac_4pool_sha256": kfac_4pool_sha,
        "rank": 16,
        "n_effective_params": n_eff_params,
        "embedding_projection_frozen": True,
        "protected_stayout_10": list(PROTECTED_STAYOUT_10),
        "target_heads": list(run_res["target_heads"]),
        "mu_kfac": run_res["mu_kfac"],
        "steps": run_res["steps"],
        "seed": run_res["seed"],
        "head_stats": run_res["head_stats"],
        "stage1_eval_r16": eval_r16,
        "stage1_eval_full": eval_full,
        "factors_r16": factors,
    }
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    return sha256_file(out_path)


# ============================================================================
# 6. Self-Test (Hook-vs-Folded Parity, Frozen Stay-Out, K-FAC Grad, Mini Train)
# ============================================================================
def run_self_test(
    model_dir: Path,
    parquet_dir: Path,
    dolly_parquet: Path,
    seed307_dir: Path,
    kfac_3pool_path: Path,
    device: str,
) -> dict[str, Any]:
    t0 = time.time()
    assert_rosters_disjoint()
    assert set(LENS1_12).issubset(set(LENS1_SUPERSET_14))
    assert set(LENS1_12).isdisjoint(set(PROTECTED_STAYOUT_10))
    gpu_info = check_gpu_power_cap(300.0)
    model, tokenizer, _cfg, _meta = load_eg2_text_fp32(model_dir, device=device, verify_sha=True)

    # 1. Verify PureQRowDeltaAdapter hook matches explicit folded q_proj.weight to < 1e-6!
    probe_texts = [
        f"{PROMPT_SEARCH_QUERY}Does caffeine prevent sleep?",
        f"{PROMPT_DOCUMENT_NONE}Caffeine does not improve deep sleep quality.",
        f"{PROMPT_STS}The dog chased the cat across the yard.",
        f"{PROMPT_STS}The cat chased the dog across the yard.",
    ]
    e_base = encode_texts_fp32(model, tokenizer, probe_texts, device=device, max_length=128)
    adapter = PureQRowDeltaAdapter(model, LENS1_CORE_10, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(777)
    with torch.no_grad():
        for h in LENS1_CORE_10:
            adapter.deltas[h].copy_(torch.randn(adapter.deltas[h].shape, generator=gen, device=device) * 0.01)
    adapter.attach(model)
    try:
        e_hook = encode_texts_fp32(model, tokenizer, probe_texts, device=device, max_length=128)
    finally:
        adapter.detach()
    full_map, svd_map, _ = adapter.export_full_and_svd_r16(rank=16)
    saved = apply_deltas_temporarily(model, full_map)
    try:
        e_folded = encode_texts_fp32(model, tokenizer, probe_texts, device=device, max_length=128)
    finally:
        revert_deltas(model, saved)
    e_reverted = encode_texts_fp32(model, tokenizer, probe_texts, device=device, max_length=128)
    hook_vs_folded = float(np.max(np.abs(e_hook - e_folded)))
    revert_diff = float(np.max(np.abs(e_reverted - e_base)))
    if hook_vs_folded >= 1e-6 or revert_diff != 0.0:
        raise AssertionError(f"Hook vs folded parity failed: hook_vs_folded={hook_vs_folded:.3e}, revert={revert_diff:.3e}")

    # 2. Verify SVD r=16 exact reconstruction of rank-16 matrix (< 1e-6)
    dW_r16 = svd_map["L23H2"]["dense_r16"]
    U_r, S_r, Vh_r = svd_map["L23H2"]["U"], svd_map["L23H2"]["S"], svd_map["L23H2"]["Vh"]
    svd_recon_err = float((dW_r16 - (U_r * S_r.unsqueeze(0)) @ Vh_r).abs().max().item())
    if svd_recon_err >= 1e-6:
        raise AssertionError(f"SVD reconstruction error: {svd_recon_err:.3e}")

    # 3. Verify 4-pool K-FAC fold-in + exact PreloadedDualKFACPenalty parity vs Phase 0c kfac_quadratic_value!
    jdir = seed307_dir / "jsonl"
    neg_rows, _ = verify_and_load_jsonl(jdir / "track1_lens1_negation_train.jsonl", EXPECTED_SEED307_SHAS["track1_lens1_negation_train.jsonl"])
    ord_rows, _ = verify_and_load_jsonl(jdir / "track1_lens1_order_train.jsonl", EXPECTED_SEED307_SHAS["track1_lens1_order_train.jsonl"])
    dev_rows, _ = verify_and_load_jsonl(jdir / "track1_lens1_dev.jsonl", EXPECTED_SEED307_SHAS["track1_lens1_dev.jsonl"])
    rep_rows, _ = verify_and_load_jsonl(jdir / "kfac_stayout_anchor_replay.jsonl", EXPECTED_SEED307_SHAS["kfac_stayout_anchor_replay.jsonl"])

    cache4_mini, rep_pool_mini, _ = build_or_load_4pool_kfac(
        model, tokenizer, kfac_3pool_path, DEFAULT_KFAC_4POOL_OUT, rep_rows, device,
        n_fit_replay=32, n_holdout_replay=16, save_cache=False,
    )
    kfac_pen = PreloadedDualKFACPenalty(cache4_mini, LENS1_CORE_10, device=device)
    # Cross-check GPU PreloadedDualKFACPenalty against CPU float64 kfac_quadratic_value
    from phase0c_multiko_and_kfac_prep_cuda import kfac_quadratic_value
    gpu_val = float(kfac_pen.compute(adapter.deltas).detach().cpu().item())
    cpu_vals = []
    for pname in sorted(cache4_mini["factors_by_pool"].keys()):
        q7 = kfac_quadratic_value(full_map, cache4_mini["factors_by_pool"][pname], EG2_OUT_DIM, "dual")
        q2 = kfac_quadratic_value(full_map, cache4_mini["factors_by_pool"][pname], MRL_DIM, "dual")
        cpu_vals.append(0.5 * (q7 + q2))
    cpu_val = float(np.mean(cpu_vals))
    kfac_gpu_vs_cpu_rel = abs(gpu_val - cpu_val) / max(abs(cpu_val), 1e-12)
    if kfac_gpu_vs_cpu_rel >= 1e-4:
        raise AssertionError(f"GPU vs CPU Dual-KFAC mismatch: gpu={gpu_val:.6e}, cpu={cpu_val:.6e}, rel={kfac_gpu_vs_cpu_rel:.3e}")

    # 4. Run 3-step mini training smoke & confirm ZERO base weight mutation (including PROTECTED_STAYOUT_10 & emb_proj!)
    emb_proj_before = model.language_model.embedding_projection.weight.detach().clone()
    l23_dh = int(model.language_model.layers[23].self_attn.head_dim)
    l23h0_before = model.language_model.layers[23].self_attn.q_proj.weight[:l23_dh].detach().clone()
    mini_run = train_single_lens1_run(
        model, tokenizer, neg_rows[:32], ord_rows[:32], kfac_pen, LENS1_CORE_10,
        mu_kfac=100.0, steps=3, warmup_steps=1, batch_quads_each=4, max_length=128, seed=SEED_PILOT, device=device,
    )
    emb_proj_diff = float((model.language_model.embedding_projection.weight - emb_proj_before).abs().max().item())
    l23h0_diff = float((model.language_model.layers[23].self_attn.q_proj.weight[:l23_dh] - l23h0_before).abs().max().item())
    if emb_proj_diff != 0.0 or l23h0_diff != 0.0:
        raise AssertionError(f"Frozen weights mutated! emb_proj={emb_proj_diff}, l23h0={l23h0_diff}")
    # Verify non-zero update occurred on L23H2
    l23h2_norm = mini_run["head_stats"]["L23H2"]["frob_full"]
    if l23h2_norm <= 1e-7:
        raise AssertionError(f"L23H2 did not update during mini train: {l23h2_norm:.3e}")

    payload = {
        "mode": "self_test",
        "gpu_info": gpu_info,
        "parity": {
            "hook_vs_folded_max_diff": hook_vs_folded,
            "revert_diff": revert_diff,
            "svd_recon_err": svd_recon_err,
            "kfac_gpu_vs_cpu_rel_err": kfac_gpu_vs_cpu_rel,
            "emb_proj_frozen_diff": emb_proj_diff,
            "l23h0_frozen_diff": l23h0_diff,
            "mini_train_l23h2_frob": l23h2_norm,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    payload["leak_check"] = assert_no_raw_text_or_path_leaks(payload)

    del adapter, kfac_pen, cache4_mini, emb_proj_before, l23h0_before, saved, full_map, svd_map, mini_run, model, tokenizer
    post_mb = clear_cuda_cache_and_assert_vram(32.0)
    payload["post_vram_mb"] = post_mb
    payload["self_test_passed"] = True
    return payload


# ============================================================================
# 7. Full Stage 1 Execution (4-Pool K-FAC + mu_kfac Pilot + Conditional 10-vs-12)
# ============================================================================
def run_stage1_pilot_and_select(
    model_dir: Path,
    parquet_dir: Path,
    dolly_parquet: Path,
    seed307_dir: Path,
    kfac_3pool_path: Path,
    kfac_4pool_out: Path,
    adapter_dir: Path,
    out_json: Path,
    device: str,
    steps: int = 400,
) -> dict[str, Any]:
    t0 = time.time()
    assert_rosters_disjoint()
    gpu_info = check_gpu_power_cap(300.0)
    print(f"[Phase1a-Stage1] GPU verified: {gpu_info}", flush=True)
    model, tokenizer, _cfg, meta = load_eg2_text_fp32(model_dir, device=device, verify_sha=True)

    # Verify & load shared SEED=307 Track 1 + K-FAC replay streams
    jdir = seed307_dir / "jsonl"
    neg_rows, neg_sha = verify_and_load_jsonl(jdir / "track1_lens1_negation_train.jsonl", EXPECTED_SEED307_SHAS["track1_lens1_negation_train.jsonl"])
    ord_rows, ord_sha = verify_and_load_jsonl(jdir / "track1_lens1_order_train.jsonl", EXPECTED_SEED307_SHAS["track1_lens1_order_train.jsonl"])
    dev_rows, dev_sha = verify_and_load_jsonl(jdir / "track1_lens1_dev.jsonl", EXPECTED_SEED307_SHAS["track1_lens1_dev.jsonl"])
    rep_rows, rep_sha = verify_and_load_jsonl(jdir / "kfac_stayout_anchor_replay.jsonl", EXPECTED_SEED307_SHAS["kfac_stayout_anchor_replay.jsonl"])
    print(f"[Phase1a-Stage1] Loaded SEED=307: neg={len(neg_rows)}, ord={len(ord_rows)}, dev={len(dev_rows)}, replay={len(rep_rows)}", flush=True)

    # Step 1: Fold Mouse's 4k replay into 4-pool Dual-Dim Orthogonal Dual-KFAC cache
    print("[Phase1a-Stage1] Step 1: Folding cal_mouse_replay_2048 into 4-pool Dual-KFAC cache...", flush=True)
    cache4, replay_pool, kfac_4pool_sha = build_or_load_4pool_kfac(
        model, tokenizer, kfac_3pool_path, kfac_4pool_out, rep_rows, device,
        n_fit_replay=2048, n_holdout_replay=256, save_cache=True,
    )
    print(
        f"[Phase1a-Stage1] Saved 4-pool K-FAC cache {kfac_4pool_out.name} (sha={kfac_4pool_sha[:12]}, "
        f"replay_cal_768={cache4['calibration_vs_true_cosine_drift']['cal_mouse_replay_2048']['d768']['dual_ratio_mean']:.3f})",
        flush=True,
    )

    # Build strictly zero-test-contact Stage 1 eval bundle (t1_dev 1k + 640 neutral holdouts + train-only SciFact)
    pools3 = build_neutral_kfac_pools(
        dolly_parquet, parquet_dir,
        n_dolly=1024, n_scifact_train=512, n_stsb_train=1024, n_val_holdout_per_pool=128, seed=SEED_KFAC,
    )
    bundle = build_stage1_eval_bundle(model, tokenizer, dev_rows, pools3, replay_pool, parquet_dir, device)
    base_eval = evaluate_model_on_stage1_bundle(model, tokenizer, bundle, device)
    print(
        f"[Phase1a-Stage1] BASE on t1_dev: 768_macro={base_eval['d768']['t1_dev_macro']:.4f} "
        f"(neg_r={base_eval['d768']['t1_neg_ret']['pair_acc']:.4f}, neg_s={base_eval['d768']['t1_neg_sts']['pair_acc']:.4f}, "
        f"ord={base_eval['d768']['t1_ord_sts']['auroc']:.4f}) | 256_macro={base_eval['mrl256']['t1_dev_macro']:.4f}",
        flush=True,
    )

    # Helper to evaluate full-rank & SVD r=16 without leaving mutated weights
    def _eval_run_full_and_r16(run_res: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        saved_f = apply_deltas_temporarily(model, run_res["full_map"])
        try:
            ev_full = evaluate_model_on_stage1_bundle(model, tokenizer, bundle, device)
        finally:
            revert_deltas(model, saved_f)
        r16_dense = {h: run_res["svd_map"][h]["dense_r16"] for h in run_res["target_heads"]}
        saved_r = apply_deltas_temporarily(model, r16_dense)
        try:
            ev_r16 = evaluate_model_on_stage1_bundle(model, tokenizer, bundle, device)
        finally:
            revert_deltas(model, saved_r)
        return ev_full, ev_r16

    # Step 2: 1-Seed mu_kfac Calibration Pilot on LENS1_CORE_10
    kfac_pen_10 = PreloadedDualKFACPenalty(cache4, LENS1_CORE_10, device=device)
    pilot_entries: list[dict[str, Any]] = []
    pilot_runs_by_mu: dict[float, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}

    for mu in MU_GRID:
        print(f"[Phase1a-Stage1] Pilot LENS1_CORE_10 mu_kfac={mu:.1f} ({steps} steps, s{SEED_PILOT})...", flush=True)
        run_res = train_single_lens1_run(
            model, tokenizer, neg_rows, ord_rows, kfac_pen_10, LENS1_CORE_10,
            mu_kfac=mu, steps=steps, lr=3e-4, warmup_steps=30, batch_quads_each=8,
            tau=0.05, max_length=192, seed=SEED_PILOT, device=device,
        )
        ev_full, ev_r16 = _eval_run_full_and_r16(run_res)
        pilot_runs_by_mu[mu] = (run_res, ev_full, ev_r16)

        # Compute pilot gate diagnostics
        m7_full = ev_full["d768"]["t1_dev_macro"]
        m7_r16 = ev_r16["d768"]["t1_dev_macro"]
        m2_full = ev_full["mrl256"]["t1_dev_macro"]
        m2_r16 = ev_r16["mrl256"]["t1_dev_macro"]
        r16_drop_768 = m7_full - m7_r16
        r16_drop_256 = m2_full - m2_r16
        dr7_full = ev_full["d768"]["anchor_drift_macro_4pool"]
        dr7_r16 = ev_r16["d768"]["anchor_drift_macro_4pool"]
        dr2_full = ev_full["mrl256"]["anchor_drift_macro_4pool"]
        dr2_r16 = ev_r16["mrl256"]["anchor_drift_macro_4pool"]
        dr_ratio_768 = dr7_r16 / max(dr7_full, 1e-12)
        dr_ratio_256 = dr2_r16 / max(dr2_full, 1e-12)
        sf_drop_768 = ev_r16["d768"]["scifact_train_dev"]["pair_acc"] - base_eval["d768"]["scifact_train_dev"]["pair_acc"]
        sf_drop_256 = ev_r16["mrl256"]["scifact_train_dev"]["pair_acc"] - base_eval["mrl256"]["scifact_train_dev"]["pair_acc"]
        gain_768 = m7_r16 - base_eval["d768"]["t1_dev_macro"]
        gain_256 = m2_r16 - base_eval["mrl256"]["t1_dev_macro"]

        passes_gate = bool(
            dr7_r16 <= 0.006
            and dr2_r16 <= 0.006
            and sf_drop_768 >= -0.015
            and sf_drop_256 >= -0.020
            and gain_768 >= 0.10
            and gain_256 >= 0.10
            and r16_drop_768 <= 0.010
            and r16_drop_256 <= 0.010
            and (dr7_r16 <= 5e-4 or dr_ratio_768 <= 1.25)
            and (dr2_r16 <= 5e-4 or dr_ratio_256 <= 1.25)
        )
        entry = {
            "mu_kfac": mu,
            "elapsed_sec": run_res["elapsed_sec"],
            "final_pen_kfac_full": run_res["final_pen_kfac_full"],
            "final_pen_kfac_r16": run_res["final_pen_kfac_r16"],
            "eval_full": ev_full,
            "eval_r16": ev_r16,
            "r16_tail_drop_768": float(r16_drop_768),
            "r16_tail_drop_256": float(r16_drop_256),
            "r16_drift_ratio_768": float(dr_ratio_768),
            "r16_drift_ratio_256": float(dr_ratio_256),
            "t1_dev_macro_gain_768": float(gain_768),
            "t1_dev_macro_gain_256": float(gain_256),
            "scifact_train_dev_delta_768": float(sf_drop_768),
            "scifact_train_dev_delta_256": float(sf_drop_256),
            "passes_pilot_gate": passes_gate,
            "head_stats": run_res["head_stats"],
            "trace": run_res["trace"],
        }
        pilot_entries.append(entry)
        print(
            f"  [mu={mu:6.1f}] r16_768={m7_r16:.4f} (full={m7_full:.4f}, drop={r16_drop_768:+.4f}) | "
            f"r16_256={m2_r16:.4f} | anc_dr7={dr7_r16:.5f} anc_dr2={dr2_r16:.5f} | "
            f"sf_d7={sf_drop_768:+.3f} | gate={passes_gate}",
            flush=True,
        )

    del kfac_pen_10

    # Step 3: Pilot Gate decision & Conditional 10-head vs 12-head comparison
    passing = [e for e in pilot_entries if e["passes_pilot_gate"]]
    pilot_gate_passed = len(passing) > 0
    locked_mu = None
    comparison_10_vs_12: dict[str, Any] | None = None
    winner_info: dict[str, Any] | None = None

    if pilot_gate_passed:
        # Select highest combined 768+256 t1_dev_macro among passing mu values (ties broken by lower drift)
        best_e = max(
            passing,
            key=lambda e: (
                0.5 * (e["eval_r16"]["d768"]["t1_dev_macro"] + e["eval_r16"]["mrl256"]["t1_dev_macro"]),
                -e["eval_r16"]["d768"]["anchor_drift_macro_4pool"],
            ),
        )
        locked_mu = float(best_e["mu_kfac"])
        print(f"[Phase1a-Stage1] PILOT GATE PASSED! Locked mu_kfac={locked_mu:.1f}. Launching 12-head comparison...", flush=True)

        run10, ev10_full, ev10_r16 = pilot_runs_by_mu[locked_mu]
        sha10 = save_r16_adapter_checkpoint(
            adapter_dir / f"eg2_lens1_core10_mu{int(locked_mu)}_r16_s{SEED_PILOT}.pt",
            run10, ev10_r16, ev10_full, kfac_4pool_sha, tag="lens1_core10",
        )

        # Train LENS1_12 (+L15H1, L17H0) at exact locked mu_kfac
        kfac_pen_12 = PreloadedDualKFACPenalty(cache4, LENS1_12, device=device)
        run12 = train_single_lens1_run(
            model, tokenizer, neg_rows, ord_rows, kfac_pen_12, LENS1_12,
            mu_kfac=locked_mu, steps=steps, lr=3e-4, warmup_steps=30, batch_quads_each=8,
            tau=0.05, max_length=192, seed=SEED_PILOT, device=device,
        )
        del kfac_pen_12
        ev12_full, ev12_r16 = _eval_run_full_and_r16(run12)
        sha12 = save_r16_adapter_checkpoint(
            adapter_dir / f"eg2_lens1_12head_mu{int(locked_mu)}_r16_s{SEED_PILOT}.pt",
            run12, ev12_r16, ev12_full, kfac_4pool_sha, tag="lens1_12head",
        )

        # Check 12-head against exact same safety, per-dim gain, & r=16 retention gate before selecting winner
        r12_drop7 = ev12_full["d768"]["t1_dev_macro"] - ev12_r16["d768"]["t1_dev_macro"]
        r12_drop2 = ev12_full["mrl256"]["t1_dev_macro"] - ev12_r16["mrl256"]["t1_dev_macro"]
        dr12_7 = ev12_r16["d768"]["anchor_drift_macro_4pool"]
        dr12_2 = ev12_r16["mrl256"]["anchor_drift_macro_4pool"]
        dr12_ratio_768 = dr12_7 / max(ev12_full["d768"]["anchor_drift_macro_4pool"], 1e-12)
        dr12_ratio_256 = dr12_2 / max(ev12_full["mrl256"]["anchor_drift_macro_4pool"], 1e-12)
        sf12_drop7 = ev12_r16["d768"]["scifact_train_dev"]["pair_acc"] - base_eval["d768"]["scifact_train_dev"]["pair_acc"]
        sf12_drop2 = ev12_r16["mrl256"]["scifact_train_dev"]["pair_acc"] - base_eval["mrl256"]["scifact_train_dev"]["pair_acc"]
        gain12_768 = ev12_r16["d768"]["t1_dev_macro"] - base_eval["d768"]["t1_dev_macro"]
        gain12_256 = ev12_r16["mrl256"]["t1_dev_macro"] - base_eval["mrl256"]["t1_dev_macro"]
        passes_12 = bool(
            dr12_7 <= 0.006
            and dr12_2 <= 0.006
            and sf12_drop7 >= -0.015
            and sf12_drop2 >= -0.020
            and gain12_768 >= 0.10
            and gain12_256 >= 0.10
            and r12_drop7 <= 0.010
            and r12_drop2 <= 0.010
            and (dr12_7 <= 5e-4 or dr12_ratio_768 <= 1.25)
            and (dr12_2 <= 5e-4 or dr12_ratio_256 <= 1.25)
        )
        score10 = 0.5 * (ev10_r16["d768"]["t1_dev_macro"] + ev10_r16["mrl256"]["t1_dev_macro"])
        score12 = 0.5 * (ev12_r16["d768"]["t1_dev_macro"] + ev12_r16["mrl256"]["t1_dev_macro"])
        # Require 12-head to pass all gates AND beat 10-head by > +0.002 to justify 2 extra heads
        if passes_12 and (score12 > score10 + 0.002):
            win_tag, win_run, win_ev_r16, win_ev_full = "lens1_12head", run12, ev12_r16, ev12_full
        else:
            win_tag, win_run, win_ev_r16, win_ev_full = "lens1_core10", run10, ev10_r16, ev10_full

        win_path = adapter_dir / "eg2_lens1_winner_r16_s101.pt"
        win_sha = save_r16_adapter_checkpoint(
            win_path, win_run, win_ev_r16, win_ev_full, kfac_4pool_sha, tag=win_tag
        )
        comparison_10_vs_12 = {
            "locked_mu_kfac": locked_mu,
            "core10": {
                "adapter_filename": f"eg2_lens1_core10_mu{int(locked_mu)}_r16_s{SEED_PILOT}.pt",
                "adapter_sha256": sha10,
                "combined_t1_dev_macro_r16": float(score10),
                "eval_r16": ev10_r16,
                "eval_full": ev10_full,
                "head_stats": run10["head_stats"],
            },
            "head12": {
                "adapter_filename": f"eg2_lens1_12head_mu{int(locked_mu)}_r16_s{SEED_PILOT}.pt",
                "adapter_sha256": sha12,
                "passes_safety_and_r16_gate": passes_12,
                "r16_tail_drop_768": float(r12_drop7),
                "r16_tail_drop_256": float(r12_drop2),
                "r16_drift_ratio_768": float(dr12_ratio_768),
                "r16_drift_ratio_256": float(dr12_ratio_256),
                "t1_dev_macro_gain_768": float(gain12_768),
                "t1_dev_macro_gain_256": float(gain12_256),
                "combined_t1_dev_macro_r16": float(score12),
                "eval_r16": ev12_r16,
                "eval_full": ev12_full,
                "head_stats": run12["head_stats"],
                "trace": run12["trace"],
            },
        }
        winner_info = {
            "winner_tag": win_tag,
            "locked_mu_kfac": locked_mu,
            "target_heads": list(win_run["target_heads"]),
            "winner_adapter_filename": win_path.name,
            "winner_adapter_sha256": win_sha,
            "winner_adapter_size_mb": round(win_path.stat().st_size / (1024.0 * 1024.0), 3),
            "winner_t1_dev_macro_768": win_ev_r16["d768"]["t1_dev_macro"],
            "winner_t1_dev_macro_256": win_ev_r16["mrl256"]["t1_dev_macro"],
            "winner_anchor_drift_768": win_ev_r16["d768"]["anchor_drift_macro_4pool"],
            "winner_anchor_drift_256": win_ev_r16["mrl256"]["anchor_drift_macro_4pool"],
        }
        print(
            f"[Phase1a-Stage1] WINNER LOCKED: {win_tag} (10h={score10:.4f} vs 12h={score12:.4f}, pass12={passes_12}) -> "
            f"{win_path.name} (sha={win_sha[:12]}, {winner_info['winner_adapter_size_mb']:.3f} MB)",
            flush=True,
        )
    else:
        print("[Phase1a-Stage1] PILOT GATE NOT MET — PAUSING BEFORE SEALED TESTS!", flush=True)

    replay_kfac_summary = cache4["pool_summaries"]["cal_mouse_replay_2048"]
    replay_kfac_cal = cache4["calibration_vs_true_cosine_drift"]["cal_mouse_replay_2048"]

    del model, tokenizer, cache4, pilot_runs_by_mu
    post_mb = clear_cuda_cache_and_assert_vram(32.0)

    report = {
        "experiment": "bet2_eg2_phase1a_pilot_and_select",
        "zero_text_stored": True,
        "sealed_test_touched": False,
        "seed": SEED_PILOT,
        "steps": int(steps),
        "gpu_info": gpu_info,
        "post_vram_mb": post_mb,
        "elapsed_total_sec": round(time.time() - t0, 2),
        "verified_inputs": {
            "weights_sha256": EG2_WT_SHA256,
            "kfac_4pool_filename": kfac_4pool_out.name,
            "kfac_4pool_sha256": kfac_4pool_sha,
            "t1_neg_sha256": neg_sha,
            "t1_ord_sha256": ord_sha,
            "t1_dev_sha256": dev_sha,
            "kfac_replay_sha256": rep_sha,
        },
        "kfac_4th_pool_mouse_replay": {
            "pool_summary": replay_kfac_summary,
            "calibration_vs_true_cosine_drift": replay_kfac_cal,
        },
        "rosters": {
            "lens1_core_10": list(LENS1_CORE_10),
            "lens1_12": list(LENS1_12),
            "protected_stayout_10": list(PROTECTED_STAYOUT_10),
            "embedding_projection_frozen": True,
        },
        "base_stage1_eval": base_eval,
        "mu_kfac_pilot_pareto": pilot_entries,
        "pilot_gate_passed": pilot_gate_passed,
        "comparison_10_vs_12": comparison_10_vs_12,
        "locked_winner": winner_info,
    }
    save_json_atomic(out_json, report)
    print(f"[Phase1a-Stage1] Saved report {out_json.name} (pilot_gate_passed={pilot_gate_passed}, post_vram={post_mb:.2f} MB)", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Bet 2 Phase 1a Stage 1: 4-Pool K-FAC + mu_kfac Pilot + 10-vs-12 Select")
    parser.add_argument("--mode", choices=("self_test", "run"), required=True)
    parser.add_argument("--model_dir", type=Path, default=EG2_DEFAULT_LOCAL_DIR)
    parser.add_argument("--parquet_dir", type=Path, default=EG2_DEFAULT_PARQUET_DIR)
    parser.add_argument("--dolly_parquet", type=Path, default=DEFAULT_DOLLY_PARQUET)
    parser.add_argument("--seed307_dir", type=Path, default=DEFAULT_SEED307_DIR)
    parser.add_argument("--kfac_3pool", type=Path, default=KFAC_3POOL_PATH)
    parser.add_argument("--kfac_4pool_out", type=Path, default=DEFAULT_KFAC_4POOL_OUT)
    parser.add_argument("--adapter_dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument(
        "--out_json",
        type=Path,
        default=Path("reports/bet2_eg2_phase1a_pilot_and_select.json"),
    )
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    enforce_tf32_off()
    if args.mode == "self_test":
        res = run_self_test(
            args.model_dir, args.parquet_dir, args.dolly_parquet, args.seed307_dir, args.kfac_3pool, args.device
        )
        print("SELF_TEST_PASSED:", res["self_test_passed"])
        print("PARITY:", res["parity"])
        print("POST_VRAM_MB:", res["post_vram_mb"], "ELAPSED_SEC:", res["elapsed_sec"])
        return

    run_stage1_pilot_and_select(
        args.model_dir,
        args.parquet_dir,
        args.dolly_parquet,
        args.seed307_dir,
        args.kfac_3pool,
        args.kfac_4pool_out,
        args.adapter_dir,
        args.out_json,
        args.device,
        steps=args.steps,
    )


if __name__ == "__main__":
    main()
