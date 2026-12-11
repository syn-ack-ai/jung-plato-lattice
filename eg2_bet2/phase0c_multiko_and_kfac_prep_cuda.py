"""Bet 2 Phase 0c: Multi-Head KO + L23H1 Sign/Routing Check & Dual-Dim K-FAC Prep.

Prepares Phase 1 Lens 1 on pinned google/embeddinggemma-2 (270M text backbone, strict fp32,
TF32=False, 250 W cap) while Mouse builds the single shared Track 1 / Track 2 dataset:

  Part 1 (Strictly on disjoint validation / train dev splits — ZERO test contact!):
    - 1A: Frozen multi-head Zero-KO additive stacking matrix across L23H1, L21H3, L15H1,
          L08H2, Mouse top-4 prompt routers, Mouse top-4 PAWS dampers, and joint 8-head
          stack at BOTH 768-d and mrl256 (logging exact additivity ratio).
    - 1B: L23H1 scale/sign-inversion sweep (alpha in {-1.0, -0.5, 0.0, +0.5, +1.0, +1.5})
          AND exact NONLINEAR forced-T_diff W_OV routing oracle on L23H1, L23H2, L23H3
          (individual & combined) to establish the true Layer-23 Q-row ceiling and
          determine whether L23H1 should be damped vs actively re-aimed.

  Part 2 (Dual-Dim 768-d + mrl256 Additive Curvature-Only K-FAC Cache):
    - Strictly neutral, eval-disjoint pools (2,560 texts total):
        * cal_dolly_1024:        512 SearchQuery + 512 Document from curated Dolly-15k
        * cal_scifact_train_512: 256 FactChecking train queries + 256 corpus docs strictly
                                 disjoint from qrels_test positive corpus IDs
        * cal_stsb_train_1024:   1,024 unique STSBenchmark train sentences strictly disjoint
                                 from STSBenchmark validation/test sentences
    - Computes exact Hutchinson/Rademacher Gauss-Newton K-FAC factors for ALL 14 Lens-1
      candidate heads (L08H2, L10H3, L11H3, L12H0, L12H2, L13H1, L15H1, L17H0, L19H3,
      L21H1, L21H3, L23H1, L23H2, L23H3) — asserted strictly disjoint from the synced
      10-head Protected Stay-Out Roster (L00H0-H3, L04H0, L05H1/H3, L08H0, L14H3, L23H0).
    - Stores BOTH Token-KFAC (A_tok, G_tok) AND Sequence-Coherent+Centered Dual-KFAC
      (A_mean, G_mean, A_cent, G_cent) separately per (pool, dim in {768, 256}), and
      empirically calibrates BOTH against TRUE fp32 cosine drift (0.5 * ||u - v||_2^2 in fp64)
      on held-out neutral slices for random and rank-16 probe deltas!

Modes:
  --mode self_test  Verifies disjoint rosters, autograd batch-vs-item exactness, nonlinear
                    T_diff hook exactness, dual-KFAC vs true cosine drift sanity, leak-free
                    JSON, and <= 32 MB post-run VRAM.
  --mode run        Full Part 1 + Part 2 execution; saves atomic .pt cache outside git +
                    commits compact verified JSON report (zero_text_stored = True).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import mteb
import numpy as np
import pyarrow.parquet as pq
import torch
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
    PROMPT_SEARCH_QUERY,
    PROMPT_STS,
    assert_no_raw_text_or_path_leaks,
    build_length_sorted_batches,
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
    compute_diff_token_mask_for_pair,
    detect_prefix_token_len,
    load_nevir_split,
    load_paws_split,
    load_scifact_split,
    score_nevir_embeddings,
    score_paws_embeddings,
    score_scifact_triples,
)

SEED_KFAC = 20261211

DEFAULT_DOLLY_PARQUET = Path(
    os.environ.get(
        "EG2_DOLLY_PARQUET",
        str(
            Path.home()
            / "systemone"
            / "saved_livesync_ckpts"
            / "item_w3_data"
            / "argilla_databricks-dolly-15k-curated-en.parquet"
        ),
    )
)
DEFAULT_KFAC_OUT = Path(
    os.environ.get(
        "EG2_KFAC_CACHE_PATH",
        str(
            Path.home()
            / "systemone"
            / "saved_livesync_ckpts"
            / "eg2_pinned"
            / "kfac_eg2_lens1_dualdim_v1.pt"
        ),
    )
)

# Synced Protected Stay-Out Roster (Paper 6570cd0 + Mouse SEED=305 L04H0 + L23H0 frozen in Lens 1)
PROTECTED_STAYOUT_10: tuple[str, ...] = (
    "L00H0", "L00H1", "L00H2", "L00H3",
    "L04H0",
    "L05H1", "L05H3",
    "L08H0",
    "L14H3",
    "L23H0",
)

# Core 10-head Lens 1 Q-row roster (6 upstream routers/dampers + 4 late L21/L23 readout)
LENS1_CORE_10: tuple[str, ...] = (
    "L08H2", "L10H3", "L11H3", "L12H0", "L12H2", "L13H1",
    "L21H3", "L23H1", "L23H2", "L23H3",
)

# 14-head Lens 1 superset cached in K-FAC (lets Phase 1 select 10, 12, or 14 heads zero-rebuild)
LENS1_SUPERSET_14: tuple[str, ...] = (
    "L08H2", "L10H3", "L11H3", "L12H0", "L12H2", "L13H1",
    "L15H1", "L17H0", "L19H3", "L21H1", "L21H3", "L23H1", "L23H2", "L23H3",
)

_HEAD_RE = re.compile(r"^L(\d{2})H(\d+)$")


def parse_head(name: str) -> tuple[int, int]:
    m = _HEAD_RE.match(name)
    if not m:
        raise ValueError(f"Invalid head name: {name!r}")
    return int(m.group(1)), int(m.group(2))


def assert_rosters_disjoint() -> None:
    overlap = set(LENS1_SUPERSET_14).intersection(set(PROTECTED_STAYOUT_10))
    if overlap:
        raise AssertionError(f"Lens 1 superset collides with protected stay-out heads: {sorted(overlap)}")
    if not set(LENS1_CORE_10).issubset(set(LENS1_SUPERSET_14)):
        raise AssertionError("LENS1_CORE_10 must be a subset of LENS1_SUPERSET_14")


# ============================================================================
# 1. Part 1A & 1B: Frozen Multi-Head KO Stacking + L23H1 Sign & Nonlinear T_diff
# ============================================================================
def _build_val_eval_cache(
    tokenizer: Any,
    slices: dict[str, Any],
    max_length: int = 512,
) -> dict[str, Any]:
    """Deduplicate and pre-tokenize validation/train slices once for fast multi-config scoring."""
    nv = slices["nevir"]
    pw = slices["paws"]
    sf = slices["scifact"]
    n_nv, n_pw, n_sf = nv["n"], pw["n"], sf["n"]

    all_raw: list[str] = []
    text_to_uid: dict[str, int] = {}

    def _reg(seq: Sequence[str]) -> np.ndarray:
        ids = np.empty(len(seq), dtype=np.int64)
        for i, s in enumerate(seq):
            uid = text_to_uid.get(s)
            if uid is None:
                uid = len(all_raw)
                text_to_uid[s] = uid
                all_raw.append(s)
            ids[i] = uid
        return ids

    idx = {
        "nv_ret_q1": _reg([f"{PROMPT_SEARCH_QUERY}{x}" for x in nv["q1"]]),
        "nv_ret_q2": _reg([f"{PROMPT_SEARCH_QUERY}{x}" for x in nv["q2"]]),
        "nv_ret_d1": _reg([f"{PROMPT_DOCUMENT_NONE}{x}" for x in nv["doc1"]]),
        "nv_ret_d2": _reg([f"{PROMPT_DOCUMENT_NONE}{x}" for x in nv["doc2"]]),
        "nv_sts_q1": _reg([f"{PROMPT_STS}{x}" for x in nv["q1"]]),
        "nv_sts_q2": _reg([f"{PROMPT_STS}{x}" for x in nv["q2"]]),
        "nv_sts_d1": _reg([f"{PROMPT_STS}{x}" for x in nv["doc1"]]),
        "nv_sts_d2": _reg([f"{PROMPT_STS}{x}" for x in nv["doc2"]]),
        "pw_s1": _reg([f"{PROMPT_STS}{x}" for x in pw["s1"]]),
        "pw_s2": _reg([f"{PROMPT_STS}{x}" for x in pw["s2"]]),
        "sf_q": _reg([f"{PROMPT_FACT_QUERY}{x}" for x in sf["q"]]),
        "sf_pos": _reg([f"{PROMPT_DOCUMENT_NONE}{x}" for x in sf["pos"]]),
        "sf_neg": _reg([f"{PROMPT_DOCUMENT_NONE}{x}" for x in sf["neg"]]),
    }
    sf_unique = np.unique(np.concatenate([idx["sf_q"], idx["sf_pos"], idx["sf_neg"]]))

    enc_all = tokenizer(
        all_raw,
        add_special_tokens=True,
        padding=False,
        truncation=True,
        max_length=max_length,
        return_attention_mask=False,
    )["input_ids"]
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    lengths = [max(1, len(x)) for x in enc_all]
    batch_indices = build_length_sorted_batches(lengths, max_tokens_per_batch=16384, max_batch_size=128)
    cached_batches: list[tuple[list[int], torch.Tensor, torch.Tensor]] = []
    for b_idx in batch_indices:
        bs = len(b_idx)
        max_l = max(len(enc_all[i]) for i in b_idx)
        ids_t = torch.full((bs, max_l), pad_id, dtype=torch.long)
        msk_t = torch.zeros((bs, max_l), dtype=torch.long)
        for r_i, orig_i in enumerate(b_idx):
            seq = enc_all[orig_i]
            ids_t[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            msk_t[r_i, : len(seq)] = 1
        cached_batches.append((b_idx, ids_t, msk_t))

    return {
        "n_unique": len(all_raw),
        "idx": idx,
        "sf_unique": sf_unique,
        "pw_labels": pw["labels"],
        "cached_batches": cached_batches,
        "n_nevir": n_nv,
        "n_paws": n_pw,
        "n_scifact": n_sf,
    }


@torch.no_grad()
def _encode_val_cache(
    model: Any,
    cache: dict[str, Any],
    device: str | torch.device,
) -> np.ndarray:
    out = np.empty((cache["n_unique"], EG2_OUT_DIM), dtype=np.float32)
    for b_idx, ids_t, msk_t in cache["cached_batches"]:
        ids_d = ids_t.to(device, non_blocking=True)
        msk_d = msk_t.to(device, non_blocking=True)
        res = model(input_ids=ids_d, attention_mask=msk_d)
        h = res.last_hidden_state.to(torch.float32)
        mf = msk_d.to(torch.float32).unsqueeze(-1)
        emb = F.normalize((h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1e-9), p=2, dim=-1)
        out[b_idx] = emb.cpu().numpy()
    return out


def _score_val_cache(
    E768: np.ndarray,
    cache: dict[str, Any],
    E768_base: np.ndarray | None = None,
    E256_base: np.ndarray | None = None,
) -> dict[str, Any]:
    E256 = truncate_mrl_l2(E768, MRL_DIM)
    idx = cache["idx"]
    sf_u = cache["sf_unique"]
    pw_y = cache["pw_labels"]

    def _one(E: np.ndarray, E_b: np.ndarray | None) -> dict[str, Any]:
        sc = {
            "nevir_ret": score_nevir_embeddings(
                E[idx["nv_ret_q1"]], E[idx["nv_ret_q2"]], E[idx["nv_ret_d1"]], E[idx["nv_ret_d2"]]
            ),
            "nevir_sts": score_nevir_embeddings(
                E[idx["nv_sts_q1"]], E[idx["nv_sts_q2"]], E[idx["nv_sts_d1"]], E[idx["nv_sts_d2"]]
            ),
            "paws": score_paws_embeddings(E[idx["pw_s1"]], E[idx["pw_s2"]], pw_y),
            "scifact": score_scifact_triples(E[idx["sf_q"]], E[idx["sf_pos"]], E[idx["sf_neg"]]),
        }
        if E_b is not None:
            sc["scifact_emb_drift"] = float(1.0 - np.mean(np.sum(E[sf_u] * E_b[sf_u], axis=-1)))
        else:
            sc["scifact_emb_drift"] = 0.0
        return sc

    return {
        "d768": _one(E768, E768_base),
        "mrl256": _one(E256, E256_base),
    }


def _apply_head_scale_hooks(model: Any, head_scales: dict[str, float]) -> list[Any]:
    """Attach o_proj pre-hooks scaling specified head slices by arbitrary alpha (0.0 = KO)."""
    lm = model.language_model
    by_layer: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for hname, alpha in head_scales.items():
        li, hi = parse_head(hname)
        by_layer[li].append((hi, float(alpha)))

    hooks = []
    for li, specs in by_layer.items():
        sa = lm.layers[li].self_attn
        d_h = int(sa.head_dim)

        def _make_pre(spec_list: list[tuple[int, float]], dh: int):
            def _hook(_mod, inp):
                x = inp[0].clone()
                for hi, alpha in spec_list:
                    sl = slice(hi * dh, (hi + 1) * dh)
                    if alpha == 0.0:
                        x[..., sl] = 0.0
                    else:
                        x[..., sl] = x[..., sl] * alpha
                return (x,) + inp[1:]
            return _hook

        hooks.append(sa.o_proj.register_forward_pre_hook(_make_pre(specs, d_h)))
    return hooks


@torch.no_grad()
def run_nonlinear_l23_tdiff_oracle(
    model: Any,
    tokenizer: Any,
    nv_slice: dict[str, Any],
    device: str | torch.device,
    max_length: int = 512,
) -> dict[str, Any]:
    """Exact NONLINEAR forward pass forcing selected L23 heads onto T_diff on NevIR_ret.

    Runs through full nonlinear L23 o_proj -> post_attention_layernorm -> MLP -> PLE ->
    layer_scalar -> lm.norm -> embedding_projection -> mean_pool -> L2_norm.
    """
    lm = model.language_model
    lay23 = lm.layers[23]
    sa23 = lay23.self_attn
    n_h = int(model.config.text_config.per_layer_config[23].num_attention_heads)
    n_kv = int(model.config.text_config.per_layer_config[23].num_key_value_heads)
    d_h = int(sa23.head_dim)
    group_sz = n_h // n_kv
    eos_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    n = nv_slice["n"]
    q1_t = [f"{PROMPT_SEARCH_QUERY}{x}" for x in nv_slice["q1"]]
    q2_t = [f"{PROMPT_SEARCH_QUERY}{x}" for x in nv_slice["q2"]]
    d1_t = [f"{PROMPT_DOCUMENT_NONE}{x}" for x in nv_slice["doc1"]]
    d2_t = [f"{PROMPT_DOCUMENT_NONE}{x}" for x in nv_slice["doc2"]]
    pq_len = detect_prefix_token_len(tokenizer, q1_t + q2_t, PROMPT_SEARCH_QUERY)
    pd_len = detect_prefix_token_len(tokenizer, d1_t + d2_t, PROMPT_DOCUMENT_NONE)

    def _prep_side(texts_a: Sequence[str], texts_b: Sequence[str], pref_len: int):
        all_t = list(texts_a) + list(texts_b)
        enc = tokenizer(
            all_t, add_special_tokens=True, padding=False, truncation=True, max_length=max_length
        )["input_ids"]
        diffs: list[list[int]] = [[] for _ in range(len(all_t))]
        for i in range(n):
            da, db = compute_diff_token_mask_for_pair(enc[i], enc[n + i], pref_len, eos_id=eos_id)
            diffs[i] = da
            diffs[n + i] = db
        batches = build_length_sorted_batches(
            [max(1, len(x)) for x in enc], max_tokens_per_batch=8192, max_batch_size=64
        )
        return enc, diffs, pref_len, batches

    q_pack = _prep_side(q1_t, q2_t, pq_len)
    d_pack = _prep_side(d1_t, d2_t, pd_len)

    def _run_config(force_heads: Sequence[int], ko_heads: Sequence[int], invert_heads: Sequence[int] = ()) -> dict[str, Any]:
        def _encode_side(pack) -> np.ndarray:
            enc, diffs, pref_len, batches = pack
            embs = np.empty((len(enc), EG2_OUT_DIM), dtype=np.float32)
            cur_vn: list[torch.Tensor | None] = [None]
            cur_b_idx: list[int] = []
            cur_lens: list[int] = []

            hk_vn = sa23.v_norm.register_forward_hook(
                lambda _m, _i, o: cur_vn.__setitem__(0, o.detach().to(torch.float32))
            )

            def _oproj_pre(_mod, inp):
                if not force_heads and not ko_heads and not invert_heads:
                    cur_vn[0] = None
                    return inp
                x = inp[0].clone()  # (bs, L, n_h * d_h)
                vn = cur_vn[0]      # (bs, n_kv, L, d_h)
                assert vn is not None and vn.ndim == 4 and vn.shape == (x.shape[0], n_kv, x.shape[1], d_h), (
                    f"Unexpected v_norm shape {None if vn is None else tuple(vn.shape)} vs {(x.shape[0], n_kv, x.shape[1], d_h)}"
                )
                for h_ko in ko_heads:
                    x[..., h_ko * d_h : (h_ko + 1) * d_h] = 0.0
                for h_inv in invert_heads:
                    x[..., h_inv * d_h : (h_inv + 1) * d_h] *= -1.0
                if force_heads:
                    for r_i, orig_i in enumerate(cur_b_idx):
                        seq_l = cur_lens[r_i]
                        d_pos = [p for p in diffs[orig_i] if p < seq_l]
                        if not d_pos:
                            continue
                        c_st = min(pref_len, max(0, seq_l - 1))
                        c_ed = (
                            seq_l - 1
                            if (eos_id is not None and seq_l - 1 > c_st and enc[orig_i][seq_l - 1] == eos_id)
                            else seq_l
                        )
                        if c_ed <= c_st:
                            continue
                        v_diff = vn[r_i][:, d_pos, :].mean(dim=1)  # (n_kv, d_h)
                        for h_f in force_heads:
                            kv_i = h_f // group_sz
                            x[r_i, c_st:c_ed, h_f * d_h : (h_f + 1) * d_h] = v_diff[kv_i].unsqueeze(0)
                cur_vn[0] = None
                return (x,) + inp[1:]

            hk_op = sa23.o_proj.register_forward_pre_hook(_oproj_pre)
            try:
                for b_idx in batches:
                    cur_b_idx = b_idx
                    cur_lens = [len(enc[i]) for i in b_idx]
                    bs = len(b_idx)
                    max_l = max(cur_lens)
                    ids_t = torch.full((bs, max_l), pad_id, dtype=torch.long)
                    msk_t = torch.zeros((bs, max_l), dtype=torch.long)
                    for r_i, orig_i in enumerate(b_idx):
                        seq = enc[orig_i]
                        ids_t[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                        msk_t[r_i, : len(seq)] = 1
                    ids_d = ids_t.to(device, non_blocking=True)
                    msk_d = msk_t.to(device, non_blocking=True)
                    out = model(input_ids=ids_d, attention_mask=msk_d)
                    h = out.last_hidden_state.to(torch.float32)
                    mf = msk_d.to(torch.float32).unsqueeze(-1)
                    e = F.normalize((h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1e-9), p=2, dim=-1)
                    embs[b_idx] = e.cpu().numpy()
            finally:
                hk_vn.remove()
                hk_op.remove()
            return embs

        eq = _encode_side(q_pack)
        ed = _encode_side(d_pack)
        eq256 = truncate_mrl_l2(eq, MRL_DIM)
        ed256 = truncate_mrl_l2(ed, MRL_DIM)
        return {
            "d768": score_nevir_embeddings(eq[:n], eq[n:], ed[:n], ed[n:]),
            "mrl256": score_nevir_embeddings(eq256[:n], eq256[n:], ed256[:n], ed256[n:]),
        }

    configs = [
        ("BASE", (), (), ()),
        ("FORCE_TDIFF_L23H1", (1,), (), ()),
        ("FORCE_TDIFF_L23H2", (2,), (), ()),
        ("FORCE_TDIFF_L23H3", (3,), (), ()),
        ("FORCE_TDIFF_L23H2_H3", (2, 3), (), ()),
        ("FORCE_TDIFF_L23H2_H3_PLUS_KO_L23H1", (2, 3), (1,), ()),
        ("FORCE_TDIFF_L23H2_H3_PLUS_INV_L23H1", (2, 3), (), (1,)),
        ("FORCE_TDIFF_L23H1_H2_H3", (1, 2, 3), (), ()),
    ]
    results: dict[str, Any] = {}
    base_res = None
    for cname, fh, kh, ih in configs:
        sc = _run_config(fh, kh, ih)
        if base_res is None:
            base_res = sc
        results[cname] = {
            "force_heads": [f"L23H{h}" for h in fh],
            "ko_heads": [f"L23H{h}" for h in kh],
            "invert_heads": [f"L23H{h}" for h in ih],
            "d768": sc["d768"],
            "mrl256": sc["mrl256"],
            "d768_delta_acc": sc["d768"]["pair_acc"] - base_res["d768"]["pair_acc"],
            "d768_delta_margin": sc["d768"]["quad_margin"] - base_res["d768"]["quad_margin"],
            "mrl256_delta_acc": sc["mrl256"]["pair_acc"] - base_res["mrl256"]["pair_acc"],
        }
    return results


def run_part1_multiko_and_l23h1(
    model: Any,
    tokenizer: Any,
    slices: dict[str, Any],
    device: str | torch.device,
) -> dict[str, Any]:
    t0 = time.time()
    cache = _build_val_eval_cache(tokenizer, slices, max_length=512)
    E_base = _encode_val_cache(model, cache, device)
    E256_base = truncate_mrl_l2(E_base, MRL_DIM)
    base_sc = _score_val_cache(E_base, cache, E_base, E256_base)

    # Part 1A: Multi-head KO additive stacking matrix
    ko_combos: list[tuple[str, list[str]]] = [
        ("BASE", []),
        ("KO_L23H1", ["L23H1"]),
        ("KO_L21H3", ["L21H3"]),
        ("KO_L15H1", ["L15H1"]),
        ("KO_L08H2", ["L08H2"]),
        ("KO_L23H1_L21H3", ["L23H1", "L21H3"]),
        ("KO_L23H1_L21H3_L15H1", ["L23H1", "L21H3", "L15H1"]),
        ("KO_L23H1_L21H3_L15H1_L08H2", ["L23H1", "L21H3", "L15H1", "L08H2"]),
        ("KO_MOUSE_TOP4_ROUTERS", ["L08H2", "L12H2", "L04H2", "L13H1"]),
        ("KO_MOUSE_TOP4_PAWS", ["L10H3", "L08H2", "L07H3", "L12H0"]),
        ("KO_JOINT_DAMPERS_8", ["L08H2", "L10H3", "L11H3", "L12H0", "L13H1", "L15H1", "L21H3", "L23H1"]),
    ]

    ko_results: dict[str, Any] = {}
    for cname, heads in ko_combos:
        if not heads:
            sc = base_sc
        else:
            hooks = _apply_head_scale_hooks(model, {h: 0.0 for h in heads})
            try:
                E = _encode_val_cache(model, cache, device)
            finally:
                for hk in hooks:
                    hk.remove()
            sc = _score_val_cache(E, cache, E_base, E256_base)

        def _deltas(dim_key: str) -> dict[str, float]:
            cur, b = sc[dim_key], base_sc[dim_key]
            return {
                "d_nevir_ret_acc": cur["nevir_ret"]["pair_acc"] - b["nevir_ret"]["pair_acc"],
                "d_nevir_ret_margin": cur["nevir_ret"]["quad_margin"] - b["nevir_ret"]["quad_margin"],
                "d_nevir_sts_acc": cur["nevir_sts"]["pair_acc"] - b["nevir_sts"]["pair_acc"],
                "d_nevir_sts_margin": cur["nevir_sts"]["quad_margin"] - b["nevir_sts"]["quad_margin"],
                "d_paws_auroc": cur["paws"]["auroc"] - b["paws"]["auroc"],
                "d_paws_gap": cur["paws"]["cos_gap"] - b["paws"]["cos_gap"],
                "d_paws_swap_cos": cur["paws"]["mean_swap_cos"] - b["paws"]["mean_swap_cos"],
                "d_scifact_acc": cur["scifact"]["pair_acc"] - b["scifact"]["pair_acc"],
                "d_scifact_margin": cur["scifact"]["margin"] - b["scifact"]["margin"],
                "scifact_emb_drift": cur["scifact_emb_drift"],
            }

        ko_results[cname] = {
            "heads": heads,
            "d768": sc["d768"],
            "mrl256": sc["mrl256"],
            "deltas_d768": _deltas("d768"),
            "deltas_mrl256": _deltas("mrl256"),
        }

    # Exact additivity check for Author's 4-head combo (L23H1 + L21H3 + L15H1 + L08H2) at BOTH 768d & mrl256
    singles = ["KO_L23H1", "KO_L21H3", "KO_L15H1", "KO_L08H2"]

    def _compute_additivity(delta_key: str) -> dict[str, Any]:
        combo4 = ko_results["KO_L23H1_L21H3_L15H1_L08H2"][delta_key]
        out_add = {}
        for metric in ("d_nevir_ret_acc", "d_nevir_ret_margin", "d_paws_auroc", "d_scifact_margin"):
            sum_s = sum(ko_results[s][delta_key][metric] for s in singles)
            actual = combo4[metric]
            out_add[metric] = {
                "sum_of_singles": float(sum_s),
                "joint_4head": float(actual),
                "ratio_joint_over_sum": float(actual / sum_s) if abs(sum_s) > 1e-9 else None,
            }
        return out_add

    additivity_4head_d768 = _compute_additivity("deltas_d768")
    additivity_4head_mrl256 = _compute_additivity("deltas_mrl256")

    # Part 1B-i: L23H1 continuous scale / sign-inversion sweep
    l23h1_sweep: dict[str, Any] = {}
    for alpha in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
        tag = f"alpha_{alpha:+.1f}"
        if alpha == 1.0:
            sc = base_sc
        else:
            hooks = _apply_head_scale_hooks(model, {"L23H1": alpha})
            try:
                E = _encode_val_cache(model, cache, device)
            finally:
                for hk in hooks:
                    hk.remove()
            sc = _score_val_cache(E, cache, E_base, E256_base)
        l23h1_sweep[tag] = {
            "alpha": float(alpha),
            "d768_nevir_ret_acc": sc["d768"]["nevir_ret"]["pair_acc"],
            "d768_nevir_ret_margin": sc["d768"]["nevir_ret"]["quad_margin"],
            "d768_nevir_sts_acc": sc["d768"]["nevir_sts"]["pair_acc"],
            "d768_paws_auroc": sc["d768"]["paws"]["auroc"],
            "d768_paws_swap_cos": sc["d768"]["paws"]["mean_swap_cos"],
            "d768_scifact_acc": sc["d768"]["scifact"]["pair_acc"],
            "d768_scifact_margin": sc["d768"]["scifact"]["margin"],
            "d768_scifact_drift": sc["d768"]["scifact_emb_drift"],
            "mrl256_nevir_ret_acc": sc["mrl256"]["nevir_ret"]["pair_acc"],
            "mrl256_paws_auroc": sc["mrl256"]["paws"]["auroc"],
            "mrl256_scifact_margin": sc["mrl256"]["scifact"]["margin"],
        }

    # Part 1B-ii: Exact nonlinear forced-T_diff W_OV routing oracle on L23H1/H2/H3
    l23_tdiff_oracle = run_nonlinear_l23_tdiff_oracle(model, tokenizer, slices["nevir"], device)

    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_unique_val_texts": cache["n_unique"],
        "n_nevir_val": cache["n_nevir"],
        "n_paws_val": cache["n_paws"],
        "n_scifact_dev": cache["n_scifact"],
        "ko_stacking": ko_results,
        "additivity_4head_d768": additivity_4head_d768,
        "additivity_4head_mrl256": additivity_4head_mrl256,
        "l23h1_scale_sweep": l23h1_sweep,
        "l23_nonlinear_tdiff_oracle": l23_tdiff_oracle,
    }


# ============================================================================
# 2. Part 2: Strictly Neutral Disjoint K-FAC Pools & Dual-Dim Gauss-Newton K-FAC
# ============================================================================
def _extract_curated_field(struct_val: Any, fallback: Any) -> str:
    if isinstance(struct_val, dict):
        vals = struct_val.get("value")
        if isinstance(vals, list) and vals:
            for v in vals:
                s = str(v or "").strip()
                if s:
                    return s
    return str(fallback or "").strip()


def _norm_text(s: str) -> str:
    return " ".join(str(s or "").lower().split())


def _collect_mteb_sentences(node: Any, out_set: set[str], *, skip_splits: frozenset[str] = frozenset()) -> None:
    """Recursively collect normalized sentence1/sentence2 strings from an MTEB task dataset."""
    if isinstance(node, dict):
        for k, v in node.items():
            if str(k) in skip_splits:
                continue
            _collect_mteb_sentences(v, out_set, skip_splits=skip_splits)
    elif hasattr(node, "column_names"):
        cols = set(node.column_names)
        for col in ("sentence1", "sentence2", "text"):
            if col in cols:
                for val in node[col]:
                    ns = _norm_text(val)
                    if ns:
                        out_set.add(ns)


def build_neutral_kfac_pools(
    dolly_parquet: Path,
    parquet_dir: Path,
    *,
    n_dolly: int = 1024,
    n_scifact_train: int = 512,
    n_stsb_train: int = 1024,
    n_val_holdout_per_pool: int = 128,
    seed: int = SEED_KFAC,
) -> dict[str, dict[str, Any]]:
    """Build 3 strictly neutral, eval-disjoint K-FAC curvature pools + disjoint calibration holdouts."""
    rng = np.random.default_rng(seed)

    # --- Pool 1: Curated Dolly-15k (stratified across all 8 categories, deduplicated SearchQuery + Document) ---
    tbl = pq.read_table(dolly_parquet).to_pydict()
    by_cat: dict[str, list[int]] = defaultdict(list)
    for i, cat in enumerate(tbl["category"]):
        by_cat[str(cat)].append(i)
    cats = sorted(by_cat.keys())
    for cat in cats:
        arr = np.array(by_cat[cat], dtype=np.int64)
        rng.shuffle(arr)
        by_cat[cat] = arr.tolist()

    total_dolly_need = n_dolly + n_val_holdout_per_pool
    seen_dolly_norm: set[str] = set()
    dolly_texts: list[str] = []
    dolly_ids: list[str] = []
    cat_ptr = {cat: 0 for cat in cats}
    # Round-robin stratified pull across all 8 categories while deduplicating formatted texts
    while len(dolly_texts) < total_dolly_need:
        progressed = False
        for cat in cats:
            if len(dolly_texts) >= total_dolly_need:
                break
            rows_c = by_cat[cat]
            while cat_ptr[cat] < len(rows_c):
                row_i = rows_c[cat_ptr[cat]]
                cat_ptr[cat] += 1
                instr = _extract_curated_field(tbl["new-instruction"][row_i], tbl["original-instruction"][row_i])
                ctx = _extract_curated_field(tbl["new-context"][row_i], tbl["original-context"][row_i])
                resp = _extract_curated_field(tbl["new-response"][row_i], tbl["original-response"][row_i])
                if len(dolly_texts) % 2 == 0:
                    cand = f"{PROMPT_SEARCH_QUERY}{instr}"
                else:
                    doc_body = ctx if len(ctx) >= 40 else (resp if resp else instr)
                    cand = f"{PROMPT_DOCUMENT_NONE}{doc_body}"
                ncand = _norm_text(cand)
                if not ncand or ncand in seen_dolly_norm:
                    continue
                seen_dolly_norm.add(ncand)
                dolly_texts.append(cand)
                dolly_ids.append(str(tbl["id"][row_i]))
                progressed = True
                break
        if not progressed:
            break

    # --- Pool 2: SciFact train queries + corpus docs STRICTLY disjoint from qrels_test! ---
    sf_tr = load_scifact_split(parquet_dir, "train")
    sf_te = load_scifact_split(parquet_dir, "test")
    test_qids = set(sf_te["q_ids"])
    test_q_norms = {_norm_text(t) for t in sf_te["q_texts"]}
    test_doc_ids = {cid for rels in sf_te["qrels"].values() for cid in rels.keys()}

    seen_sf_q: set[str] = set()
    clean_tr_q: list[tuple[str, str]] = []
    for qid, qtx in zip(sf_tr["q_ids"], sf_tr["q_texts"]):
        nq = _norm_text(qtx)
        if qid not in test_qids and nq and nq not in test_q_norms and nq not in seen_sf_q:
            seen_sf_q.add(nq)
            clean_tr_q.append((qid, qtx))

    seen_sf_d: set[str] = set()
    clean_tr_d: list[tuple[str, str, str]] = []
    for did, ti, bd in zip(sf_tr["doc_ids"], sf_tr["doc_titles"], sf_tr["doc_bodies"]):
        t_clean = ti.strip() or "none"
        formatted_d = f"title: {t_clean} | text: {bd}"
        nd = _norm_text(formatted_d)
        if did not in test_doc_ids and bd.strip() and nd not in seen_sf_d:
            seen_sf_d.add(nd)
            clean_tr_d.append((did, t_clean, bd))

    assert all(qid not in test_qids for qid, _ in clean_tr_q)
    assert all(did not in test_doc_ids for did, _, _ in clean_tr_d)

    rng.shuffle(clean_tr_q)
    rng.shuffle(clean_tr_d)
    total_sf_need = n_scifact_train + n_val_holdout_per_pool
    n_sf_q = min(total_sf_need // 2, len(clean_tr_q))
    n_sf_d = total_sf_need - n_sf_q
    q_pairs = [(f"{PROMPT_FACT_QUERY}{qtx}", f"q:{qid}") for qid, qtx in clean_tr_q[:n_sf_q]]
    d_pairs = [(f"title: {t_clean} | text: {bd}", f"d:{did}") for did, t_clean, bd in clean_tr_d[:n_sf_d]]
    # Strict alternating interleave [q0, d0, q1, d1, ...] so BOTH fit & holdout are exact 50/50 Q/Doc
    sf_texts: list[str] = []
    sf_ids: list[str] = []
    for k_i in range(max(len(q_pairs), len(d_pairs))):
        if k_i < len(q_pairs):
            sf_texts.append(q_pairs[k_i][0])
            sf_ids.append(q_pairs[k_i][1])
        if k_i < len(d_pairs):
            sf_texts.append(d_pairs[k_i][0])
            sf_ids.append(d_pairs[k_i][1])

    # --- Pool 3: STSBenchmark train sentences STRICTLY disjoint from STSB val/test, STS15, SICK-R, PAWS, & NevIR! ---
    stsb_tasks = {t.metadata.name: t for t in mteb.get_tasks(tasks=["STSBenchmark", "STS15", "SICK-R"])}
    for t_obj in stsb_tasks.values():
        t_obj.load_data()

    forbidden_stsb: set[str] = set()
    # Exclude STSBenchmark val & test
    _collect_mteb_sentences(stsb_tasks["STSBenchmark"].dataset, forbidden_stsb, skip_splits=frozenset({"train"}))
    # Exclude ALL splits of STS15 and SICK-R (guards against SemEval-2015 verbatim overlap!)
    _collect_mteb_sentences(stsb_tasks["STS15"].dataset, forbidden_stsb)
    _collect_mteb_sentences(stsb_tasks["SICK-R"].dataset, forbidden_stsb)
    # Also guard against PAWS val/test & NevIR val/test
    for sp in ("validation", "test"):
        pw_s = load_paws_split(parquet_dir, sp)
        for s in pw_s["s1"] + pw_s["s2"]:
            forbidden_stsb.add(_norm_text(s))
        nv_s = load_nevir_split(parquet_dir, sp)
        for s in nv_s["q1"] + nv_s["q2"] + nv_s["doc1"] + nv_s["doc2"]:
            forbidden_stsb.add(_norm_text(s))

    seen_tr: set[str] = set()
    stsb_candidates: list[str] = []
    ds_tr = stsb_tasks["STSBenchmark"].dataset["train"]
    n_excluded_overlap = 0
    for col in ("sentence1", "sentence2"):
        for s in ds_tr[col]:
            s_str = str(s).strip()
            ns = _norm_text(s_str)
            if not s_str or not ns or ns in seen_tr:
                continue
            if ns in forbidden_stsb:
                n_excluded_overlap += 1
                continue
            seen_tr.add(ns)
            stsb_candidates.append(s_str)
    rng.shuffle(stsb_candidates)
    total_stsb_need = n_stsb_train + n_val_holdout_per_pool
    picked_stsb = stsb_candidates[:total_stsb_need]
    stsb_texts = [f"{PROMPT_STS}{s}" for s in picked_stsb]
    # Real content-bound SHA-256 prefix IDs (zero raw text stored!)
    stsb_ids = [f"stsb_{hashlib.sha256(s.encode('utf-8')).hexdigest()[:16]}" for s in picked_stsb]

    def _pack(texts: list[str], ids: list[str], n_fit: int, extra_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        fit_t, val_t = texts[:n_fit], texts[n_fit : n_fit + n_val_holdout_per_pool]
        fit_ids, val_ids = ids[:n_fit], ids[n_fit : n_fit + n_val_holdout_per_pool]
        if len(fit_t) != n_fit or len(val_t) != n_val_holdout_per_pool:
            raise AssertionError(
                f"Insufficient unique texts in pool: got fit={len(fit_t)}/{n_fit}, val={len(val_t)}/{n_val_holdout_per_pool}"
            )
        fit_norm = {_norm_text(t) for t in fit_t}
        val_norm = {_norm_text(t) for t in val_t}
        if len(fit_norm) != len(fit_t) or not fit_norm.isdisjoint(val_norm):
            raise AssertionError("Fit/holdout text deduplication or disjointness assertion failed!")
        id_sha = hashlib.sha256("\n".join(fit_ids).encode("utf-8")).hexdigest()
        res = {
            "fit_texts": fit_t,
            "holdout_texts": val_t,
            "n_fit": len(fit_t),
            "n_holdout": len(val_t),
            "fit_ids_sha256": id_sha,
            "fit_holdout_disjoint": True,
        }
        if extra_meta:
            res.update(extra_meta)
        return res

    return {
        "cal_dolly_1024": _pack(dolly_texts, dolly_ids, n_dolly),
        "cal_scifact_train_512": _pack(sf_texts, sf_ids, n_scifact_train),
        "cal_stsb_train_1024": _pack(
            stsb_texts,
            stsb_ids,
            n_stsb_train,
            extra_meta={"n_stsb_train_excluded_eval_overlap": int(n_excluded_overlap)},
        ),
    }


def compute_dualdim_kfac_for_pool(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    target_heads: Sequence[str],
    device: str | torch.device,
    *,
    n_probes: int = 2,
    max_length: int = 512,
    batch_size: int = 16,
    seed: int = SEED_KFAC,
) -> dict[str, Any]:
    """Compute exact Hutchinson Gauss-Newton Token-KFAC + Dual-KFAC for BOTH 768d & mrl256.

    Uses torch.autograd.grad(s_r, q_outs, retain_graph=...) with Rademacher probes v_r in {-1,+1}^d
    so ZERO .grad buffers are ever written to model parameters!
    """
    lm = model.language_model
    parsed = [(h, *parse_head(h)) for h in target_heads]
    unique_layers = sorted({li for _, li, _ in parsed})
    heads_by_layer: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    head_dim_by_name: dict[str, int] = {}
    for hname, li, hi in parsed:
        dh = int(lm.layers[li].self_attn.head_dim)
        heads_by_layer[li].append((hname, hi, dh))
        head_dim_by_name[hname] = dh

    # Temporarily enable requires_grad ONLY on target layers' q_proj.weight so q_out is tracked
    model.requires_grad_(False)
    for li in unique_layers:
        lm.layers[li].self_attn.q_proj.weight.requires_grad_(True)

    # Float64 accumulators per head and per dim
    # Note: A_tok, A_mean, A_cent depend ONLY on inputs x_in (shared across 768d & 256d and across heads on same layer!)
    d_in_by_layer = {li: int(lm.layers[li].self_attn.q_proj.in_features) for li in unique_layers}
    layer_A_tok = {li: torch.zeros((d_in_by_layer[li], d_in_by_layer[li]), dtype=torch.float64, device=device) for li in unique_layers}
    layer_A_mean = {li: torch.zeros((d_in_by_layer[li], d_in_by_layer[li]), dtype=torch.float64, device=device) for li in unique_layers}
    layer_A_cent = {li: torch.zeros((d_in_by_layer[li], d_in_by_layer[li]), dtype=torch.float64, device=device) for li in unique_layers}
    G_tok = {
        dim: {h: torch.zeros((head_dim_by_name[h], head_dim_by_name[h]), dtype=torch.float64, device=device) for h in target_heads}
        for dim in (EG2_OUT_DIM, MRL_DIM)
    }
    G_mean = {
        dim: {h: torch.zeros((head_dim_by_name[h], head_dim_by_name[h]), dtype=torch.float64, device=device) for h in target_heads}
        for dim in (EG2_OUT_DIM, MRL_DIM)
    }
    G_cent = {
        dim: {h: torch.zeros((head_dim_by_name[h], head_dim_by_name[h]), dtype=torch.float64, device=device) for h in target_heads}
        for dim in (EG2_OUT_DIM, MRL_DIM)
    }

    enc_all = tokenizer(
        list(texts),
        add_special_tokens=True,
        padding=False,
        truncation=True,
        max_length=max_length,
        return_attention_mask=False,
    )["input_ids"]
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    batches = build_length_sorted_batches(
        [max(1, len(x)) for x in enc_all],
        max_tokens_per_batch=4096,
        max_batch_size=batch_size,
    )

    cap_xin: dict[int, torch.Tensor] = {}
    cap_qout: dict[int, torch.Tensor] = {}
    hooks = []
    for li in unique_layers:
        def _make_q_hook(idx: int):
            def _hk(_mod, inp, out):
                cap_xin[idx] = inp[0].detach()
                cap_qout[idx] = out
            return _hk
        hooks.append(lm.layers[li].self_attn.q_proj.register_forward_hook(_make_q_hook(li)))

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    total_texts = 0
    total_valid_tokens = 0
    t0 = time.time()

    try:
        for b_idx in batches:
            bs = len(b_idx)
            max_l = max(len(enc_all[i]) for i in b_idx)
            ids_t = torch.full((bs, max_l), pad_id, dtype=torch.long)
            msk_t = torch.zeros((bs, max_l), dtype=torch.long)
            for r_i, orig_i in enumerate(b_idx):
                seq = enc_all[orig_i]
                ids_t[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                msk_t[r_i, : len(seq)] = 1
            ids_d = ids_t.to(device, non_blocking=True)
            msk_d = msk_t.to(device, non_blocking=True)
            mf = msk_d.to(torch.float32).unsqueeze(-1)  # (bs, L, 1)
            denom = mf.sum(dim=1).clamp(min=1e-9)       # (bs, 1)
            mf_bool = msk_d.bool()                      # (bs, L)

            cap_xin.clear()
            cap_qout.clear()
            with torch.enable_grad():
                out = model(input_ids=ids_d, attention_mask=msk_d)
                h_last = out.last_hidden_state.to(torch.float32)
                pooled = (h_last * mf).sum(dim=1) / denom  # (bs, 768)
                e_768 = F.normalize(pooled, p=2, dim=-1)
                e_256 = F.normalize(pooled[:, :MRL_DIM], p=2, dim=-1)

                q_list = [cap_qout[li] for li in unique_layers]

                # Accumulate exact input second moments (A_tok, A_mean, A_cent) once per batch
                with torch.no_grad():
                    n_tok_b = int(msk_d.sum().item())
                    total_valid_tokens += n_tok_b
                    total_texts += bs
                    mf64 = mf.to(torch.float64)
                    denom64 = denom.to(torch.float64)
                    for li in unique_layers:
                        xin64 = cap_xin[li].to(torch.float64)  # (bs, L, 512)
                        x_valid = xin64[mf_bool]               # (n_tok_b, 512)
                        layer_A_tok[li].addmm_(x_valid.T, x_valid)
                        mu_x = (xin64 * mf64).sum(dim=1) / denom64  # (bs, 512)
                        layer_A_mean[li].addmm_(mu_x.T, mu_x)
                        xc = (xin64 - mu_x.unsqueeze(1))[mf_bool]   # (n_tok_b, 512)
                        layer_A_cent[li].addmm_(xc.T, xc)

                # Run R Rademacher probes on BOTH 768-d and mrl256!
                probe_plan = [(EG2_OUT_DIM, e_768, r) for r in range(n_probes)] + [
                    (MRL_DIM, e_256, r) for r in range(n_probes)
                ]
                for p_idx, (dim, e_d, _r) in enumerate(probe_plan):
                    is_last = p_idx == (len(probe_plan) - 1)
                    # Exact Rademacher {-1, +1}^dim probe: E[v v^T] = I_dim
                    v = torch.randint(0, 2, (bs, dim), generator=gen, device=device, dtype=torch.float32) * 2.0 - 1.0
                    scalar = (v * e_d).sum()
                    grads = torch.autograd.grad(
                        scalar, q_list, retain_graph=(not is_last), create_graph=False
                    )
                    with torch.no_grad():
                        for li, g_full in zip(unique_layers, grads):
                            g64 = g_full.detach().to(torch.float64) * mf64  # (bs, L, n_h*d_h)
                            for hname, hi, dh in heads_by_layer[li]:
                                gh = g64[..., hi * dh : (hi + 1) * dh]  # (bs, L, dh)
                                gh_v = gh[mf_bool]                      # (n_tok_b, dh)
                                G_tok[dim][hname].addmm_(gh_v.T, gh_v)
                                g_sum = gh.sum(dim=1)                   # (bs, dh)
                                G_mean[dim][hname].addmm_(g_sum.T, g_sum)
                                g_avg = g_sum / denom64                 # (bs, dh)
                                gc_v = (gh - g_avg.unsqueeze(1))[mf_bool]
                                G_cent[dim][hname].addmm_(gc_v.T, gc_v)
            cap_xin.clear()
            cap_qout.clear()
    finally:
        cap_xin.clear()
        cap_qout.clear()
        for hk in hooks:
            hk.remove()
        model.requires_grad_(False)
        for li in unique_layers:
            lm.layers[li].self_attn.q_proj.weight.grad = None

    def _sym_f32(mat: torch.Tensor, scale: float) -> torch.Tensor:
        m = (mat / max(scale, 1.0))
        m = 0.5 * (m + m.T)
        return m.to(torch.float32).cpu()

    factors_out: dict[str, Any] = {
        "n_texts": int(total_texts),
        "n_valid_tokens": int(total_valid_tokens),
        "mean_seq_len": float(total_valid_tokens / max(total_texts, 1)),
        "n_probes": int(n_probes),
        "elapsed_sec": round(time.time() - t0, 2),
        "A_tok_by_layer": {li: _sym_f32(layer_A_tok[li], float(total_valid_tokens)) for li in unique_layers},
        "A_mean_by_layer": {li: _sym_f32(layer_A_mean[li], float(total_texts)) for li in unique_layers},
        "A_cent_by_layer": {li: _sym_f32(layer_A_cent[li], float(total_valid_tokens)) for li in unique_layers},
        "G_tok": {
            dim: {h: _sym_f32(G_tok[dim][h], float(total_texts * n_probes)) for h in target_heads}
            for dim in (EG2_OUT_DIM, MRL_DIM)
        },
        "G_mean": {
            dim: {h: _sym_f32(G_mean[dim][h], float(total_texts * n_probes)) for h in target_heads}
            for dim in (EG2_OUT_DIM, MRL_DIM)
        },
        "G_cent": {
            dim: {h: _sym_f32(G_cent[dim][h], float(total_texts * n_probes)) for h in target_heads}
            for dim in (EG2_OUT_DIM, MRL_DIM)
        },
    }
    return factors_out


def kfac_quadratic_value(
    delta_by_head: dict[str, torch.Tensor],
    pool_factors: dict[str, Any],
    dim: int,
    mode: str,
) -> float:
    """Evaluate 0.5 * Delta^T F Delta on CPU float64 for either 'tok' or 'dual' K-FAC."""
    total = 0.0
    for hname, dW in delta_by_head.items():
        li, _ = parse_head(hname)
        W64 = dW.detach().to(torch.float64).cpu()  # (dh, 512)
        if mode == "tok":
            A = pool_factors["A_tok_by_layer"][li].to(torch.float64)
            G = pool_factors["G_tok"][dim][hname].to(torch.float64)
            total += 0.5 * float(torch.sum((G @ W64) * (W64 @ A)).item())
        elif mode == "dual":
            Am = pool_factors["A_mean_by_layer"][li].to(torch.float64)
            Gm = pool_factors["G_mean"][dim][hname].to(torch.float64)
            Ac = pool_factors["A_cent_by_layer"][li].to(torch.float64)
            Gc = pool_factors["G_cent"][dim][hname].to(torch.float64)
            t_mean = float(torch.sum((Gm @ W64) * (W64 @ Am)).item())
            t_cent = float(torch.sum((Gc @ W64) * (W64 @ Ac)).item())
            total += 0.5 * (t_mean + t_cent)
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return total


@torch.no_grad()
def calibrate_kfac_against_true_cosine_drift(
    model: Any,
    tokenizer: Any,
    pools_data: dict[str, dict[str, Any]],
    kfac_by_pool: dict[str, dict[str, Any]],
    target_heads: Sequence[str],
    device: str | torch.device,
    *,
    n_random_probes: int = 4,
    n_rank16_probes: int = 4,
    probe_frob_norm: float = 0.05,
    seed: int = SEED_KFAC + 99,
) -> dict[str, Any]:
    """Compare Token-KFAC and Dual-KFAC against TRUE fp32 (1 - cos) drift on held-out pool texts."""
    lm = model.language_model
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    # Construct deterministic small probe deltas (isotropic & rank-16) across target_heads
    probe_deltas: list[tuple[str, dict[str, torch.Tensor]]] = []
    for p_kind, count in [("iso", n_random_probes), ("rank16", n_rank16_probes)]:
        for k_i in range(count):
            d_map: dict[str, torch.Tensor] = {}
            sq_sum = 0.0
            for hname in target_heads:
                li, _ = parse_head(hname)
                dh = int(lm.layers[li].self_attn.head_dim)
                d_in = int(lm.layers[li].self_attn.q_proj.in_features)
                if p_kind == "iso":
                    M = torch.randn((dh, d_in), generator=gen, dtype=torch.float32)
                else:
                    U = torch.randn((dh, 16), generator=gen, dtype=torch.float32)
                    V = torch.randn((16, d_in), generator=gen, dtype=torch.float32)
                    M = U @ V
                d_map[hname] = M
                sq_sum += float(M.pow(2).sum().item())
            scale = probe_frob_norm / math.sqrt(max(sq_sum, 1e-12))
            for hname in target_heads:
                d_map[hname] = d_map[hname] * scale
            probe_deltas.append((f"{p_kind}_{k_i}", d_map))

    # Encode untouched base holdout embeddings once per pool
    base_holdout: dict[str, dict[int, np.ndarray]] = {}
    for pname, pinfo in pools_data.items():
        e768 = encode_texts_fp32(model, tokenizer, pinfo["holdout_texts"], device=device, max_length=512, embed_dim=768)
        base_holdout[pname] = {
            EG2_OUT_DIM: e768,
            MRL_DIM: truncate_mrl_l2(e768, MRL_DIM),
        }

    # Apply each probe delta cleanly in-place and revert immediately in finally block
    cal_report: dict[str, dict[str, Any]] = {
        pname: {str(d): {"true": [], "tok": [], "dual": [], "kinds": []} for d in (EG2_OUT_DIM, MRL_DIM)}
        for pname in pools_data
    }

    for ptag, d_map in probe_deltas:
        saved: dict[int, torch.Tensor] = {}
        try:
            for hname, dW in d_map.items():
                li, hi = parse_head(hname)
                W = lm.layers[li].self_attn.q_proj.weight
                if li not in saved:
                    saved[li] = W.detach().clone()
                dh = int(lm.layers[li].self_attn.head_dim)
                W.data[hi * dh : (hi + 1) * dh, :].add_(dW.to(device=W.device, dtype=W.dtype))

            for pname, pinfo in pools_data.items():
                e768_p = encode_texts_fp32(
                    model, tokenizer, pinfo["holdout_texts"], device=device, max_length=512, embed_dim=768
                )
                e_pert = {EG2_OUT_DIM: e768_p, MRL_DIM: truncate_mrl_l2(e768_p, MRL_DIM)}
                for dim in (EG2_OUT_DIM, MRL_DIM):
                    # Exact unit-sphere identity 1 - u·v = 0.5 * ||u - v||_2^2 in float64
                    # (zero float32 catastrophic cancellation down to 1e-14!).
                    u64 = e_pert[dim].astype(np.float64)
                    v64 = base_holdout[pname][dim].astype(np.float64)
                    u64 = u64 / np.maximum(np.linalg.norm(u64, axis=-1, keepdims=True), 1e-12)
                    v64 = v64 / np.maximum(np.linalg.norm(v64, axis=-1, keepdims=True), 1e-12)
                    d_true = float(0.5 * np.mean(np.sum((u64 - v64) ** 2, axis=-1)))
                    q_tok = kfac_quadratic_value(d_map, kfac_by_pool[pname], dim, "tok")
                    q_dual = kfac_quadratic_value(d_map, kfac_by_pool[pname], dim, "dual")
                    slot = cal_report[pname][str(dim)]
                    slot["true"].append(d_true)
                    slot["tok"].append(q_tok)
                    slot["dual"].append(q_dual)
                    slot["kinds"].append(ptag)
        finally:
            for li, orig_w in saved.items():
                lm.layers[li].self_attn.q_proj.weight.data.copy_(orig_w)

    # Summarize ratios & correlations
    summary: dict[str, Any] = {}
    for pname in pools_data:
        summary[pname] = {}
        for d_str in (str(EG2_OUT_DIM), str(MRL_DIM)):
            slot = cal_report[pname][d_str]
            tr = np.array(slot["true"], dtype=np.float64)
            tk = np.array(slot["tok"], dtype=np.float64)
            du = np.array(slot["dual"], dtype=np.float64)
            r_tk = tk / np.maximum(tr, 1e-12)
            r_du = du / np.maximum(tr, 1e-12)
            corr_tk = float(np.corrcoef(tr, tk)[0, 1]) if np.std(tr) > 1e-12 and np.std(tk) > 1e-12 else 0.0
            corr_du = float(np.corrcoef(tr, du)[0, 1]) if np.std(tr) > 1e-12 and np.std(du) > 1e-12 else 0.0
            summary[pname][f"d{d_str}"] = {
                "n_probes": len(tr),
                "mean_true_cosine_drift": float(np.mean(tr)),
                "tok_ratio_mean": float(np.mean(r_tk)),
                "tok_ratio_min": float(np.min(r_tk)),
                "tok_ratio_max": float(np.max(r_tk)),
                "tok_pearson_r": corr_tk,
                "dual_ratio_mean": float(np.mean(r_du)),
                "dual_ratio_min": float(np.min(r_du)),
                "dual_ratio_max": float(np.max(r_du)),
                "dual_pearson_r": corr_du,
                "recommended_formula": "dual" if abs(float(np.mean(r_du)) - 1.0) <= abs(float(np.mean(r_tk)) - 1.0) else "tok",
            }
    return summary


# ============================================================================
# 3. Self-Test (Disjoint Rosters, Autograd Exactness, Nonlinear Oracle, Leaks)
# ============================================================================
def run_self_test(
    model_dir: Path,
    parquet_dir: Path,
    dolly_parquet: Path,
    device: str,
) -> dict[str, Any]:
    t0 = time.time()
    assert_rosters_disjoint()
    gpu_info = check_gpu_power_cap(300.0)
    model, tokenizer, _cfg, meta = load_eg2_text_fp32(model_dir, device=device, verify_sha=True)

    # 1. Verify multi-head scale hook: alpha=1.0 == base (0.0 diff), alpha=0.0 matches single-head KO, hook removal restores 0.0
    probe_texts = [
        f"{PROMPT_SEARCH_QUERY}Does caffeine prevent sleep?",
        f"{PROMPT_DOCUMENT_NONE}Caffeine does not improve deep sleep quality.",
        f"{PROMPT_STS}The dog chased the cat across the yard.",
        f"{PROMPT_STS}The cat chased the dog across the yard.",
    ]
    e_base = encode_texts_fp32(model, tokenizer, probe_texts, device=device, max_length=256)
    hks_id = _apply_head_scale_hooks(model, {"L23H1": 1.0, "L08H2": 1.0})
    try:
        e_id = encode_texts_fp32(model, tokenizer, probe_texts, device=device, max_length=256)
    finally:
        for h in hks_id:
            h.remove()
    scale1_diff = float(np.max(np.abs(e_id - e_base)))
    if scale1_diff != 0.0:
        raise AssertionError(f"alpha=1.0 hook altered output: {scale1_diff:.3e}")

    hks_ko = _apply_head_scale_hooks(model, {"L23H1": 0.0, "L08H2": 0.0})
    try:
        e_ko = encode_texts_fp32(model, tokenizer, probe_texts, device=device, max_length=256)
    finally:
        for h in hks_ko:
            h.remove()
    e_restored = encode_texts_fp32(model, tokenizer, probe_texts, device=device, max_length=256)
    ko_changed = float(np.max(np.abs(e_ko - e_base)))
    ko_restored_diff = float(np.max(np.abs(e_restored - e_base)))
    if ko_changed <= 1e-5 or ko_restored_diff != 0.0:
        raise AssertionError(f"KO hook check failed: changed={ko_changed:.3e}, restored={ko_restored_diff:.3e}")

    # 2. Verify autograd.grad batch-vs-item exactness on L23 q_proj output (< 1e-5) and ZERO parameter .grad written!
    lm = model.language_model
    lm.layers[23].self_attn.q_proj.weight.requires_grad_(True)
    inp_b = tokenizer(probe_texts[:2], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    cap_b: list[torch.Tensor] = []
    hk_q = lm.layers[23].self_attn.q_proj.register_forward_hook(lambda _m, _i, o: cap_b.append(o))
    try:
        gen_t = torch.Generator(device=device)
        gen_t.manual_seed(12345)
        v_b = torch.randint(0, 2, (2, EG2_OUT_DIM), generator=gen_t, device=device, dtype=torch.float32) * 2.0 - 1.0
        with torch.enable_grad():
            out_b = model(**inp_b)
            mf_b = inp_b["attention_mask"].to(torch.float32).unsqueeze(-1)
            eb = F.normalize((out_b.last_hidden_state.to(torch.float32) * mf_b).sum(dim=1) / mf_b.sum(dim=1), p=2, dim=-1)
            g_b = torch.autograd.grad((v_b * eb).sum(), cap_b[0])[0].detach()
        # Compare item 0 against bs=1 forward
        inp_0 = tokenizer([probe_texts[0]], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        cap_b.clear()
        with torch.enable_grad():
            out_0 = model(**inp_0)
            mf_0 = inp_0["attention_mask"].to(torch.float32).unsqueeze(-1)
            e0 = F.normalize((out_0.last_hidden_state.to(torch.float32) * mf_0).sum(dim=1) / mf_0.sum(dim=1), p=2, dim=-1)
            g_0 = torch.autograd.grad((v_b[:1] * e0).sum(), cap_b[0])[0].detach()
        l0 = int(inp_0["attention_mask"].sum().item())
        grad_batch_vs_bs1 = float((g_b[0, :l0] - g_0[0, :l0]).abs().max().item())
        param_grad_is_none = lm.layers[23].self_attn.q_proj.weight.grad is None
    finally:
        hk_q.remove()
        model.requires_grad_(False)
    if grad_batch_vs_bs1 >= 1e-5 or not param_grad_is_none:
        raise AssertionError(f"Autograd check failed: diff={grad_batch_vs_bs1:.3e}, grad_none={param_grad_is_none}")

    # 3. Verify exact 0-overlap neutral pools + tiny end-to-end Part 1 + Part 2 + calibration smoke
    mini_slices = build_disjoint_census_slices(
        parquet_dir, model, tokenizer, device,
        n_nevir_b1=12, n_nevir_ko=8, n_paws_b1=16, n_paws_ko=12, n_sf_b1=12, n_sf_ko=8,
    )
    p1_mini = run_part1_multiko_and_l23h1(model, tokenizer, mini_slices, device)
    # Non-vacuous check: nonlinear L23 T_diff oracle BASE matches Part 1A BASE & FORCE_TDIFF_L23H1 shifts margin!
    oracle_base_768 = p1_mini["l23_nonlinear_tdiff_oracle"]["BASE"]["d768"]["quad_margin"]
    ko_base_768 = p1_mini["ko_stacking"]["BASE"]["d768"]["nevir_ret"]["quad_margin"]
    oracle_base_256 = p1_mini["l23_nonlinear_tdiff_oracle"]["BASE"]["mrl256"]["quad_margin"]
    ko_base_256 = p1_mini["ko_stacking"]["BASE"]["mrl256"]["nevir_ret"]["quad_margin"]
    oracle_base_diff = max(abs(oracle_base_768 - ko_base_768), abs(oracle_base_256 - ko_base_256))
    oracle_l23h1_shift = abs(p1_mini["l23_nonlinear_tdiff_oracle"]["FORCE_TDIFF_L23H1"]["d768_delta_margin"])
    if oracle_base_diff >= 1e-5 or oracle_l23h1_shift <= 1e-7:
        raise AssertionError(
            f"Nonlinear L23 oracle check failed: base_diff={oracle_base_diff:.3e}, l23h1_shift={oracle_l23h1_shift:.3e}"
        )

    mini_pools = build_neutral_kfac_pools(
        dolly_parquet, parquet_dir,
        n_dolly=16, n_scifact_train=16, n_stsb_train=16, n_val_holdout_per_pool=8,
    )
    mini_kfac = {
        pname: compute_dualdim_kfac_for_pool(
            model, tokenizer, pinfo["fit_texts"], LENS1_SUPERSET_14, device, n_probes=2, batch_size=8
        )
        for pname, pinfo in mini_pools.items()
    }
    mini_cal = calibrate_kfac_against_true_cosine_drift(
        model, tokenizer, mini_pools, mini_kfac, LENS1_SUPERSET_14, device,
        n_random_probes=2, n_rank16_probes=2, probe_frob_norm=0.05,
    )
    # Confirm weight revert after calibration left base model bit-for-bit identical!
    e_post_cal = encode_texts_fp32(model, tokenizer, probe_texts, device=device, max_length=256)
    cal_revert_diff = float(np.max(np.abs(e_post_cal - e_base)))
    if cal_revert_diff != 0.0:
        raise AssertionError(f"Model weights not cleanly restored after K-FAC calibration: {cal_revert_diff:.3e}")

    payload = {
        "mode": "self_test",
        "gpu_info": gpu_info,
        "rosters_disjoint": True,
        "n_lens1_superset": len(LENS1_SUPERSET_14),
        "n_protected_stayout": len(PROTECTED_STAYOUT_10),
        "parity": {
            "scale1_diff": scale1_diff,
            "ko_changed_max": ko_changed,
            "ko_restored_diff": ko_restored_diff,
            "grad_batch_vs_bs1_max_diff": grad_batch_vs_bs1,
            "param_grad_is_none": param_grad_is_none,
            "cal_weight_revert_diff": cal_revert_diff,
            "oracle_base_vs_ko_base_diff": oracle_base_diff,
            "oracle_l23h1_abs_margin_shift": oracle_l23h1_shift,
        },
        "mini_p1_combos": len(p1_mini["ko_stacking"]),
        "mini_p1_l23_oracle_configs": len(p1_mini["l23_nonlinear_tdiff_oracle"]),
        "mini_cal_sample": mini_cal["cal_dolly_1024"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    payload["leak_check"] = assert_no_raw_text_or_path_leaks(payload)

    del lm, inp_b, out_b, mf_b, eb, g_b, inp_0, out_0, mf_0, e0, g_0, v_b, cap_b, model, tokenizer, mini_kfac
    post_mb = clear_cuda_cache_and_assert_vram(32.0)
    payload["post_vram_mb"] = post_mb
    payload["self_test_passed"] = True
    return payload


# ============================================================================
# 4. Full Phase 0c Execution
# ============================================================================
def run_full_phase0c(
    model_dir: Path,
    parquet_dir: Path,
    dolly_parquet: Path,
    kfac_out: Path,
    out_json: Path,
    device: str,
) -> dict[str, Any]:
    t0 = time.time()
    assert_rosters_disjoint()
    gpu_info = check_gpu_power_cap(300.0)
    print(f"[Phase0c] GPU verified: {gpu_info}", flush=True)
    model, tokenizer, _cfg, meta = load_eg2_text_fp32(model_dir, device=device, verify_sha=True)

    # Part 1: Full val slices (225 NevIR val, 400 PAWS val, 200 SciFact train hard-neg)
    print("[Phase0c] Part 1: Building strictly test-disjoint val/train slices...", flush=True)
    slices = build_disjoint_census_slices(
        parquet_dir, model, tokenizer, device,
        n_nevir_b1=225, n_nevir_ko=225,
        n_paws_b1=400, n_paws_ko=400,
        n_sf_b1=200, n_sf_ko=200,
    )
    print("[Phase0c] Part 1: Running Multi-Head KO stacking + L23H1 sign sweep + nonlinear T_diff oracle...", flush=True)
    part1 = run_part1_multiko_and_l23h1(model, tokenizer, slices, device)
    print(f"[Phase0c] Part 1 done in {part1['elapsed_sec']}s", flush=True)

    # Part 2: Build 3 strictly neutral, eval-disjoint pools (2,560 texts total) & compute Dual-Dim K-FAC
    print("[Phase0c] Part 2: Building strictly neutral eval-disjoint K-FAC pools (2,560 texts)...", flush=True)
    pools = build_neutral_kfac_pools(
        dolly_parquet, parquet_dir,
        n_dolly=1024, n_scifact_train=512, n_stsb_train=1024, n_val_holdout_per_pool=128,
        seed=SEED_KFAC,
    )
    kfac_by_pool: dict[str, dict[str, Any]] = {}
    pool_summaries: dict[str, Any] = {}
    for p_idx, (pname, pinfo) in enumerate(pools.items()):
        # Match 2,048 total rank-1 Hutchinson probe samples across all 3 pools (n_probes=4 for 512-text pool, 2 for 1,024-text pools)
        n_pr = 4 if pinfo["n_fit"] <= 512 else 2
        print(f"[Phase0c] Computing Dual-Dim (768d+mrl256) K-FAC for {pname} (n={pinfo['n_fit']}, probes={n_pr})...", flush=True)
        fac = compute_dualdim_kfac_for_pool(
            model, tokenizer, pinfo["fit_texts"], LENS1_SUPERSET_14, device,
            n_probes=n_pr, max_length=512, batch_size=16, seed=SEED_KFAC + 1000 * p_idx,
        )
        kfac_by_pool[pname] = fac
        pool_summaries[pname] = {
            "n_fit": pinfo["n_fit"],
            "n_holdout": pinfo["n_holdout"],
            "fit_ids_sha256": pinfo["fit_ids_sha256"],
            "fit_holdout_disjoint": pinfo["fit_holdout_disjoint"],
            **(
                {"n_stsb_train_excluded_eval_overlap": pinfo["n_stsb_train_excluded_eval_overlap"]}
                if "n_stsb_train_excluded_eval_overlap" in pinfo
                else {}
            ),
            "n_valid_tokens": fac["n_valid_tokens"],
            "mean_seq_len": round(fac["mean_seq_len"], 2),
            "n_probes": fac["n_probes"],
            "elapsed_sec": fac["elapsed_sec"],
            "per_head_g_trace_768": {
                h: float(torch.trace(fac["G_tok"][EG2_OUT_DIM][h]).item()) for h in LENS1_SUPERSET_14
            },
            "per_head_g_trace_256": {
                h: float(torch.trace(fac["G_tok"][MRL_DIM][h]).item()) for h in LENS1_SUPERSET_14
            },
        }
        print(f"[Phase0c]   {pname} done in {fac['elapsed_sec']}s ({fac['n_valid_tokens']} tokens)", flush=True)

    # Empirical calibration against TRUE fp32 cosine drift on held-out pool texts
    print("[Phase0c] Part 2: Calibrating Token-KFAC vs Dual-KFAC against true fp32 cosine drift...", flush=True)
    cal_summary = calibrate_kfac_against_true_cosine_drift(
        model, tokenizer, pools, kfac_by_pool, LENS1_SUPERSET_14, device,
        n_random_probes=4, n_rank16_probes=4, probe_frob_norm=0.05, seed=SEED_KFAC + 99,
    )

    # Atomically save K-FAC cache (.pt) outside git (zero raw text inside .pt!)
    kfac_out.parent.mkdir(parents=True, exist_ok=True)
    cache_payload = {
        "schema_version": "bet2_eg2_kfac_dualdim_v1",
        "model_id": meta["model_id"],
        "model_revision": EG2_REVISION,
        "weights_sha256": EG2_WT_SHA256,
        "seed_kfac": SEED_KFAC,
        "lens1_core_10": list(LENS1_CORE_10),
        "lens1_superset_14": list(LENS1_SUPERSET_14),
        "protected_stayout_10": list(PROTECTED_STAYOUT_10),
        "pool_summaries": pool_summaries,
        "calibration_vs_true_cosine_drift": cal_summary,
        "factors_by_pool": kfac_by_pool,
    }
    tmp_pt = kfac_out.with_suffix(".pt.tmp")
    torch.save(cache_payload, tmp_pt)
    tmp_pt.replace(kfac_out)
    kfac_sha = sha256_file(kfac_out)
    kfac_size_mb = kfac_out.stat().st_size / (1024.0 * 1024.0)

    del model, tokenizer, kfac_by_pool, cache_payload
    post_mb = clear_cuda_cache_and_assert_vram(32.0)

    report = {
        "experiment": "bet2_eg2_phase0c_multiko_and_kfac_prep",
        "zero_text_stored": True,
        "strictly_test_disjoint": True,
        "seed_census": SEED_CENSUS,
        "seed_kfac": SEED_KFAC,
        "gpu_info": gpu_info,
        "post_vram_mb": post_mb,
        "elapsed_total_sec": round(time.time() - t0, 2),
        "model_meta": {k: v for k, v in meta.items() if k != "layers"},
        "rosters": {
            "lens1_core_10": list(LENS1_CORE_10),
            "lens1_superset_14": list(LENS1_SUPERSET_14),
            "protected_stayout_10": list(PROTECTED_STAYOUT_10),
            "rosters_disjoint": True,
        },
        "part1_multiko_and_l23h1": part1,
        "part2_kfac_dualdim_cache": {
            "cache_filename": kfac_out.name,
            "cache_sha256": kfac_sha,
            "cache_size_mb": round(kfac_size_mb, 2),
            "total_fit_texts": sum(v["n_fit"] for v in pool_summaries.values()),
            "pools": pool_summaries,
            "calibration_vs_true_cosine_drift": cal_summary,
        },
    }
    save_json_atomic(out_json, report)
    print(
        f"[Phase0c] Saved verified report {out_json.name} + K-FAC cache {kfac_out.name} "
        f"(sha={kfac_sha[:12]}, {kfac_size_mb:.2f} MB, post_vram={post_mb:.2f} MB, total={report['elapsed_total_sec']}s)",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Bet 2 Phase 0c: Multi-KO + Dual-Dim K-FAC Prep")
    parser.add_argument("--mode", choices=("self_test", "run"), required=True)
    parser.add_argument("--model_dir", type=Path, default=EG2_DEFAULT_LOCAL_DIR)
    parser.add_argument("--parquet_dir", type=Path, default=EG2_DEFAULT_PARQUET_DIR)
    parser.add_argument("--dolly_parquet", type=Path, default=DEFAULT_DOLLY_PARQUET)
    parser.add_argument("--kfac_out", type=Path, default=DEFAULT_KFAC_OUT)
    parser.add_argument(
        "--out_json",
        type=Path,
        default=Path("reports/bet2_eg2_phase0c_multiko_and_kfac_prep.json"),
    )
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    enforce_tf32_off()
    if args.mode == "self_test":
        res = run_self_test(args.model_dir, args.parquet_dir, args.dolly_parquet, args.device)
        print("SELF_TEST_PASSED:", res["self_test_passed"])
        print("PARITY:", res["parity"])
        print("MINI_CAL:", res["mini_cal_sample"])
        print("POST_VRAM_MB:", res["post_vram_mb"], "ELAPSED_SEC:", res["elapsed_sec"])
        return

    run_full_phase0c(
        args.model_dir, args.parquet_dir, args.dolly_parquet, args.kfac_out, args.out_json, args.device
    )


if __name__ == "__main__":
    main()
