#!/usr/bin/env python3
"""
Exploratory Phase G2 Step 2 — TRAIN ON THE CHAT MODEL (`google/gemma-4-E2B-it`).

Authority:
  AUTHOR'S NOTE (2026-12-07 ~08:20 PT) (paper agent), Phase G2 Step 2.
  Triggered after Phase G1 (`0e8bbca`, primary s3a:py_nr = 0.81875, UNCLEAR)
  and Phase G2 Step 1 STACK (`3283d98`, primary s3a:py_nr = 0.73958, NO_REPAIR).

Recipe (exact 53050c00 hyperparams on google/gemma-4-E2B-it@4adf1574, Q rows only):
  - STEPS=500, WARMUP=30, cosine to 0.1*LR, LR=3e-4, WEIGHT_DECAY=0.01,
    GRAD_CLIP=1.0, GRAD_ACCUM=2, LOOKUP_MB=8, KL_MB=4, KL_TOP_K=32, LAMBDA_KL=1.0
  - Training mix: exact c67f00ed... (N=8,000, comment-stripped guarded mix, 0 eval overlap),
    stratified 50/50 blend (4,000 primary chat-template prefill + 4,000 raw single-BOS=2),
    seeded by fresh SEED_G2S2_SPLIT=20261328.
  - KL anchor: untouched google/gemma-4-E2B-it (single GPU model, toggleable sparse Q hook),
    50/50 blend of BOS-prefixed ordinary text and chat-template continuation text
    (assistant turn guaranteed inside KL_MAX_LEN=256), seeded by SEED_G2S2_KL_SPLIT=20261329.
  - 4 arms x 3 seeds (101, 102, 103) = 12 deltas (all Q rows only, mixed head_dim aware):
      * CHAT_OWN       : L29H1 (512), L27H7 (256), L21H6 (256)  [1,572,864 params]
      * CTRL_CHAT_OWN  : L29H6 (512), L27H0 (256), L21H0 (256)  [1,572,864 params]
      * BASE_HEADS     : L24H3 (512), L29H1 (512), L29H0 (512)  [2,359,296 params]
      * CTRL_BASE_HEADS: L24H0 (512), L29H6 (512), L29H3 (512)  [2,359,296 params]
    Note: L29H5 (used in -Base 53050c00 CTRL_Q_only) ranks #3-#4 in gemma-4-E2B-it and is
    excluded from all controls. All control heads satisfy primary either-val < 0.30
    (outside all primary top-20 lists: <0.263 on s3a_py_nr, <0.198 on s2a_py_nr).
  - Full eval (13 arms: chat_alone + 12 deltas):
      * All 10,880 G1(b) items x 3 frozen prompt forms (primary, raw, free)
      * bf16 WikiText-2 dWT2_bos (PRIMARY bar <= +0.01, base=5.2067, explicit BOS=2)
        AND companion dWT2_raw (no-BOS, base=9.7339, exact 53050c00 chunking)
      * 50 everyday self-written user requests (SHA 1551643c...f4b0, outside git):
        greedy 48 new tokens + exact chunked full-vocab & top-32 KL on first 32 reply toks
      * Held-out dev KL on raw-BOS and template-form KL dev splits
      * Paired already-right retention counts (kept, broken, fixed, still_wrong)
  - Zero prompt or reply text stored anywhere in git, script, logs, or JSON.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_2c_gemma4_e2b_guarded_mix_cuda as g2c_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as sr1_mod  # noqa: E402
import run_exploratory_cue_or_rule_cuda as cor_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_E2B_IT = g1_mod.REV_E2B_IT
REV_QWEN_06B = gp_mod.QWEN_06B_REV
BOS_ID = g1_mod.BOS_ID
EOS_IDS = g1_mod.EOS_IDS
PAD_ID = g1_mod.PAD_ID
SEEDS_3: tuple[int, ...] = (101, 102, 103)

# Fresh disjoint seeds from registry (last used: 20261327 in G1)
SEED_G2S2_SPLIT = 20261328
SEED_G2S2_KL_SPLIT = 20261329

EXPECTED_BASE_MIX_SHA = cor_mod.EXPECTED_BASE_MIX_SHA
EXPECTED_NC_MIX_SHA = g2c_mod.EXPECTED_NC_MIX_SHA
EXPECTED_CHAT50_SHA = "1551643c2175f721e80e81e7e0a517f20d91de2fd2bb34b722a952bc2376f4b0"
EXPECTED_WT2_BOS_ANCHOR = 5.206671
STEP1_MAX_OTHER_DROP_PRI = 0.17292  # c2:alias_chain:A (0.55000 -> 0.37708) in 3283d98

KL_TPL_USER_PREFIX = "Continue the following passage naturally.\n\n"
KL_TPL_MAX_WORDS = 150
EVAL_SCHEMA_VERSION = "g2s2_v1"

# Pre-registered arm definitions (Q rows only)
ARM_HEADS: dict[str, tuple[tuple[int, int], ...]] = {
    "CHAT_OWN": ((29, 1), (27, 7), (21, 6)),
    "CTRL_CHAT_OWN": ((29, 6), (27, 0), (21, 0)),
    "BASE_HEADS": ((24, 3), (29, 1), (29, 0)),
    "CTRL_BASE_HEADS": ((24, 0), (29, 6), (29, 3)),
}
ARM_ORDER: tuple[str, ...] = ("CHAT_OWN", "CTRL_CHAT_OWN", "BASE_HEADS", "CTRL_BASE_HEADS")
ARM_PAIRS: tuple[tuple[str, str], ...] = (
    ("CHAT_OWN", "CTRL_CHAT_OWN"),
    ("BASE_HEADS", "CTRL_BASE_HEADS"),
)
ALL_TOUCHED_LAYERS: tuple[int, ...] = (21, 24, 27, 29)

HEAD_SELECTION_RATIONALE = {
    "CHAT_OWN": (
        "Exact top-3 heads on G1(d) primary s3a:python_assign_not_recent (0e8bbca): "
        "L29H1 (full, hd=512, either=0.55663, rank #1), "
        "L27H7 (sliding, hd=256, either=0.53798, rank #2), "
        "L21H6 (sliding, hd=256, either=0.51283, rank #3; strongest solo zero-out d_sn=-0.0875, d_mg=-0.467). "
        "Note: L29H5 was #4 on s3a_py_nr (0.50895) and #3 by +0.0025 on pooled_py (0.45416 vs 0.45164)."
    ),
    "CTRL_CHAT_OWN": (
        "Matched layers (29, 27, 21) and head_dims (512, 256, 256; 1,572,864 params), "
        "CTRL_Q_only rule (disjoint from all either>=0.30 heads): lowest head index per layer "
        "outside ALL primary AND raw top-20 lists in 0e8bbca (<0.263 on primary s3a, <0.198 on primary s2a)."
    ),
    "BASE_HEADS": (
        "Exact ~08:20 PT BASE_HEADS arm matching 53050c00 Q_only: "
        "L24H3, L29H1, L29H0 (all full_attention, hd=512; 2,359,296 params)."
    ),
    "CTRL_BASE_HEADS": (
        "Matched layers (24, 29, 29) and head_dims (512, 512, 512; 2,359,296 params), "
        "CTRL_Q_only rule on primary (disjoint from all primary either>=0.30 heads; all <0.263 on "
        "primary s3a and <0.198 on primary s2a). Excludes L29H5 (#3-#4 in chat); replaces it with "
        "L29H3 (outside all primary top-20 & raw s3a top-20; lowest remaining L29 head on raw s2a=0.30698 #19 "
        "and raw pooled_py=0.31126 #20 vs L29H7 0.33877/0.31480)."
    ),
}

REFEREE_PRED = (
    "The look-up bar is met, and the largest drop on an unguarded family is under half of "
    "what Step 1 shows (< 0.08646 vs Step 1 alias_chain:A drop 0.17292). dWT2 still misses, so PARTIAL."
)

WT2_BOS_NOTE = (
    "google/gemma-4-E2B-it sets tokenizer.add_bos_token=False (BOS lives inside chat_template.jinja). "
    "In Step 1 (3283d98), raw no-BOS chunks inflated chat_alone WT2 NLL to 9.7339 and flipped dWT2 negative "
    "(-0.02364), whereas single-BOS chunks (base 5.2067) gave dWT2_bos=+0.02108 (ctrl +0.00504). "
    "Therefore dWT2_bos (explicit single BOS=2 per chunk) is registered as the PRIMARY dWT2 cost bar (<= +0.01), "
    "with companion dWT2_raw (no-BOS) co-reported beside it in full."
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def atomic_write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    import torch
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def snapshot_q_weights_any_hd(lm: Any, layers_idx: tuple[int, ...] = ALL_TOUCHED_LAYERS) -> dict[str, Any]:
    q_snap: dict[int, Any] = {}
    o_snap: dict[int, Any] = {}
    k_snap: dict[int, Any] = {}
    for li in sorted(set(layers_idx)):
        sa = lm.layers[li].self_attn
        q_snap[li] = sa.q_proj.weight.detach().cpu().clone()
        if hasattr(sa, "o_proj") and sa.o_proj is not None:
            o_snap[li] = sa.o_proj.weight.detach().cpu().clone()
    k_check = sorted(set(layers_idx) | {i for i in (13, 14) if i < len(lm.layers)})
    for li in k_check:
        sa = lm.layers[li].self_attn
        if hasattr(sa, "k_proj") and sa.k_proj is not None:
            k_snap[li] = sa.k_proj.weight.detach().cpu().clone()
    return {"q": q_snap, "o": o_snap, "k": k_snap}


def restore_q_weights_any_hd(lm: Any, orig_snap: dict[str, Any]) -> None:
    import torch
    with torch.no_grad():
        for li, w_cpu in orig_snap["q"].items():
            w = lm.layers[li].self_attn.q_proj.weight
            w.copy_(w_cpu.to(device=w.device, dtype=w.dtype))


def apply_gemma_delta_any_hd(lm: Any, orig_snap: dict[str, Any], delta_path: Path) -> dict[str, Any]:
    import torch
    restore_q_weights_any_hd(lm, orig_snap)
    pay = torch.load(delta_path, map_location="cpu", weights_only=True)
    n_params = 0
    sq_sum = 0.0
    per_head_l2: dict[str, float] = {}
    applied_heads: list[tuple[int, int]] = []
    with torch.no_grad():
        for k, d_cpu in sorted(pay["dq"].items()):
            li_s, hi_s = str(k).split(":")
            li, hi = int(li_s), int(hi_s)
            assert li in orig_snap["q"], f"Layer {li} missing from snapshot!"
            sa = lm.layers[li].self_attn
            hd = int(sa.head_dim)
            d_in = int(sa.q_proj.in_features)
            assert tuple(d_cpu.shape) == (hd, d_in), f"Shape mismatch {k}: {d_cpu.shape} vs {(hd, d_in)}"
            w = sa.q_proj.weight
            r0, r1 = hi * hd, (hi + 1) * hd
            w_new = (orig_snap["q"][li][r0:r1].float() + d_cpu.float()).to(dtype=w.dtype, device=w.device)
            w[r0:r1].copy_(w_new)
            n_params += int(d_cpu.numel())
            hl2 = float(d_cpu.float().norm().item())
            sq_sum += hl2 * hl2
            per_head_l2[f"L{li}H{hi}"] = round(hl2, 6)
            applied_heads.append((li, hi))
    return {
        "n_params": n_params,
        "delta_l2": round(math.sqrt(sq_sum), 6),
        "per_head_l2": per_head_l2,
        "applied_heads": [f"L{l}H{h}" for l, h in sorted(applied_heads)],
    }


def verify_untargeted_rows_exact_any_hd(
    lm: Any, orig_snap: dict[str, Any], target_heads: tuple[tuple[int, int], ...] | list[tuple[int, int]]
) -> dict[str, Any]:
    import torch
    tset = {(int(l), int(h)) for l, h in target_heads}
    for li, o_q in sorted(orig_snap["q"].items()):
        sa = lm.layers[li].self_attn
        hd = int(sa.head_dim)
        n_q = int(sa.q_proj.out_features) // hd
        assert n_q * hd == int(sa.q_proj.out_features)
        w_q = sa.q_proj.weight.detach().cpu()
        for hh in range(n_q):
            r0, r1 = hh * hd, (hh + 1) * hd
            if (li, hh) not in tset:
                assert torch.equal(w_q[r0:r1], o_q[r0:r1]), f"Untargeted Q row mutated at L{li}H{hh}!"
        if li in orig_snap.get("o", {}):
            assert torch.equal(sa.o_proj.weight.detach().cpu(), orig_snap["o"][li]), f"O proj mutated at L{li}!"
    for li, o_k in sorted(orig_snap.get("k", {}).items()):
        w_k = lm.layers[li].self_attn.k_proj.weight.detach().cpu()
        assert torch.equal(w_k, o_k), f"Donor K proj mutated at L{li}!"
    return {
        "untargeted_q_o_and_donor_k_exact_match": True,
        "checked_q_layers": sorted(orig_snap["q"].keys()),
        "checked_k_donor_layers": sorted(orig_snap.get("k", {}).keys()),
        "target_heads": [f"L{l}H{h}" for l, h in sorted(tset)],
    }


@contextmanager
def sparse_gemma_patch_any_hd(
    lm: Any,
    q_heads: tuple[tuple[int, int], ...],
    device: Any,
):
    """Per-layer head_dim-aware differentiable sparse fp32 Q-row delta post-hook.

    Supports Gemma-4 hybrid layers (sliding head_dim=256 AND full head_dim=512).
    Toggleable via state['enabled'] so a single GPU model supplies both ref & student.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    by_layer: dict[int, list[int]] = {}
    for li, hi in q_heads:
        by_layer.setdefault(int(li), []).append(int(hi))
    for li in by_layer:
        by_layer[li] = sorted(set(by_layer[li]))

    dq: dict[tuple[int, int], nn.Parameter] = {}
    head_dims: dict[int, int] = {}
    params: list[nn.Parameter] = []
    for li, hs in sorted(by_layer.items()):
        sa = lm.layers[li].self_attn
        hd = int(sa.head_dim)
        d_in = int(sa.q_proj.in_features)
        out_f = int(sa.q_proj.out_features)
        n_q = out_f // hd
        assert n_q * hd == out_f, f"L{li}: out_features={out_f} not divisible by head_dim={hd}"
        head_dims[li] = hd
        for hi in hs:
            assert 0 <= hi < n_q, f"L{li}H{hi} out of range [0, {n_q})"
            p = nn.Parameter(torch.zeros((hd, d_in), dtype=torch.float32, device=device))
            dq[(li, hi)] = p
            params.append(p)

    state: dict[str, Any] = {
        "enabled": True,
        "dq": dq,
        "head_dims": head_dims,
        "params": params,
    }
    hooks = []

    def _mk_q_hook(li: int, hs: list[int], hd: int):
        def _post(_mod: Any, args: tuple[Any, ...], out: Any) -> Any:
            if not state["enabled"]:
                return out
            x = args[0]
            chunks = list(out.split(hd, dim=-1))
            for hi in hs:
                w_d = dq[(li, hi)].to(dtype=x.dtype)
                chunks[hi] = chunks[hi] + F.linear(x, w_d)
            return torch.cat(chunks, dim=-1)
        return _post

    for li, hs in sorted(by_layer.items()):
        hooks.append(
            lm.layers[li].self_attn.q_proj.register_forward_hook(_mk_q_hook(li, hs, head_dims[li]))
        )

    try:
        yield state
    finally:
        for hk in hooks:
            hk.remove()


def build_stratified_5050_mask(group_tags: list[str], seed: int) -> list[bool]:
    """Return bool list (True=primary, False=raw), stratified 50/50 by group_tag."""
    rng = np.random.default_rng(seed)
    by_g: dict[str, list[int]] = {}
    for i, gt in enumerate(group_tags):
        by_g.setdefault(gt, []).append(i)
    is_primary = [False] * len(group_tags)
    odd_flip = 0
    for gt in sorted(by_g.keys()):
        idxs = list(by_g[gt])
        perm = rng.permutation(len(idxs)).tolist()
        k = len(idxs) // 2
        if len(idxs) % 2 == 1:
            k += odd_flip
            odd_flip = 1 - odd_flip
        for j in perm[:k]:
            is_primary[idxs[j]] = True
    return is_primary


def encode_kl_template_passage(
    gtok: Any, txt: str, max_len: int, model_tag_ids: list[int]
) -> tuple[list[int] | None, bool]:
    """Turn a plain passage into a user->assistant continuation chat-template sequence.

    Caps raw word count first so the <|turn>model transition AND assistant continuation
    tokens fit inside [:max_len]. Returns (ids_or_none, has_model_turn_inside).
    """
    words = txt.split()
    if len(words) < 8:
        return None, False
    words = words[:KL_TPL_MAX_WORDS]
    mid = max(4, min(len(words) - 4, len(words) // 2))
    # If token length before assistant would push assistant past max_len - 24, shorten part1
    for shrink in (1.0, 0.75, 0.5):
        m_try = max(4, int(mid * shrink))
        p1 = " ".join(words[:m_try])
        p2 = " ".join(words[m_try:])
        rendered = str(
            gtok.apply_chat_template(
                [
                    {"role": "user", "content": KL_TPL_USER_PREFIX + p1},
                    {"role": "assistant", "content": p2},
                ],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        )
        ids = [int(x) for x in gtok.encode(rendered, add_special_tokens=False)]
        assert ids and ids[0] == BOS_ID and (len(ids) < 2 or ids[1] != BOS_ID), f"Bad BOS in KL tpl: {ids[:3]}"
        if len(ids) > max_len:
            ids = ids[:max_len]
        tlen = len(model_tag_ids)
        tag_pos = -1
        for i in range(len(ids) - tlen + 1):
            if ids[i : i + tlen] == model_tag_ids:
                tag_pos = i
                break
        if tag_pos >= 0 and (len(ids) - (tag_pos + tlen)) >= 8:
            return ids, True
    return (ids if len(ids) >= 16 else None), (tag_pos >= 0)


def build_mixed_kl_pool(
    pack_path: Path,
    qtok: Any,
    gtok: Any,
    n_train: int,
    n_dev: int,
    max_len: int,
    seed_sample: int,
    seed_split: int,
    chat50_reqs: list[str],
) -> tuple[list[list[int]], list[list[int]], list[list[int]], dict[str, Any]]:
    """Build 50/50 BOS-raw + chat-template KL pool (train mixed; dev split raw & tpl)."""
    npz = np.load(pack_path, allow_pickle=True)
    ids_flat = npz["ids_flat"]
    ids_off = npz["ids_off"]
    train_local = npz["train_local"]
    dev_local = npz["dev_local"]

    rng_s = np.random.default_rng(seed_sample)
    tr_pick = rng_s.choice(train_local, size=min(n_train, len(train_local)), replace=False).tolist()
    dv_pick = dev_local[: min(n_dev, len(dev_local))].tolist()

    model_tag_ids = [int(x) for x in gtok.encode("<|turn>model\n", add_special_tokens=False)]
    assert len(model_tag_ids) >= 1
    c50_norm = {s.strip().lower() for s in chat50_reqs}

    def _decode_row(r: int) -> str:
        s0 = int(ids_off[int(r)])
        s1 = int(ids_off[int(r) + 1])
        return str(qtok.decode(ids_flat[s0:s1].tolist(), skip_special_tokens=True))

    rng_sp = np.random.default_rng(seed_split)
    tr_tpl_mask = np.zeros(len(tr_pick), dtype=bool)
    tr_tpl_mask[rng_sp.choice(len(tr_pick), size=len(tr_pick) // 2, replace=False)] = True

    tr_seqs: list[list[int]] = []
    n_tr_raw = n_tr_tpl = n_tr_tpl_has_turn = n_tr_fallback = 0
    for idx, r in enumerate(tr_pick):
        txt = _decode_row(r)
        assert txt.strip().lower() not in c50_norm, "KL passage collided with chat50 request!"
        if bool(tr_tpl_mask[idx]):
            ids, has_turn = encode_kl_template_passage(gtok, txt, max_len, model_tag_ids)
            if ids is not None and len(ids) >= 16:
                tr_seqs.append(ids)
                n_tr_tpl += 1
                if has_turn:
                    n_tr_tpl_has_turn += 1
                continue
            n_tr_fallback += 1
        ids_r = g1_mod.encode_raw(gtok, txt)[:max_len]
        if len(ids_r) >= 16:
            tr_seqs.append(ids_r)
            n_tr_raw += 1

    dv_raw: list[list[int]] = []
    dv_tpl: list[list[int]] = []
    n_dv_tpl_has_turn = 0
    for idx, r in enumerate(dv_pick):
        txt = _decode_row(r)
        if idx % 2 == 0:
            ids_r = g1_mod.encode_raw(gtok, txt)[:max_len]
            if len(ids_r) >= 16:
                dv_raw.append(ids_r)
        else:
            ids_t, has_turn = encode_kl_template_passage(gtok, txt, max_len, model_tag_ids)
            if ids_t is not None and len(ids_t) >= 16:
                dv_tpl.append(ids_t)
                if has_turn:
                    n_dv_tpl_has_turn += 1

    def _hash_seqs(seqs: list[list[int]]) -> str:
        hh = hashlib.sha256()
        for s in seqs:
            hh.update(np.asarray(s, dtype=np.int32).tobytes() + b"\x00")
        return hh.hexdigest()

    meta = {
        "n_train_total": len(tr_seqs),
        "n_train_raw_bos": n_tr_raw,
        "n_train_template": n_tr_tpl,
        "n_train_template_with_model_turn": n_tr_tpl_has_turn,
        "frac_train_template_with_model_turn": round(n_tr_tpl_has_turn / max(1, n_tr_tpl), 5),
        "n_train_template_fallback_to_raw": n_tr_fallback,
        "n_dev_raw_bos": len(dv_raw),
        "n_dev_template": len(dv_tpl),
        "n_dev_template_with_model_turn": n_dv_tpl_has_turn,
        "max_len": int(max_len),
        "seed_sample": int(seed_sample),
        "seed_split": int(seed_split),
        "train_median_len": float(np.median([len(s) for s in tr_seqs])),
        "dev_raw_median_len": float(np.median([len(s) for s in dv_raw])),
        "dev_tpl_median_len": float(np.median([len(s) for s in dv_tpl])),
        "model_tag_ids": model_tag_ids,
        "train_ids_sha256": _hash_seqs(tr_seqs),
        "dev_raw_ids_sha256": _hash_seqs(dv_raw),
        "dev_tpl_ids_sha256": _hash_seqs(dv_tpl),
        "overlap_with_chat50": 0,
    }
    return tr_seqs, dv_raw, dv_tpl, meta


def pick_better_arm_for_step3(
    verdicts_by_arm: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Deterministic selector among repair arms for Phase G2 Step 3 (if PARTIAL)."""
    rank_map = {"REPAIRS_CHAT": 3, "PARTIAL": 2, "BELOW_BAR": 1, "NO_REPAIR": 0}
    scored = []
    for arm_nm, vd in verdicts_by_arm.items():
        key = (
            rank_map.get(vd["label"], -1),
            -len(vd["missed_cost_bars"]),
            -float(vd["dwt2_mean"]),
            float(vd["margin_vs_ctrl"]),
            float(vd["s3_rep_mean"]),
        )
        scored.append((key, arm_nm, vd["label"], len(vd["missed_cost_bars"]), vd["dwt2_mean"], vd["margin_vs_ctrl"]))
    scored.sort(reverse=True)
    best = scored[0]
    return {
        "best_arm": best[1],
        "best_label": best[2],
        "trigger_step3": best[2] == "PARTIAL",
        "ranking": [
            {
                "arm": nm,
                "label": lb,
                "n_missed_cost_bars": nmc,
                "dwt2_bos_mean": dw,
                "margin_vs_ctrl": mg,
            }
            for _, nm, lb, nmc, dw, mg in scored
        ],
    }


def compute_paired_retention(ref_ok: np.ndarray, cur_ok: np.ndarray) -> dict[str, Any]:
    n = int(ref_ok.shape[0])
    kept = int((ref_ok & cur_ok).sum())
    broken = int((ref_ok & (~cur_ok)).sum())
    fixed = int(((~ref_ok) & cur_ok).sum())
    still_wrong = int(((~ref_ok) & (~cur_ok)).sum())
    n_ref = kept + broken
    return {
        "n": n,
        "kept_right": kept,
        "broken": broken,
        "fixed": fixed,
        "still_wrong": still_wrong,
        "already_right_retention": round(kept / n_ref, 5) if n_ref > 0 else None,
        "net_gain_items": fixed - broken,
    }


def mode_self_test() -> None:
    t0 = time.time()
    import torch
    import torch.nn as nn

    # 1. Mixed head_dim (256 sliding + 512 full) sparse patch, merge, restore & invariance test
    class _MockSA(nn.Module):
        def __init__(self, hd: int, has_kv: bool, d_model: int = 32, n_q: int = 8):
            super().__init__()
            self.head_dim = hd
            self.q_proj = nn.Linear(d_model, n_q * hd, bias=False)
            self.o_proj = nn.Linear(n_q * hd, d_model, bias=False)
            if has_kv:
                self.k_proj = nn.Linear(d_model, hd, bias=False)

    class _MockLayer(nn.Module):
        def __init__(self, hd: int, has_kv: bool, d_model: int = 32):
            super().__init__()
            self.self_attn = _MockSA(hd, has_kv, d_model)

    class _MockLM(nn.Module):
        def __init__(self):
            super().__init__()
            # Mirror Gemma-4 E2B KV-sharing: L15+ omit k_proj; full_attn (hd=16) at 14, 24, 29
            self.layers = nn.ModuleList(
                [_MockLayer(16 if i in (14, 24, 29) else 8, i < 15, 32) for i in range(30)]
            )

    torch.manual_seed(7)
    mock_lm = _MockLM()
    for p in mock_lm.parameters():
        p.requires_grad_(False)
    orig = snapshot_q_weights_any_hd(mock_lm, ALL_TOUCHED_LAYERS)
    x = torch.randn(2, 5, 32)

    for arm_nm, heads in ARM_HEADS.items():
        restore_q_weights_any_hd(mock_lm, orig)
        base_outs = {li: mock_lm.layers[li].self_attn.q_proj(x).detach() for li in ALL_TOUCHED_LAYERS}
        with sparse_gemma_patch_any_hd(mock_lm, heads, x.device) as sp:
            # Zero-delta step-0 parity (exact bitwise 0.0)
            for li in ALL_TOUCHED_LAYERS:
                o_hk = mock_lm.layers[li].self_attn.q_proj(x)
                assert float((o_hk - base_outs[li]).abs().max().item()) == 0.0

            # Gradient flow test into all targeted dq params
            loss = sum(mock_lm.layers[li].self_attn.q_proj(x).pow(2).mean() for li, _ in heads)
            loss.backward()
            for (li, hi), p in sp["dq"].items():
                assert p.grad is not None and float(p.grad.abs().max().item()) > 0.0

            # Non-zero delta hook vs enabled=False vs saved/merged disk roundtrip (weights_only=True)
            with torch.no_grad():
                for p in sp["params"]:
                    p.copy_(torch.randn_like(p) * 0.1)
                sp["enabled"] = False
                for li in ALL_TOUCHED_LAYERS:
                    assert torch.equal(mock_lm.layers[li].self_attn.q_proj(x), base_outs[li])
                sp["enabled"] = True
                hk_outs = {li: mock_lm.layers[li].self_attn.q_proj(x).detach() for li in ALL_TOUCHED_LAYERS}
                tmp_pt = Path(f"/tmp/_selftest_g2s2_{arm_nm}.pt")
                atomic_torch_save(
                    tmp_pt,
                    {
                        "arm": arm_nm,
                        "seed": 101,
                        "q_heads": [list(h) for h in heads],
                        "dq": {f"{l}:{h}": p.detach().cpu().float() for (l, h), p in sp["dq"].items()},
                    },
                )
        try:
            apply_info = apply_gemma_delta_any_hd(mock_lm, orig, tmp_pt)
            inv_info = verify_untargeted_rows_exact_any_hd(mock_lm, orig, heads)
            assert inv_info["untargeted_q_o_and_donor_k_exact_match"] is True and inv_info["checked_k_donor_layers"] == [13, 14]
            assert apply_info["delta_l2"] > 0.0
            for li in ALL_TOUCHED_LAYERS:
                mg_out = mock_lm.layers[li].self_attn.q_proj(x)
                assert float((mg_out - hk_outs[li]).abs().max().item()) < 1e-5, (arm_nm, li)
        finally:
            if tmp_pt.exists():
                tmp_pt.unlink()
    restore_q_weights_any_hd(mock_lm, orig)
    verify_untargeted_rows_exact_any_hd(mock_lm, orig, [])

    # 2. Disjointness & layer/param matching checks
    for rep_nm, ctl_nm in ARM_PAIRS:
        rh, ch = ARM_HEADS[rep_nm], ARM_HEADS[ctl_nm]
        assert set(rh).isdisjoint(set(ch)), (rep_nm, ctl_nm)
        assert sorted(l for l, _ in rh) == sorted(l for l, _ in ch)
        assert (29, 5) not in ch, "L29H5 must NOT be in any chat control arm!"
    # Check exact 1536 param counts
    def _cnt(hs: tuple[tuple[int, int], ...]) -> int:
        return sum((512 if l in (4, 9, 14, 19, 24, 29, 34) else 256) * 1536 for l, _ in hs)
    assert _cnt(ARM_HEADS["CHAT_OWN"]) == _cnt(ARM_HEADS["CTRL_CHAT_OWN"]) == 1_572_864
    assert _cnt(ARM_HEADS["BASE_HEADS"]) == _cnt(ARM_HEADS["CTRL_BASE_HEADS"]) == 2_359_296

    # 3. Stratified 50/50 split test (including odd groups)
    tags = ["a"] * 100 + ["b"] * 51 + ["c"] * 49 + ["d"] * 200
    m = build_stratified_5050_mask(tags, SEED_G2S2_SPLIT)
    assert sum(m) == 200 and len(m) == 400
    assert sum(m[:100]) == 50 and sum(m[200:]) == 100
    assert {sum(m[100:151]), sum(m[151:200])} == {25, 25}

    # 4. Verdict + Step 3 selector + paired retention sanity
    gu = {"var_shadowing": 0.85, "compute_inc": 0.9875, "pronoun_reference": 1.0}
    ou = {"list_indexing": 0.88125, "alias_chain": 0.55, "entity_in_box": 1.0, "func_arg_binding": 0.99375}
    v_part = g2s1_mod.decide_g2_verdict(
        [0.95, 0.94, 0.96], [0.80, 0.81, 0.82], 0.025,
        gu, {"var_shadowing": 0.83, "compute_inc": 0.98, "pronoun_reference": 1.0},
        ou, {"list_indexing": 0.86, "alias_chain": 0.50, "entity_in_box": 1.0, "func_arg_binding": 0.99},
        apply_floor_rule=True,
    )
    v_part2 = g2s1_mod.decide_g2_verdict(
        [0.93, 0.92, 0.94], [0.80, 0.80, 0.80], 0.018,
        gu, {"var_shadowing": 0.84, "compute_inc": 0.98, "pronoun_reference": 1.0},
        ou, {"list_indexing": 0.87, "alias_chain": 0.52, "entity_in_box": 1.0, "func_arg_binding": 0.99},
        apply_floor_rule=True,
    )
    assert v_part["label"] == "PARTIAL" and v_part2["label"] == "PARTIAL"
    sel = pick_better_arm_for_step3({"CHAT_OWN": v_part, "BASE_HEADS": v_part2})
    assert sel["best_arm"] == "BASE_HEADS" and sel["trigger_step3"] is True

    ret = compute_paired_retention(np.array([1, 1, 0, 0], dtype=bool), np.array([1, 0, 1, 0], dtype=bool))
    assert ret["kept_right"] == 1 and ret["broken"] == 1 and ret["fixed"] == 1 and ret["already_right_retention"] == 0.5

    # 5. Tokenizer template KL sanity (CPU only if local cache exists)
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    tpl_ok = False
    if snap_it.exists():
        from transformers import AutoTokenizer
        gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
        mtag = [int(x) for x in gtok.encode("<|turn>model\n", add_special_tokens=False)]
        syn = " ".join([f"token{i}" for i in range(220)])
        ids, has_turn = encode_kl_template_passage(gtok, syn, gp_mod.KL_MAX_LEN, mtag)
        assert ids is not None and has_turn and ids[0] == BOS_ID and ids[1] != BOS_ID
        assert len(ids) <= gp_mod.KL_MAX_LEN
        tpl_ok = True

    print(
        json.dumps(
            {
                "status": "SELF_TEST_PASS",
                "script_sha256": sha256_file(Path(__file__).resolve()),
                "arms": {k: [f"L{l}H{h}" for l, h in v] for k, v in ARM_HEADS.items()},
                "param_counts": {k: _cnt(v) for k, v in ARM_HEADS.items()},
                "seeds": {"run": list(SEEDS_3), "split": SEED_G2S2_SPLIT, "kl_split": SEED_G2S2_KL_SPLIT},
                "tokenizer_kl_tpl_checked": tpl_ok,
                "elapsed_sec": round(time.time() - t0, 3),
            }
        )
    )


def eval_dev_kl_gemma(
    lm: Any, W_lm: Any, softcap: float | None, dev_cache: list[dict[str, Any]], device: Any
) -> float:
    """Evaluate top-32 KL on pre-cached untouched reference dev sequences."""
    import torch
    import torch.nn.functional as F

    d_dim = int(W_lm.shape[1])
    tot_kl = 0.0
    tot_n = 0
    with torch.inference_mode():
        for rec in dev_cache:
            if rec["n_corr"] == 0:
                continue
            inp = rec["inp"].to(device)
            att = rec["att"].to(device)
            hs = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            sel_b = rec["sel_b"].to(device)
            sel_t = rec["sel_t"].to(device)
            top_idx = rec["top_idx"].to(device)
            top_r = rec["top_vals_r"].to(device)
            hs_sel = hs[sel_b, sel_t, :]
            n_c = int(top_idx.shape[0])
            top_k = int(top_idx.shape[1])
            tv_s_chunks = []
            for m0 in range(0, n_c, 64):
                m1 = min(n_c, m0 + 64)
                mc = m1 - m0
                w_c = W_lm.index_select(0, top_idx[m0:m1].reshape(-1)).view(mc, top_k, d_dim)
                raw_s = torch.bmm(w_c, hs_sel[m0:m1].to(w_c.dtype).unsqueeze(-1)).squeeze(-1).float()
                tv_s_chunks.append(gp_mod.apply_softcap(raw_s, softcap))
            top_s = torch.cat(tv_s_chunks, dim=0)
            p_r = F.softmax(top_r, dim=-1)
            kl_v = torch.sum(p_r * (F.log_softmax(top_r, dim=-1) - F.log_softmax(top_s, dim=-1)), dim=-1)
            tot_kl += float(kl_v.sum().item())
            tot_n += n_c
            del inp, att, hs, sel_b, sel_t, top_idx, top_r, hs_sel, top_s, kl_v
    return tot_kl / float(max(1, tot_n))


def build_local_dev_ref_cache(
    lm: Any, W_lm: Any, softcap: float | None, seqs: list[list[int]], pad_id: int, device: Any, batch_size: int = 4
) -> list[dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    cache: list[dict[str, Any]] = []
    with torch.inference_mode():
        for b0 in range(0, len(seqs), batch_size):
            sub = seqs[b0 : b0 + batch_size]
            inp, att = gp_mod.make_padded_batch(sub, pad_id, device)
            hr = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            bsz, seqlen, _ = hr.shape
            sb_l, st_l, tr_l, ti_l = [], [], [], []
            for bi in range(bsz):
                vm_b = att[bi, 1:].bool()
                if not vm_b.any():
                    continue
                tgt_b = inp[bi, 1:]
                hr_b = hr[bi, :-1, :]
                for t0 in range(0, seqlen - 1, 64):
                    t1 = min(seqlen - 1, t0 + 64)
                    vm_c = vm_b[t0:t1]
                    if not vm_c.any():
                        continue
                    lg_c = F.linear(hr_b[t0:t1].to(W_lm.dtype), W_lm)
                    cm_c = vm_c & (lg_c.argmax(dim=-1) == tgt_b[t0:t1])
                    if not cm_c.any():
                        continue
                    ri = torch.nonzero(cm_c, as_tuple=False).squeeze(-1)
                    raw_top, ti_c = torch.topk(lg_c[ri].float(), k=gp_mod.KL_TOP_K, dim=-1)
                    sb_l.append(torch.full_like(ri, bi).cpu())
                    st_l.append((ri + t0).cpu())
                    tr_l.append(gp_mod.apply_softcap(raw_top, softcap).cpu())
                    ti_l.append(ti_c.cpu())
            if tr_l:
                cache.append(
                    {
                        "inp": inp.cpu(),
                        "att": att.cpu(),
                        "sel_b": torch.cat(sb_l, dim=0),
                        "sel_t": torch.cat(st_l, dim=0),
                        "top_vals_r": torch.cat(tr_l, dim=0),
                        "top_idx": torch.cat(ti_l, dim=0),
                        "n_corr": int(sum(int(x.shape[0]) for x in tr_l)),
                    }
                )
            else:
                cache.append({"n_corr": 0})
            del inp, att, hr
    return cache


def mode_run(args: argparse.Namespace) -> None:
    t_start = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    hf_hub = Path(args.hf_hub)
    dd = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    chat50_path = Path(args.chat50_path)
    out_path = Path(args.out)
    lambda_kl = float(args.lambda_kl)
    sel_arms = tuple(x.strip() for x in args.arms.split(",") if x.strip())
    sel_seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    for a in sel_arms:
        assert a in ARM_HEADS, f"Unknown arm: {a}"

    snap_it = hf_hub / "models--google--gemma-4-E2B-it" / "snapshots" / REV_E2B_IT
    snap_q = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_QWEN_06B
    assert snap_it.exists(), f"Missing snapshot: {snap_it}"
    assert snap_q.exists(), f"Missing snapshot: {snap_q}"
    assert chat50_path.exists(), f"Missing chat50 file: {chat50_path}"

    chat50_sha = sha256_file(chat50_path)
    assert chat50_sha == EXPECTED_CHAT50_SHA, f"chat50 SHA mismatch: {chat50_sha}"
    chat50_obj = json.loads(chat50_path.read_text(encoding="utf-8"))
    chat50_reqs = chat50_obj["requests"] if isinstance(chat50_obj, dict) else list(chat50_obj)
    assert len(chat50_reqs) == 50

    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained(str(snap_q), local_files_only=True)
    assert int(gtok.bos_token_id) == BOS_ID and int(gtok.pad_token_id) == PAD_ID
    digit_tid_by_val = {d: int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)}
    d10_set = set(digit_tid_by_val.values())

    # 1. Build frozen G1/G2 eval dataset (10,880 items x 3 forms, exact hash checks)
    spec_hashes = g1_mod.format_spec_hashes()
    assert spec_hashes == g2s1_mod.EXPECTED_SPEC_HASHES, spec_hashes
    records, slice_indices, all_cls, prompt_hashes = g2s1_mod.build_g1_eval_records(gtok)
    print(
        f"[EVAL DATA OK] n={len(records)} slices={len(slice_indices)} exact Phase G1 hashes verified! "
        f"chat50_sha={chat50_sha[:16]} ({time.time()-t_start:.1f}s)",
        flush=True,
    )

    # Encode 50 chat cost prompts (exact same rendering as Step 1)
    chat50_ids: list[list[int]] = []
    h_c50_ids = hashlib.sha256()
    for rq in chat50_reqs:
        txt = str(
            gtok.apply_chat_template(
                [{"role": "user", "content": rq}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        ids = [int(x) for x in gtok.encode(txt, add_special_tokens=False)]
        assert ids[0] == BOS_ID and ids[1] != BOS_ID
        chat50_ids.append(ids)
        h_c50_ids.update(bytes(f"{ids}\n", "utf-8"))
    chat50_ids_sha = h_c50_ids.hexdigest()

    # 2. Build exact c67f00ed... training mix & stratified 50/50 (primary + raw) blend
    print("[TRAIN DATA] Building exact c67f00ed guarded mix (N=8,000, 50/50 primary+raw)...", flush=True)
    excl_p1, _ = sr1_mod.collect_all_eval_prompts()
    base_mix_items, base_mix_meta = sr1_mod.build_guarded_train_mix_20261280(qtok, excl_p1)
    assert base_mix_meta["mix_prompts_sha256"] == EXPECTED_BASE_MIX_SHA, base_mix_meta
    nc_items, nc_meta = cor_mod.build_nc_mix_from_base(qtok, base_mix_items, excl_p1)
    assert nc_meta["mix_prompts_sha256_nc"] == EXPECTED_NC_MIX_SHA, nc_meta
    assert len(nc_items) == 8000

    group_tags = [str(x["group_tag"]) for x in nc_items]
    is_pri_mask = build_stratified_5050_mask(group_tags, SEED_G2S2_SPLIT)
    assert sum(is_pri_mask) == 4000

    tr_prompts: list[str] = []
    tr_ids: list[list[int]] = []
    tr_ans: list[int] = []
    per_group_counts: dict[str, dict[str, int]] = {}
    h_blend = hashlib.sha256()
    lens_pri: list[int] = []
    lens_raw: list[int] = []

    for x, use_pri in zip(nc_items, is_pri_mask):
        gt = str(x["group_tag"])
        if gt not in per_group_counts:
            per_group_counts[gt] = {"primary": 0, "raw": 0}
        per_group_counts[gt]["primary" if use_pri else "raw"] += 1

        p_str = str(qtok.decode(x["input_ids"], skip_special_tokens=False))
        a_str = str(qtok.decode([int(x["ans_tid"])]))
        a_val = int(a_str)
        a_gid = digit_tid_by_val[a_val]

        if use_pri:
            rend = g1_mod.render_primary_text(gtok, p_str)
            ids = [int(t) for t in gtok.encode(rend, add_special_tokens=False)]
            assert ids[0] == BOS_ID and ids[1] != BOS_ID
            ids_plus = [int(t) for t in gtok.encode(rend + a_str, add_special_tokens=False)]
            assert ids_plus == ids + [a_gid], f"Primary boundary split on group {gt}!"
            lens_pri.append(len(ids))
        else:
            ids = g1_mod.encode_raw(gtok, p_str)
            ids_plus = g1_mod.encode_raw(gtok, p_str + a_str)
            assert ids_plus == ids + [a_gid], f"Raw boundary split on group {gt}!"
            lens_raw.append(len(ids))

        tr_prompts.append(p_str)
        tr_ids.append(ids)
        tr_ans.append(a_gid)
        h_blend.update(bytes(f"{'P' if use_pri else 'R'}|{gt}|{ids}|{a_gid}\n", "utf-8"))

    tr_prompts_sha = gc_mod.prompts_sha256(tr_prompts)
    assert tr_prompts_sha == EXPECTED_NC_MIX_SHA, tr_prompts_sha
    tr_prompt_set = set(tr_prompts)
    assert len(tr_prompt_set) == 8000
    # Strict zero overlap against all 10,880 eval items
    eval_raw_set = {
        x["prompt"]
        for x in (
            gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
            + gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
            + g2c_mod.rt_mod.base_mod.generate_lookup_dataset(seed=g2c_mod.bnd_mod.SEED_LOOKUP_2A_FRESH, n_per_cell=160)
            + gc_mod.pa_mod.generate_three_assign_dataset(seed=g2c_mod.bnd_mod.SEED_LOOKUP_3A_FRESH, n_per_cell=160)
        )
    }
    assert tr_prompt_set.isdisjoint(eval_raw_set), "Train/eval lookup overlap!"
    assert tr_prompt_set.isdisjoint(excl_p1), "Train/excl_p1 overlap!"
    tr_blend_ids_sha = h_blend.hexdigest()
    del tr_prompts, tr_prompt_set, eval_raw_set, base_mix_items, nc_items
    print(
        f"  [NC BLEND OK] N=8000 (4000 pri + 4000 raw, 100% single-tok boundary verified) "
        f"raw_sha={tr_prompts_sha[:12]} blend_sha={tr_blend_ids_sha[:12]} "
        f"max_len pri={max(lens_pri)} raw={max(lens_raw)}",
        flush=True,
    )

    # 3. Build 50/50 BOS-raw + template-form KL anchor pool
    print("[KL DATA] Building 50/50 BOS-raw + chat-template KL anchor pool...", flush=True)
    kl_tr_seqs, kl_dv_raw, kl_dv_tpl, kl_meta = build_mixed_kl_pool(
        dd / "live_sync_frames_pack.npz",
        qtok,
        gtok,
        gp_mod.KL_POOL_TRAIN_N,
        gp_mod.KL_DEV_N,
        gp_mod.KL_MAX_LEN,
        gp_mod.SEED_KL_SAMPLE,
        SEED_G2S2_KL_SPLIT,
        chat50_reqs,
    )
    del qtok
    assert kl_meta["frac_train_template_with_model_turn"] >= 0.99, kl_meta
    print(
        f"  [KL OK] train={kl_meta['n_train_total']} (raw={kl_meta['n_train_raw_bos']}, "
        f"tpl={kl_meta['n_train_template']}, model_turn={kl_meta['frac_train_template_with_model_turn']:.4f}) "
        f"dev_raw={kl_meta['n_dev_raw_bos']} dev_tpl={kl_meta['n_dev_template']} ({time.time()-t_start:.1f}s)",
        flush=True,
    )

    # 4. WikiText-2 chunks: BOTH BOS-prefixed (PRIMARY) and raw no-BOS (companion)
    wt2_lines = json.loads((dd / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all_ids = gtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)
    wt2_chunks_raw = [
        wt2_all_ids[i : i + gp_mod.WT2_SEQ_LEN]
        for i in range(
            0,
            min(len(wt2_all_ids) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN),
            gp_mod.WT2_SEQ_LEN,
        )
    ]
    wt2_chunks_bos = [[BOS_ID] + ch[:-1] for ch in wt2_chunks_raw]
    assert len(wt2_chunks_bos) == gp_mod.WT2_MAX_CHUNKS

    # 5. Load SINGLE GPU model: google/gemma-4-E2B-it
    print(f"[MODEL] Loading SINGLE GPU model google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    orig_snap = snapshot_q_weights_any_hd(lm, ALL_TOUCHED_LAYERS)

    # Verify exact layer head_dims
    layer_hds = {li: int(lm.layers[li].self_attn.head_dim) for li in ALL_TOUCHED_LAYERS}
    assert layer_hds == {21: 256, 24: 512, 27: 256, 29: 512}, layer_hds

    pri_ids = [r["ids_pri"] for r in records]
    raw_ids = [r["ids_raw"] for r in records]
    fre_ids = [r["ids_fre"] for r in records]

    # Startup parity checks: bf16 readout, mixed-hd zero-delta hooks, KL self-identity
    with torch.inference_mode():
        pi, pa = gp_mod.make_padded_batch(pri_ids[:4], PAD_ID, dev)
        rl = model(input_ids=pi, attention_mask=pa, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :]
        ob = gp_mod.apply_softcap(F.linear(hl, W_lm), softcap)
        bf16_parity = float((ob.float() - rl.float()).abs().max().item())
        assert bf16_parity < 1e-3, f"Startup bf16 parity failed: {bf16_parity}"

        for check_arm in ("CHAT_OWN", "BASE_HEADS"):
            with sparse_gemma_patch_any_hd(lm, ARM_HEADS[check_arm], dev) as sp0:
                sp0["enabled"] = False
                h0 = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state
                sp0["enabled"] = True
                h1 = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state
                assert float((h1 - h0).abs().max().item()) == 0.0, f"Step-0 hook diff on {check_arm}!"

        ki_t, ka_t = gp_mod.make_padded_batch(kl_tr_seqs[:2], PAD_ID, dev)
        hk_t = lm(input_ids=ki_t, attention_mask=ka_t, use_cache=False).last_hidden_state
        kl_self, n_self = gp_mod.chunked_top32_kl_gemma(hk_t, hk_t, W_lm, softcap, ki_t, ka_t, top_k=gp_mod.KL_TOP_K)
        kl_self_f = float(kl_self.item())
        assert kl_self_f < 1e-5 and n_self > 0, (kl_self_f, n_self)
        del pi, pa, rl, hl, ob, h0, h1, ki_t, ka_t, hk_t, kl_self
    torch.cuda.empty_cache()
    print(f"[STARTUP OK] bf16_parity={bf16_parity:.6f} step0_hook=0.0 kl_self={kl_self_f:.2e} (n={n_self}) hds={layer_hds}", flush=True)

    # Pre-cache dev KL references on untouched chat model
    dev_ref_raw = build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_raw, PAD_ID, dev, batch_size=4)
    dev_ref_tpl = build_local_dev_ref_cache(lm, W_lm, softcap, kl_dv_tpl, PAD_ID, dev, batch_size=4)
    print(
        f"[DEV KL CACHE OK] raw_corr={sum(r['n_corr'] for r in dev_ref_raw)} "
        f"tpl_corr={sum(r['n_corr'] for r in dev_ref_tpl)}",
        flush=True,
    )

    # Helpers for scoring 10,880 items + tracking exact boolean correctness arrays for retention
    ans_tids_arr = np.asarray([int(r["ans_tid"]) for r in records], dtype=np.int64)
    comp_tids_arr = np.asarray([int(r["comp_tid"]) for r in records], dtype=np.int64)
    mid_tids_arr = np.asarray([int(r["mid_tid"]) for r in records], dtype=np.int64)

    def _sum_st(top1_ids: list[int]) -> tuple[dict[str, Any], np.ndarray]:
        t1 = np.asarray(top1_ids, dtype=np.int64)
        ok_all = t1 == ans_tids_arr
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            ix = np.asarray(idxs, dtype=np.int64)
            sub_t = t1[ix]
            at, ct, mt = ans_tids_arr[ix], comp_tids_arr[ix], mid_tids_arr[ix]
            rec: dict[str, Any] = {
                "acc": round(float((sub_t == at).mean()), 5),
                "said_comp": round(float((sub_t == ct).mean()), 5),
                "said_other": round(float(((sub_t != at) & (sub_t != ct)).mean()), 5),
            }
            if records[idxs[0]]["is_digit"]:
                rec["non_digit"] = round(float(np.mean([int(t) not in d10_set for t in sub_t])), 5)
            if mt[0] >= 0:
                rec["said_mid"] = round(float((sub_t == mt).mean()), 5)
            out[sn] = rec
        for dtag in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dtag}:")]
            out[f"{dtag}:all_1280"] = {
                "acc": round(float(np.mean([out[k]["acc"] for k in ks])), 5),
                "said_comp": round(float(np.mean([out[k]["said_comp"] for k in ks])), 5),
                "said_other": round(float(np.mean([out[k]["said_other"] for k in ks])), 5),
            }
        return out, ok_all

    def _sum_free(replies: list[str]) -> tuple[dict[str, Any], str, np.ndarray]:
        hr = hashlib.sha256()
        for rp in replies:
            hr.update(rp.encode("utf-8", errors="replace") + b"\x00")
        ok_all = np.zeros(len(records), dtype=bool)
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            n = len(idxs)
            is_d = records[idxs[0]]["is_digit"]
            ca = cc = cm = cn = 0
            for i in idxs:
                rr = records[i]
                tag = (
                    g1_mod.score_free_digit(replies[i], rr["ans_str"], rr["comp_str"], rr["mid_str"])
                    if is_d
                    else g1_mod.score_free_word(replies[i], rr["ans_str"], rr["comp_str"], rr["classes_str"])
                )
                if tag == "ans":
                    ca += 1
                    ok_all[i] = True
                elif tag == "comp":
                    cc += 1
                elif tag == "mid":
                    cm += 1
                elif tag in ("no_number", "no_match"):
                    cn += 1
            rec: dict[str, Any] = {
                "acc": round(ca / n, 5),
                "said_comp": round(cc / n, 5),
                "said_other": round((n - ca - cc) / n, 5),
                "no_parse_rate": round(cn / n, 5),
            }
            if records[idxs[0]]["mid_str"] is not None:
                rec["said_mid"] = round(cm / n, 5)
            out[sn] = rec
        for dtag in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dtag}:")]
            out[f"{dtag}:all_1280"] = {
                "acc": round(float(np.mean([out[k]["acc"] for k in ks])), 5),
                "said_comp": round(float(np.mean([out[k]["said_comp"] for k in ks])), 5),
                "said_other": round(float(np.mean([out[k]["said_other"] for k in ks])), 5),
                "no_parse_rate": round(float(np.mean([out[k]["no_parse_rate"] for k in ks])), 5),
            }
        return out, hr.hexdigest(), ok_all

    ret_idx_groups = {
        "s3a:py_nr": np.asarray(slice_indices["s3a:python_assign_not_recent"], dtype=np.int64),
        "s2a:py_nr": np.asarray(slice_indices["s2a:python_assign_not_recent"], dtype=np.int64),
        "lk3:all_1280": np.asarray([i for k in slice_indices if k.startswith("lk3_fresh:") for i in slice_indices[k]], dtype=np.int64),
        "lk2:all_1280": np.asarray([i for k in slice_indices if k.startswith("lk2_fresh:") for i in slice_indices[k]], dtype=np.int64),
        "c2:lookup_3assign:A3": np.asarray(slice_indices["c2:lookup_3assign:A3"], dtype=np.int64),
        "c2:alias_chain:A": np.asarray(slice_indices["c2:alias_chain:A"], dtype=np.int64),
        "c2:var_shadowing:A": np.asarray(slice_indices["c2:var_shadowing:A"], dtype=np.int64),
    }

    # 6. Always evaluate chat_alone first (builds ref_chat_cache & exact retention baseline)
    print("[EVAL 0] Evaluating untouched chat_alone & verifying exact Phase G1 anchors...", flush=True)
    tb0 = time.time()
    restore_q_weights_any_hd(lm, orig_snap)
    inv0 = verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])
    t1_p0, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
    sc_p0, ref_ok_p = _sum_st(t1_p0)
    t1_r0, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
    sc_r0, ref_ok_r = _sum_st(t1_r0)
    rep_f0 = g1_mod.batch_greedy_generate_gemma(model, gtok, fre_ids, max_new_tokens=16, batch_size=64, device=dev)
    sc_f0, fre_sha0, ref_ok_f = _sum_free(rep_f0)
    del rep_f0
    u_wt2_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_chunks_raw, 64))
    u_wt2_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_chunks_bos, 64))
    assert abs(sc_p0["s3a:python_assign_not_recent"]["acc"] - g2s1_mod.G1_ANCHOR_PRI_S3PY) < 1e-6
    assert abs(sc_r0["s3a:python_assign_not_recent"]["acc"] - g2s1_mod.G1_ANCHOR_RAW_S3PY) < 1e-6
    assert abs(sc_f0["s3a:python_assign_not_recent"]["acc"] - g2s1_mod.G1_ANCHOR_FRE_S3PY) < 1e-6
    assert abs(u_wt2_raw - g2s1_mod.G1_ANCHOR_WT2) < 1e-4
    assert abs(u_wt2_bos - EXPECTED_WT2_BOS_ANCHOR) < 1e-4, (u_wt2_bos, EXPECTED_WT2_BOS_ANCHOR)
    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, None)
    dkl_r0 = eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_raw, dev)
    dkl_t0 = eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_tpl, dev)
    assert dkl_r0 < 1e-5 and dkl_t0 < 1e-5, (dkl_r0, dkl_t0)

    per_arm: dict[str, Any] = {
        "chat_alone": {
            "arm": "chat_alone",
            "family": "chat_alone",
            "seed": None,
            "q_heads": [],
            "n_params": 0,
            "delta_l2": 0.0,
            "delta_sha256": None,
            "invariance": inv0,
            "wt2_bos_nll": round(u_wt2_bos, 6),
            "d_wt2_bos_nll": 0.0,
            "wt2_raw_nll": round(u_wt2_raw, 6),
            "d_wt2_raw_nll": 0.0,
            "dev_kl_raw_bos": round(dkl_r0, 6),
            "dev_kl_template": round(dkl_t0, 6),
            "chat_cost_50": cc_0,
            "free_replies_sha256": fre_sha0,
            "forms": {"primary": sc_p0, "raw": sc_r0, "free": sc_f0},
            "elapsed_eval_sec": round(time.time() - tb0, 2),
        }
    }
    print(
        f"  [chat_alone OK] s3a:py_nr P={sc_p0['s3a:python_assign_not_recent']['acc']:.4f} "
        f"R={sc_r0['s3a:python_assign_not_recent']['acc']:.4f} F={sc_f0['s3a:python_assign_not_recent']['acc']:.4f} | "
        f"WT2 bos={u_wt2_bos:.5f} raw={u_wt2_raw:.5f} | chat50 len={cc_0['mean_reply_len_toks']} "
        f"({time.time()-tb0:.1f}s)",
        flush=True,
    )

    # 7. Train & immediately evaluate each (arm, seed) with atomic checkpoint + eval JSON resume
    jobs = [(fnm, sd) for fnm in sel_arms for sd in sel_seeds]
    n_jobs = len(jobs)
    n_tr = len(tr_ids)
    n_kl = len(kl_tr_seqs)
    delta_shas: dict[str, str] = {}
    train_logs: dict[str, Any] = {}
    peak_vram_gb = 0.0

    for ji, (fnm, sd) in enumerate(jobs, 1):
        an = f"{fnm}_s{sd}"
        heads = ARM_HEADS[fnm]
        dp = ckpt_dir / f"delta_{an}.pt"
        ep = ckpt_dir / f"eval_{an}.json"

        # 7a. Train if delta file does not exist
        if dp.exists():
            dsha = sha256_file(dp)
            pay_meta = torch.load(dp, map_location="cpu", weights_only=True)
            train_logs[an] = {
                "resumed_existing_delta": True,
                "delta_sha256": dsha,
                "n_params": int(pay_meta.get("n_params", 0)),
                "lambda_kl": float(pay_meta.get("lambda_kl", lambda_kl)),
                "train_hist": pay_meta.get("train_hist", []),
                "hook_vs_merged_logit_max_diff": pay_meta.get("hook_vs_merged_logit_max_diff"),
                "train_elapsed_sec": pay_meta.get("train_elapsed_sec"),
            }
            del pay_meta
            print(f"[TRAIN SKIP {ji}/{n_jobs}] {an}: {dp.name} (sha={dsha[:12]})", flush=True)
        else:
            ta = time.time()
            restore_q_weights_any_hd(lm, orig_snap)
            gp_mod.set_gemma_attn_impl(model, "sdpa")
            torch.cuda.reset_peak_memory_stats(dev)
            torch.manual_seed(sd)
            np.random.seed(sd)
            rng = np.random.default_rng(sd)
            lk_perm = rng.permutation(n_tr)
            kl_perm = rng.permutation(n_kl)
            lk_ptr = kl_ptr = 0

            print(
                f"[TRAIN {ji}/{n_jobs}] {an} heads={[f'L{l}H{h}' for l, h in heads]} "
                f"lambda_kl={lambda_kl} steps={gp_mod.STEPS}...",
                flush=True,
            )
            with sparse_gemma_patch_any_hd(lm, heads, dev) as sp:
                n_trainable = sum(int(p.numel()) for p in sp["params"])
                # Step-0 zero-delta invariance on first 2 training examples
                with torch.inference_mode():
                    tb, tab = gp_mod.make_padded_batch(tr_ids[:2], PAD_ID, dev)
                    sp["enabled"] = False
                    h0 = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
                    sp["enabled"] = True
                    h1 = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
                    assert float((h1 - h0).abs().max().item()) == 0.0
                    del tb, tab, h0, h1

                opt = torch.optim.AdamW(sp["params"], lr=gp_mod.LR, weight_decay=gp_mod.WEIGHT_DECAY)
                hist: list[dict[str, Any]] = []
                for step in range(1, gp_mod.STEPS + 1):
                    if step <= gp_mod.WARMUP:
                        cur_lr = gp_mod.LR * (step / float(gp_mod.WARMUP))
                    else:
                        prog = (step - gp_mod.WARMUP) / float(gp_mod.STEPS - gp_mod.WARMUP)
                        cur_lr = gp_mod.LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr

                    opt.zero_grad(set_to_none=True)
                    s_ce = s_kl = 0.0
                    s_ncorr = 0
                    for _ga in range(gp_mod.GRAD_ACCUM):
                        if lk_ptr + gp_mod.LOOKUP_MB > n_tr:
                            lk_perm = rng.permutation(n_tr)
                            lk_ptr = 0
                        bi_idx = lk_perm[lk_ptr : lk_ptr + gp_mod.LOOKUP_MB].tolist()
                        lk_ptr += gp_mod.LOOKUP_MB
                        seqs_l = [tr_ids[g] for g in bi_idx]
                        inp_l, att_l = gp_mod.make_padded_batch(seqs_l, PAD_ID, dev)
                        lp_l = torch.tensor([len(s) - 1 for s in seqs_l], dtype=torch.long, device=dev)
                        ans_t = torch.tensor([tr_ans[g] for g in bi_idx], dtype=torch.long, device=dev)
                        sp["enabled"] = True
                        hs_l = lm(input_ids=inp_l, attention_mask=att_l, use_cache=False).last_hidden_state
                        h_r = hs_l[torch.arange(gp_mod.LOOKUP_MB, device=dev), lp_l, :]
                        lg_r = gp_mod.apply_softcap(F.linear(h_r.to(W_lm.dtype), W_lm).float(), softcap)
                        l_ce = F.cross_entropy(lg_r, ans_t)
                        s_ce += float(l_ce.item()) / gp_mod.GRAD_ACCUM
                        (l_ce / float(gp_mod.GRAD_ACCUM)).backward()
                        del inp_l, att_l, lp_l, ans_t, hs_l, h_r, lg_r, l_ce

                        if kl_ptr + gp_mod.KL_MB > n_kl:
                            kl_perm = rng.permutation(n_kl)
                            kl_ptr = 0
                        ki_idx = kl_perm[kl_ptr : kl_ptr + gp_mod.KL_MB].tolist()
                        kl_ptr += gp_mod.KL_MB
                        inp_k, att_k = gp_mod.make_padded_batch([kl_tr_seqs[g] for g in ki_idx], PAD_ID, dev)
                        sp["enabled"] = False
                        with torch.inference_mode():
                            hr_k = lm(input_ids=inp_k, attention_mask=att_k, use_cache=False).last_hidden_state.detach()
                        sp["enabled"] = True
                        hs_k = lm(input_ids=inp_k, attention_mask=att_k, use_cache=False).last_hidden_state
                        l_kl, n_c = gp_mod.chunked_top32_kl_gemma(
                            hs_k, hr_k, W_lm, softcap, inp_k, att_k, top_k=gp_mod.KL_TOP_K
                        )
                        s_kl += float(l_kl.item()) / gp_mod.GRAD_ACCUM
                        s_ncorr += int(n_c)
                        ((lambda_kl * l_kl) / float(gp_mod.GRAD_ACCUM)).backward()
                        del inp_k, att_k, hr_k, hs_k, l_kl

                    gn = float(torch.nn.utils.clip_grad_norm_(sp["params"], gp_mod.GRAD_CLIP).item())
                    opt.step()
                    if step in (1, 100, 250, 500):
                        v_gb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
                        peak_vram_gb = max(peak_vram_gb, v_gb)
                        hist.append(
                            {
                                "step": step,
                                "ce": round(s_ce, 4),
                                "kl": round(s_kl, 5),
                                "n_corr": s_ncorr,
                                "gn": round(gn, 3),
                                "vram_gb": round(v_gb, 2),
                                "el_s": round(time.time() - ta, 1),
                            }
                        )
                        print(
                            f"  [{an}] step={step:3d}/{gp_mod.STEPS} ce={s_ce:.4f} kl={s_kl:.5f} "
                            f"gn={gn:.3f} vram={v_gb:.2f}GB ({time.time()-ta:.1f}s)",
                            flush=True,
                        )

                # Capture hooked logits before removing hook, for post-merge parity check
                with torch.inference_mode():
                    pi, pa = gp_mod.make_padded_batch(pri_ids[:4], PAD_ID, dev)
                    sp["enabled"] = True
                    h_hk = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :].float()
                    cls_t = torch.tensor(all_cls, dtype=torch.long, device=dev)
                    lg_hk = gp_mod.apply_softcap(F.linear(h_hk, W_lm.index_select(0, cls_t).float()), softcap)
                    tr_el = round(time.time() - ta, 2)
                    payload = {
                        "arm": fnm,
                        "seed": int(sd),
                        "base_rev": REV_E2B_IT,
                        "script_sha256": script_sha,
                        "nc_mix_sha256": tr_prompts_sha,
                        "blend_ids_sha256": tr_blend_ids_sha,
                        "kl_ids_sha256": kl_meta["train_ids_sha256"],
                        "q_heads": [[int(l), int(h)] for l, h in heads],
                        "head_dims": {str(l): int(d) for l, d in sp["head_dims"].items()},
                        "n_params": int(n_trainable),
                        "lambda_kl": float(lambda_kl),
                        "train_hist": hist,
                        "train_elapsed_sec": tr_el,
                        "dq": {f"{l}:{h}": p.detach().cpu().float() for (l, h), p in sp["dq"].items()},
                    }
                    atomic_torch_save(dp, payload)
                del opt
            # Verify hook-vs-merged logit parity on exact merged weights
            m_chk = apply_gemma_delta_any_hd(lm, orig_snap, dp)
            inv_chk = verify_untargeted_rows_exact_any_hd(lm, orig_snap, heads)
            with torch.inference_mode():
                h_mg = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :].float()
                lg_mg = gp_mod.apply_softcap(F.linear(h_mg, W_lm.index_select(0, cls_t).float()), softcap)
                hm_diff = float((lg_mg - lg_hk).abs().max().item())
                assert hm_diff < 0.25, f"Hook vs merged logit diff too large on {an}: {hm_diff}"
                del pi, pa, h_hk, h_mg, lg_hk, lg_mg, cls_t
            # Update payload with hm_diff
            payload["hook_vs_merged_logit_max_diff"] = round(hm_diff, 6)
            atomic_torch_save(dp, payload)
            dsha = sha256_file(dp)
            train_logs[an] = {
                "resumed_existing_delta": False,
                "delta_sha256": dsha,
                "n_params": int(n_trainable),
                "delta_l2": m_chk["delta_l2"],
                "per_head_l2": m_chk["per_head_l2"],
                "lambda_kl": float(lambda_kl),
                "hook_vs_merged_logit_max_diff": round(hm_diff, 6),
                "invariance": inv_chk,
                "train_hist": hist,
                "train_elapsed_sec": tr_el,
            }
            print(
                f"  [SAVED {an}] sha={dsha[:12]} l2={m_chk['delta_l2']:.4f} "
                f"hm_logit_diff={hm_diff:.5f} ({tr_el:.1f}s)",
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()

        delta_shas[an] = dsha

        # 7b. Evaluate arm (or load matching cached eval JSON)
        loaded_cache = False
        if ep.exists():
            try:
                cached = json.loads(ep.read_text(encoding="utf-8"))
                if (
                    cached.get("schema_version") == EVAL_SCHEMA_VERSION
                    and cached.get("delta_sha256") == dsha
                    and cached.get("chat50_sha256") == chat50_sha
                ):
                    per_arm[an] = cached
                    loaded_cache = True
                    sp_a = cached["forms"]["primary"]["s3a:python_assign_not_recent"]["acc"]
                    print(
                        f"[EVAL SKIP {ji}/{n_jobs}] {an}: cached {ep.name} "
                        f"(s3a_py_nr P={sp_a:.4f} dWT2_bos={cached['d_wt2_bos_nll']:+.5f})",
                        flush=True,
                    )
            except Exception:
                loaded_cache = False

        if not loaded_cache:
            te = time.time()
            apply_info = apply_gemma_delta_any_hd(lm, orig_snap, dp)
            inv_info = verify_untargeted_rows_exact_any_hd(lm, orig_snap, heads)

            t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
            sc_p, ok_p = _sum_st(t1_p)
            t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
            sc_r, ok_r = _sum_st(t1_r)
            rep_f = g1_mod.batch_greedy_generate_gemma(model, gtok, fre_ids, max_new_tokens=16, batch_size=64, device=dev)
            sc_f, fre_sha, ok_f = _sum_free(rep_f)
            del rep_f

            wt2_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_chunks_raw, 64))
            wt2_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_chunks_bos, 64))
            dkl_r = eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_raw, dev)
            dkl_t = eval_dev_kl_gemma(lm, W_lm, softcap, dev_ref_tpl, dev)
            cc_res, _ = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)

            retention = {
                fm: {
                    gn: compute_paired_retention(ref_arr[ix], cur_arr[ix])
                    for gn, ix in ret_idx_groups.items()
                }
                for fm, ref_arr, cur_arr in (
                    ("primary", ref_ok_p, ok_p),
                    ("raw", ref_ok_r, ok_r),
                    ("free", ref_ok_f, ok_f),
                )
            }

            arm_rec = {
                "schema_version": EVAL_SCHEMA_VERSION,
                "arm": an,
                "family": fnm,
                "seed": int(sd),
                "q_heads": [f"L{l}H{h}" for l, h in heads],
                "n_params": apply_info["n_params"],
                "delta_l2": apply_info["delta_l2"],
                "per_head_l2": apply_info["per_head_l2"],
                "delta_sha256": dsha,
                "chat50_sha256": chat50_sha,
                "invariance": inv_info,
                "wt2_bos_nll": round(wt2_bos, 6),
                "d_wt2_bos_nll": round(wt2_bos - u_wt2_bos, 6),
                "wt2_raw_nll": round(wt2_raw, 6),
                "d_wt2_raw_nll": round(wt2_raw - u_wt2_raw, 6),
                "dev_kl_raw_bos": round(dkl_r, 6),
                "dev_kl_template": round(dkl_t, 6),
                "chat_cost_50": cc_res,
                "free_replies_sha256": fre_sha,
                "paired_retention": retention,
                "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f},
                "elapsed_eval_sec": round(time.time() - te, 2),
            }
            atomic_write_json(ep, arm_rec)
            per_arm[an] = arm_rec
            print(
                f"[EVAL {ji}/{n_jobs}] {an} ({time.time()-te:.1f}s) | "
                f"s3a:py_nr P={sc_p['s3a:python_assign_not_recent']['acc']:.4f} "
                f"R={sc_r['s3a:python_assign_not_recent']['acc']:.4f} "
                f"F={sc_f['s3a:python_assign_not_recent']['acc']:.4f} | "
                f"lk3 P={sc_p['lk3_fresh:all_1280']['acc']:.4f} c2l3 P={sc_p['c2:lookup_3assign:A3']['acc']:.4f} | "
                f"vsA={sc_p['c2:var_shadowing:A']['acc']:.4f} liA={sc_p['c2:list_indexing:A']['acc']:.4f} "
                f"alA={sc_p['c2:alias_chain:A']['acc']:.4f} | "
                f"dWT2 bos={wt2_bos-u_wt2_bos:+.5f} raw={wt2_raw-u_wt2_raw:+.5f} | "
                f"dkl r={dkl_r:.4f} t={dkl_t:.4f} | "
                f"chat50 id={cc_res['frac_identical_tok_seq']:.2f} kl={cc_res['mean_kl_first32_full_vocab']:.4f}",
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()

    # Restore untouched weights cleanly
    restore_q_weights_any_hd(lm, orig_snap)
    verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])

    # 8. Aggregate 3-seed group means & full verdicts
    def _grp_mean(gnm: str) -> dict[str, Any]:
        al = ["chat_alone"] if gnm == "chat_alone" else [f"{gnm}_s{s}" for s in sel_seeds]
        f_means: dict[str, dict[str, float]] = {}
        for fm in ("primary", "raw", "free"):
            ks = sorted(per_arm["chat_alone"]["forms"][fm].keys())
            f_means[fm] = {k: round(float(np.mean([per_arm[a]["forms"][fm][k]["acc"] for a in al])), 5) for k in ks}
        return {
            "seeds": [] if gnm == "chat_alone" else list(sel_seeds),
            "q_heads": [] if gnm == "chat_alone" else [f"L{l}H{h}" for l, h in ARM_HEADS[gnm]],
            "n_params": per_arm[al[0]]["n_params"],
            "delta_l2_mean": round(float(np.mean([per_arm[a]["delta_l2"] for a in al])), 6),
            "d_wt2_bos_mean": round(float(np.mean([per_arm[a]["d_wt2_bos_nll"] for a in al])), 6),
            "d_wt2_bos_per_seed": [per_arm[a]["d_wt2_bos_nll"] for a in al],
            "d_wt2_raw_mean": round(float(np.mean([per_arm[a]["d_wt2_raw_nll"] for a in al])), 6),
            "d_wt2_raw_per_seed": [per_arm[a]["d_wt2_raw_nll"] for a in al],
            "dev_kl_raw_bos_mean": round(float(np.mean([per_arm[a]["dev_kl_raw_bos"] for a in al])), 6),
            "dev_kl_template_mean": round(float(np.mean([per_arm[a]["dev_kl_template"] for a in al])), 6),
            "chat_cost_50_mean": {
                "frac_identical_tok_seq": round(float(np.mean([per_arm[a]["chat_cost_50"]["frac_identical_tok_seq"] for a in al])), 5),
                "frac_identical_text": round(float(np.mean([per_arm[a]["chat_cost_50"]["frac_identical_text"] for a in al])), 5),
                "mean_kl_first32_full_vocab": round(float(np.mean([per_arm[a]["chat_cost_50"]["mean_kl_first32_full_vocab"] for a in al])), 6),
                "mean_kl_first32_top32": round(float(np.mean([per_arm[a]["chat_cost_50"]["mean_kl_first32_top32"] for a in al])), 6),
            },
            "forms_acc_mean": f_means,
        }

    grp_names = ("chat_alone",) + sel_arms
    grp = {gn: _grp_mean(gn) for gn in grp_names}

    def _verdict_pair(rep_nm: str, ctl_nm: str, fm: str, cell: str, wt2_key: str, apply_floor: bool) -> dict[str, Any]:
        rep_s = [per_arm[f"{rep_nm}_s{s}"]["forms"][fm][cell]["acc"] for s in sel_seeds]
        ctl_s = [per_arm[f"{ctl_nm}_s{s}"]["forms"][fm][cell]["acc"] for s in sel_seeds]
        gu = {f: grp["chat_alone"]["forms_acc_mean"][fm][f"c2:{f}:{'A3' if f == 'compute_inc' else 'A'}"] for f in g1_mod.GUARD_3_FAMS}
        gr = {f: grp[rep_nm]["forms_acc_mean"][fm][f"c2:{f}:{'A3' if f == 'compute_inc' else 'A'}"] for f in g1_mod.GUARD_3_FAMS}
        ou = {f: grp["chat_alone"]["forms_acc_mean"][fm][f"c2:{f}:A"] for f in g1_mod.OTHER_4_FAMS}
        orr = {f: grp[rep_nm]["forms_acc_mean"][fm][f"c2:{f}:A"] for f in g1_mod.OTHER_4_FAMS}
        return g2s1_mod.decide_g2_verdict(
            rep_s, ctl_s, grp[rep_nm][wt2_key], gu, gr, ou, orr, apply_floor_rule=apply_floor
        )

    def _all_slice_drop_audit(arm_nm: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for fm in ("primary", "raw", "free"):
            um = grp["chat_alone"]["forms_acc_mean"][fm]
            am = grp[arm_nm]["forms_acc_mean"][fm]
            c2_inf_drops = []
            c2_all_drops = []
            scope_rows = {}
            other4_a_drops = []
            for k in sorted(um.keys()):
                if k.startswith("c2:"):
                    u, r = um[k], am[k]
                    dr = round(max(0.0, u - r), 5)
                    uninf = g1_mod.is_floor_uninformative(u)
                    row = {"slice": k, "unt": u, "rep": r, "drop": dr, "delta": round(r - u, 5), "uninformative": uninf}
                    c2_all_drops.append(row)
                    if not uninf:
                        c2_inf_drops.append(row)
                    fam = k.split(":")[1]
                    if fam in g1_mod.OTHER_4_FAMS and k.endswith(":A"):
                        other4_a_drops.append(row)
                elif k.startswith("scope_"):
                    u, r = um[k], am[k]
                    scope_rows[k] = {
                        "unt": u, "rep": r, "delta": round(r - u, 5),
                        "uninformative": g1_mod.is_floor_uninformative(u),
                    }
            c2_inf_drops.sort(key=lambda z: -z["drop"])
            c2_all_drops.sort(key=lambda z: -z["drop"])
            other4_inf = [z for z in other4_a_drops if not z["uninformative"]]
            max_o4_inf = max((z["drop"] for z in other4_inf), default=0.0)
            max_o4_all = max((z["drop"] for z in other4_a_drops), default=0.0)
            out[fm] = {
                "max_other4_A_drop_informative": round(max_o4_inf, 5),
                "max_other4_A_drop_all": round(max_o4_all, 5),
                "under_half_step1_008646": bool(max_o4_inf < 0.5 * STEP1_MAX_OTHER_DROP_PRI),
                "top5_c2_drops_informative": c2_inf_drops[:5],
                "top5_c2_drops_all": c2_all_drops[:5],
                "c2_informative_gt_010": [z for z in c2_inf_drops if z["drop"] > 0.10 + 1e-12],
                "scope": scope_rows,
            }
        return out

    verdicts: dict[str, Any] = {}
    primary_bos_for_sel: dict[str, dict[str, Any]] = {}
    for rep_nm, ctl_nm in ARM_PAIRS:
        if rep_nm in sel_arms and ctl_nm in sel_arms:
            v_pri_bos = _verdict_pair(rep_nm, ctl_nm, "primary", "s3a:python_assign_not_recent", "d_wt2_bos_mean", True)
            primary_bos_for_sel[rep_nm] = v_pri_bos
            o4_inf_drop = max(
                (v["drop"] for v in v_pri_bos["other_checks"].values() if not v["uninformative"]),
                default=0.0,
            )
            verdicts[rep_nm] = {
                "control_arm": ctl_nm,
                "primary_s3a_py_nr_wt2_bos_floor_rule": v_pri_bos,
                "primary_s3a_py_nr_wt2_bos_ignore_floor": _verdict_pair(rep_nm, ctl_nm, "primary", "s3a:python_assign_not_recent", "d_wt2_bos_mean", False),
                "primary_s3a_py_nr_wt2_raw_floor_rule": _verdict_pair(rep_nm, ctl_nm, "primary", "s3a:python_assign_not_recent", "d_wt2_raw_mean", True),
                "primary_s3a_py_nr_wt2_raw_ignore_floor": _verdict_pair(rep_nm, ctl_nm, "primary", "s3a:python_assign_not_recent", "d_wt2_raw_mean", False),
                "primary_lk3_py_nr_wt2_bos_floor_rule": _verdict_pair(rep_nm, ctl_nm, "primary", "lk3_fresh:python_assign_not_recent", "d_wt2_bos_mean", True),
                "primary_c2_lookup_3assign_A3_wt2_bos_floor_rule": _verdict_pair(rep_nm, ctl_nm, "primary", "c2:lookup_3assign:A3", "d_wt2_bos_mean", True),
                "companion_raw_s3a_py_nr_wt2_bos_floor_rule": _verdict_pair(rep_nm, ctl_nm, "raw", "s3a:python_assign_not_recent", "d_wt2_bos_mean", True),
                "companion_free_s3a_py_nr_wt2_bos_floor_rule": _verdict_pair(rep_nm, ctl_nm, "free", "s3a:python_assign_not_recent", "d_wt2_bos_mean", True),
                "referee_checks_primary_wt2_bos": {
                    "lookup_bar_met": v_pri_bos["clauses"]["lookup_bar_met"],
                    "max_other4_informative_drop": round(o4_inf_drop, 5),
                    "step1_max_other4_drop": STEP1_MAX_OTHER_DROP_PRI,
                    "half_step1_bar": round(0.5 * STEP1_MAX_OTHER_DROP_PRI, 5),
                    "unguarded_drop_under_half_step1": bool(o4_inf_drop < 0.5 * STEP1_MAX_OTHER_DROP_PRI),
                    "dwt2_bos_missed": not v_pri_bos["clauses"]["wt2_ok"],
                    "label_is_partial": v_pri_bos["label"] == "PARTIAL",
                },
            }

    step3_selection = pick_better_arm_for_step3(primary_bos_for_sel) if primary_bos_for_sel else None
    all_drop_audits = {nm: _all_slice_drop_audit(nm) for nm in sel_arms}

    report = {
        "status": "OK",
        "schema_version": EVAL_SCHEMA_VERSION,
        "experiment": "GEMMA4_E2B_IT_G2_STEP2_TRAIN",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~08:20 PT) (paper agent), Phase G2 Step 2 (TRAIN ON THE CHAT MODEL)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "prior_refs": {"g1_find": "0e8bbca", "g2_step1_stack": "3283d98", "base_guarded_mix": "53050c00"},
        "fp32_readout_note": g1_mod.FP32_NOTE,
        "self_repair_note": g1_mod.SELF_REPAIR_NOTE,
        "open_book_disclaimer": g1_mod.OPEN_BOOK_NOTE,
        "wt2_bos_primary_note": WT2_BOS_NOTE,
        "referee_prediction": REFEREE_PRED,
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "startup_checks": {
            "bf16_parity_max_abs_diff": round(bf16_parity, 6),
            "step0_hook_diff": 0.0,
            "kl_self_identity": kl_self_f,
            "kl_self_n_corr": n_self,
            "layer_head_dims": {str(k): v for k, v in layer_hds.items()},
            "g1_anchors_verified_exact": True,
            "wt2_bos_anchor_verified_exact": True,
            "peak_train_vram_gb": round(peak_vram_gb, 3),
        },
        "hyperparams": {
            "steps": gp_mod.STEPS,
            "warmup": gp_mod.WARMUP,
            "lr": gp_mod.LR,
            "lr_min_ratio": 0.1,
            "weight_decay": gp_mod.WEIGHT_DECAY,
            "grad_clip": gp_mod.GRAD_CLIP,
            "grad_accum": gp_mod.GRAD_ACCUM,
            "lookup_mb": gp_mod.LOOKUP_MB,
            "kl_mb": gp_mod.KL_MB,
            "kl_top_k": gp_mod.KL_TOP_K,
            "lambda_kl": lambda_kl,
            "q_rows_only": True,
            "seeds": list(sel_seeds),
        },
        "head_selection_rationale": HEAD_SELECTION_RATIONALE,
        "arms_spec": {k: [f"L{l}H{h}" for l, h in ARM_HEADS[k]] for k in sel_arms},
        "train_mix_meta": {
            "base_mix_sha256": EXPECTED_BASE_MIX_SHA,
            "nc_mix_raw_prompts_sha256": tr_prompts_sha,
            "blend_ids_sha256": tr_blend_ids_sha,
            "n_total": 8000,
            "n_primary": 4000,
            "n_raw": 4000,
            "seed_split": SEED_G2S2_SPLIT,
            "single_tok_boundary_pass_rate": 1.0,
            "eval_overlap_count": 0,
            "max_len_primary": max(lens_pri),
            "median_len_primary": float(np.median(lens_pri)),
            "max_len_raw": max(lens_raw),
            "median_len_raw": float(np.median(lens_raw)),
            "per_group_counts": dict(sorted(per_group_counts.items())),
        },
        "kl_anchor_meta": kl_meta,
        "eval_hashes": {
            "prompt_format_spec_sha256s": spec_hashes,
            "tokenized_prompt_sha256s": prompt_hashes,
            "chat50_requests_sha256": chat50_sha,
            "chat50_tokenized_ids_sha256": chat50_ids_sha,
        },
        "delta_sha256s": delta_shas,
        "train_logs": train_logs,
        "verdicts": verdicts,
        "step3_selection": step3_selection,
        "all_slice_drop_audits": all_drop_audits,
        "group_means": grp,
        "per_arm": per_arm,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    atomic_write_json(out_path, report)
    rep_sha = sha256_file(out_path)
    print(f"\n[DONE] Saved {out_path} ({out_path.stat().st_size} B, SHA={rep_sha}) elapsed={report['elapsed_sec']:.1f}s", flush=True)
    for rep_nm, vd in verdicts.items():
        vb = vd["primary_s3a_py_nr_wt2_bos_floor_rule"]
        vr = vd["primary_s3a_py_nr_wt2_raw_floor_rule"]
        print(
            f"  SUMMARY {rep_nm}: wt2_bos={vb['label']} (s3={vb['s3_rep_per_seed']} mean={vb['s3_rep_mean']:.4f} "
            f"ctrl={vb['s3_ctrl_mean']:.4f} dWT2_bos={vb['dwt2_mean']:+.5f} missed={vb['missed_cost_bars']}) | "
            f"wt2_raw={vr['label']} (dWT2_raw={vr['dwt2_mean']:+.5f})",
            flush=True,
        )
    if step3_selection:
        print(f"  STEP3_SELECTION: {step3_selection['best_arm']} ({step3_selection['best_label']}, trigger_step3={step3_selection['trigger_step3']})", flush=True)


def parse_args() -> argparse.Namespace:
    home = Path.home()
    ap = argparse.ArgumentParser(description="Phase G2 Step 2: Train Q-row repair on google/gemma-4-E2B-it")
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", default=str(gp_mod.default_hf_hub()))
    ap.add_argument("--data-dir", default=str(gp_mod.default_data_dir()))
    ap.add_argument("--ckpt-dir", default=str(home / "systemone/saved_livesync_ckpts/gemma4_e2b_it_g2_step2"))
    ap.add_argument("--chat50-path", default=str(home / "systemone/saved_livesync_ckpts/gemma4_e2b_it_chat_cost_50_requests.json"))
    ap.add_argument(
        "--out",
        default=str(
            SCRIPT_DIR.parent
            / "v4_reasoning_unlock"
            / "exploratory_gemma4_e2b_it_g2_step2_train_report.json"
        ),
    )
    ap.add_argument("--lambda-kl", type=float, default=gp_mod.LAMBDA_KL)
    ap.add_argument("--arms", default=",".join(ARM_ORDER))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS_3))
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)
