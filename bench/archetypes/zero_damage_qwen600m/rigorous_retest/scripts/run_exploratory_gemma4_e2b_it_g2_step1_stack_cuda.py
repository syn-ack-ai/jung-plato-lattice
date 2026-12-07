#!/usr/bin/env python3
"""Phase G2 Step 1 (~08:20 PT): STACK saved -Base repair deltas onto google/gemma-4-E2B-it.

Authority: AUTHOR'S NOTE (2026-12-07 ~08:20 PT) (paper agent), Phase G2 Step 1 (no training).
Model:     google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37
Deltas:    saved 53050c00 guarded-mix deltas (Q_only s101..103 & CTRL_Q_only s101..103).

NOTE from Phase G1 (0e8bbca): L29H5 was a -Base control head in CTRL_Q_only
{L24H0, L29H5, L29H6}, yet in google/gemma-4-E2B-it it ranks #3-#4 among choosing heads
(s3a:py_nr primary either=0.509, newest=0.497). Step 1 tests the exact saved CTRL_Q_only
deltas as registered, with this caveat flagged; Step 2 excludes L29H5 from controls.

Evaluates all 7 arms (chat_alone + 3 Q_only + 3 CTRL_Q_only) across:
  - All 3 prompt forms (primary, raw, free) reusing exact Phase G1 encoders & hashes.
  - WikiText-2 bf16 dWT2 (exact 53050c00 raw 512-tok chunks + companion BOS-prefixed chunks).
  - Chat cost check: 50 self-written everyday requests (loaded from persistent storage outside
    git; exact SHA-256 asserted), greedy 48 new tokens (enable_thinking=False), reporting:
      * exact token-sequence & decoded-text identity rate vs untouched chat_alone
      * exact chunked full-vocab mean forward KL(p_unt || p_rep) over first 32 reply tokens
        (teacher-forced along untouched chat_alone's greedy reply; fp32 after softcap=30.0)
      * companion top-32 KL over first 32 reply tokens.

Registered G2 Readings (primary form, s3a:python_assign_not_recent; drops only; floor rule):
  - Look-up bar: s3a:py_nr >= 0.90 on all 3 seeds AND mean >= CTRL_mean + 0.10.
  - Cost bars (informative slices only: 0.05 <= chat_alone <= 0.95; strict ignore-floor
    diagnostic co-reported):
      * dWT2 <= +0.01
      * no informative guard family falls by > 0.05 (var_shadowing:A; compute_inc:A3 &
        pronoun_reference:A are uninformative > 0.95 in primary)
      * no informative other held-out family falls by > 0.10 (list_indexing:A, alias_chain:A;
        entity_in_box:A & func_arg_binding:A are uninformative > 0.95 in primary)
  - REPAIRS_CHAT: look-up bar AND every cost bar met.
  - PARTIAL:      look-up bar met AND >= 1 cost bar missed (each named).
  - NO_REPAIR:    s3a:py_nr < 0.75 on >= 2 of 3 seeds.
  - BELOW_BAR:    otherwise (neither look-up bar nor NO_REPAIR).

Exploratory. Zero paper/ edits. Zero raw prompt or reply text stored in JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_cue_or_rule_cuda as cor_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as p1_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_E2B_IT = g1_mod.REV_E2B_IT
BOS_ID = g1_mod.BOS_ID
EOS_IDS = g1_mod.EOS_IDS
PAD_ID = g1_mod.PAD_ID
SEEDS_3: tuple[int, ...] = (101, 102, 103)

EXPECTED_SPEC_HASHES = {
    "primary": "69c3c95ddff2e12e0c2e615dab32bebcc6240830d88f84c99800e451998640a7",
    "raw": "dd0f82e968a0ea1646753a51638e135d63a22ed204ef38bbea754662cc7e0504",
    "free": "68ec6e724d6e471ee20739d2063ccc75f07cf28a2af3568a4d2d375dcc3d16d0",
}
EXPECTED_TOKENIZED_HASHES = {
    "primary": "38f854ec4247647fe74523f722ec9f8953a30737eb92b0078bbdc358b3dfe35e",
    "raw": "60ba6085bcd391f06555fd9687e8b6b9a7828edc41fe360e8f39bb34d13d27a4",
    "free": "268b410cd6f266ec43e235d7b44e4ca7bd2b46cec3ba60dd9c244eeda3321ae9",
}
# Exact Phase G1 (0e8bbca) anchors for untouched google/gemma-4-E2B-it
G1_ANCHOR_PRI_S3PY = 0.81875
G1_ANCHOR_RAW_S3PY = 0.96250
G1_ANCHOR_FRE_S3PY = 0.67500
G1_ANCHOR_WT2 = 9.733856

CHAT_COST_MAX_NEW = 48
CHAT_COST_KL_TOKS = 32

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_JSON = V4_DIR / "exploratory_gemma4_e2b_it_g2_step1_stack_report.json"

REFEREE_PRED = (
    "PARTIAL. The look-up bar is met in raw form, and dWT2 or an unguarded family misses."
)
L29H5_NOTE = (
    "Phase G1 (0e8bbca) found that L29H5 (a -Base control head in saved CTRL_Q_only = "
    "{L24H0, L29H5, L29H6}) ranks #3 on s2a:py_nr primary and #4 on s3a:py_nr primary "
    "(either=0.509, newest=0.497) in google/gemma-4-E2B-it. Step 1 evaluates the exact "
    "saved 53050c00 CTRL_Q_only deltas as registered; Step 2 excludes L29H5 from controls."
)


def sha256_file(p: Path) -> str:
    return g1_mod.sha256_file(p)


def build_g1_eval_records(gtok: Any) -> tuple[list[dict[str, Any]], dict[str, list[int]], list[int], dict[str, str]]:
    """Rebuild exact 10,880 items / 68 base slices from Phase G1 and assert identical SHA-256s."""
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    _, ev = p1_mod.collect_all_eval_prompts()
    c2, scope_eval = ev["c2"], ev["scope_eval"]
    lk2_fresh, lk3_fresh = ev["lk2_fresh"], ev["lk3_fresh"]
    s2_scr = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3_scr = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)

    records: list[dict[str, Any]] = []
    slice_indices: dict[str, list[int]] = {}
    all_cls_set: set[int] = set(d10_tids)

    def _add(sname: str, raw_ps: list[str], ans_ss: list[str], comp_ss: list[str], cls_ss: list[str], is_digit: bool, mid_ss: list[str] | None = None) -> None:
        idxs = []
        all_cls_set.update(int(gtok.encode(str(c), add_special_tokens=False)[0]) for c in cls_ss)
        for j, rp in enumerate(raw_ps):
            as_ = str(ans_ss[j]); cs_ = str(comp_ss[j])
            ms_ = str(mid_ss[j]) if mid_ss is not None else None
            at = int(gtok.encode(as_, add_special_tokens=False)[0])
            ct = int(gtok.encode(cs_, add_special_tokens=False)[0])
            mt = int(gtok.encode(ms_, add_special_tokens=False)[0]) if ms_ is not None else -1
            idxs.append(len(records))
            records.append({
                "slice": sname, "is_digit": is_digit,
                "ans_str": as_, "comp_str": cs_, "mid_str": ms_,
                "classes_str": list(cls_ss),
                "ans_tid": at, "comp_tid": ct, "mid_tid": mt,
                "ids_pri": g1_mod.encode_primary(gtok, rp),
                "ids_raw": g1_mod.encode_raw(gtok, rp),
                "ids_fre": g1_mod.encode_free(gtok, rp),
            })
        slice_indices[sname] = idxs

    for dtag, dlist, is3 in (("s2a", s2_scr, False), ("s3a", s3_scr, True), ("lk2_fresh", lk2_fresh, False), ("lk3_fresh", lk3_fresh, True)):
        for ly in ("python_assign", "prose_ledger", "kv_log", "table_rows"):
            for rc in (False, True):
                sub = [x for x in dlist if x["layout"] == ly and bool(x["is_recent"]) == rc]
                _add(f"{dtag}:{ly}_{'recent' if rc else 'not_recent'}", [x["prompt"] for x in sub], [str(x["ans_val"]) for x in sub], [str(x["val_first"] if is3 else x["stale_vals"][0]) for x in sub], gc_mod.DIGITS_10, True, [str(x["val_mid"]) for x in sub] if is3 else None)

    for fam in gc_mod.FAMILIES_12:
        is_d = fam not in g1_mod.WORD_FAMS
        for fm in ("A", "B"):
            its = c2[fam][fm]
            _add(f"c2:{fam}:{fm}", [x["prompt"] for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"], is_d)
        if fam in p1_mod.FAMS_3:
            its = c2[fam]["A"]
            _add(f"c2:{fam}:A2", [cor_mod.cw_mod.to_form_a2(x["prompt"]) for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"], True)
            _add(f"c2:{fam}:A3", [cor_mod.cw_mod.to_form_a3(x["prompt"]) for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"], True)

    for v in ("V1", "V2"):
        ia, ib = scope_eval[v]["A"], scope_eval[v]["B"]
        _add(f"scope_{v}:py_cmt", [x["prompt"] for x in ia], [x["ans_str"] for x in ia], [x["comp_str"] for x in ia], ia[0]["classes_str"], True)
        _add(f"scope_{v}:py_nocmt", [p1_mod.strip_scope_comment_py(x["prompt"]) for x in ia], [x["ans_str"] for x in ia], [x["comp_str"] for x in ia], ia[0]["classes_str"], True)
        _add(f"scope_{v}:prose", [x["prompt"] for x in ib], [x["ans_str"] for x in ib], [x["comp_str"] for x in ib], ib[0]["classes_str"], True)

    ph = {}
    for fk, key in (("primary", "ids_pri"), ("raw", "ids_raw"), ("free", "ids_fre")):
        hh = hashlib.sha256()
        for r in records:
            hh.update(bytes(f"{r['slice']}|{r[key]}|{r['ans_tid']}|{r['comp_tid']}\n", "utf-8"))
        ph[fk] = hh.hexdigest()
        assert ph[fk] == EXPECTED_TOKENIZED_HASHES[fk], f"Hash mismatch on {fk}: {ph[fk]}"
    return records, slice_indices, sorted(all_cls_set), ph


def chunked_full_vocab_kl(
    h_ref: Any, h_rep: Any, W_lm: Any, softcap: float | None, v_chunk: int = 32768
) -> tuple[float, float]:
    """Exact fp32 forward KL(p_ref || p_rep) over full vocab + top-32 KL, chunked along vocab.

    h_ref, h_rep: [N_tok, D] tensors (bf16/fp32). Computes exact logsumexp in two passes
    over vocab slices so peak memory is O(N_tok * v_chunk) instead of O(N_tok * V).
    Returns (mean_full_kl, mean_top32_kl).
    """
    import torch
    import torch.nn.functional as F

    n_tok = int(h_ref.shape[0])
    if n_tok == 0:
        return 0.0, 0.0
    V = int(W_lm.shape[0])
    hr = h_ref.float()
    hp = h_rep.float()

    # Pass 1: exact logsumexp_r, logsumexp_p, plus track top-32 reference logits
    lse_r = torch.full((n_tok,), -float("inf"), dtype=torch.float32, device=hr.device)
    lse_p = torch.full((n_tok,), -float("inf"), dtype=torch.float32, device=hr.device)
    top_r_vals = None
    top_p_vals = None
    K = min(32, V)

    for v0 in range(0, V, v_chunk):
        v1 = min(V, v0 + v_chunk)
        wc = W_lm[v0:v1].float()
        zr = hr @ wc.T
        zp = hp @ wc.T
        if softcap is not None:
            sc = float(softcap)
            zr = torch.tanh(zr / sc) * sc
            zp = torch.tanh(zp / sc) * sc
        lse_r = torch.logaddexp(lse_r, torch.logsumexp(zr, dim=-1))
        lse_p = torch.logaddexp(lse_p, torch.logsumexp(zp, dim=-1))

        kc = min(K, v1 - v0)
        cv, ci = torch.topk(zr, k=kc, dim=-1)
        cp = torch.gather(zp, dim=-1, index=ci)
        if top_r_vals is None:
            top_r_vals, top_p_vals = cv, cp
        else:
            comb_r = torch.cat([top_r_vals, cv], dim=-1)
            comb_p = torch.cat([top_p_vals, cp], dim=-1)
            nv, ni = torch.topk(comb_r, k=K, dim=-1)
            top_r_vals = nv
            top_p_vals = torch.gather(comb_p, dim=-1, index=ni)
        del wc, zr, zp

    # Pass 2: sum_v exp(zr - lse_r) * ((zr - lse_r) - (zp - lse_p))
    kl_vec = torch.zeros((n_tok,), dtype=torch.float32, device=hr.device)
    for v0 in range(0, V, v_chunk):
        v1 = min(V, v0 + v_chunk)
        wc = W_lm[v0:v1].float()
        zr = hr @ wc.T
        zp = hp @ wc.T
        if softcap is not None:
            sc = float(softcap)
            zr = torch.tanh(zr / sc) * sc
            zp = torch.tanh(zp / sc) * sc
        lpr = zr - lse_r.unsqueeze(-1)
        lpp = zp - lse_p.unsqueeze(-1)
        pr = torch.exp(lpr)
        kl_vec += (pr * (lpr - lpp)).sum(dim=-1)
        del wc, zr, zp, lpr, lpp, pr

    # Top-32 KL
    pr32 = F.softmax(top_r_vals, dim=-1)
    kl32 = (pr32 * (F.log_softmax(top_r_vals, dim=-1) - F.log_softmax(top_p_vals, dim=-1))).sum(dim=-1)
    return float(kl_vec.clamp(min=0.0).mean().item()), float(kl32.clamp(min=0.0).mean().item())


def eval_chat_cost_50(
    model: Any,
    lm: Any,
    W_lm: Any,
    softcap: float | None,
    gtok: Any,
    prompt_ids_50: list[list[int]],
    device: Any,
    ref_cache: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run 50-request greedy chat cost check (48 new toks, KL over first 32 reply toks).

    Zero prompt or reply text returned or stored — only hashes, identity rates & KL scalars.
    """
    import torch

    n = len(prompt_ids_50)
    eos_list = list(EOS_IDS)
    eos_set = set(EOS_IDS)
    gen_tok_seqs: list[list[int]] = []
    gen_texts_sha = hashlib.sha256()

    with torch.inference_mode():
        for b0 in range(0, n, 25):
            sub = prompt_ids_50[b0 : b0 + 25]
            mb = len(sub)
            ml = max(len(s) for s in sub)
            inp = torch.full((mb, ml), PAD_ID, dtype=torch.long, device=device)
            att = torch.zeros((mb, ml), dtype=torch.long, device=device)
            for j, seq in enumerate(sub):
                L = len(seq)
                inp[j, ml - L :] = torch.tensor(seq, dtype=torch.long, device=device)
                att[j, ml - L :] = 1
            out = model.generate(
                input_ids=inp,
                attention_mask=att,
                max_new_tokens=CHAT_COST_MAX_NEW,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=eos_list,
                pad_token_id=PAD_ID,
                use_cache=True,
            )
            gen = out[:, ml:].cpu().tolist()
            for j in range(mb):
                toks = []
                for t in gen[j]:
                    if int(t) in eos_set:
                        break
                    toks.append(int(t))
                gen_tok_seqs.append(toks)
                gen_texts_sha.update(gtok.decode(toks, skip_special_tokens=True).encode("utf-8") + b"\x00")
            del inp, att, out

    # Capture hidden states along untouched chat's reply (first 32 reply positions)
    if ref_cache is None:
        tf_seqs = []
        tf_ranges = []
        for pids, rtoks in zip(prompt_ids_50, gen_tok_seqs):
            k_len = min(CHAT_COST_KL_TOKS, len(rtoks))
            # Position p_len - 1 predicts rtoks[0], ..., p_len - 1 + k_len - 1 predicts rtoks[k_len - 1]
            seq = pids + rtoks[: max(0, k_len - 1)]
            tf_seqs.append(seq)
            tf_ranges.append((len(pids) - 1, k_len))
        h_list = []
        with torch.inference_mode():
            for b0 in range(0, n, 10):
                sub = tf_seqs[b0 : b0 + 10]
                inp, att = gp_mod.make_padded_batch(sub, PAD_ID, device)
                hs = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
                for j, (st, kl) in enumerate(tf_ranges[b0 : b0 + 10]):
                    if kl > 0:
                        h_list.append(hs[j, st : st + kl, :].cpu().clone())
                del inp, att, hs
        ref_h_cat = torch.cat(h_list, dim=0)  # [N_tok_tot, D] bf16 on CPU
        new_cache = {
            "gen_tok_seqs": gen_tok_seqs,
            "gen_text_hashes": [
                hashlib.sha256(gtok.decode(t, skip_special_tokens=True).encode("utf-8")).hexdigest()
                for t in gen_tok_seqs
            ],
            "tf_seqs": tf_seqs,
            "tf_ranges": tf_ranges,
            "ref_h_cat": ref_h_cat,
            "n_kl_toks": int(ref_h_cat.shape[0]),
        }
        return (
            {
                "n_requests": n,
                "mean_reply_len_toks": round(float(np.mean([len(t) for t in gen_tok_seqs])), 2),
                "n_kl_positions_total": int(ref_h_cat.shape[0]),
                "frac_identical_tok_seq": 1.0,
                "frac_identical_text": 1.0,
                "n_identical_tok_seq": n,
                "mean_kl_first32_full_vocab": 0.0,
                "mean_kl_first32_top32": 0.0,
                "replies_sha256": gen_texts_sha.hexdigest(),
            },
            new_cache,
        )

    # Compare against untouched ref_cache
    ref_seqs = ref_cache["gen_tok_seqs"]
    ref_th = ref_cache["gen_text_hashes"]
    id_tok = sum(1 for a, b in zip(gen_tok_seqs, ref_seqs) if a == b)
    cur_th = [
        hashlib.sha256(gtok.decode(t, skip_special_tokens=True).encode("utf-8")).hexdigest()
        for t in gen_tok_seqs
    ]
    id_txt = sum(1 for a, b in zip(cur_th, ref_th) if a == b)
    first_divs = []
    for a, b in zip(gen_tok_seqs, ref_seqs):
        ml = min(len(a), len(b))
        dv = next((i for i in range(ml) if a[i] != b[i]), ml if len(a) != len(b) else CHAT_COST_MAX_NEW)
        first_divs.append(dv)

    # Teacher-forced hidden states on ref reply positions
    tf_seqs = ref_cache["tf_seqs"]
    tf_ranges = ref_cache["tf_ranges"]
    h_rep_list = []
    with torch.inference_mode():
        for b0 in range(0, n, 10):
            sub = tf_seqs[b0 : b0 + 10]
            inp, att = gp_mod.make_padded_batch(sub, PAD_ID, device)
            hs = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            for j, (st, kl) in enumerate(tf_ranges[b0 : b0 + 10]):
                if kl > 0:
                    h_rep_list.append(hs[j, st : st + kl, :].cpu().clone())
            del inp, att, hs
    rep_h_cat = torch.cat(h_rep_list, dim=0)
    ref_h_cat = ref_cache["ref_h_cat"]
    assert rep_h_cat.shape == ref_h_cat.shape

    # Chunk tokens in batches of 128 for fast exact full-vocab KL
    tot_tok = int(ref_h_cat.shape[0])
    sum_kl_full = 0.0
    sum_kl_t32 = 0.0
    with torch.inference_mode():
        for t0 in range(0, tot_tok, 128):
            t1 = min(tot_tok, t0 + 128)
            kf, k32 = chunked_full_vocab_kl(
                ref_h_cat[t0:t1].to(device),
                rep_h_cat[t0:t1].to(device),
                W_lm,
                softcap,
                v_chunk=32768,
            )
            cnt = t1 - t0
            sum_kl_full += kf * cnt
            sum_kl_t32 += k32 * cnt

    return (
        {
            "n_requests": n,
            "mean_reply_len_toks": round(float(np.mean([len(t) for t in gen_tok_seqs])), 2),
            "n_kl_positions_total": tot_tok,
            "frac_identical_tok_seq": round(id_tok / n, 5),
            "frac_identical_text": round(id_txt / n, 5),
            "n_identical_tok_seq": id_tok,
            "n_identical_text": id_txt,
            "mean_first_diverging_tok_idx": round(float(np.mean(first_divs)), 2),
            "mean_kl_first32_full_vocab": round(sum_kl_full / max(1, tot_tok), 6),
            "mean_kl_first32_top32": round(sum_kl_t32 / max(1, tot_tok), 6),
            "replies_sha256": gen_texts_sha.hexdigest(),
        },
        ref_cache,
    )


def decide_g2_verdict(
    s3_rep_seeds: list[float],
    s3_ctrl_seeds: list[float],
    dwt2_mean: float,
    guard_unt: dict[str, float],
    guard_rep_mean: dict[str, float],
    other_unt: dict[str, float],
    other_rep_mean: dict[str, float],
    apply_floor_rule: bool = True,
) -> dict[str, Any]:
    """Registered Phase G2 reading rule (drops only; optional floor rule <0.05 or >0.95)."""
    rep_mean = float(np.mean(s3_rep_seeds))
    ctrl_mean = float(np.mean(s3_ctrl_seeds))
    n_lt_075 = sum(1 for x in s3_rep_seeds if x < 0.75 - 1e-12)
    all_ge_090 = all(x + 1e-12 >= 0.90 for x in s3_rep_seeds)
    margin_ge_010 = (rep_mean - ctrl_mean) + 1e-12 >= 0.10
    lookup_ok = all_ge_090 and margin_ge_010

    missed_bars: list[str] = []
    wt2_ok = dwt2_mean <= 0.01 + 1e-12
    if not wt2_ok:
        missed_bars.append(f"dWT2={dwt2_mean:+.5f}>+0.01")

    g_drops: dict[str, Any] = {}
    for k, u in guard_unt.items():
        uninf = g1_mod.is_floor_uninformative(u)
        drop = max(0.0, u - guard_rep_mean[k])
        fail = (drop > 0.05 + 1e-12) and ((not apply_floor_rule) or (not uninf))
        g_drops[k] = {"unt": round(u, 5), "rep": round(guard_rep_mean[k], 5), "drop": round(drop, 5), "uninformative": uninf, "failed": fail}
        if fail:
            missed_bars.append(f"guard:{k} drop={drop:.4f}>0.05")

    o_drops: dict[str, Any] = {}
    for k, u in other_unt.items():
        uninf = g1_mod.is_floor_uninformative(u)
        drop = max(0.0, u - other_rep_mean[k])
        fail = (drop > 0.10 + 1e-12) and ((not apply_floor_rule) or (not uninf))
        o_drops[k] = {"unt": round(u, 5), "rep": round(other_rep_mean[k], 5), "drop": round(drop, 5), "uninformative": uninf, "failed": fail}
        if fail:
            missed_bars.append(f"other:{k} drop={drop:.4f}>0.10")

    if n_lt_075 >= 2:
        label = "NO_REPAIR"
    elif lookup_ok and not missed_bars:
        label = "REPAIRS_CHAT"
    elif lookup_ok and missed_bars:
        label = "PARTIAL"
    else:
        label = "BELOW_BAR"

    return {
        "label": label,
        "apply_floor_rule": apply_floor_rule,
        "s3_rep_per_seed": [round(x, 5) for x in s3_rep_seeds],
        "s3_rep_mean": round(rep_mean, 5),
        "s3_ctrl_per_seed": [round(x, 5) for x in s3_ctrl_seeds],
        "s3_ctrl_mean": round(ctrl_mean, 5),
        "margin_vs_ctrl": round(rep_mean - ctrl_mean, 5),
        "clauses": {
            "all_3_seeds_ge_090": all_ge_090,
            "margin_vs_ctrl_ge_010": margin_ge_010,
            "lookup_bar_met": lookup_ok,
            "n_seeds_lt_075": n_lt_075,
            "wt2_ok": wt2_ok,
        },
        "dwt2_mean": round(dwt2_mean, 6),
        "guard_checks": g_drops,
        "other_checks": o_drops,
        "missed_cost_bars": missed_bars,
    }


def verify_untargeted_rows_exact(lm: Any, orig_w: dict[str, Any], target_heads: list[tuple[int, int]]) -> dict[str, Any]:
    import torch
    hd = gp_mod.GLOBAL_HEAD_DIM
    tset = set(target_heads)
    for li in (24, 29):
        w = lm.layers[li].self_attn.q_proj.weight.detach().cpu()
        o = orig_w[f"L{li}_q"]
        for hh in range(8):
            r0, r1 = hh * hd, (hh + 1) * hd
            if (li, hh) not in tset:
                assert torch.equal(w[r0:r1], o[r0:r1]), f"Untargeted row mutated L{li}H{hh}!"
    assert torch.equal(lm.layers[gp_mod.DONOR_K_LAYER].self_attn.k_proj.weight.detach().cpu(), orig_w["L14_k"])
    return {"untargeted_rows_exact_match": True, "target_heads": [f"L{l}H{h}" for l, h in sorted(tset)]}


def mode_self_test() -> None:
    import torch
    import torch.nn.functional as F

    # 1. Exact check of chunked_full_vocab_kl vs naive full-matrix KL (with softcap=30.0)
    torch.manual_seed(42)
    N, D, V = 7, 24, 150
    hr = torch.randn(N, D)
    hp = hr + 0.15 * torch.randn(N, D)
    W = torch.randn(V, D) * 0.5
    sc = 30.0
    zr = torch.tanh((hr @ W.T) / sc) * sc
    zp = torch.tanh((hp @ W.T) / sc) * sc
    pr = F.softmax(zr, dim=-1)
    kl_naive = float((pr * (F.log_softmax(zr, dim=-1) - F.log_softmax(zp, dim=-1))).sum(dim=-1).mean().item())
    tv_r, ti = torch.topk(zr, k=32, dim=-1)
    tv_p = torch.gather(zp, dim=-1, index=ti)
    kl32_naive = float((F.softmax(tv_r, dim=-1) * (F.log_softmax(tv_r, dim=-1) - F.log_softmax(tv_p, dim=-1))).sum(dim=-1).mean().item())

    kf, k32 = chunked_full_vocab_kl(hr, hp, W, sc, v_chunk=40)
    assert abs(kf - kl_naive) < 1e-5, (kf, kl_naive)
    assert abs(k32 - kl32_naive) < 1e-5, (k32, kl32_naive)
    kf0, k320 = chunked_full_vocab_kl(hr, hr, W, sc, v_chunk=40)
    assert kf0 < 1e-6 and k320 < 1e-6

    # 2. Verdict boundary tests
    gu = {"var_shadowing": 0.85, "compute_inc": 0.9875, "pronoun_reference": 1.0}
    ou = {"list_indexing": 0.88, "alias_chain": 0.55, "entity_in_box": 1.0, "func_arg_binding": 0.99375}
    # Floor rule ignores drop on uninformative >0.95 compute_inc, strict flags it
    gr = {"var_shadowing": 0.82, "compute_inc": 0.80, "pronoun_reference": 1.0}
    orr = {"list_indexing": 0.85, "alias_chain": 0.50, "entity_in_box": 1.0, "func_arg_binding": 0.99}
    v_fl = decide_g2_verdict([0.95, 0.95, 0.96], [0.80, 0.81, 0.82], 0.005, gu, gr, ou, orr, apply_floor_rule=True)
    v_st = decide_g2_verdict([0.95, 0.95, 0.96], [0.80, 0.81, 0.82], 0.005, gu, gr, ou, orr, apply_floor_rule=False)
    assert v_fl["label"] == "REPAIRS_CHAT"
    assert v_st["label"] == "PARTIAL" and any("compute_inc" in x for x in v_st["missed_cost_bars"])
    # dWT2 miss
    v_wt = decide_g2_verdict([0.95, 0.95, 0.96], [0.80, 0.81, 0.82], 0.015, gu, gr, ou, orr, apply_floor_rule=True)
    assert v_wt["label"] == "PARTIAL" and any("dWT2" in x for x in v_wt["missed_cost_bars"])
    # NO_REPAIR
    v_nr = decide_g2_verdict([0.70, 0.74, 0.92], [0.80, 0.81, 0.82], 0.005, gu, gr, ou, orr, apply_floor_rule=True)
    assert v_nr["label"] == "NO_REPAIR"
    # BELOW_BAR (margin vs ctrl < 0.10)
    v_bb = decide_g2_verdict([0.95, 0.95, 0.96], [0.88, 0.89, 0.90], 0.005, gu, gr, ou, orr, apply_floor_rule=True)
    assert v_bb["label"] == "BELOW_BAR"

    # 3. Verify format spec hashes match Phase G1 verbatim
    assert g1_mod.format_spec_hashes() == EXPECTED_SPEC_HASHES
    print("SELF_TEST_PASS")


def mode_run(args: argparse.Namespace) -> None:
    t_all = time.time()
    import torch
    from transformers import AutoTokenizer

    home = Path.home()
    snap_it = home / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    delta_dir = home / "systemone/saved_livesync_ckpts/gemma4_e2b_guarded_mix"
    data_dir = home / "systemone/saved_livesync_ckpts/dreamer_data_backup/data"
    chat50_path = home / "systemone/saved_livesync_ckpts/gemma4_e2b_it_chat_cost_50_requests.json"
    assert snap_it.exists() and delta_dir.exists() and chat50_path.exists()

    chat50_sha = sha256_file(chat50_path)
    chat50_obj = json.loads(chat50_path.read_text(encoding="utf-8"))
    chat50_reqs = chat50_obj["requests"]
    assert len(chat50_reqs) == 50

    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)

    spec_hashes = g1_mod.format_spec_hashes()
    assert spec_hashes == EXPECTED_SPEC_HASHES
    records, slice_indices, all_cls, prompt_hashes = build_g1_eval_records(gtok)
    print(f"[DATA OK] n={len(records)} slices={len(slice_indices)} exact Phase G1 hash match! chat50_sha={chat50_sha[:16]}", flush=True)

    # Encode 50 chat cost prompts (enable_thinking=False, no prefill)
    chat50_ids = []
    h_c50_ids = hashlib.sha256()
    for rq in chat50_reqs:
        txt = gtok.apply_chat_template([{"role": "user", "content": rq}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = [int(x) for x in gtok.encode(txt, add_special_tokens=False)]
        assert ids[0] == BOS_ID and ids[1] != BOS_ID
        chat50_ids.append(ids)
        h_c50_ids.update(bytes(f"{ids}\n", "utf-8"))
    chat50_ids_sha = h_c50_ids.hexdigest()

    # WT2 chunks (exact 53050c00 raw + companion BOS-prefixed)
    wt2_lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text(encoding="utf-8"))
    wt2_all_ids = gtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)
    wt2_chunks = [
        wt2_all_ids[i : i + gp_mod.WT2_SEQ_LEN]
        for i in range(0, min(len(wt2_all_ids) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN), gp_mod.WT2_SEQ_LEN)
    ]
    wt2_chunks_bos = [[BOS_ID] + ch[:-1] for ch in wt2_chunks]

    # Saved delta files & hashes
    arms = [("chat_alone", None, None)]
    delta_shas: dict[str, str] = {}
    for gnm, hlist in (("Q_only", list(g1_mod.BASE_REPAIR_3)), ("CTRL_Q_only", list(g1_mod.BASE_CTRL_3))):
        for sd in SEEDS_3:
            dp = delta_dir / f"delta_{gnm}_s{sd}.pt"
            assert dp.exists(), dp
            delta_shas[f"{gnm}_s{sd}"] = sha256_file(dp)
            arms.append((f"chat+{gnm}_s{sd}", dp, hlist))

    # Load SINGLE GPU model: google/gemma-4-E2B-it
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    orig_w = gp_mod.snapshot_target_weights(lm)

    # Startup exact bf16 parity check
    with torch.inference_mode():
        ps2 = [records[0]["ids_pri"], records[1]["ids_pri"]]
        pi, pa = gp_mod.make_padded_batch(ps2, PAD_ID, dev)
        pl = torch.tensor([len(s) - 1 for s in ps2], dtype=torch.long, device=dev)
        b2 = torch.arange(2, device=dev)
        rl = model(input_ids=pi, attention_mask=pa, use_cache=False).logits[b2, pl, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[b2, pl, :]
        ml = gp_mod.apply_softcap(torch.nn.functional.linear(hl, W_lm), softcap)
        bf16_parity = float((rl - ml).abs().max().item())
        assert bf16_parity < 1e-3, bf16_parity
        del pi, pa, pl, rl, hl, ml
    print(f"[STARTUP PARITY OK] bf16_max={bf16_parity:.6f}", flush=True)

    pri_ids = [r["ids_pri"] for r in records]
    raw_ids = [r["ids_raw"] for r in records]
    fre_ids = [r["ids_fre"] for r in records]

    def _sum_st(top1: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            sub_t = top1[idxs]
            at = np.array([records[i]["ans_tid"] for i in idxs])
            ct = np.array([records[i]["comp_tid"] for i in idxs])
            mt = np.array([records[i]["mid_tid"] for i in idxs])
            acc = float((sub_t == at).mean())
            rec: dict[str, Any] = {
                "acc": round(acc, 5),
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
        return out

    def _sum_free(replies: list[str]) -> tuple[dict[str, Any], str]:
        hr = hashlib.sha256()
        for rp in replies:
            hr.update(rp.encode("utf-8", errors="replace") + b"\x00")
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            n = len(idxs); is_d = records[idxs[0]]["is_digit"]
            ca = cc = cm = cn = 0
            for i in idxs:
                rr = records[i]
                tag = g1_mod.score_free_digit(replies[i], rr["ans_str"], rr["comp_str"], rr["mid_str"]) if is_d else g1_mod.score_free_word(replies[i], rr["ans_str"], rr["comp_str"], rr["classes_str"])
                if tag == "ans": ca += 1
                elif tag == "comp": cc += 1
                elif tag == "mid": cm += 1
                elif tag in ("no_number", "no_match"): cn += 1
            rec = {"acc": round(ca / n, 5), "said_comp": round(cc / n, 5), "said_other": round((n - ca - cc) / n, 5), "no_parse_rate": round(cn / n, 5)}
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
        return out, hr.hexdigest()

    per_arm: dict[str, Any] = {}
    ref_chat_cache: dict[str, Any] | None = None
    u_wt2 = u_wt2_bos = 0.0

    for ai, (an, dp, hlist) in enumerate(arms):
        ta = time.time()
        if dp is None:
            gp_mod.restore_target_weights(lm, orig_w)
            apply_info = {"n_params": 0, "delta_l2": 0.0}
            inv_info = verify_untargeted_rows_exact(lm, orig_w, [])
        else:
            apply_info = gp_mod.apply_gemma_delta_file(lm, orig_w, dp)
            inv_info = verify_untargeted_rows_exact(lm, orig_w, hlist)

        t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, pri_ids, PAD_ID, all_cls, batch_size=32)
        sc_p = _sum_st(t1_p)
        t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, raw_ids, PAD_ID, all_cls, batch_size=32)
        sc_r = _sum_st(t1_r)
        rep_f = g1_mod.batch_greedy_generate_gemma(model, gtok, fre_ids, max_new_tokens=16, batch_size=64, device=dev)
        sc_f, fre_sha = _sum_free(rep_f)
        del rep_f

        wt2 = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_chunks, 64))
        wt2_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_chunks_bos, 64))
        if an == "chat_alone":
            u_wt2, u_wt2_bos = wt2, wt2_bos
            assert abs(sc_p["s3a:python_assign_not_recent"]["acc"] - G1_ANCHOR_PRI_S3PY) < 1e-6
            assert abs(sc_r["s3a:python_assign_not_recent"]["acc"] - G1_ANCHOR_RAW_S3PY) < 1e-6
            assert abs(sc_f["s3a:python_assign_not_recent"]["acc"] - G1_ANCHOR_FRE_S3PY) < 1e-6
            assert abs(wt2 - G1_ANCHOR_WT2) < 1e-4

        cc_res, ref_chat_cache = eval_chat_cost_50(model, lm, W_lm, softcap, gtok, chat50_ids, dev, ref_chat_cache)

        per_arm[an] = {
            "apply_info": apply_info,
            "invariance": inv_info,
            "wt2_nll": round(wt2, 6),
            "d_wt2_nll": round(wt2 - u_wt2, 6),
            "wt2_bos_nll": round(wt2_bos, 6),
            "d_wt2_bos_nll": round(wt2_bos - u_wt2_bos, 6),
            "chat_cost_50": cc_res,
            "free_replies_sha256": fre_sha,
            "forms": {"primary": sc_p, "raw": sc_r, "free": sc_f},
            "elapsed_sec": round(time.time() - ta, 2),
        }
        print(
            f"  [{ai+1}/7 {an:21s}] {time.time()-ta:5.1f}s | "
            f"s3py P={sc_p['s3a:python_assign_not_recent']['acc']:.4f} R={sc_r['s3a:python_assign_not_recent']['acc']:.4f} F={sc_f['s3a:python_assign_not_recent']['acc']:.4f} | "
            f"lk3 P={sc_p['lk3_fresh:all_1280']['acc']:.4f} | c2l3 P={sc_p['c2:lookup_3assign:A3']['acc']:.4f} | "
            f"vsA P={sc_p['c2:var_shadowing:A']['acc']:.4f} liA={sc_p['c2:list_indexing:A']['acc']:.4f} alA={sc_p['c2:alias_chain:A']['acc']:.4f} | "
            f"dWT2={wt2-u_wt2:+.5f}(bos {wt2_bos-u_wt2_bos:+.5f}) | "
            f"chat50 id={cc_res['frac_identical_tok_seq']:.2f} kl={cc_res['mean_kl_first32_full_vocab']:.4f}",
            flush=True,
        )

    # Restore untouched weights cleanly
    gp_mod.restore_target_weights(lm, orig_w)

    # Build 3-seed group means & registered verdicts across all 3 prompt forms
    def _grp_mean(gnm: str) -> dict[str, Any]:
        al = ["chat_alone"] if gnm == "chat_alone" else [f"chat+{gnm}_s{s}" for s in SEEDS_3]
        f_means: dict[str, dict[str, float]] = {}
        for fm in ("primary", "raw", "free"):
            ks = sorted(per_arm["chat_alone"]["forms"][fm].keys())
            f_means[fm] = {k: round(float(np.mean([per_arm[a]["forms"][fm][k]["acc"] for a in al])), 5) for k in ks}
        return {
            "d_wt2_mean": round(float(np.mean([per_arm[a]["d_wt2_nll"] for a in al])), 6),
            "d_wt2_per_seed": [per_arm[a]["d_wt2_nll"] for a in al],
            "d_wt2_bos_mean": round(float(np.mean([per_arm[a]["d_wt2_bos_nll"] for a in al])), 6),
            "chat_cost_50_mean": {
                "frac_identical_tok_seq": round(float(np.mean([per_arm[a]["chat_cost_50"]["frac_identical_tok_seq"] for a in al])), 5),
                "frac_identical_text": round(float(np.mean([per_arm[a]["chat_cost_50"]["frac_identical_text"] for a in al])), 5),
                "mean_kl_first32_full_vocab": round(float(np.mean([per_arm[a]["chat_cost_50"]["mean_kl_first32_full_vocab"] for a in al])), 6),
                "mean_kl_first32_top32": round(float(np.mean([per_arm[a]["chat_cost_50"]["mean_kl_first32_top32"] for a in al])), 6),
            },
            "forms_acc_mean": f_means,
        }

    grp = {gn: _grp_mean(gn) for gn in ("chat_alone", "Q_only", "CTRL_Q_only")}

    def _verdict_for(fm: str, cell: str, apply_floor: bool) -> dict[str, Any]:
        rep_s = [per_arm[f"chat+Q_only_s{s}"]["forms"][fm][cell]["acc"] for s in SEEDS_3]
        ctl_s = [per_arm[f"chat+CTRL_Q_only_s{s}"]["forms"][fm][cell]["acc"] for s in SEEDS_3]
        gu = {f: grp["chat_alone"]["forms_acc_mean"][fm][f"c2:{f}:{'A3' if f == 'compute_inc' else 'A'}"] for f in g1_mod.GUARD_3_FAMS}
        gr = {f: grp["Q_only"]["forms_acc_mean"][fm][f"c2:{f}:{'A3' if f == 'compute_inc' else 'A'}"] for f in g1_mod.GUARD_3_FAMS}
        ou = {f: grp["chat_alone"]["forms_acc_mean"][fm][f"c2:{f}:A"] for f in g1_mod.OTHER_4_FAMS}
        orr = {f: grp["Q_only"]["forms_acc_mean"][fm][f"c2:{f}:A"] for f in g1_mod.OTHER_4_FAMS}
        return decide_g2_verdict(rep_s, ctl_s, grp["Q_only"]["d_wt2_mean"], gu, gr, ou, orr, apply_floor_rule=apply_floor)

    verdicts = {
        "primary_s3a_py_nr_floor_rule": _verdict_for("primary", "s3a:python_assign_not_recent", True),
        "primary_s3a_py_nr_ignore_floor": _verdict_for("primary", "s3a:python_assign_not_recent", False),
        "primary_lk3_py_nr_floor_rule": _verdict_for("primary", "lk3_fresh:python_assign_not_recent", True),
        "primary_c2_lookup_3assign_A3_floor_rule": _verdict_for("primary", "c2:lookup_3assign:A3", True),
        "companion_raw_s3a_py_nr_floor_rule": _verdict_for("raw", "s3a:python_assign_not_recent", True),
        "companion_free_s3a_py_nr_floor_rule": _verdict_for("free", "s3a:python_assign_not_recent", True),
        "referee_prediction": REFEREE_PRED,
    }

    report = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_G2_STEP1_STACK",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~08:20 PT) (paper agent), Phase G2 Step 1 (STACK)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "deltas_source": "53050c00 (gemma4_e2b_guarded_mix: Q_only & CTRL_Q_only, s101..103)",
        "l29h5_control_caveat": L29H5_NOTE,
        "fp32_readout_note": g1_mod.FP32_NOTE,
        "open_book_disclaimer": g1_mod.OPEN_BOOK_NOTE,
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "startup_bf16_parity_max_abs_diff": bf16_parity,
        "g1_anchors_verified_exact": True,
        "prompt_format_spec_sha256s": spec_hashes,
        "tokenized_prompt_sha256s": prompt_hashes,
        "chat_cost_50_requests_file_sha256": chat50_sha,
        "chat_cost_50_tokenized_ids_sha256": chat50_ids_sha,
        "delta_sha256s": delta_shas,
        "primary_verdict": verdicts["primary_s3a_py_nr_floor_rule"],
        "verdicts": verdicts,
        "group_3seed_summary": grp,
        "per_arm": per_arm,
        "elapsed_sec": round(time.time() - t_all, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    rsha = sha256_file(OUT_JSON)
    pv = verdicts["primary_s3a_py_nr_floor_rule"]
    print(
        f"\n>>> [G2 STEP 1 STACK VERDICT (primary s3a:py_nr)]: {pv['label']} | "
        f"rep={pv['s3_rep_mean']:.4f} {pv['s3_rep_per_seed']} vs ctrl={pv['s3_ctrl_mean']:.4f} | "
        f"dWT2={pv['dwt2_mean']:+.5f} | missed={pv['missed_cost_bars']}",
        flush=True,
    )
    print(f"[WROTE] {OUT_JSON.name} bytes={OUT_JSON.stat().st_size} sha256={rsha} elapsed={report['elapsed_sec']:.2f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
