#!/usr/bin/env python3
"""
Exploratory Item 167 — R1c: Pre-Value Token CKA, Running-Value Probes, and Logit Lens on T1c
(ZERO Training; Referee Note 2026-12-02 20:25 PT Points 2 & 3).

STATUS: EXPLORATORY_UNREGISTERED (NO training; pre-committed BEFORE running; base models ONLY:
`google/gemma-4-E4B` and `google/gemma-4-31B`, `bf16`, native single BOS, exact B=1 unpadded;
ZERO task text or activations in git — numeric matrices, curves, counts, and SHA-256 hashes only).

Context (Referee Note 2026-12-02 20:25 PT Points 2 & 3):
  - Prior R1 (`exploratory_item167_t1c_r1_student_probe_cka_report.json`, SHA-256 `9e67c9c43bb6...`)
    scored the STEP-END token (last token of the written value), where the value is already in the
    input. Both the R1 probe results and the R1 CKA matrices are therefore labelled:
      "reads the written value; not a test of computation".
  - R1c repeats R1 at the PRE-VALUE token (strictly computed steps: 2nd statement onward of each
    chain, asserted `chain_step_idx >= 1`), reporting:
      (a) Linear CKA: band (`E4B L14..L19` vs `31B L29..L33`) and depth grid (`30/50/70/85%`),
      (b) Running-value linear probes (5-fold problem-grouped CV, float64 Ridge) + permuted control,
      (c) Logit lens: share of steps where the correct value's first token is the top-1 prediction,
          per layer, both models,
      (d) 12-band (12 x 32 = 384 PCs) quiet-vs-loud PCA readout at `eq_tok` (Author's Reply
          2026-12-03 11:56 PT; zero additional forward passes; PCA & whitening fit strictly on
          train rows only): per-band fast-state (current step value) & slow-context (chain
          membership) ridge probes on raw and whitened states, variance shares, chance levels,
          and pre-committed referee reading evaluation.

CRITICAL GEMMA-4 TOKENIZER AUDIT (verified on all 3,952 fit + 8,636 test computed steps before running):
  Gemma-4 SentencePiece tokenizes `" = -10."` as `[' =', ' -', '1', '0', '.']`, whereas `" = 10."`
  is tokenized as `[' =', ' ', '1', '0', '.']`. Consequently:
    - At `pv_char_tok` = `digit_toks[0] - 1` (the literal token before the value's first char token),
      the current input token is `' ='` whenever `val < 0` and `' '` whenever `val >= 0`. That 1-bit
      input-token identity alone leaks `sign(val)` with linear probe `R^2 = 0.67391` on fit!
    - At `eq_tok` (`' ='`), the current input token is 100.0% identically `' ='` on EVERY step (zero
      value leakage AND zero sign leakage; asserted `n_unique_cur_toks == 1`, `token_identity_r2 == 0`).
    - At `pv_digit_tok` (`first_numeral_tok - 1`: `' '` for `val >= 0`, `' -'` for `val < 0`), the
      next token is ALWAYS the first numeral digit `'0'..'9'`; within-sign subsets (`val >= 0` at `' '`,
      `val < 0` at `' -'`) each have 100% constant current token (zero sign leakage) right before
      the first numeral!
  R1c therefore reports ALL THREE cleanly and unambiguously:
    1. `eq_tok` (`' ='`, primary strictly leak-free pre-value position): CKA, running-value probes
       (all + within-sign `val >= 0` / `val < 0`) + permuted control, and sign-token logit lens.
    2. `pv_char_tok` (literal token before value's first token): logit lens (exact Point 3c: share
       where correct value's first token `' -'` or `'0'..'9'` is top-1), PLUS CKA & probes explicitly
       accompanied by the 1-bit token-identity leakage diagnostic (`sign_leakage_r2`).
    3. `pv_digit_tok` (token before first numeral `'0'..'9'`): exact 10-way first-digit logit lens
       (all + `val >= 0` + `val < 0`), PLUS within-sign leak-free CKA & probes (`val >= 0` at `' '`
       and `val < 0` at `' -'`), plus `full_value_span_top1` logit lens for direct R1b comparison.

Two Hardware Modes:
  - `--mode band_e4b_only`: Runs on `dreamer` RTX 4090 (`24 GB`) using ALREADY-SAVED `31B L29..L33`
    states for every trace token from `item167_t1c_r0_teacher_pack_local.npz` (`3,952/3,952` fit
    steps covered!) + `google/gemma-4-E4B` base (`bf16`): outputs fit band CKA, `31B L29..L33` +
    `E4B` band & depth-grid probes (fit + test), and `E4B` per-layer logit lens (fit + test).
  - `--mode full_g4`: Runs on next G4 session: adds `google/gemma-4-31B` base depth-grid CKA &
    probes (fit + test) and `31B` per-layer logit lens (fit + test), cross-verifying `31B` fit
    `L29..L33` against the saved R0 pack (`max_abs_diff < 1e-2`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import item167_t1c_interleaved_chains as T1C
import run_exploratory_item167_r0_teacher_traces_cuda as R0
import run_exploratory_item167_r1_student_probe_cka_cuda as R1
import run_exploratory_item167_r1b_locate_step_layers_cuda as R1B

TEACHER_HF_ID = R0.TEACHER_HF_ID  # "google/gemma-4-31B"
STUDENT_HF_ID = R1.STUDENT_HF_ID  # "google/gemma-4-E4B"
PRIOR_R1_STEP_END_LABEL = "reads the written value; not a test of computation"
POS_NAMES = ("eq_tok", "pv_char_tok", "pv_digit_tok")
PCA_BAND_N_BANDS = 12
PCA_BAND_WIDTH = 32
PCA_BAND_TOTAL_PCS = PCA_BAND_N_BANDS * PCA_BAND_WIDTH  # 384
PCA_QUIET_THIRD_BANDS = (9, 10, 11, 12)  # 1-indexed bands 9..12 (PCs 257..384)
# Extend R1's alpha_mult grid upward by 1e4..1e5 so low-d (32D) bands at n_tr~3,162-3,952
# share the same effective regularization ceiling (lam / avg_eig ~ 1000) as full-width R1.
PCA_BAND_RIDGE_ALPHA_MULT_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _eval_layers_for_model(n_layers: int, must_include: tuple[int, ...]) -> list[int]:
    """Every 2nd layer [0, 2, ..., n_layers-2] + final layer + all band & depth-grid layers."""
    s = set(range(0, n_layers, 2))
    s.add(n_layers - 1)
    s.update(int(x) for x in must_include)
    return sorted(s)


def _locate_prevalue_records_for_split(
    tok,
    items: list[dict[str, Any]],
    fewshot: list[dict[str, Any]],
    kept_indices: np.ndarray,
    fid_flat: np.ndarray,
    fid_off: np.ndarray,
    se_flat: np.ndarray,
    se_off: np.ndarray,
    tr_flat: np.ndarray | None = None,
    tr_off: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build exact pre-value token indices (`eq_tok`, `pv_char_tok`, `pv_digit_tok`) and verify
    100% parity against the R0 pack's `full_ids`, `step_end`, and (when present) saved fit band."""
    prob_records: list[dict[str, Any]] = []
    eq_band_flat_idxs: list[int] = []
    pv_char_band_flat_idxs: list[int] = []
    pv_digit_band_flat_idxs: list[int] = []

    step_vals: list[int] = []
    step_pids: list[int] = []
    step_lens: list[int] = []
    step_chain_step_idxs: list[int] = []
    step_chain_ids: list[int] = []
    step_is_asked_chain: list[int] = []
    step_is_first_intro_chain: list[int] = []
    eq_cur_tok_ids: list[int] = []
    pv_char_cur_tok_ids: list[int] = []
    pv_digit_cur_tok_ids: list[int] = []

    for pi, orig_idx in enumerate(kept_indices.tolist()):
        it = items[int(orig_idx)]
        f0, f1 = int(fid_off[pi]), int(fid_off[pi + 1])
        s0, s1 = int(se_off[pi]), int(se_off[pi + 1])
        fids_pack = fid_flat[f0:f1].tolist()
        se_pack = se_flat[s0:s1].tolist()

        ptxt = T1C.build_trace_prompt(it["problem"], fewshot)
        v = T1C.verify_trace_and_extract_spans(it["gold_trace"], it)
        assert v["all_steps_and_final_correct"]
        spans = R1B._locate_step_value_token_spans(tok, ptxt, v["clean_trace"], v["step_val_char_spans"])
        assert spans[0]["full_ids"] == fids_pack, f"full_ids mismatch at pi={pi}"
        assert [sp["end_tok"] for sp in spans] == se_pack, f"step_end mismatch at pi={pi}"

        tr_pos_to_global: dict[int, int] | None = None
        if tr_flat is not None and tr_off is not None:
            t0_i, t1_i = int(tr_off[pi]), int(tr_off[pi + 1])
            tr_pos_to_global = {int(pos): (t0_i + rel) for rel, pos in enumerate(tr_flat[t0_i:t1_i].tolist())}

        asked_cid = int(it["asked_chain"])
        first_intro_cid = int(it["interleave"][0])
        p_steps = []
        p_asked_flags: list[int] = []
        p_first_flags: list[int] = []
        for sp in spans:
            assert int(sp["chain_step_idx"]) >= 1, "Strictly computed steps (2nd statement onward) only!"
            val = int(sp["running_val"])
            cid = int(sp["chain_id"])
            is_asked = 1 if cid == asked_cid else 0
            is_first = 1 if cid == first_intro_cid else 0
            eq_tok = int(sp["eq_tok"])
            val_first_tok = int(sp["digit_toks"][0])
            pv_char_tok = val_first_tok - 1
            first_num_tok = int(sp["digit_toks"][1]) if val < 0 else int(sp["digit_toks"][0])
            pv_digit_tok = first_num_tok - 1

            # Strict zero-leakage assertions on token ordering & decoded strings
            assert eq_tok <= pv_char_tok <= pv_digit_tok < first_num_tok <= int(sp["end_tok"])
            assert pv_char_tok < val_first_tok
            first_num_str = tok.decode([fids_pack[first_num_tok]])
            assert len(first_num_str) == 1 and first_num_str in "0123456789", f"Unexpected first numeral tok {first_num_str!r}"

            if tr_pos_to_global is not None:
                assert eq_tok in tr_pos_to_global, f"eq_tok={eq_tok} missing from R0 fit band"
                assert pv_char_tok in tr_pos_to_global, f"pv_char_tok={pv_char_tok} missing from R0 fit band"
                assert pv_digit_tok in tr_pos_to_global, f"pv_digit_tok={pv_digit_tok} missing from R0 fit band"
                eq_band_flat_idxs.append(tr_pos_to_global[eq_tok])
                pv_char_band_flat_idxs.append(tr_pos_to_global[pv_char_tok])
                pv_digit_band_flat_idxs.append(tr_pos_to_global[pv_digit_tok])

            eq_cur_tok_ids.append(int(fids_pack[eq_tok]))
            pv_char_cur_tok_ids.append(int(fids_pack[pv_char_tok]))
            pv_digit_cur_tok_ids.append(int(fids_pack[pv_digit_tok]))
            step_vals.append(val)
            step_pids.append(int(pi))
            step_lens.append(int(it["length"]))
            step_chain_step_idxs.append(int(sp["chain_step_idx"]))
            step_chain_ids.append(cid)
            step_is_asked_chain.append(is_asked)
            step_is_first_intro_chain.append(is_first)
            p_asked_flags.append(is_asked)
            p_first_flags.append(is_first)
            p_steps.append(
                {
                    "eq_tok": eq_tok,
                    "eq_next_id": int(fids_pack[eq_tok + 1]),
                    "pv_char_tok": pv_char_tok,
                    "pv_char_next_id": int(fids_pack[val_first_tok]),
                    "pv_digit_tok": pv_digit_tok,
                    "pv_digit_next_id": int(fids_pack[first_num_tok]),
                    "val_toks": [int(p) for p in sp["val_toks"]],
                    "val_next_ids": [int(fids_pack[p]) for p in sp["val_toks"]],
                    "running_val": val,
                    "chain_id": cid,
                    "is_asked_chain": is_asked,
                    "is_first_introduced_chain": is_first,
                    "length": int(it["length"]),
                }
            )
        assert sum(p_asked_flags) * 2 == len(p_asked_flags), f"Unbalanced asked_chain in problem {pi}"
        assert sum(p_first_flags) * 2 == len(p_first_flags), f"Unbalanced first_intro_chain in problem {pi}"
        prob_records.append({"problem_pos": int(pi), "length": int(it["length"]), "full_ids": fids_pack, "steps": p_steps})

    # Assert strictly 100% constant input token at eq_tok (ZERO value or sign leakage!)
    eq_uniq = sorted(set(eq_cur_tok_ids))
    assert len(eq_uniq) == 1, f"Expected 100% constant eq_tok token id, got {eq_uniq}"

    y_arr = np.array(step_vals, dtype=np.float64)
    # Quantify exact 1-bit sign/token-identity leakage R^2 for every position
    def _tok_id_r2(cur_ids: list[int]) -> dict[str, Any]:
        u = sorted(set(cur_ids))
        if len(u) <= 1:
            r2_val = 0.0
        else:
            x = np.array([1.0 if tid == u[0] else 0.0 for tid in cur_ids], dtype=np.float64)
            r = float(np.corrcoef(x, y_arr)[0, 1]) if (np.std(x) > 1e-12 and np.std(y_arr) > 1e-12) else 0.0
            r2_val = r * r
        return {
            "n_unique_cur_tok_ids": len(u),
            "unique_cur_tok_strings": [tok.decode([tid]) for tid in u],
            "cur_tok_identity_r2_on_running_val": round(float(r2_val), 5),
        }

    return {
        "prob_records": prob_records,
        "n_problems": len(prob_records),
        "n_steps": len(step_vals),
        "y": y_arr,
        "pids": np.array(step_pids, dtype=np.int32),
        "lengths": np.array(step_lens, dtype=np.int32),
        "chain_step_idxs": np.array(step_chain_step_idxs, dtype=np.int32),
        "chain_ids": np.array(step_chain_ids, dtype=np.int32),
        "is_asked_chain": np.array(step_is_asked_chain, dtype=np.int32),
        "is_first_introduced_chain": np.array(step_is_first_intro_chain, dtype=np.int32),
        "band_flat_idxs": {
            "eq_tok": np.array(eq_band_flat_idxs, dtype=np.int64) if eq_band_flat_idxs else None,
            "pv_char_tok": np.array(pv_char_band_flat_idxs, dtype=np.int64) if pv_char_band_flat_idxs else None,
            "pv_digit_tok": np.array(pv_digit_band_flat_idxs, dtype=np.int64) if pv_digit_band_flat_idxs else None,
        },
        "token_leakage_audit": {
            "eq_tok": _tok_id_r2(eq_cur_tok_ids),
            "pv_char_tok": _tok_id_r2(pv_char_cur_tok_ids),
            "pv_digit_tok": _tok_id_r2(pv_digit_cur_tok_ids),
        },
    }


def _extract_t31b_fit_band_from_r0_pack(pack: dict[str, np.ndarray], fit_meta: dict[str, Any]) -> dict[str, dict[int, np.ndarray]]:
    """Slice exact `31B L29..L33` pre-value states directly from the saved R0 pack (`fit_band_L29..L33`)."""
    assert str(pack["storage_mode"]) == "per_layer_L29_L33", f"Expected per_layer_L29_L33 pack, got {pack['storage_mode']}"
    out: dict[str, dict[int, np.ndarray]] = {}
    for pname in POS_NAMES:
        idxs = fit_meta["band_flat_idxs"][pname]
        assert idxs is not None and len(idxs) == fit_meta["n_steps"]
        out[pname] = {li: pack[f"fit_band_L{li}"][idxs].copy() for li in R0.TEACHER_BAND_157}
    return out


@torch.no_grad()
def _extract_model_preval_acts_and_logit_lens(
    hf_id: str,
    model_tag: str,
    capture_layers: tuple[int, ...],
    splits_meta: dict[str, dict[str, Any]],
    hf_token: str | None,
    dev: torch.device,
) -> tuple[str, dict[str, dict[str, dict[int, np.ndarray]]], dict[str, Any]]:
    """Single B=1 exact bf16 pass per split capturing hidden states at `capture_layers` for
    (`eq_tok`, `pv_char_tok`, `pv_digit_tok`) AND exact per-layer logit lens across every 2nd layer
    + capture layers + final layer."""
    t0 = time.time()
    print(f"\n[ITEM167_R1C:{model_tag}] Loading {hf_id} (bf16, native single BOS, exact B=1)...", flush=True)
    model, _tok, rev_sha = PB._load_model_bf16(hf_id, hf_token)
    layers, emb = PB._find_decoder_layers_and_embed(model)
    norm_mod, lm_head, softcap = R1B._get_final_norm_lm_head_softcap(model)
    n_layers = len(layers)
    d_model = int(emb.weight.shape[1])
    ll_layers = _eval_layers_for_model(n_layers, capture_layers)
    cap_layer_set = set(int(x) for x in capture_layers)

    # Parity check: norm_mod + lm_head + softcap vs full model.logits on first trace
    first_split = next(iter(splits_meta.values()))
    fids0 = first_split["prob_records"][0]["full_ids"]
    inp0 = torch.tensor([fids0], dtype=torch.long, device=dev)
    chk: dict[str, torch.Tensor] = {}
    hk0 = layers[n_layers - 1].register_forward_hook(
        lambda _m, _i, o: chk.__setitem__("last", (o[0] if isinstance(o, tuple) else o).detach())
    )
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg_full0 = model(input_ids=inp0, use_cache=False).logits[0, -1].float()
            lg_rec0 = lm_head(norm_mod(chk["last"][:, -1:, :])[0, 0]).float()
            if softcap is not None and softcap > 0.0:
                lg_rec0 = float(softcap) * torch.tanh(lg_rec0 / float(softcap))
        max_diff = float(torch.max(torch.abs(lg_full0 - lg_rec0)).item())
        assert max_diff < 0.15, f"Logit-lens head parity failed on {model_tag}: max_diff={max_diff:.4f}"
        print(f"  [ITEM167_R1C:{model_tag}] n_layers={n_layers} d_model={d_model} ll_layers={len(ll_layers)} head_parity_max_diff={max_diff:.5f}", flush=True)
    finally:
        hk0.remove()
        del inp0, chk

    acts_out: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    ll_out: dict[str, Any] = {}

    cap: dict[int, torch.Tensor] = {}
    hooks = [
        layers[li].register_forward_hook(
            lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach())
        )
        for li in ll_layers
    ]
    try:
        for split_name, smeta in splits_meta.items():
            ts = time.time()
            n_steps = int(smeta["n_steps"])
            prob_records = smeta["prob_records"]
            sp_acts = {
                pname: {li: np.empty((n_steps, d_model), dtype=np.float16) for li in capture_layers}
                for pname in POS_NAMES
            }

            # Per-layer hit counters (overall, by sign, and by problem length)
            uniq_lens = sorted(set(int(L) for L in smeta["lengths"].tolist()))
            cnt_total = 0
            cnt_nonneg = 0
            cnt_neg = 0
            cnt_by_len = {L: 0 for L in uniq_lens}

            def _init_hit_dict() -> dict[int, int]:
                return {li: 0 for li in ll_layers}

            hits_pv_char = _init_hit_dict()
            hits_pv_char_nonneg = _init_hit_dict()
            hits_pv_char_neg = _init_hit_dict()
            hits_pv_char_by_len = {L: _init_hit_dict() for L in uniq_lens}

            hits_pv_digit = _init_hit_dict()
            hits_pv_digit_nonneg = _init_hit_dict()
            hits_pv_digit_neg = _init_hit_dict()
            hits_pv_digit_by_len = {L: _init_hit_dict() for L in uniq_lens}

            hits_eq_sign = _init_hit_dict()
            hits_full_val = _init_hit_dict()
            hits_full_val_by_len = {L: _init_hit_dict() for L in uniq_lens}

            cursor = 0
            for pi, rec in enumerate(prob_records):
                fids = rec["full_ids"]
                steps = rec["steps"]
                L_prob = int(rec["length"])
                n_st = len(steps)
                inp = torch.tensor([fids], dtype=torch.long, device=dev)
                cap.clear()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    PB._forward_hidden_only(model, inp, torch.ones_like(inp))

                eq_pos_l = [st["eq_tok"] for st in steps]
                pvc_pos_l = [st["pv_char_tok"] for st in steps]
                pvd_pos_l = [st["pv_digit_tok"] for st in steps]

                # Deduplicate all unique positions needing lm_head projection for this problem
                uniq_pos_set = set(eq_pos_l) | set(pvc_pos_l) | set(pvd_pos_l)
                for st in steps:
                    for vt in st["val_toks"]:
                        uniq_pos_set.add(vt - 1)
                uniq_pos = sorted(uniq_pos_set)
                pos_to_u = {p: idx for idx, p in enumerate(uniq_pos)}

                eq_u = np.array([pos_to_u[p] for p in eq_pos_l], dtype=np.int64)
                pvc_u = np.array([pos_to_u[p] for p in pvc_pos_l], dtype=np.int64)
                pvd_u = np.array([pos_to_u[p] for p in pvd_pos_l], dtype=np.int64)
                eq_tgt = np.array([st["eq_next_id"] for st in steps], dtype=np.int64)
                pvc_tgt = np.array([st["pv_char_next_id"] for st in steps], dtype=np.int64)
                pvd_tgt = np.array([st["pv_digit_next_id"] for st in steps], dtype=np.int64)
                is_nonneg = np.array([st["running_val"] >= 0 for st in steps], dtype=bool)
                is_neg = ~is_nonneg
                full_pairs = [([pos_to_u[vt - 1] for vt in st["val_toks"]], st["val_next_ids"]) for st in steps]

                cnt_total += n_st
                cnt_nonneg += int(is_nonneg.sum())
                cnt_neg += int(is_neg.sum())
                cnt_by_len[L_prob] += n_st

                uniq_pos_t = torch.tensor(uniq_pos, dtype=torch.long, device=dev)
                eq_pos_t = torch.tensor(eq_pos_l, dtype=torch.long, device=dev)
                pvc_pos_t = torch.tensor(pvc_pos_l, dtype=torch.long, device=dev)
                pvd_pos_t = torch.tensor(pvd_pos_l, dtype=torch.long, device=dev)

                for li in ll_layers:
                    h_full = cap[li][0]  # [T, d]
                    if li in cap_layer_set:
                        sp_acts["eq_tok"][li][cursor : cursor + n_st] = h_full[eq_pos_t].to(torch.float16).cpu().numpy()
                        sp_acts["pv_char_tok"][li][cursor : cursor + n_st] = h_full[pvc_pos_t].to(torch.float16).cpu().numpy()
                        sp_acts["pv_digit_tok"][li][cursor : cursor + n_st] = h_full[pvd_pos_t].to(torch.float16).cpu().numpy()
                    # Top-1 token prediction via norm_mod + lm_head (softcap is strictly monotonic -> identical argmax!)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        top1_u = torch.argmax(lm_head(norm_mod(h_full[uniq_pos_t])), dim=-1).cpu().numpy()

                    c_eq = top1_u[eq_u] == eq_tgt
                    c_pvc = top1_u[pvc_u] == pvc_tgt
                    c_pvd = top1_u[pvd_u] == pvd_tgt

                    hits_eq_sign[li] += int(c_eq.sum())
                    hits_pv_char[li] += int(c_pvc.sum())
                    hits_pv_char_nonneg[li] += int(c_pvc[is_nonneg].sum())
                    hits_pv_char_neg[li] += int(c_pvc[is_neg].sum())
                    hits_pv_char_by_len[L_prob][li] += int(c_pvc.sum())

                    hits_pv_digit[li] += int(c_pvd.sum())
                    hits_pv_digit_nonneg[li] += int(c_pvd[is_nonneg].sum())
                    hits_pv_digit_neg[li] += int(c_pvd[is_neg].sum())
                    hits_pv_digit_by_len[L_prob][li] += int(c_pvd.sum())

                    fv_hit = sum(1 for u_idxs, t_ids in full_pairs if all(int(top1_u[u]) == tid for u, tid in zip(u_idxs, t_ids)))
                    hits_full_val[li] += fv_hit
                    hits_full_val_by_len[L_prob][li] += fv_hit

                cursor += n_st
                cap.clear()
                del inp, uniq_pos_t, eq_pos_t, pvc_pos_t, pvd_pos_t
                if (pi + 1) % 250 == 0 or (pi + 1) == len(prob_records):
                    print(f"  [ITEM167_R1C:{model_tag}:{split_name}] {pi+1}/{len(prob_records)} probs ({time.time()-ts:.1f}s)", flush=True)

            assert cursor == n_steps
            acts_out[split_name] = sp_acts

            per_layer_rows = []
            for li in ll_layers:
                per_layer_rows.append(
                    {
                        "layer": int(li),
                        "depth_pct": round(100.0 * float(li + 1) / float(n_layers), 2),
                        "pv_char_first_token_top1": round(hits_pv_char[li] / float(max(1, cnt_total)), 5),
                        "pv_char_nonneg_top1": round(hits_pv_char_nonneg[li] / float(max(1, cnt_nonneg)), 5),
                        "pv_char_neg_top1": round(hits_pv_char_neg[li] / float(max(1, cnt_neg)), 5),
                        "pv_digit_first_numeral_top1": round(hits_pv_digit[li] / float(max(1, cnt_total)), 5),
                        "pv_digit_nonneg_top1": round(hits_pv_digit_nonneg[li] / float(max(1, cnt_nonneg)), 5),
                        "pv_digit_neg_top1": round(hits_pv_digit_neg[li] / float(max(1, cnt_neg)), 5),
                        "eq_tok_sign_token_top1": round(hits_eq_sign[li] / float(max(1, cnt_total)), 5),
                        "full_value_span_top1": round(hits_full_val[li] / float(max(1, cnt_total)), 5),
                        "by_length": {
                            f"L{L}": {
                                "pv_char_first_token_top1": round(hits_pv_char_by_len[L][li] / float(max(1, cnt_by_len[L])), 5),
                                "pv_digit_first_numeral_top1": round(hits_pv_digit_by_len[L][li] / float(max(1, cnt_by_len[L])), 5),
                                "full_value_span_top1": round(hits_full_val_by_len[L][li] / float(max(1, cnt_by_len[L])), 5),
                            }
                            for L in uniq_lens
                        },
                    }
                )

            ll_out[split_name] = {
                "n_layers_total": int(n_layers),
                "eval_layers": [int(x) for x in ll_layers],
                "n_steps": int(cnt_total),
                "n_nonneg_steps": int(cnt_nonneg),
                "n_neg_steps": int(cnt_neg),
                "n_steps_by_length": {f"L{L}": int(cnt_by_len[L]) for L in uniq_lens},
                "per_layer": per_layer_rows,
            }
            best_row = max(per_layer_rows, key=lambda r: r["pv_digit_first_numeral_top1"])
            print(
                f"  [ITEM167_R1C:{model_tag}:{split_name} LL_PEAK] L{best_row['layer']} ({best_row['depth_pct']}%) | "
                f"pv_char_first={best_row['pv_char_first_token_top1']:.4f} | pv_digit_num={best_row['pv_digit_first_numeral_top1']:.4f} | "
                f"eq_sign={best_row['eq_tok_sign_token_top1']:.4f} | full_val={best_row['full_value_span_top1']:.4f}",
                flush=True,
            )
    finally:
        for hk in hooks:
            hk.remove()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[ITEM167_R1C:{model_tag}] Extraction + logit lens finished in {time.time()-t0:.1f}s", flush=True)
    return rev_sha, acts_out, ll_out


def _compute_band_only_cka(e4b_acts: dict[int, np.ndarray], t31b_acts: dict[int, np.ndarray], seed: int) -> dict[str, Any]:
    """Compute E4B L14..L19 vs 31B L29..L33 band CKA (6x5 matrix + concat + permuted null)."""
    band_mat = {}
    band_vals = []
    for sl in R1.STUDENT_BAND_157:
        band_mat[f"e4b_L{sl}"] = {}
        for tl in R0.TEACHER_BAND_157:
            c = R1.linear_cka_float64(e4b_acts[sl], t31b_acts[tl])
            band_mat[f"e4b_L{sl}"][f"t31b_L{tl}"] = round(c, 5)
            band_vals.append(c)
    e4b_cat = np.concatenate([e4b_acts[sl].astype(np.float32) for sl in R1.STUDENT_BAND_157], axis=1)
    t31b_cat = np.concatenate([t31b_acts[tl].astype(np.float32) for tl in R0.TEACHER_BAND_157], axis=1)
    band_concat_cka = R1.linear_cka_float64(e4b_cat, t31b_cat)
    perm = np.random.default_rng(seed).permutation(len(e4b_cat))
    band_concat_null = R1.linear_cka_float64(e4b_cat, t31b_cat[perm])
    del e4b_cat, t31b_cat
    return {
        "n_steps": int(len(e4b_acts[R1.STUDENT_BAND_157[0]])),
        "band_e4b_L14_19_vs_t31b_L29_33": {
            "matrix": band_mat,
            "mean_pair_cka": round(float(np.mean(band_vals)), 5),
            "max_pair_cka": round(float(np.max(band_vals)), 5),
            "concat_band_cka": round(band_concat_cka, 5),
            "concat_band_permuted_null_cka": round(band_concat_null, 5),
        },
    }


def _fit_pca_top_k_train_only(
    X_tr: np.ndarray, X_ev: np.ndarray, n_pcs: int = PCA_BAND_TOTAL_PCS
) -> dict[str, Any]:
    """Fit exact float64 centered PCA strictly on training rows (`X_tr`), returning raw & train-whitened
    top-`n_pcs` projections for (`X_tr`, `X_ev`) and exact variance shares per band."""
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xev = np.asarray(X_ev, dtype=np.float64)
    n_tr, d = Xtr.shape
    assert n_tr > n_pcs and d >= n_pcs, f"Need n_tr>{n_pcs} and d>={n_pcs}, got ({n_tr}, {d})"
    mu = Xtr.mean(axis=0, keepdims=True)
    Xc_tr = Xtr - mu
    Xc_ev = Xev - mu
    if n_tr <= d:
        K = Xc_tr @ Xc_tr.T
        evals, U = np.linalg.eigh(K)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        U = U[:, order]
        tot_ss = float(np.sum(evals))
        ev_k = evals[:n_pcs]
        V_k = (Xc_tr.T @ U[:, :n_pcs]) / np.sqrt(np.maximum(ev_k, 1e-18))[None, :]
    else:
        C = Xc_tr.T @ Xc_tr
        evals, V = np.linalg.eigh(C)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        tot_ss = float(np.sum(evals))
        ev_k = evals[:n_pcs]
        V_k = V[:, order[:n_pcs]]

    var_k = ev_k / float(max(1, n_tr - 1))
    std_k = np.sqrt(np.maximum(var_k, 1e-12))
    Z_tr_raw = Xc_tr @ V_k
    Z_ev_raw = Xc_ev @ V_k
    Z_tr_white = Z_tr_raw / std_k[None, :]
    Z_ev_white = Z_ev_raw / std_k[None, :]

    top_ss = float(np.sum(ev_k))
    band_var_total = []
    band_var_top384 = []
    for b in range(PCA_BAND_N_BANDS):
        s0, s1 = b * PCA_BAND_WIDTH, (b + 1) * PCA_BAND_WIDTH
        bss = float(np.sum(ev_k[s0:s1]))
        band_var_total.append(bss / max(1e-18, tot_ss))
        band_var_top384.append(bss / max(1e-18, top_ss))
    return {
        "Z_tr_raw": Z_tr_raw,
        "Z_ev_raw": Z_ev_raw,
        "Z_tr_white": Z_tr_white,
        "Z_ev_white": Z_ev_white,
        "band_var_share_of_total": band_var_total,
        "band_var_share_of_top384": band_var_top384,
        "top384_var_share_of_total": top_ss / max(1e-18, tot_ss),
        "tail_residual_var_share": max(0.0, 1.0 - top_ss / max(1e-18, tot_ss)),
        "max_pc_std_top384": float(std_k[0]),
        "min_pc_std_top384": float(std_k[-1]),
    }


def _ridge_multi_fit_predict_from_gram(
    Xc_tr: np.ndarray,
    Yc_tr: np.ndarray,
    mu_y: np.ndarray,
    Xc_ev: np.ndarray,
    G: np.ndarray,
    XtY: np.ndarray,
    sq_norm_mean: float,
    alpha_mult: float,
) -> np.ndarray:
    """Exact multi-target primal Ridge matching `R1._ridge_scalar_fit_predict` for `n_tr > d`."""
    d = G.shape[0]
    lam = max(1e-12, float(alpha_mult) * max(1e-12, sq_norm_mean))
    G_reg = G.copy()
    G_reg[np.arange(d), np.arange(d)] += lam
    W = np.linalg.solve(G_reg, XtY)
    return (Xc_ev @ W) + mu_y[None, :]


def _tune_and_predict_ridge_band_multi(
    Z_tr: np.ndarray,
    Y_tr_cols: list[np.ndarray],
    pids_tr: np.ndarray,
    Z_ev: np.ndarray,
    seed: int,
) -> tuple[list[np.ndarray], list[float]]:
    """Tune Ridge alpha_mult independently per target via inner 4-fold problem-grouped CV on `Z_tr`,
    sharing precomputed `(Xc.T @ Xc, Xc.T @ Yc)` across targets & alphas for exact equivalence to
    `R1._ridge_scalar_fit_predict` at ~50x higher speed."""
    Ztr = np.asarray(Z_tr, dtype=np.float64)
    Zev = np.asarray(Z_ev, dtype=np.float64)
    Ytr = np.column_stack([np.asarray(y, dtype=np.float64) for y in Y_tr_cols])
    n_tr, d = Ztr.shape
    n_t = Ytr.shape[1]
    assert n_tr > d, f"Expected n_tr > d for band primal ridge, got ({n_tr}, {d})"

    inner_folds = R1._make_problem_folds(pids_tr, n_folds=4, seed=seed)
    fold_cache = []
    for inf in range(4):
        itr = inner_folds != inf
        iva = inner_folds == inf
        X_i = Ztr[itr]
        Y_i = Ytr[itr]
        mu_x = X_i.mean(axis=0, keepdims=True)
        mu_y = Y_i.mean(axis=0)
        Xc_i = X_i - mu_x
        Yc_i = Y_i - mu_y[None, :]
        Xc_v = Ztr[iva] - mu_x
        sq_m = float(np.sum(Xc_i * Xc_i) / max(1, Xc_i.shape[0]))
        G_i = Xc_i.T @ Xc_i
        XtY_i = Xc_i.T @ Yc_i
        fold_cache.append((iva, Xc_i, Yc_i, mu_y, Xc_v, G_i, XtY_i, sq_m))

    best_a = [float(PCA_BAND_RIDGE_ALPHA_MULT_GRID[0])] * n_t
    best_mse = [float("inf")] * n_t
    for a_m in PCA_BAND_RIDGE_ALPHA_MULT_GRID:
        in_oof = np.empty_like(Ytr)
        for iva, Xc_i, Yc_i, mu_y, Xc_v, G_i, XtY_i, sq_m in fold_cache:
            in_oof[iva] = _ridge_multi_fit_predict_from_gram(Xc_i, Yc_i, mu_y, Xc_v, G_i, XtY_i, sq_m, a_m)
        mses = np.mean((Ytr - in_oof) ** 2, axis=0)
        for t in range(n_t):
            if float(mses[t]) < best_mse[t]:
                best_mse[t] = float(mses[t])
                best_a[t] = float(a_m)

    # Full-train fit using each target's own CV-selected alpha_mult
    mu_x_f = Ztr.mean(axis=0, keepdims=True)
    mu_y_f = Ytr.mean(axis=0)
    Xc_f = Ztr - mu_x_f
    Yc_f = Ytr - mu_y_f[None, :]
    Xc_e = Zev - mu_x_f
    sq_m_f = float(np.sum(Xc_f * Xc_f) / max(1, n_tr))
    G_f = Xc_f.T @ Xc_f
    XtY_f = Xc_f.T @ Yc_f

    preds_out = [np.empty(Zev.shape[0], dtype=np.float64) for _ in range(n_t)]
    for a_val in sorted(set(best_a)):
        t_idxs = [t for t, a in enumerate(best_a) if a == a_val]
        sub_pred = _ridge_multi_fit_predict_from_gram(
            Xc_f, Yc_f[:, t_idxs], mu_y_f[t_idxs], Xc_e, G_f, XtY_f[:, t_idxs], sq_m_f, a_val
        )
        for col_i, t in enumerate(t_idxs):
            preds_out[t] = sub_pred[:, col_i]
    return preds_out, best_a


def _auroc_binary(y_bin: np.ndarray, scores: np.ndarray) -> float:
    yb = np.asarray(y_bin, dtype=np.int32)
    sc = np.asarray(scores, dtype=np.float64)
    n1 = int(np.sum(yb == 1))
    n0 = int(np.sum(yb == 0))
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(sc, kind="mergesort")
    sc_s = sc[order]
    yb_s = yb[order]
    ranks = np.empty(len(sc_s), dtype=np.float64)
    i = 0
    while i < len(sc_s):
        j = i + 1
        while j < len(sc_s) and sc_s[j] == sc_s[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    sum_r1 = float(np.sum(ranks[yb_s == 1]))
    return float((sum_r1 - n1 * (n1 + 1) / 2.0) / float(n1 * n0))


def _within_problem_same_chain_cos_acc(
    Z_ev: np.ndarray, chain_ids: np.ndarray, pids: np.ndarray, boot_idx: np.ndarray
) -> dict[str, Any]:
    """Label-convention-free check on problems with >=2 steps per chain (L>=3): per step, is mean cosine
    similarity higher to other steps of the SAME chain than to steps of the OTHER chain? (chance = 0.50)."""
    Z = np.asarray(Z_ev, dtype=np.float64)
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    Zn = Z / np.maximum(norms, 1e-12)
    uniq_p, inv = np.unique(pids, return_inverse=True)
    n_p = len(uniq_p)
    p_hits = np.zeros(n_p, dtype=np.float64)
    p_cnt = np.zeros(n_p, dtype=np.float64)
    for pi in range(n_p):
        m = inv == pi
        idxs = np.flatnonzero(m)
        cids = chain_ids[idxs]
        if int(np.sum(cids == 0)) < 2 or int(np.sum(cids == 1)) < 2:
            continue
        Zp = Zn[idxs]
        S = Zp @ Zp.T
        for a in range(len(idxs)):
            same = (cids == cids[a])
            same[a] = False
            diff = cids != cids[a]
            ms = float(np.mean(S[a, same]))
            md = float(np.mean(S[a, diff]))
            p_hits[pi] += 1.0 if ms > md else (0.5 if ms == md else 0.0)
            p_cnt[pi] += 1.0
    tot_cnt = float(np.sum(p_cnt))
    if tot_cnt < 1.0:
        return {"n_eligible_steps": 0, "acc": None, "acc_ci95": None, "chance_acc": 0.5}
    acc = float(np.sum(p_hits) / tot_cnt)
    b_cnt = p_cnt[boot_idx].sum(axis=1)
    valid_b = b_cnt > 0.0
    b_acc = p_hits[boot_idx].sum(axis=1)[valid_b] / b_cnt[valid_b]
    lo, hi = np.quantile(b_acc, [0.025, 0.975])
    return {
        "n_eligible_steps": int(tot_cnt),
        "acc": round(acc, 5),
        "acc_ci95": [round(float(lo), 5), round(float(hi), 5)],
        "chance_acc": 0.5,
    }


def _score_pca_12band_predictions(
    preds_val_by_band: dict[str, np.ndarray],
    preds_first_by_band: dict[str, np.ndarray],
    preds_asked_by_band: dict[str, np.ndarray],
    preds_rawcid_by_band: dict[str, np.ndarray],
    perm_val_by_band: dict[str, np.ndarray],
    perm_first_by_band: dict[str, np.ndarray],
    perm_asked_by_band: dict[str, np.ndarray],
    Z_ev_by_band: dict[str, np.ndarray],
    y_val_ev: np.ndarray,
    y_first_ev: np.ndarray,
    y_asked_ev: np.ndarray,
    y_rawcid_ev: np.ndarray,
    pids_ev: np.ndarray,
    train_mode_val: int,
    train_mean_round_val: int,
    band_var_total: list[float],
    band_var_top384: list[float],
    seed: int,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Score all 12 bands + pooled bands 9-12 concat with ONE shared problem-grouped bootstrap matrix."""
    yt = np.asarray(y_val_ev, dtype=np.float64)
    yt_int = np.rint(yt).astype(np.int64)
    yf = np.asarray(y_first_ev, dtype=np.int32)
    ya = np.asarray(y_asked_ev, dtype=np.int32)
    yr = np.asarray(y_rawcid_ev, dtype=np.int32)

    uniq_p, inv = np.unique(pids_ev, return_inverse=True)
    n_p = len(uniq_p)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_p, size=(n_boot, n_p))
    p_cnt = np.bincount(inv, minlength=n_p).astype(np.float64)
    p_ysum = np.bincount(inv, weights=yt, minlength=n_p)
    p_y2sum = np.bincount(inv, weights=yt ** 2, minlength=n_p)
    b_cnt = p_cnt[boot_idx].sum(axis=1)
    b_ysum = p_ysum[boot_idx].sum(axis=1)
    b_y2sum = p_y2sum[boot_idx].sum(axis=1)
    b_sst = np.maximum(1e-18, b_y2sum - (b_ysum ** 2) / np.maximum(1.0, b_cnt))
    sst_all = max(1e-18, float(np.sum((yt - yt.mean()) ** 2)))

    chance_exact_mode = float(np.mean(yt_int == int(train_mode_val)))
    chance_exact_mean_round = float(np.mean(yt_int == int(train_mean_round_val)))
    chance_sign = max(float(np.mean(yt >= 0.0)), float(np.mean(yt < 0.0)))
    chance_first = max(float(np.mean(yf == 1)), float(np.mean(yf == 0)))
    chance_asked = max(float(np.mean(ya == 1)), float(np.mean(ya == 0)))

    def _boot_scalar(yp: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        err = yt - yp
        sse = float(np.sum(err ** 2))
        r2 = 1.0 - sse / sst_all
        mae = float(np.mean(np.abs(err)))
        pr = float(np.corrcoef(yt, yp)[0, 1]) if (np.std(yt) > 1e-12 and np.std(yp) > 1e-12) else 0.0
        exact_hit = (np.rint(yp).astype(np.int64) == yt_int).astype(np.float64)
        sign_hit = ((yp >= 0.0) == (yt >= 0.0)).astype(np.float64)
        exact_acc = float(np.mean(exact_hit))
        sign_acc = float(np.mean(sign_hit))

        p_sse = np.bincount(inv, weights=err ** 2, minlength=n_p)
        p_ex = np.bincount(inv, weights=exact_hit, minlength=n_p)
        p_sg = np.bincount(inv, weights=sign_hit, minlength=n_p)
        b_r2 = 1.0 - p_sse[boot_idx].sum(axis=1) / b_sst
        b_ex = p_ex[boot_idx].sum(axis=1) / np.maximum(1.0, b_cnt)
        b_sg = p_sg[boot_idx].sum(axis=1) / np.maximum(1.0, b_cnt)
        r2_lo, r2_hi = np.quantile(b_r2, [0.025, 0.975])
        ex_lo, ex_hi = np.quantile(b_ex, [0.025, 0.975])
        sg_lo, sg_hi = np.quantile(b_sg, [0.025, 0.975])
        d = {
            "r2": round(float(r2), 5),
            "r2_ci95": [round(float(r2_lo), 5), round(float(r2_hi), 5)],
            "chance_r2": 0.0,
            "exact_round_acc": round(float(exact_acc), 5),
            "exact_round_acc_ci95": [round(float(ex_lo), 5), round(float(ex_hi), 5)],
            "chance_train_mode_acc": round(chance_exact_mode, 5),
            "chance_train_mean_round_acc": round(chance_exact_mean_round, 5),
            "sign_acc": round(float(sign_acc), 5),
            "sign_acc_ci95": [round(float(sg_lo), 5), round(float(sg_hi), 5)],
            "chance_sign_acc": round(chance_sign, 5),
            "mae": round(float(mae), 5),
            "pearson_r": round(float(pr), 5),
        }
        return d, b_r2, b_ex

    def _boot_binary(yb: np.ndarray, yp: np.ndarray, chance_val: float) -> dict[str, Any]:
        hit = ((yp >= 0.5).astype(np.int32) == yb).astype(np.float64)
        acc = float(np.mean(hit))
        p_hit = np.bincount(inv, weights=hit, minlength=n_p)
        b_acc = p_hit[boot_idx].sum(axis=1) / np.maximum(1.0, b_cnt)
        lo, hi = np.quantile(b_acc, [0.025, 0.975])
        auroc = _auroc_binary(yb, yp)
        yb_f = yb.astype(np.float64)
        sst_b = max(1e-18, float(np.sum((yb_f - yb_f.mean()) ** 2)))
        r2_b = 1.0 - float(np.sum((yb_f - yp) ** 2)) / sst_b
        return {
            "acc": round(acc, 5),
            "acc_ci95": [round(float(lo), 5), round(float(hi), 5)],
            "chance_acc": round(float(chance_val), 5),
            "auroc": round(float(auroc), 5),
            "r2": round(float(r2_b), 5),
        }

    bands_out: dict[str, Any] = {}
    b_r2_draws: dict[str, np.ndarray] = {}
    b_ex_draws: dict[str, np.ndarray] = {}
    band_keys = (
        [f"band_{b:02d}" for b in range(1, PCA_BAND_N_BANDS + 1)]
        + ["bands_09_12_concat_128d", "top384_all_12bands_concat_384d"]
    )

    for bk in band_keys:
        if bk.startswith("band_"):
            bi = int(bk.split("_")[1])
            pc_start = (bi - 1) * PCA_BAND_WIDTH + 1
            pc_end = bi * PCA_BAND_WIDTH
            v_tot = band_var_total[bi - 1]
            v_top = band_var_top384[bi - 1]
        elif bk == "bands_09_12_concat_128d":
            pc_start, pc_end = 8 * PCA_BAND_WIDTH + 1, PCA_BAND_TOTAL_PCS
            v_tot = float(sum(band_var_total[8:12]))
            v_top = float(sum(band_var_top384[8:12]))
        else:
            pc_start, pc_end = 1, PCA_BAND_TOTAL_PCS
            v_tot = float(sum(band_var_total))
            v_top = float(sum(band_var_top384))

        val_d, b_r2, b_ex = _boot_scalar(preds_val_by_band[bk])
        val_perm_d, _, _ = _boot_scalar(perm_val_by_band[bk])
        val_d["permuted_r2"] = val_perm_d["r2"]
        val_d["permuted_exact_round_acc"] = val_perm_d["exact_round_acc"]

        first_d = _boot_binary(yf, preds_first_by_band[bk], chance_first)
        first_d["permuted_acc"] = _boot_binary(yf, perm_first_by_band[bk], chance_first)["acc"]
        asked_d = _boot_binary(ya, preds_asked_by_band[bk], chance_asked)
        asked_d["permuted_acc"] = _boot_binary(ya, perm_asked_by_band[bk], chance_asked)["acc"]
        rawcid_d = _boot_binary(yr, preds_rawcid_by_band[bk], 0.5)
        cos_chain_d = _within_problem_same_chain_cos_acc(Z_ev_by_band[bk], yr, pids_ev, boot_idx)

        b_r2_draws[bk] = b_r2
        b_ex_draws[bk] = b_ex
        bands_out[bk] = {
            "pc_range_1indexed": [pc_start, pc_end],
            "n_pcs": pc_end - pc_start + 1,
            "var_share_of_total": round(float(v_tot), 6),
            "var_share_of_top384": round(float(v_top), 6),
            "fast_state_step_value": val_d,
            "slow_context_chain_first_introduced": first_d,
            "slow_context_chain_is_asked": asked_d,
            "slow_context_same_chain_within_problem_cos": cos_chain_d,
            "sanity_raw_generator_chain_id_unidentifiable": rawcid_d,
        }

    # Evaluate referee's 11:56 PT reading on quietest third (bands 9-12) vs loudest band (band 1)
    q_keys = [f"band_{b:02d}" for b in PCA_QUIET_THIRD_BANDS]
    b1_r2 = float(bands_out["band_01"]["fast_state_step_value"]["r2"])
    b1_ex = float(bands_out["band_01"]["fast_state_step_value"]["exact_round_acc"])
    q_r2_vals = [float(bands_out[k]["fast_state_step_value"]["r2"]) for k in q_keys]
    q_ex_vals = [float(bands_out[k]["fast_state_step_value"]["exact_round_acc"]) for k in q_keys]
    q_mean_r2 = float(np.mean(q_r2_vals))
    q_mean_ex = float(np.mean(q_ex_vals))

    q_r2_boot = np.mean(np.stack([b_r2_draws[k] for k in q_keys], axis=0), axis=0)
    q_ex_boot = np.mean(np.stack([b_ex_draws[k] for k in q_keys], axis=0), axis=0)
    q_r2_lo, q_r2_hi = np.quantile(q_r2_boot, [0.025, 0.975])
    q_ex_lo, q_ex_hi = np.quantile(q_ex_boot, [0.025, 0.975])
    diff_half_r2_lo, diff_half_r2_hi = np.quantile(q_r2_boot - 0.5 * b_r2_draws["band_01"], [0.025, 0.975])

    q_concat_r2 = float(bands_out["bands_09_12_concat_128d"]["fast_state_step_value"]["r2"])
    q_concat_r2_ci = bands_out["bands_09_12_concat_128d"]["fast_state_step_value"]["r2_ci95"]
    q_concat_ex = float(bands_out["bands_09_12_concat_128d"]["fast_state_step_value"]["exact_round_acc"])
    q_concat_ex_ci = bands_out["bands_09_12_concat_128d"]["fast_state_step_value"]["exact_round_acc_ci95"]

    ratio_r2 = (q_mean_r2 / b1_r2) if b1_r2 > 1e-9 else None
    ratio_concat_r2 = (q_concat_r2 / b1_r2) if b1_r2 > 1e-9 else None
    b1_ex_excess = b1_ex - chance_exact_mode
    q_ex_excess = q_mean_ex - chance_exact_mode
    ratio_ex_excess = (q_ex_excess / b1_ex_excess) if b1_ex_excess > 1e-9 else None

    quiet_mean_beats_chance_r2 = bool(q_r2_lo > 0.0)
    all_4_quiet_beat_chance_r2 = bool(all(bands_out[k]["fast_state_step_value"]["r2_ci95"][0] > 0.0 for k in q_keys))
    quiet_ge_half_loudest_r2 = bool(q_mean_r2 >= 0.5 * max(0.0, b1_r2))
    quiet_concat_meets_r2 = bool(q_concat_r2_ci[0] > 0.0 and q_concat_r2 >= 0.5 * max(0.0, b1_r2))

    quiet_mean_beats_chance_ex = bool(q_ex_lo > chance_exact_mode)
    quiet_ge_half_loudest_ex = bool(q_ex_excess >= 0.5 * max(0.0, b1_ex_excess))
    q_concat_ex_excess = q_concat_ex - chance_exact_mode
    quiet_concat_meets_ex = bool(q_concat_ex_ci[0] > chance_exact_mode and q_concat_ex_excess >= 0.5 * max(0.0, b1_ex_excess))

    reading_summary = {
        "loudest_band_01_r2": round(b1_r2, 5),
        "quiet_bands_09_12_mean_r2": round(q_mean_r2, 5),
        "quiet_bands_09_12_mean_r2_ci95": [round(float(q_r2_lo), 5), round(float(q_r2_hi), 5)],
        "quiet_mean_to_loudest_r2_ratio": round(float(ratio_r2), 5) if ratio_r2 is not None else None,
        "quiet_mean_minus_half_loudest_r2_ci95": [round(float(diff_half_r2_lo), 5), round(float(diff_half_r2_hi), 5)],
        "quiet_mean_beats_chance_r2_ci95": quiet_mean_beats_chance_r2,
        "all_4_quiet_bands_beat_chance_r2_ci95": all_4_quiet_beat_chance_r2,
        "quiet_mean_ge_half_loudest_r2": quiet_ge_half_loudest_r2,
        "meets_single_model_criterion_r2_mean_of_bands_9_12": bool(quiet_mean_beats_chance_r2 and quiet_ge_half_loudest_r2),
        "quiet_bands_09_12_concat_128d_r2": round(q_concat_r2, 5),
        "quiet_bands_09_12_concat_128d_r2_ci95": q_concat_r2_ci,
        "quiet_concat_to_loudest_r2_ratio": round(float(ratio_concat_r2), 5) if ratio_concat_r2 is not None else None,
        "meets_single_model_criterion_r2_concat_128d": quiet_concat_meets_r2,
        "loudest_band_01_exact_round_acc": round(b1_ex, 5),
        "quiet_bands_09_12_mean_exact_round_acc": round(q_mean_ex, 5),
        "quiet_bands_09_12_mean_exact_round_acc_ci95": [round(float(q_ex_lo), 5), round(float(q_ex_hi), 5)],
        "chance_train_mode_exact_round_acc": round(chance_exact_mode, 5),
        "quiet_mean_to_loudest_exact_excess_ratio": round(float(ratio_ex_excess), 5) if ratio_ex_excess is not None else None,
        "meets_single_model_criterion_exact_round_acc": bool(quiet_mean_beats_chance_ex and quiet_ge_half_loudest_ex),
        "quiet_bands_09_12_concat_128d_exact_round_acc": round(q_concat_ex, 5),
        "quiet_bands_09_12_concat_128d_exact_round_acc_ci95": q_concat_ex_ci,
        "meets_single_model_criterion_exact_round_acc_concat_128d": quiet_concat_meets_ex,
    }
    return {
        "n_eval_steps": int(len(yt)),
        "n_eval_problems": int(n_p),
        "bands": bands_out,
        "referee_reading_check": reading_summary,
    }


def _per_problem_flip_binary(y_bin: np.ndarray, pids: np.ndarray, seed: int) -> np.ndarray:
    """Flip each problem's 0/1 chain label with probability 0.5 (exact balanced null preserving per-problem 50/50 split)."""
    rng = np.random.default_rng(seed)
    uniq_p, inv = np.unique(pids, return_inverse=True)
    flips = rng.integers(0, 2, size=len(uniq_p), dtype=np.int32)
    return np.asarray(y_bin, dtype=np.int32) ^ flips[inv]


def _run_pca_12band_fit_to_test(
    X_fit: np.ndarray,
    fit_meta: dict[str, Any],
    X_test: np.ndarray,
    test_meta: dict[str, Any],
    seed_base: int,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Fit 12x32 PCA strictly on `fit` rows, ridge-probe fast state + slow context per band on raw and whitened states,
    evaluate on held-out `test` (all, L2..4 in-dist, and L6..16 long)."""
    pca = _fit_pca_top_k_train_only(X_fit, X_test, n_pcs=PCA_BAND_TOTAL_PCS)
    y_fit = fit_meta["y"]
    pids_fit = fit_meta["pids"]
    f_fit = fit_meta["is_first_introduced_chain"].astype(np.float64)
    a_fit = fit_meta["is_asked_chain"].astype(np.float64)
    r_fit = fit_meta["chain_ids"].astype(np.float64)

    y_fit_perm = np.random.default_rng(seed_base + 701).permutation(y_fit)
    f_fit_perm = _per_problem_flip_binary(fit_meta["is_first_introduced_chain"], pids_fit, seed_base + 702).astype(np.float64)
    a_fit_perm = _per_problem_flip_binary(fit_meta["is_asked_chain"], pids_fit, seed_base + 703).astype(np.float64)

    vals_u, vals_c = np.unique(np.rint(y_fit).astype(np.int64), return_counts=True)
    train_mode_val = int(vals_u[int(np.argmax(vals_c))])
    train_mean_round_val = int(np.rint(float(np.mean(y_fit))))

    band_slices = {f"band_{b:02d}": slice((b - 1) * PCA_BAND_WIDTH, b * PCA_BAND_WIDTH) for b in range(1, PCA_BAND_N_BANDS + 1)}
    band_slices["bands_09_12_concat_128d"] = slice(8 * PCA_BAND_WIDTH, PCA_BAND_TOTAL_PCS)
    band_slices["top384_all_12bands_concat_384d"] = slice(0, PCA_BAND_TOTAL_PCS)

    targets_fit = [y_fit, f_fit, a_fit, r_fit, y_fit_perm, f_fit_perm, a_fit_perm]
    out_modes: dict[str, Any] = {}
    for m_idx, (mode_name, Z_tr_all, Z_ev_all) in enumerate(
        [("raw", pca["Z_tr_raw"], pca["Z_ev_raw"]), ("whitened", pca["Z_tr_white"], pca["Z_ev_white"])]
    ):
        preds_val, preds_first, preds_asked, preds_rawcid = {}, {}, {}, {}
        perm_val, perm_first, perm_asked = {}, {}, {}
        Z_ev_by_band = {}
        for b_idx, (bk, sl) in enumerate(band_slices.items()):
            Ztr_b = Z_tr_all[:, sl]
            Zev_b = Z_ev_all[:, sl]
            Z_ev_by_band[bk] = Zev_b
            sb = seed_base + 1000 * m_idx + 20 * b_idx
            p_list, _ = _tune_and_predict_ridge_band_multi(Ztr_b, targets_fit, pids_fit, Zev_b, sb + 1)
            preds_val[bk], preds_first[bk], preds_asked[bk], preds_rawcid[bk], perm_val[bk], perm_first[bk], perm_asked[bk] = p_list

        test_lens = test_meta["lengths"]
        m_id = test_lens <= 4
        m_long = test_lens >= 6
        subsets = {"test_all": np.ones(len(test_lens), dtype=bool)}
        if int(m_id.sum()) >= 20:
            subsets["test_in_dist_L2_4"] = m_id
        if int(m_long.sum()) >= 20:
            subsets["test_long_L6_16"] = m_long

        sub_out: dict[str, Any] = {}
        for sub_idx, (sub_name, mask) in enumerate(subsets.items()):
            sub_out[sub_name] = _score_pca_12band_predictions(
                {k: v[mask] for k, v in preds_val.items()},
                {k: v[mask] for k, v in preds_first.items()},
                {k: v[mask] for k, v in preds_asked.items()},
                {k: v[mask] for k, v in preds_rawcid.items()},
                {k: v[mask] for k, v in perm_val.items()},
                {k: v[mask] for k, v in perm_first.items()},
                {k: v[mask] for k, v in perm_asked.items()},
                {k: v[mask] for k, v in Z_ev_by_band.items()},
                test_meta["y"][mask],
                test_meta["is_first_introduced_chain"][mask],
                test_meta["is_asked_chain"][mask],
                test_meta["chain_ids"][mask],
                test_meta["pids"][mask],
                train_mode_val,
                train_mean_round_val,
                pca["band_var_share_of_total"],
                pca["band_var_share_of_top384"],
                seed=seed_base + 5000 + 100 * m_idx + 10 * sub_idx,
                n_boot=n_boot,
            )
        out_modes[mode_name] = sub_out

    return {
        "protocol": "fit_to_test_pca_on_fit_only",
        "n_train_steps": int(len(y_fit)),
        "n_test_steps": int(len(test_meta["y"])),
        "top384_var_share_of_total": round(float(pca["top384_var_share_of_total"]), 6),
        "tail_residual_var_share": round(float(pca["tail_residual_var_share"]), 6),
        "max_pc_std_top384": round(float(pca["max_pc_std_top384"]), 6),
        "min_pc_std_top384": round(float(pca["min_pc_std_top384"]), 6),
        "band_var_share_of_total": [round(float(x), 6) for x in pca["band_var_share_of_total"]],
        "band_var_share_of_top384": [round(float(x), 6) for x in pca["band_var_share_of_top384"]],
        "raw": out_modes["raw"],
        "whitened": out_modes["whitened"],
    }


def _run_pca_12band_cv5(
    X: np.ndarray,
    meta: dict[str, Any],
    seed_base: int,
    n_folds: int = 5,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Problem-grouped 5-fold CV where 12x32 PCA & whitening are fitted strictly on each outer fold's
    training rows ONLY (zero eval leakage into PCA or whitening!)."""
    y_val = meta["y"]
    pids = meta["pids"]
    y_first = meta["is_first_introduced_chain"].astype(np.float64)
    y_asked = meta["is_asked_chain"].astype(np.float64)
    y_rawcid = meta["chain_ids"].astype(np.float64)
    n = len(y_val)
    folds = R1._make_problem_folds(pids, n_folds=n_folds, seed=seed_base)

    y_val_perm = np.random.default_rng(seed_base + 701).permutation(y_val)
    y_first_perm = _per_problem_flip_binary(meta["is_first_introduced_chain"], pids, seed_base + 702).astype(np.float64)
    y_asked_perm = _per_problem_flip_binary(meta["is_asked_chain"], pids, seed_base + 703).astype(np.float64)

    band_slices = {f"band_{b:02d}": slice((b - 1) * PCA_BAND_WIDTH, b * PCA_BAND_WIDTH) for b in range(1, PCA_BAND_N_BANDS + 1)}
    band_slices["bands_09_12_concat_128d"] = slice(8 * PCA_BAND_WIDTH, PCA_BAND_TOTAL_PCS)
    band_slices["top384_all_12bands_concat_384d"] = slice(0, PCA_BAND_TOTAL_PCS)

    target_names = ("val", "first", "asked", "rawcid", "perm_val", "perm_first", "perm_asked")
    target_arrays = [y_val, y_first, y_asked, y_rawcid, y_val_perm, y_first_perm, y_asked_perm]
    oof: dict[str, dict[str, dict[str, np.ndarray]]] = {
        m: {
            t: {bk: np.empty(n, dtype=np.float64) for bk in band_slices}
            for t in target_names
        }
        for m in ("raw", "whitened")
    }
    Z_oof: dict[str, dict[str, np.ndarray]] = {
        m: {bk: np.empty((n, sl.stop - sl.start), dtype=np.float64) for bk, sl in band_slices.items()}
        for m in ("raw", "whitened")
    }
    fold_var_tot = []
    fold_var_top = []
    fold_top384_share = []
    fold_tail_share = []
    fold_max_std = []
    fold_min_std = []

    for f in range(n_folds):
        tr = folds != f
        va = folds == f
        pca = _fit_pca_top_k_train_only(X[tr], X[va], n_pcs=PCA_BAND_TOTAL_PCS)
        fold_var_tot.append(pca["band_var_share_of_total"])
        fold_var_top.append(pca["band_var_share_of_top384"])
        fold_top384_share.append(pca["top384_var_share_of_total"])
        fold_tail_share.append(pca["tail_residual_var_share"])
        fold_max_std.append(pca["max_pc_std_top384"])
        fold_min_std.append(pca["min_pc_std_top384"])
        t_tr_list = [arr[tr] for arr in target_arrays]
        for m_idx, (mode_name, Z_tr_all, Z_va_all) in enumerate(
            [("raw", pca["Z_tr_raw"], pca["Z_ev_raw"]), ("whitened", pca["Z_tr_white"], pca["Z_ev_white"])]
        ):
            for b_idx, (bk, sl) in enumerate(band_slices.items()):
                Ztr_b = Z_tr_all[:, sl]
                Zva_b = Z_va_all[:, sl]
                Z_oof[mode_name][bk][va] = Zva_b
                sb = seed_base + 10000 * m_idx + 1000 * f + 20 * b_idx
                p_list, _ = _tune_and_predict_ridge_band_multi(Ztr_b, t_tr_list, pids[tr], Zva_b, sb + 1)
                for t_name, p_arr in zip(target_names, p_list):
                    oof[mode_name][t_name][bk][va] = p_arr

    mean_var_tot = np.mean(np.array(fold_var_tot, dtype=np.float64), axis=0).tolist()
    mean_var_top = np.mean(np.array(fold_var_top, dtype=np.float64), axis=0).tolist()
    vals_u, vals_c = np.unique(np.rint(y_val).astype(np.int64), return_counts=True)
    mode_val = int(vals_u[int(np.argmax(vals_c))])
    mean_round_val = int(np.rint(float(np.mean(y_val))))

    out_modes = {}
    for m_idx, mode_name in enumerate(("raw", "whitened")):
        out_modes[mode_name] = _score_pca_12band_predictions(
            oof[mode_name]["val"],
            oof[mode_name]["first"],
            oof[mode_name]["asked"],
            oof[mode_name]["rawcid"],
            oof[mode_name]["perm_val"],
            oof[mode_name]["perm_first"],
            oof[mode_name]["perm_asked"],
            Z_oof[mode_name],
            y_val,
            meta["is_first_introduced_chain"],
            meta["is_asked_chain"],
            meta["chain_ids"],
            pids,
            mode_val,
            mean_round_val,
            mean_var_tot,
            mean_var_top,
            seed=seed_base + 50000 + 100 * m_idx,
            n_boot=n_boot,
        )

    return {
        "protocol": "5fold_problem_grouped_cv_pca_per_fold_train_only",
        "n_steps": int(n),
        "n_problems": int(len(np.unique(pids))),
        "top384_var_share_of_total_mean_across_folds": round(float(np.mean(fold_top384_share)), 6),
        "tail_residual_var_share_mean_across_folds": round(float(np.mean(fold_tail_share)), 6),
        "max_pc_std_top384_mean_across_folds": round(float(np.mean(fold_max_std)), 6),
        "min_pc_std_top384_mean_across_folds": round(float(np.mean(fold_min_std)), 6),
        "band_var_share_of_total_mean_across_folds": [round(float(x), 6) for x in mean_var_tot],
        "band_var_share_of_top384_mean_across_folds": [round(float(x), 6) for x in mean_var_top],
        "raw": out_modes["raw"],
        "whitened": out_modes["whitened"],
    }


def _probe_with_within_sign(
    X: np.ndarray,
    y: np.ndarray,
    pids: np.ndarray,
    seed_base: int,
    include_within_sign: bool = True,
) -> dict[str, Any]:
    """Run problem-grouped 5-fold CV linear probe + permuted control on all steps, and (optionally)
    separately on leak-free constant-sign subsets (`val >= 0` and `val < 0`)."""
    res: dict[str, Any] = {
        "all_steps": R1.run_cv_probe_with_permuted_control(X, y, pids, n_folds=5, seed=seed_base),
    }
    if include_within_sign:
        m_pos = y >= 0.0
        m_neg = y < 0.0
        res["within_sign_nonneg_only"] = (
            R1.run_cv_probe_with_permuted_control(X[m_pos], y[m_pos], pids[m_pos], n_folds=5, seed=seed_base + 31)
            if int(m_pos.sum()) >= 40
            else None
        )
        res["within_sign_neg_only"] = (
            R1.run_cv_probe_with_permuted_control(X[m_neg], y[m_neg], pids[m_neg], n_folds=5, seed=seed_base + 67)
            if int(m_neg.sum()) >= 40
            else None
        )
    return res


def _save_preval_npz(
    path: Path,
    r0_pack_sha: str,
    model_hf_id: str,
    rev_sha: str,
    layers_saved: tuple[int, ...],
    acts: dict[str, dict[str, dict[int, np.ndarray]]],
    logit_lens: dict[str, Any],
) -> str:
    arrays: dict[str, Any] = {
        "r0_pack_sha": np.array(r0_pack_sha),
        "model_hf_id": np.array(model_hf_id),
        "rev_sha": np.array(rev_sha),
        "layers_saved": np.array(layers_saved, dtype=np.int32),
        "logit_lens_json": np.array(json.dumps(logit_lens)),
    }
    for sp_name, pos_d in acts.items():
        for pname, layer_d in pos_d.items():
            for li, arr in layer_d.items():
                arrays[f"{sp_name}_{pname}_L{li}"] = arr.astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return _sha256_file(path)


def _load_preval_npz(
    path: Path, expected_r0_pack_sha: str, expected_layers: tuple[int, ...], split_names: tuple[str, ...]
) -> tuple[str, dict[str, dict[str, dict[int, np.ndarray]]], dict[str, Any], str]:
    sha = _sha256_file(path)
    with np.load(path, allow_pickle=False) as z:
        assert str(z["r0_pack_sha"].item()) == expected_r0_pack_sha, "R0 pack SHA mismatch with pre-captured NPZ!"
        rev_sha = str(z["rev_sha"].item())
        ll = json.loads(str(z["logit_lens_json"].item()))
        acts: dict[str, dict[str, dict[int, np.ndarray]]] = {}
        for sp_name in split_names:
            acts[sp_name] = {
                pname: {li: z[f"{sp_name}_{pname}_L{li}"] for li in expected_layers}
                for pname in POS_NAMES
            }
    return rev_sha, acts, ll, sha


def _self_test() -> None:
    rng = np.random.default_rng(167991)
    # 1) Verify eval layer builder includes every 2nd layer, final layer, and all band/grid layers
    e4b_ll = _eval_layers_for_model(42, R1.STUDENT_ALL_LAYERS)
    t31b_ll = _eval_layers_for_model(60, R0.TEACHER_ALL_LAYERS)
    assert set(R1.STUDENT_ALL_LAYERS).issubset(set(e4b_ll)) and 41 in e4b_ll
    assert set(R0.TEACHER_ALL_LAYERS).issubset(set(t31b_ll)) and 59 in t31b_ll
    # 2) Verify band-only CKA + within-sign probe on synthetic signed targets
    n_probs, spp = 60, 4
    n = n_probs * spp
    pids = np.repeat(np.arange(n_probs, dtype=np.int32), spp)
    Z = rng.normal(size=(n, 6))
    y = np.rint(12.0 * Z[:, 0] - 5.0 * Z[:, 1]).astype(np.float64)
    A, _ = np.linalg.qr(rng.normal(size=(24, 6)))
    B, _ = np.linalg.qr(rng.normal(size=(32, 6)))
    e4b_d = {li: (Z @ A.T + rng.normal(scale=0.05, size=(n, 24))).astype(np.float16) for li in R1.STUDENT_BAND_157}
    t31b_d = {li: (Z @ B.T + rng.normal(scale=0.05, size=(n, 32))).astype(np.float16) for li in R0.TEACHER_BAND_157}
    ck = _compute_band_only_cka(e4b_d, t31b_d, seed=167992)
    assert ck["band_e4b_L14_19_vs_t31b_L29_33"]["concat_band_cka"] > 0.95
    assert ck["band_e4b_L14_19_vs_t31b_L29_33"]["concat_band_permuted_null_cka"] < 0.25
    pr = _probe_with_within_sign(e4b_d[16].astype(np.float32), y, pids, seed_base=167993, include_within_sign=True)
    assert pr["all_steps"]["true_label"]["r2"] > 0.90
    assert pr["all_steps"]["permuted_label_control"]["r2"] < 0.10
    assert pr["within_sign_nonneg_only"]["true_label"]["r2"] > 0.80
    assert pr["within_sign_neg_only"]["true_label"]["r2"] > 0.80

    # 3) Verify 12-band (12x32=384 PCs) quiet-vs-loud PCA readout on synthetic 400D states
    #    Use realistic n_tr=2400 (matching fit's n_tr/p ratio so sample PCA preserves quiet bands!),
    #    verify BOTH Gram (n_tr<=d) and covariance (n_tr>d) PCA paths, multi-target ridge parity
    #    with R1._ridge_scalar_fit_predict, fit_to_test, AND 5-fold CV!
    n_p_tr, n_p_te, spp_b = 600, 100, 4  # 2,400 train rows, 400 test rows
    n_tr_b, n_te_b, d_syn = n_p_tr * spp_b, n_p_te * spp_b, 400
    pids_tr_b = np.repeat(np.arange(n_p_tr, dtype=np.int32), spp_b)
    pids_te_b = np.repeat(np.arange(n_p_te, dtype=np.int32), spp_b)
    first_tr = np.tile(np.array([1, 1, 0, 0], dtype=np.int32), n_p_tr)
    first_te = np.tile(np.array([1, 1, 0, 0], dtype=np.int32), n_p_te)
    asked_tr = np.tile(np.array([0, 1, 0, 1], dtype=np.int32), n_p_tr)
    asked_te = np.tile(np.array([0, 1, 0, 1], dtype=np.int32), n_p_te)
    raw_tr = _per_problem_flip_binary(first_tr, pids_tr_b, 167994)
    raw_te = _per_problem_flip_binary(first_te, pids_te_b, 167995)

    # 12 cleanly separated variance bands + 16 tiny tail dims
    band_tiers = np.geomspace(100.0, 0.25, PCA_BAND_N_BANDS)
    sigmas = np.concatenate([np.repeat(band_tiers, PCA_BAND_WIDTH), np.full(d_syn - PCA_BAND_TOTAL_PCS, 0.02)])
    U_tr = rng.normal(size=(n_tr_b, d_syn))
    U_te = rng.normal(size=(n_te_b, d_syn))
    Q_rot, _ = np.linalg.qr(rng.normal(size=(d_syn, d_syn)))

    # Verify exact parity between n_tr<=d Gram branch and direct SVD on a wide 600D matrix
    X_wide_tr = rng.normal(size=(410, 600))
    X_wide_ev = rng.normal(size=(20, 600))
    p_wide = _fit_pca_top_k_train_only(X_wide_tr, X_wide_ev, n_pcs=PCA_BAND_TOTAL_PCS)
    Xc_w = X_wide_tr - X_wide_tr.mean(axis=0, keepdims=True)
    _, sv_w, _ = np.linalg.svd(Xc_w, full_matrices=False)
    tot_w = float(np.sum(sv_w ** 2))
    assert abs(p_wide["top384_var_share_of_total"] - float(np.sum(sv_w[:PCA_BAND_TOTAL_PCS] ** 2)) / tot_w) < 1e-10

    # Verify exact parity between batched multi-target Ridge and R1._ridge_scalar_fit_predict
    Z_chk_tr = U_tr[:300, :32]
    Z_chk_ev = U_te[:80, :32]
    y_chk1 = 3.0 * Z_chk_tr[:, 0] - 2.0 * Z_chk_tr[:, 5]
    y_chk2 = (Z_chk_tr[:, 2] > 0.0).astype(np.float64)
    p_multi, a_multi = _tune_and_predict_ridge_band_multi(Z_chk_tr, [y_chk1, y_chk2], pids_tr_b[:300], Z_chk_ev, seed=167999)
    p_ref1 = R1._ridge_scalar_fit_predict(Z_chk_tr, y_chk1, Z_chk_ev, a_multi[0])
    p_ref2 = R1._ridge_scalar_fit_predict(Z_chk_tr, y_chk2, Z_chk_ev, a_multi[1])
    assert float(np.max(np.abs(p_multi[0] - p_ref1))) < 1e-11
    assert float(np.max(np.abs(p_multi[1] - p_ref2))) < 1e-11

    # Case A: fast state y in Band 10 (PC 290, quiet, ~0.003% var) + slow chain in Band 11 (PC 325, quiet)
    y_tr_q = np.rint(8.0 * U_tr[:, 290] + 2.0 * U_tr[:, 0]).astype(np.float64)
    y_te_q = np.rint(8.0 * U_te[:, 290] + 2.0 * U_te[:, 0]).astype(np.float64)
    U_tr_a = U_tr.copy()
    U_te_a = U_te.copy()
    U_tr_a[:, 325] = (2.0 * first_tr - 1.0) * 1.4 + rng.normal(scale=0.2, size=n_tr_b)
    U_te_a[:, 325] = (2.0 * first_te - 1.0) * 1.4 + rng.normal(scale=0.2, size=n_te_b)
    X_tr_a = (U_tr_a * sigmas[None, :]) @ Q_rot.T
    X_te_a = (U_te_a * sigmas[None, :]) @ Q_rot.T
    m_tr_a = {
        "y": y_tr_q, "pids": pids_tr_b, "lengths": np.full(n_tr_b, 3, dtype=np.int32),
        "is_first_introduced_chain": first_tr, "is_asked_chain": asked_tr, "chain_ids": raw_tr,
    }
    m_te_a = {
        "y": y_te_q, "pids": pids_te_b, "lengths": np.full(n_te_b, 3, dtype=np.int32),
        "is_first_introduced_chain": first_te, "is_asked_chain": asked_te, "chain_ids": raw_te,
    }
    res_a = _run_pca_12band_fit_to_test(X_tr_a, m_tr_a, X_te_a, m_te_a, seed_base=167996, n_boot=300)
    b10_r2 = res_a["raw"]["test_all"]["bands"]["band_10"]["fast_state_step_value"]["r2"]
    b11_facc = res_a["raw"]["test_all"]["bands"]["band_11"]["slow_context_chain_first_introduced"]["acc"]
    b11_rawcid = res_a["raw"]["test_all"]["bands"]["band_11"]["sanity_raw_generator_chain_id_unidentifiable"]["acc"]
    assert b10_r2 > 0.70, f"Expected quiet band_10 r2>0.70, got {b10_r2}"
    assert b11_facc > 0.85, f"Expected quiet band_11 chain_first acc>0.85, got {b11_facc}"
    assert 0.35 <= b11_rawcid <= 0.65, f"Expected raw chain_id near chance 0.50, got {b11_rawcid}"
    assert res_a["raw"]["test_all"]["referee_reading_check"]["meets_single_model_criterion_r2_mean_of_bands_9_12"] is True
    assert res_a["whitened"]["test_all"]["referee_reading_check"]["meets_single_model_criterion_r2_mean_of_bands_9_12"] is True
    assert res_a["raw"]["test_all"]["bands"]["top384_all_12bands_concat_384d"]["fast_state_step_value"]["r2"] > 0.70

    # Also verify 5-fold CV path (train-only PCA inside every fold!) on Case A
    res_cv = _run_pca_12band_cv5(X_tr_a, m_tr_a, seed_base=167998, n_folds=5, n_boot=200)
    cv_b10_r2 = res_cv["raw"]["bands"]["band_10"]["fast_state_step_value"]["r2"]
    assert cv_b10_r2 > 0.65, f"Expected cv5 quiet band_10 r2>0.65, got {cv_b10_r2}"
    assert res_cv["raw"]["referee_reading_check"]["meets_single_model_criterion_r2_mean_of_bands_9_12"] is True

    # Case B: fast state y ONLY in loud Band 1 (PC 0) -> quiet bands 9-12 must NOT pass reading
    y_tr_l = np.rint(10.0 * U_tr[:, 0]).astype(np.float64)
    y_te_l = np.rint(10.0 * U_te[:, 0]).astype(np.float64)
    m_tr_b = dict(m_tr_a, y=y_tr_l)
    m_te_b = dict(m_te_a, y=y_te_l)
    res_b = _run_pca_12band_fit_to_test(X_tr_a, m_tr_b, X_te_a, m_te_b, seed_base=167997, n_boot=300)
    b1_r2 = res_b["raw"]["test_all"]["bands"]["band_01"]["fast_state_step_value"]["r2"]
    assert b1_r2 > 0.90, f"Expected loud band_01 r2>0.90, got {b1_r2}"
    assert res_b["raw"]["test_all"]["referee_reading_check"]["meets_single_model_criterion_r2_mean_of_bands_9_12"] is False
    assert res_b["raw"]["test_all"]["referee_reading_check"]["meets_single_model_criterion_r2_concat_128d"] is False

    print(
        f"[ITEM167_R1C_SELF_TEST] PASS | e4b_ll={len(e4b_ll)} t31b_ll={len(t31b_ll)} | "
        f"band_cka={ck['band_e4b_L14_19_vs_t31b_L29_33']['concat_band_cka']:.4f} "
        f"| probe_all={pr['all_steps']['true_label']['r2']:.4f} "
        f"pos={pr['within_sign_nonneg_only']['true_label']['r2']:.4f} "
        f"neg={pr['within_sign_neg_only']['true_label']['r2']:.4f} "
        f"| pca12_quiet_caseA(b10_r2={b10_r2:.3f}, cv5_b10={cv_b10_r2:.3f}, b11_chain={b11_facc:.3f}, raw_cid={b11_rawcid:.3f}) "
        f"pca12_loud_caseB(b1_r2={b1_r2:.3f}, quiet_meets=False)"
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    ap = argparse.ArgumentParser(description="Item 167 R1c (T1c): Pre-value token CKA, running-value probes, and logit lens")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=("band_e4b_only", "full_g4"), default="band_e4b_only")
    ap.add_argument("--r0-pack-npz", type=Path, default=repo_root.parent / "item167_t1c_out" / "item167_t1c_r0_teacher_pack_local.npz")
    ap.add_argument("--e4b-preval-npz", type=Path, default=None, help="Optional pre-captured E4B pre-value states + logit lens NPZ.")
    ap.add_argument("--save-e4b-preval-npz", type=Path, default=None, help="Optional path to save E4B pre-value states + logit lens NPZ.")
    ap.add_argument("--t31b-preval-npz", type=Path, default=None, help="Optional pre-captured 31B pre-value states + logit lens NPZ (full_g4).")
    ap.add_argument("--save-t31b-preval-npz", type=Path, default=None, help="Optional path to save 31B pre-value states + logit lens NPZ (full_g4).")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    if args.out_json is None:
        fname = (
            "exploratory_item167_t1c_r1c_prevalue_band_e4b_report.json"
            if args.mode == "band_e4b_only"
            else "exploratory_item167_t1c_r1c_prevalue_full_report.json"
        )
        args.out_json = SCRIPT_DIR.parent / "v4_reasoning_unlock" / fname

    t0_all = time.time()
    hf_token = os.environ.get("HF_TOKEN") or None
    r0_pack_sha = _sha256_file(args.r0_pack_npz)
    z = np.load(args.r0_pack_npz, allow_pickle=False)
    pack = {k: z[k] for k in z.files}
    assert np.all(pack["fit_step_chain_step_idxs"] >= 1) and np.all(pack["test_step_chain_step_idxs"] >= 1)

    ds = T1C.generate_item167_t1c_datasets()
    assert ds["manifest"]["sha256"]["fit"] == str(pack["fit_dataset_sha256"])
    assert ds["manifest"]["sha256"]["test"] == str(pack["test_dataset_sha256"])

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(STUDENT_HF_ID, token=hf_token)

    print("[ITEM167_R1C] Locating exact pre-value token positions & auditing sign-token leakage...", flush=True)
    fit_meta = _locate_prevalue_records_for_split(
        tok, ds["fit"], ds["fewshot"],
        pack["fit_kept_item_idx"], pack["fit_full_ids_flat"], pack["fit_full_ids_offsets"],
        pack["fit_step_end_in_full_flat"], pack["fit_step_end_offsets"],
        pack["fit_trace_tok_in_full_flat"], pack["fit_trace_offsets"],
    )
    test_meta = _locate_prevalue_records_for_split(
        tok, ds["test"], ds["fewshot"],
        pack["test_kept_global_idx"], pack["test_full_ids_flat"], pack["test_full_ids_offsets"],
        pack["test_step_end_in_full_flat"], pack["test_step_end_offsets"],
    )
    assert np.array_equal(fit_meta["y"].astype(np.int64), pack["fit_step_running_vals"].astype(np.int64))
    assert np.array_equal(test_meta["y"].astype(np.int64), pack["test_step_running_vals"].astype(np.int64))
    print(f"  [ITEM167_R1C AUDIT] fit_leakage={fit_meta['token_leakage_audit']}", flush=True)
    print(f"  [ITEM167_R1C AUDIT] test_leakage={test_meta['token_leakage_audit']}", flush=True)

    # 1) Slice saved 31B L29..L33 fit pre-value states directly from R0 pack (100% coverage)
    t31b_fit_band_from_pack = _extract_t31b_fit_band_from_r0_pack(pack, fit_meta)
    teacher_rev_sha = str(pack["teacher_rev_sha"])

    # 2) E4B extraction + logit lens (or load pre-captured NPZ)
    e4b_npz_sha = None
    if args.e4b_preval_npz is not None:
        rev_e4b, e4b_acts, e4b_ll, e4b_npz_sha = _load_preval_npz(
            args.e4b_preval_npz, r0_pack_sha, R1.STUDENT_ALL_LAYERS, ("fit", "test")
        )
    else:
        assert torch.cuda.is_available(), "CUDA GPU required unless --e4b-preval-npz is supplied"
        dev = torch.device("cuda")
        rev_e4b, e4b_acts, e4b_ll = _extract_model_preval_acts_and_logit_lens(
            STUDENT_HF_ID, "E4B", R1.STUDENT_ALL_LAYERS, {"fit": fit_meta, "test": test_meta}, hf_token, dev
        )
        if args.save_e4b_preval_npz is not None:
            e4b_npz_sha = _save_preval_npz(
                args.save_e4b_preval_npz, r0_pack_sha, STUDENT_HF_ID, rev_e4b, R1.STUDENT_ALL_LAYERS, e4b_acts, e4b_ll
            )
            print(f"  [ITEM167_R1C] Saved E4B pre-value NPZ sha={e4b_npz_sha[:12]}", flush=True)

    # 3) Optional 31B full_g4 extraction + depth-grid + logit lens
    t31b_acts = None
    t31b_ll = None
    t31b_npz_sha = None
    pack_parity_max_abs_diff = None
    if args.mode == "full_g4":
        if args.t31b_preval_npz is not None:
            t31b_rev_chk, t31b_acts, t31b_ll, t31b_npz_sha = _load_preval_npz(
                args.t31b_preval_npz, r0_pack_sha, R0.TEACHER_ALL_LAYERS, ("fit", "test")
            )
        else:
            assert torch.cuda.is_available(), "CUDA GPU required for --mode full_g4 unless --t31b-preval-npz is supplied"
            dev = torch.device("cuda")
            t31b_rev_chk, t31b_acts, t31b_ll = _extract_model_preval_acts_and_logit_lens(
                TEACHER_HF_ID, "31B", R0.TEACHER_ALL_LAYERS, {"fit": fit_meta, "test": test_meta}, hf_token, dev
            )
            if args.save_t31b_preval_npz is not None:
                t31b_npz_sha = _save_preval_npz(
                    args.save_t31b_preval_npz, r0_pack_sha, TEACHER_HF_ID, t31b_rev_chk, R0.TEACHER_ALL_LAYERS, t31b_acts, t31b_ll
                )
                print(f"  [ITEM167_R1C] Saved 31B pre-value NPZ sha={t31b_npz_sha[:12]}", flush=True)
        # Cross-verify freshly extracted 31B fit L29..L33 against saved R0 pack slices
        max_d = 0.0
        for pname in POS_NAMES:
            for li in R0.TEACHER_BAND_157:
                d = float(np.max(np.abs(t31b_acts["fit"][pname][li].astype(np.float32) - t31b_fit_band_from_pack[pname][li].astype(np.float32))))
                max_d = max(max_d, d)
        pack_parity_max_abs_diff = round(max_d, 6)
        assert max_d < 0.05, f"31B fit L29..L33 pre-value parity vs R0 pack failed: max_d={max_d}"
        print(f"  [ITEM167_R1C] 31B vs saved R0 pack fit L29..L33 max_abs_diff={pack_parity_max_abs_diff}", flush=True)

    # 4) Compute CKA (a) and Running-Value Linear Probes (b) on CPU
    fit_y, fit_pids = fit_meta["y"], fit_meta["pids"]
    test_y, test_pids, test_lens = test_meta["y"], test_meta["pids"], test_meta["lengths"]
    fit_m_pos, fit_m_neg = (fit_y >= 0.0), (fit_y < 0.0)
    test_m_pos, test_m_neg = (test_y >= 0.0), (test_y < 0.0)

    cka_report: dict[str, Any] = {}
    probes_report: dict[str, Any] = {}

    for pidx, pname in enumerate(POS_NAMES):
        s_off = pidx * 1000
        print(f"[ITEM167_R1C] Computing CKA & running-value probes at position={pname}...", flush=True)

        # (a) CKA
        t_fit_use = t31b_acts["fit"][pname] if t31b_acts is not None else t31b_fit_band_from_pack[pname]
        if t31b_acts is not None:
            cka_fit_all = R1._compute_cka_suite(e4b_acts["fit"][pname], t31b_acts["fit"][pname], seed=167801 + s_off)
            cka_fit_pos = R1._compute_cka_suite(
                {li: e4b_acts["fit"][pname][li][fit_m_pos] for li in R1.STUDENT_ALL_LAYERS},
                {li: t31b_acts["fit"][pname][li][fit_m_pos] for li in R0.TEACHER_ALL_LAYERS},
                seed=167803 + s_off,
            )
            cka_fit_neg = R1._compute_cka_suite(
                {li: e4b_acts["fit"][pname][li][fit_m_neg] for li in R1.STUDENT_ALL_LAYERS},
                {li: t31b_acts["fit"][pname][li][fit_m_neg] for li in R0.TEACHER_ALL_LAYERS},
                seed=167804 + s_off,
            )
            cka_test_all = R1._compute_cka_suite(e4b_acts["test"][pname], t31b_acts["test"][pname], seed=167802 + s_off)
            cka_test_pos = R1._compute_cka_suite(
                {li: e4b_acts["test"][pname][li][test_m_pos] for li in R1.STUDENT_ALL_LAYERS},
                {li: t31b_acts["test"][pname][li][test_m_pos] for li in R0.TEACHER_ALL_LAYERS},
                seed=167805 + s_off,
            )
            cka_test_neg = R1._compute_cka_suite(
                {li: e4b_acts["test"][pname][li][test_m_neg] for li in R1.STUDENT_ALL_LAYERS},
                {li: t31b_acts["test"][pname][li][test_m_neg] for li in R0.TEACHER_ALL_LAYERS},
                seed=167806 + s_off,
            )
            m_long = test_lens >= 6
            cka_test_long = R1._compute_cka_suite(
                {li: e4b_acts["test"][pname][li][m_long] for li in R1.STUDENT_ALL_LAYERS},
                {li: t31b_acts["test"][pname][li][m_long] for li in R0.TEACHER_ALL_LAYERS},
                seed=167807 + s_off,
            )
            cka_test_by_len = {}
            for L in T1C.TEST_LENGTHS:
                ml = test_lens == L
                if int(ml.sum()) >= 10:
                    cka_test_by_len[f"L{L}"] = R1._compute_cka_suite(
                        {li: e4b_acts["test"][pname][li][ml] for li in R1.STUDENT_ALL_LAYERS},
                        {li: t31b_acts["test"][pname][li][ml] for li in R0.TEACHER_ALL_LAYERS},
                        seed=167810 + s_off + L,
                    )
            cka_report[pname] = {
                "token_leakage_audit_fit": fit_meta["token_leakage_audit"][pname],
                "fit_L2_4_all": cka_fit_all,
                "fit_L2_4_within_sign_nonneg": cka_fit_pos,
                "fit_L2_4_within_sign_neg": cka_fit_neg,
                "test_all_L2_16": cka_test_all,
                "test_all_within_sign_nonneg": cka_test_pos,
                "test_all_within_sign_neg": cka_test_neg,
                "test_long_L6_16": cka_test_long,
                "test_by_length": cka_test_by_len,
            }
        else:
            cka_fit_all = _compute_band_only_cka(e4b_acts["fit"][pname], t_fit_use, seed=167801 + s_off)
            cka_fit_pos = _compute_band_only_cka(
                {li: e4b_acts["fit"][pname][li][fit_m_pos] for li in R1.STUDENT_BAND_157},
                {li: t_fit_use[li][fit_m_pos] for li in R0.TEACHER_BAND_157},
                seed=167803 + s_off,
            )
            cka_fit_neg = _compute_band_only_cka(
                {li: e4b_acts["fit"][pname][li][fit_m_neg] for li in R1.STUDENT_BAND_157},
                {li: t_fit_use[li][fit_m_neg] for li in R0.TEACHER_BAND_157},
                seed=167804 + s_off,
            )
            cka_report[pname] = {
                "token_leakage_audit_fit": fit_meta["token_leakage_audit"][pname],
                "fit_L2_4_band_only_all": cka_fit_all,
                "fit_L2_4_band_only_within_sign_nonneg": cka_fit_pos,
                "fit_L2_4_band_only_within_sign_neg": cka_fit_neg,
                "depth_grid_and_test_cka_status": "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
            }

        # (b) Running-value linear probes (+ permuted control)
        # Depth-grid probes
        grid_probes: dict[str, Any] = {}
        for dp, sl, tl in zip(R0.DEPTH_GRID_PCTS, R1.STUDENT_DEPTH_GRID_LAYERS, R0.TEACHER_DEPTH_GRID_LAYERS):
            s_fit_p = _probe_with_within_sign(e4b_acts["fit"][pname][sl], fit_y, fit_pids, seed_base=167710 + s_off + dp)
            s_test_p = _probe_with_within_sign(e4b_acts["test"][pname][sl], test_y, test_pids, seed_base=167730 + s_off + dp)
            s_pred_te = R1._ridge_scalar_fit_predict(
                e4b_acts["fit"][pname][sl], fit_y, e4b_acts["test"][pname][sl],
                s_fit_p["all_steps"]["true_label"]["median_cv_alpha_mult"],
            )
            s_f2t_by_l = {
                f"L{L}": R1._score_scalar_predictions(test_y[test_lens == L], s_pred_te[test_lens == L], test_pids[test_lens == L], n_boot=1000, seed=167750 + s_off + dp + L)
                for L in T1C.TEST_LENGTHS
                if int((test_lens == L).sum()) >= 5
            }

            if t31b_acts is not None:
                t_fit_p = _probe_with_within_sign(t31b_acts["fit"][pname][tl], fit_y, fit_pids, seed_base=167700 + s_off + dp)
                t_test_p = _probe_with_within_sign(t31b_acts["test"][pname][tl], test_y, test_pids, seed_base=167720 + s_off + dp)
                t_pred_te = R1._ridge_scalar_fit_predict(
                    t31b_acts["fit"][pname][tl], fit_y, t31b_acts["test"][pname][tl],
                    t_fit_p["all_steps"]["true_label"]["median_cv_alpha_mult"],
                )
                t_f2t_by_l = {
                    f"L{L}": R1._score_scalar_predictions(test_y[test_lens == L], t_pred_te[test_lens == L], test_pids[test_lens == L], n_boot=1000, seed=167740 + s_off + dp + L)
                    for L in T1C.TEST_LENGTHS
                    if int((test_lens == L).sum()) >= 5
                }
                t_f2t_all = R1._score_scalar_predictions(test_y, t_pred_te, test_pids, n_boot=2000, seed=167760 + s_off + dp)
            else:
                t_fit_p = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
                t_test_p = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
                t_f2t_all = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
                t_f2t_by_l = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"

            grid_probes[f"d{dp}"] = {
                "depth_pct": int(dp),
                "teacher_layer": int(tl),
                "student_layer": int(sl),
                "fit_5fold_cv": {"teacher_31b": t_fit_p, "student_e4b": s_fit_p},
                "test_5fold_cv": {"teacher_31b": t_test_p, "student_e4b": s_test_p},
                "fit_to_test_transfer": {
                    "teacher_31b_all": t_f2t_all,
                    "student_e4b_all": R1._score_scalar_predictions(test_y, s_pred_te, test_pids, n_boot=2000, seed=167770 + s_off + dp),
                    "teacher_31b_by_length": t_f2t_by_l,
                    "student_e4b_by_length": s_f2t_by_l,
                },
            }

        # Band-concat probes (ALWAYS available for 31B on fit from saved R0 pack, plus E4B fit+test, plus 31B test in full_g4)
        t_fit_bcat = np.concatenate([t_fit_use[tl].astype(np.float32) for tl in R0.TEACHER_BAND_157], axis=1)
        s_fit_bcat = np.concatenate([e4b_acts["fit"][pname][sl].astype(np.float32) for sl in R1.STUDENT_BAND_157], axis=1)
        s_test_bcat = np.concatenate([e4b_acts["test"][pname][sl].astype(np.float32) for sl in R1.STUDENT_BAND_157], axis=1)
        band_probe: dict[str, Any] = {
            "fit_5fold_cv": {
                "teacher_L29_33": _probe_with_within_sign(t_fit_bcat, fit_y, fit_pids, seed_base=167780 + s_off),
                "student_L14_19": _probe_with_within_sign(s_fit_bcat, fit_y, fit_pids, seed_base=167781 + s_off),
            },
            "test_5fold_cv": {
                "teacher_L29_33": (
                    _probe_with_within_sign(
                        np.concatenate([t31b_acts["test"][pname][tl].astype(np.float32) for tl in R0.TEACHER_BAND_157], axis=1),
                        test_y, test_pids, seed_base=167782 + s_off,
                    )
                    if t31b_acts is not None
                    else "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
                ),
                "student_L14_19": _probe_with_within_sign(s_test_bcat, test_y, test_pids, seed_base=167783 + s_off),
            },
        }
        del t_fit_bcat, s_fit_bcat, s_test_bcat

        probes_report[pname] = {
            "token_leakage_audit_fit": fit_meta["token_leakage_audit"][pname],
            "token_leakage_audit_test": test_meta["token_leakage_audit"][pname],
            "by_depth_grid": grid_probes,
            "band_concat_L14_19_vs_L29_33": band_probe,
        }
        t_b = band_probe["fit_5fold_cv"]["teacher_L29_33"]["all_steps"]["true_label"]["r2"]
        s_b = band_probe["fit_5fold_cv"]["student_L14_19"]["all_steps"]["true_label"]["r2"]
        c_b = (
            cka_report[pname]["fit_L2_4_all"]["band_e4b_L14_19_vs_t31b_L29_33"]["concat_band_cka"]
            if t31b_acts is not None
            else cka_report[pname]["fit_L2_4_band_only_all"]["band_e4b_L14_19_vs_t31b_L29_33"]["concat_band_cka"]
        )
        print(
            f"  [ITEM167_R1C:{pname}] fit_band_concat_CKA={c_b:.4f} | fit_band_probe R^2: 31B={t_b:.4f} E4B={s_b:.4f} "
            f"(tok_id_leakage_R^2={fit_meta['token_leakage_audit'][pname]['cur_tok_identity_r2_on_running_val']:.4f})",
            flush=True,
        )

    # 5) 12-Band (12 x 32 = 384 PCs) Quiet-vs-Loud PCA Readout at `eq_tok` (Author's Reply 2026-12-03 11:56 PT;
    #    ZERO additional forward passes; PCA & whitening fit strictly on training rows ONLY)
    print("[ITEM167_R1C] Running 12-band (12x32 PCA) quiet-vs-loud readout at eq_tok (raw & whitened)...", flush=True)
    t_pca0 = time.time()
    e4b_eq_fit = e4b_acts["fit"]["eq_tok"]
    e4b_eq_test = e4b_acts["test"]["eq_tok"]
    t31b_eq_fit = t31b_acts["fit"]["eq_tok"] if t31b_acts is not None else t31b_fit_band_from_pack["eq_tok"]
    t31b_eq_test = t31b_acts["test"]["eq_tok"] if t31b_acts is not None else None

    pca12_e4b: dict[str, Any] = {"by_depth_grid": {}, "mid_band_single_layer": {}, "band_concat_L14_19": {}}
    pca12_31b: dict[str, Any] = {"by_depth_grid": {}, "mid_band_single_layer": {}, "band_concat_L29_33": {}}

    for dp, sl, tl in zip(R0.DEPTH_GRID_PCTS, R1.STUDENT_DEPTH_GRID_LAYERS, R0.TEACHER_DEPTH_GRID_LAYERS):
        print(f"  [PCA12:eq_tok] E4B d{dp} (L{sl})...", flush=True)
        pca12_e4b["by_depth_grid"][f"d{dp}"] = {
            "depth_pct": int(dp),
            "layer": int(sl),
            "fit_5fold_cv": _run_pca_12band_cv5(e4b_eq_fit[sl], fit_meta, seed_base=168100 + dp),
            "fit_to_test": _run_pca_12band_fit_to_test(e4b_eq_fit[sl], fit_meta, e4b_eq_test[sl], test_meta, seed_base=168200 + dp),
        }
        if t31b_eq_test is not None:
            print(f"  [PCA12:eq_tok] 31B d{dp} (L{tl})...", flush=True)
            pca12_31b["by_depth_grid"][f"d{dp}"] = {
                "depth_pct": int(dp),
                "layer": int(tl),
                "fit_5fold_cv": _run_pca_12band_cv5(t31b_eq_fit[tl], fit_meta, seed_base=168300 + dp),
                "fit_to_test": _run_pca_12band_fit_to_test(t31b_eq_fit[tl], fit_meta, t31b_eq_test[tl], test_meta, seed_base=168400 + dp),
            }
        else:
            pca12_31b["by_depth_grid"][f"d{dp}"] = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"

    # Matched single mid-band layers (E4B L16 vs 31B L31 — both available immediately in band_e4b_only!)
    e4b_mid_l, t31b_mid_l = 16, 31
    print(f"  [PCA12:eq_tok] Mid-band single layers E4B L{e4b_mid_l} & 31B L{t31b_mid_l}...", flush=True)
    pca12_e4b["mid_band_single_layer"] = {
        "layer": e4b_mid_l,
        "fit_5fold_cv": _run_pca_12band_cv5(e4b_eq_fit[e4b_mid_l], fit_meta, seed_base=168510),
        "fit_to_test": _run_pca_12band_fit_to_test(e4b_eq_fit[e4b_mid_l], fit_meta, e4b_eq_test[e4b_mid_l], test_meta, seed_base=168520),
    }
    pca12_31b["mid_band_single_layer"] = {
        "layer": t31b_mid_l,
        "fit_5fold_cv": _run_pca_12band_cv5(t31b_eq_fit[t31b_mid_l], fit_meta, seed_base=168530),
        "fit_to_test": (
            _run_pca_12band_fit_to_test(t31b_eq_fit[t31b_mid_l], fit_meta, t31b_eq_test[t31b_mid_l], test_meta, seed_base=168540)
            if t31b_eq_test is not None
            else "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
        ),
    }

    # Matched band-concat (E4B L14..19 vs 31B L29..33)
    print("  [PCA12:eq_tok] Band concat E4B L14..19 & 31B L29..33...", flush=True)
    e4b_eq_fit_cat = np.concatenate([e4b_eq_fit[li].astype(np.float32) for li in R1.STUDENT_BAND_157], axis=1)
    e4b_eq_test_cat = np.concatenate([e4b_eq_test[li].astype(np.float32) for li in R1.STUDENT_BAND_157], axis=1)
    t31b_eq_fit_cat = np.concatenate([t31b_eq_fit[li].astype(np.float32) for li in R0.TEACHER_BAND_157], axis=1)
    pca12_e4b["band_concat_L14_19"] = {
        "layers": list(R1.STUDENT_BAND_157),
        "fit_5fold_cv": _run_pca_12band_cv5(e4b_eq_fit_cat, fit_meta, seed_base=168610),
        "fit_to_test": _run_pca_12band_fit_to_test(e4b_eq_fit_cat, fit_meta, e4b_eq_test_cat, test_meta, seed_base=168620),
    }
    if t31b_eq_test is not None:
        t31b_eq_test_cat = np.concatenate([t31b_eq_test[li].astype(np.float32) for li in R0.TEACHER_BAND_157], axis=1)
        t31b_cat_f2t: Any = _run_pca_12band_fit_to_test(t31b_eq_fit_cat, fit_meta, t31b_eq_test_cat, test_meta, seed_base=168640)
        del t31b_eq_test_cat
    else:
        t31b_cat_f2t = "PENDING_NEXT_G4_SESSION_FULL_G4_MODE"
    pca12_31b["band_concat_L29_33"] = {
        "layers": list(R0.TEACHER_BAND_157),
        "fit_5fold_cv": _run_pca_12band_cv5(t31b_eq_fit_cat, fit_meta, seed_base=168630),
        "fit_to_test": t31b_cat_f2t,
    }
    del e4b_eq_fit_cat, e4b_eq_test_cat, t31b_eq_fit_cat

    def _pair_reading_verdict(e4b_blk: dict[str, Any], t31b_blk: Any, proto: str, sub: str | None) -> dict[str, Any]:
        out_v: dict[str, Any] = {}
        for smode in ("raw", "whitened"):
            eb = e4b_blk[proto][smode] if sub is None else e4b_blk[proto][smode][sub]
            er = eb["referee_reading_check"]
            if isinstance(t31b_blk, dict) and isinstance(t31b_blk.get(proto), dict):
                tb = t31b_blk[proto][smode] if sub is None else t31b_blk[proto][smode][sub]
                tr = tb["referee_reading_check"]
                both_mean_r2 = bool(er["meets_single_model_criterion_r2_mean_of_bands_9_12"] and tr["meets_single_model_criterion_r2_mean_of_bands_9_12"])
                both_concat_r2 = bool(er["meets_single_model_criterion_r2_concat_128d"] and tr["meets_single_model_criterion_r2_concat_128d"])
                both_ex = bool(er["meets_single_model_criterion_exact_round_acc"] and tr["meets_single_model_criterion_exact_round_acc"])
                out_v[smode] = {
                    "e4b_quiet_mean_r2": er["quiet_bands_09_12_mean_r2"],
                    "e4b_loud_b1_r2": er["loudest_band_01_r2"],
                    "e4b_meets_r2_mean": er["meets_single_model_criterion_r2_mean_of_bands_9_12"],
                    "t31b_quiet_mean_r2": tr["quiet_bands_09_12_mean_r2"],
                    "t31b_loud_b1_r2": tr["loudest_band_01_r2"],
                    "t31b_meets_r2_mean": tr["meets_single_model_criterion_r2_mean_of_bands_9_12"],
                    "both_models_meet_reading_r2_mean": both_mean_r2,
                    "both_models_meet_reading_r2_concat_128d": both_concat_r2,
                    "both_models_meet_reading_exact_round_acc": both_ex,
                    "verdict_r2_mean": "QUIET_DIRECTIONS_CARRY_REASONING_STATE" if both_mean_r2 else "NOT_MET",
                }
            else:
                out_v[smode] = {
                    "e4b_quiet_mean_r2": er["quiet_bands_09_12_mean_r2"],
                    "e4b_loud_b1_r2": er["loudest_band_01_r2"],
                    "e4b_meets_r2_mean": er["meets_single_model_criterion_r2_mean_of_bands_9_12"],
                    "t31b_status": "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
                    "verdict_r2_mean": "PARTIAL_E4B_ONLY_PENDING_31B_G4",
                }
        return out_v

    two_model_summary: dict[str, Any] = {
        "mid_band_L16_vs_L31_fit_5fold_cv": _pair_reading_verdict(pca12_e4b["mid_band_single_layer"], pca12_31b["mid_band_single_layer"], "fit_5fold_cv", None),
        "band_concat_L14_19_vs_L29_33_fit_5fold_cv": _pair_reading_verdict(pca12_e4b["band_concat_L14_19"], pca12_31b["band_concat_L29_33"], "fit_5fold_cv", None),
        "mid_band_L16_vs_L31_fit_to_test_all": _pair_reading_verdict(pca12_e4b["mid_band_single_layer"], pca12_31b["mid_band_single_layer"], "fit_to_test", "test_all"),
        "band_concat_L14_19_vs_L29_33_fit_to_test_all": _pair_reading_verdict(pca12_e4b["band_concat_L14_19"], pca12_31b["band_concat_L29_33"], "fit_to_test", "test_all"),
    }
    for dp in R0.DEPTH_GRID_PCTS:
        two_model_summary[f"depth_d{dp}_fit_5fold_cv"] = _pair_reading_verdict(pca12_e4b["by_depth_grid"][f"d{dp}"], pca12_31b["by_depth_grid"][f"d{dp}"], "fit_5fold_cv", None)
        two_model_summary[f"depth_d{dp}_fit_to_test_all"] = _pair_reading_verdict(pca12_e4b["by_depth_grid"][f"d{dp}"], pca12_31b["by_depth_grid"][f"d{dp}"], "fit_to_test", "test_all")

    pca12_report = {
        "source_directive": "AUTHOR'S REPLY 2026-12-03 11:56 PT (analysis add-on to Item 167 R1c; zero new forward passes; pre-committed before R1c runs)",
        "position": "eq_tok",
        "n_bands": PCA_BAND_N_BANDS,
        "pcs_per_band": PCA_BAND_WIDTH,
        "total_pcs": PCA_BAND_TOTAL_PCS,
        "quiet_third_bands_1indexed": list(PCA_QUIET_THIRD_BANDS),
        "pca_and_whitening_fit_scope": "strictly train rows only (fit split for fit_to_test; outer fold train split for fit_5fold_cv)",
        "targets": {
            "fast_state_step_value": "current step running integer value (exact quantity R1c probes; ridge R^2 chance=0.0, exact_round_acc chance=train-mode accuracy)",
            "slow_context_chain_first_introduced": "text-identifiable chain membership: 1 if step belongs to chain introduced first in problem (interleave[0]), else 0 (exact 50/50 per problem, chance=0.50)",
            "slow_context_chain_is_asked": "text-identifiable goal-relevant chain membership: 1 if step belongs to asked chain, else 0 (exact 50/50 per problem, chance=0.50)",
            "slow_context_same_chain_within_problem_cos": "label-convention-free diagnostic (L>=3): per step, whether mean band cosine to same-chain steps exceeds other-chain steps within the same problem (chance=0.50)",
            "sanity_raw_generator_chain_id_unidentifiable": "raw generator coin-flip chain_id in {0,1} (expected ~0.50; confirms zero generator leakage)",
        },
        "referee_reading_rule": "quiet directions carry reasoning state ONLY IF quietest third of bands (9-12) predicts step value above chance with 95% CI excluding chance, at both models, and at least half as well as loudest band (band 1)",
        "elapsed_s": round(time.time() - t_pca0, 1),
        "referee_reading_two_model_summary": two_model_summary,
        "student_e4b": pca12_e4b,
        "teacher_31b": pca12_31b,
    }
    mb_s = two_model_summary["mid_band_L16_vs_L31_fit_5fold_cv"]["raw"]
    print(
        f"  [PCA12:eq_tok] DONE in {pca12_report['elapsed_s']}s | mid_band fit_5fold raw: "
        f"E4B(b1={mb_s['e4b_loud_b1_r2']:.4f}, q9-12={mb_s['e4b_quiet_mean_r2']:.4f}) "
        f"31B(b1={mb_s.get('t31b_loud_b1_r2')}, q9-12={mb_s.get('t31b_quiet_mean_r2')}) -> {mb_s['verdict_r2_mean']}",
        flush=True,
    )

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "item": "item167_t1c_r1c_prevalue_probe_cka_logitlens",
        "mode": args.mode,
        "source_directive": "REFEREE NOTE 2026-12-02 20:25 PT Points 2 & 3 + AUTHOR'S REPLY 2026-12-03 11:56 PT (12-band PCA quiet-vs-loud add-on at eq_tok)",
        "student_training_performed": False,
        "prior_r1_step_end_label": PRIOR_R1_STEP_END_LABEL,
        "prior_r1_report_sha256": "9e67c9c43bb6",
        "position_definitions_and_tokenizer_audit": {
            "eq_tok": "PRIMARY STRICTLY LEAK-FREE PRE-VALUE TOKEN: always 100% identically ' =' (zero value and zero sign leakage; cur_tok_identity_r2 == 0.0).",
            "pv_char_tok": "LITERAL LAST TOKEN BEFORE VALUE'S FIRST TOKEN (digit_toks[0] - 1): next token is value's first char (' -' for neg, '0'..'9' for non-neg). NOTE: Gemma-4 SentencePiece merges ' -' for negatives vs standalone ' ' for non-negatives, so cur_tok (' =' vs ' ') leaks sign(val) with 1-bit R^2 ~ 0.674 — use eq_tok or within-sign subsets for leak-free probes/CKA!",
            "pv_digit_tok": "TOKEN STRICTLY BEFORE FIRST NUMERAL '0'..'9' (' ' for non-neg, ' -' for neg): exact 10-way first-digit logit lens; within-sign subsets ('val >= 0' at ' ', 'val < 0' at ' -') are 100% constant input token (zero sign leakage).",
            "fit_audit": fit_meta["token_leakage_audit"],
            "test_audit": test_meta["token_leakage_audit"],
        },
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "r0_pack_npz_name": args.r0_pack_npz.name,
        "r0_pack_npz_sha256": r0_pack_sha,
        "e4b_preval_npz_sha256": e4b_npz_sha,
        "t31b_preval_npz_sha256": t31b_npz_sha,
        "t31b_vs_r0_pack_fit_band_max_abs_diff": pack_parity_max_abs_diff,
        "models": {
            "teacher": {
                "hf_id": TEACHER_HF_ID,
                "rev_sha": teacher_rev_sha,
                "band_157": list(R0.TEACHER_BAND_157),
                "depth_grid_layers": list(R0.TEACHER_DEPTH_GRID_LAYERS),
                "depth_grid_and_logit_lens_status": "COMPLETE" if args.mode == "full_g4" else "PENDING_NEXT_G4_SESSION",
            },
            "student": {
                "hf_id": STUDENT_HF_ID,
                "rev_sha": rev_e4b,
                "band_157": list(R1.STUDENT_BAND_157),
                "depth_grid_layers": list(R1.STUDENT_DEPTH_GRID_LAYERS),
                "depth_grid_and_logit_lens_status": "COMPLETE",
            },
        },
        "computed_step_counts": {
            "fit_n_problems": int(fit_meta["n_problems"]),
            "fit_n_computed_steps": int(fit_meta["n_steps"]),
            "test_n_problems": int(test_meta["n_problems"]),
            "test_n_computed_steps": int(test_meta["n_steps"]),
        },
        "a_cka_by_position": cka_report,
        "b_running_value_probes_by_position": probes_report,
        "c_logit_lens": {
            "student_e4b": e4b_ll,
            "teacher_31b": t31b_ll if t31b_ll is not None else "PENDING_NEXT_G4_SESSION_FULL_G4_MODE",
        },
        "d_eq_tok_pca_12band_quiet_vs_loud": pca12_report,
        "elapsed_s": round(time.time() - t0_all, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_sha = _sha256_file(args.out_json)
    print(f"[ITEM167_R1C] DONE_OK mode={args.mode} json={args.out_json.name} sha={out_sha[:12]} elapsed_s={report['elapsed_s']}", flush=True)


if __name__ == "__main__":
    main()
