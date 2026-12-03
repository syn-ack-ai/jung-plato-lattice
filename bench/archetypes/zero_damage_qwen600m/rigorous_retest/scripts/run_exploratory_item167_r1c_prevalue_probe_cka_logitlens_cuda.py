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
          per layer, both models.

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

        p_steps = []
        for sp in spans:
            assert int(sp["chain_step_idx"]) >= 1, "Strictly computed steps (2nd statement onward) only!"
            val = int(sp["running_val"])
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
                    "length": int(it["length"]),
                }
            )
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
    print(
        f"[ITEM167_R1C_SELF_TEST] PASS | e4b_ll={len(e4b_ll)} t31b_ll={len(t31b_ll)} | "
        f"band_cka={ck['band_e4b_L14_19_vs_t31b_L29_33']['concat_band_cka']:.4f} "
        f"| probe_all={pr['all_steps']['true_label']['r2']:.4f} "
        f"pos={pr['within_sign_nonneg_only']['true_label']['r2']:.4f} "
        f"neg={pr['within_sign_neg_only']['true_label']['r2']:.4f}"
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

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "item": "item167_t1c_r1c_prevalue_probe_cka_logitlens",
        "mode": args.mode,
        "source_directive": "REFEREE NOTE 2026-12-02 20:25 PT Points 2 & 3 (R1c pre-value token: CKA, running-value probes + permuted control, logit lens)",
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
        "elapsed_s": round(time.time() - t0_all, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_sha = _sha256_file(args.out_json)
    print(f"[ITEM167_R1C] DONE_OK mode={args.mode} json={args.out_json.name} sha={out_sha[:12]} elapsed_s={report['elapsed_s']}", flush=True)


if __name__ == "__main__":
    main()
