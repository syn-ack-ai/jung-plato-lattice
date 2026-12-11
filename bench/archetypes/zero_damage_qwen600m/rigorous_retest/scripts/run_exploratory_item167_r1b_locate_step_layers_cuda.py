#!/usr/bin/env python3
"""
Exploratory Item 167 — R1b: Locate the Step-Tracking Layers on T1c (Two Interleaved Chains, ZERO Training).
(Referee Add-On 2026-12-02 16:10 PT + Referee Correction 16:15 PT.)

STATUS: EXPLORATORY_UNREGISTERED (NO training; pre-committed BEFORE running; base models ONLY:
`google/gemma-4-31B` and `google/gemma-4-E4B`, `bf16`, native single BOS; ZERO task text or
activations in git — numeric curves, window recommendation, and SHA-256 hashes only).

Exact Specification (16:10 PT + 16:15 PT):
  On the kept fit traces and the length-6 and length-8 test traces, for `google/gemma-4-31B`
  base (every 2nd layer [0, 2, ..., 58] + L59 ceiling) and `google/gemma-4-E4B` base
  (every 2nd layer [0, 2, ..., 40] + L41 ceiling):
  1. Logit lens: at every computed step-end token (2nd statement onward of each chain), apply
     the model's exact final norm + lm_head; report the share of steps where the correct step
     value is the top-1 prediction, per layer.
  2. Activation patching (16:15 PT exact T1c rule): for each problem (L in {4, 6, 8}), pick a
     same-length donor problem with a different value at the ASKED chain's second statement
     (`asked_stmt2_val_D != asked_stmt2_val_R`). Replace the recipient's state at one layer with
     the donor's state at the end token of the asked chain's second statement (primary) AND at
     its pre-value ' =' token (companion). Report, per layer:
       - Share of later ASKED-chain steps and final answers following `val_R + (val2_D - val2_R)`
       - Share of later UNASKED-chain steps remaining unchanged (chain-specificity check!)
       - Control: patch with the recipient's own state (effect MUST be 0.000, asserted!).
  3. Beside each curve: R1 problem-grouped 5-fold CV linear probe accuracy for the computed
     running value, per layer (+ permuted-label control).
  4. Report the layer window where all three rise together, per model. If it differs from
     `L29..L33` (teacher) or `L14..L19` (student), state the window R2 would use instead,
     recorded BEFORE R2 runs in the next G4 session.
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
from transformers import StoppingCriteria, StoppingCriteriaList

SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (SCRIPT_DIR, SCRIPT_DIR.parent, SCRIPT_DIR.parent / "v4_reasoning_unlock"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import extract_partb_108_109_110_111_113b_cuda as PB
import item167_t1c_interleaved_chains as T1C
import run_exploratory_item167_r1_student_probe_cka_cuda as R1

TEACHER_HF_ID = "google/gemma-4-31B"
STUDENT_HF_ID = "google/gemma-4-E4B"
DEFAULT_TEACHER_WINDOW = (29, 30, 31, 32, 33)
DEFAULT_STUDENT_WINDOW = (14, 15, 16, 17, 18, 19)
PATCH_LENGTHS = (4, 6, 8)
N_PATCH_PER_LENGTH = 32


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _get_final_norm_lm_head_softcap(model):
    norm_mod = None
    if hasattr(model, "model"):
        m = model.model
        if hasattr(m, "language_model") and hasattr(m.language_model, "norm"):
            norm_mod = m.language_model.norm
        elif hasattr(m, "norm"):
            norm_mod = m.norm
    if norm_mod is None:
        raise RuntimeError("Could not locate final norm module")
    lm_head = getattr(model, "lm_head", None) or (model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None)
    if lm_head is None:
        raise RuntimeError("Could not locate lm_head")
    softcap = None
    cfg = getattr(model, "config", None)
    if cfg is not None:
        for obj in (getattr(cfg, "text_config", None), cfg):
            if obj is not None:
                sc = getattr(obj, "final_logit_softcapping", None)
                if sc is not None and float(sc) > 0.0:
                    softcap = float(sc)
                    break
    return norm_mod, lm_head, softcap


def _locate_step_value_token_spans(
    tok,
    prompt_text: str,
    clean_trace: str,
    step_val_char_spans: list[tuple[int, int, int, int, int, int]],
) -> list[dict[str, Any]]:
    full_text = prompt_text + clean_trace
    trace_c0 = len(prompt_text)
    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    raw_ids = list(enc["input_ids"])
    offs = list(enc["offset_mapping"])
    bos_id = tok.bos_token_id
    if bos_id is not None and (not raw_ids or raw_ids[0] != int(bos_id)):
        full_ids = [int(bos_id)] + raw_ids
        t_shift = 1
    else:
        full_ids = raw_ids
        t_shift = 0

    spans_out = []
    for vs, ve, rval, snum, cid, cstep in step_val_char_spans:
        assert cstep >= 1
        abs_vs = trace_c0 + vs
        abs_ve = trace_c0 + ve
        eq_char = full_text.rfind("=", max(trace_c0, abs_vs - 5), abs_vs)
        assert eq_char >= trace_c0
        eq_hits = [ti + t_shift for ti, (cs, ce) in enumerate(offs) if cs <= eq_char < ce]
        val_hits = [ti + t_shift for ti, (cs, ce) in enumerate(offs) if ce > abs_vs and cs < abs_ve]
        assert eq_hits and val_hits
        eq_tok = int(eq_hits[-1])
        full_val_toks = list(range(eq_tok + 1, int(val_hits[-1]) + 1))
        spans_out.append(
            {
                "full_ids": full_ids,
                "eq_tok": eq_tok,
                "val_toks": full_val_toks,
                "digit_toks": [int(x) for x in val_hits],
                "end_tok": int(val_hits[-1]),
                "running_val": int(rval),
                "trace_line_idx": int(snum) - 1,
                "chain_id": int(cid),
                "chain_step_idx": int(cstep),
            }
        )
    return spans_out


def _build_asked_stmt2_disjoint_donors(items: list[dict[str, Any]], seed: int) -> list[int]:
    """Assign each T1c problem i a same-length donor j != i with asked_stmt2_val_j != asked_stmt2_val_i."""
    n = len(items)
    assert n >= 2
    rng = np.random.default_rng(seed)
    for _ in range(500):
        perm = rng.permutation(n).tolist()
        if all(perm[i] != i and int(items[perm[i]]["asked_stmt2_val"]) != int(items[i]["asked_stmt2_val"]) for i in range(n)):
            return perm
    out = []
    for i in range(n):
        cands = [j for j in range(n) if j != i and int(items[j]["asked_stmt2_val"]) != int(items[i]["asked_stmt2_val"])]
        assert cands
        out.append(int(cands[int(rng.integers(0, len(cands)))]))
    return out


def _parse_t1c_suffix_values(suffix_text: str, item: dict[str, Any], after_trace_idx: int) -> tuple[dict[str, int], int | None]:
    """Parse generated variable values for computed steps strictly after `after_trace_idx`, plus final Answer."""
    later_vars = {st["lhs"] for st in item["computed_steps"] if st["trace_line_idx"] > after_trace_idx}
    vals_by_var: dict[str, int] = {}
    ans_val: int | None = None
    for ln in suffix_text.splitlines():
        s = ln.strip()
        if not s:
            if ans_val is not None:
                break
            continue
        if s.startswith("Problem:"):
            break
        m_a = T1C.ANS_LINE_RE.match(s)
        if m_a is not None:
            ans_val = int(m_a.group(1))
            break
        m_s = T1C.STEP_LINE_RE.match(s)
        if m_s is not None and m_s.group(1) in later_vars:
            vals_by_var[m_s.group(1)] = int(m_s.group(5))
    return vals_by_var, ans_val


class _SuffixStopCriteria(StoppingCriteria):
    def __init__(self, tok, prompt_width: int):
        super().__init__()
        self.tok = tok
        self.prompt_width = int(prompt_width)
        self.done: list[bool] | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        bs = input_ids.shape[0]
        if self.done is None:
            self.done = [False] * bs
        gp = input_ids[:, self.prompt_width :]
        if gp.shape[1] < 2:
            return False
        for i in range(bs):
            if self.done[i]:
                continue
            txt = self.tok.decode(gp[i].tolist(), skip_special_tokens=True)
            if "\n\n" in txt or "\nProblem:" in txt:
                self.done[i] = True
            else:
                for ln in txt.split("\n")[:-1]:
                    if T1C.ANS_LINE_RE.match(ln):
                        self.done[i] = True
                        break
        return all(self.done)


def _locate_joint_window(layer_rows: list[dict[str, Any]], window_size: int) -> dict[str, Any]:
    layers = [int(r["layer"]) for r in layer_rows]
    ll = np.array([float(r["logit_lens_full_val_top1"]) for r in layer_rows], dtype=np.float64)
    pe = np.array([float(r["patch_end_final_follow_donor"]) for r in layer_rows], dtype=np.float64)
    pp = np.array([float(r["patch_preval_final_follow_donor"]) for r in layer_rows], dtype=np.float64)
    pr = np.array([float(r["probe_r2"]) for r in layer_rows], dtype=np.float64)
    p_comb = np.maximum(pe, pp)

    def _norm01(v: np.ndarray) -> np.ndarray:
        lo, hi = float(np.min(v)), float(np.max(v))
        return np.zeros_like(v) if (hi - lo < 1e-6) else np.clip((v - lo) / (hi - lo), 0.0, 1.0)

    def _rise_layer(v: np.ndarray, frac: float = 0.25) -> int:
        hits = np.where(_norm01(v) >= frac)[0]
        return int(layers[int(hits[0])]) if len(hits) > 0 else int(layers[-1])

    joint_activity = (_norm01(ll) * _norm01(p_comb) * _norm01(pr)) ** (1.0 / 3.0)
    best_lo, best_score = layers[0], -1.0
    max_layer = layers[-1]
    for lo in range(0, max_layer - window_size + 2):
        hi = lo + window_size - 1
        sub = [joint_activity[i] for i, ly in enumerate(layers) if lo <= ly <= hi]
        if sub and float(np.mean(sub)) > best_score:
            best_score = float(np.mean(sub))
            best_lo = lo
    return {
        "onset_25pct_layer": {"logit_lens": _rise_layer(ll, 0.25), "patching_max": _rise_layer(p_comb, 0.25), "r1_probe": _rise_layer(pr, 0.25)},
        "peak_patching_layer": int(layers[int(np.argmax(p_comb))]),
        "peak_patching_end_value": round(float(np.max(pe)), 5),
        "peak_patching_preval_value": round(float(np.max(pp)), 5),
        "best_joint_window_layers": list(range(best_lo, best_lo + window_size)),
        "best_joint_activity_score": round(float(best_score), 5),
    }


@torch.no_grad()
def _run_model_r1b(
    hf_id: str,
    model_tag: str,
    default_window: tuple[int, ...],
    ds: dict[str, Any],
    pack: dict[str, np.ndarray],
    hf_token: str | None,
    dev: torch.device,
    n_patch_per_len: int = N_PATCH_PER_LENGTH,
) -> dict[str, Any]:
    t0 = time.time()
    print(f"\n[ITEM167_R1B:{model_tag}] Loading {hf_id}...", flush=True)
    model, tok, rev_sha = PB._load_model_bf16(hf_id, hf_token)
    layers, _emb = PB._find_decoder_layers_and_embed(model)
    norm_mod, lm_head, softcap = _get_final_norm_lm_head_softcap(model)
    n_layers = len(layers)
    eval_layers = list(range(0, n_layers, 2))
    if (n_layers - 1) not in eval_layers:
        eval_layers.append(n_layers - 1)
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id)
    fewshot = ds["fewshot"]
    d_model = int(model.get_input_embeddings().weight.shape[1])

    fit_items = ds["fit"]
    kept_fit_idxs = pack["fit_kept_item_idx"].tolist()
    traces_all: list[dict[str, Any]] = []
    for pid_local, orig_idx in enumerate(kept_fit_idxs):
        it = fit_items[int(orig_idx)]
        ptxt = T1C.build_trace_prompt(it["problem"], fewshot)
        v = T1C.verify_trace_and_extract_spans(it["gold_trace"], it)
        assert v["all_steps_and_final_correct"]
        spans = _locate_step_value_token_spans(tok, ptxt, v["clean_trace"], v["step_val_char_spans"])
        traces_all.append({"group": "fit", "length": int(it["length"]), "problem_id": pid_local, "item": it, "spans": spans})

    base_pid = len(traces_all)
    for L in (6, 8):
        for it in ds["test_by_len"][L]:
            ptxt = T1C.build_trace_prompt(it["problem"], fewshot)
            v = T1C.verify_trace_and_extract_spans(it["gold_trace"], it)
            assert v["all_steps_and_final_correct"]
            spans = _locate_step_value_token_spans(tok, ptxt, v["clean_trace"], v["step_val_char_spans"])
            traces_all.append({"group": f"test_L{L}", "length": int(L), "problem_id": base_pid, "item": it, "spans": spans})
            base_pid += 1

    # Verify norm + lm_head + softcap parity
    fids0 = traces_all[0]["spans"][0]["full_ids"]
    inp0 = torch.tensor([fids0], dtype=torch.long, device=dev)
    cap_chk: dict[str, torch.Tensor] = {}
    hk0 = layers[n_layers - 1].register_forward_hook(lambda _m, _i, o: cap_chk.__setitem__("last", (o[0] if isinstance(o, tuple) else o).detach()))
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg_full0 = model(input_ids=inp0, use_cache=False).logits[0, -1].float()
            lg_rec0 = lm_head(norm_mod(cap_chk["last"][:, -1:, :])[0, 0]).float()
            if softcap is not None and softcap > 0.0:
                lg_rec0 = float(softcap) * torch.tanh(lg_rec0 / float(softcap))
        assert float(torch.max(torch.abs(lg_full0 - lg_rec0)).item()) < 0.15
    finally:
        hk0.remove()
        del inp0, cap_chk

    # 1) SINGLE B=1 PASS FOR LOGIT LENS + PER-LAYER PROBE STATES (strictly computed step-end tokens!)
    t_ll = time.time()
    n_total_steps = sum(len(tr["spans"]) for tr in traces_all)
    probe_states = {li: np.empty((n_total_steps, d_model), dtype=np.float16) for li in eval_layers}
    probe_y = np.empty(n_total_steps, dtype=np.float64)
    probe_pids = np.empty(n_total_steps, dtype=np.int32)
    ll_full_hits = {li: 0 for li in eval_layers}
    ll_first_digit_hits = {li: 0 for li in eval_layers}
    ll_grp_hits = {g: {li: 0 for li in eval_layers} for g in (0, 1, 2)}
    ll_grp_steps = {0: 0, 1: 0, 2: 0}

    cap: dict[int, torch.Tensor] = {}
    hooks = [
        layers[li].register_forward_hook(lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach()))
        for li in eval_layers
    ]
    try:
        step_cursor = 0
        for ti, tr in enumerate(traces_all):
            fids = tr["spans"][0]["full_ids"]
            grp_code = 0 if tr["group"] == "fit" else (1 if tr["group"] == "test_L6" else 2)
            inp = torch.tensor([fids], dtype=torch.long, device=dev)
            cap.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                PB._forward_hidden_only(model, inp, torch.ones_like(inp))

            pred_positions, target_ids, step_slices, end_positions = [], [], [], []
            for sp in tr["spans"]:
                s0 = len(pred_positions)
                for p in sp["val_toks"]:
                    pred_positions.append(p - 1)
                    target_ids.append(int(fids[p]))
                fd_rel = sp["val_toks"].index(sp["digit_toks"][0])
                step_slices.append((s0, len(pred_positions), s0 + fd_rel))
                end_positions.append(sp["end_tok"])
                probe_y[step_cursor] = float(sp["running_val"])
                probe_pids[step_cursor] = int(tr["problem_id"])
                step_cursor += 1
                ll_grp_steps[grp_code] += 1

            pred_pos_t = torch.tensor(pred_positions, dtype=torch.long, device=dev)
            tgt_t = torch.tensor(target_ids, dtype=torch.long, device=dev)
            end_pos_t = torch.tensor(end_positions, dtype=torch.long, device=dev)
            st_a = step_cursor - len(end_positions)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for li in eval_layers:
                    hl = cap[li][0]
                    probe_states[li][st_a:step_cursor] = hl[end_pos_t].to(torch.float16).cpu().numpy()
                    top1 = torch.argmax(lm_head(norm_mod(hl[pred_pos_t].unsqueeze(0))[0]), dim=-1)
                    eq_mask = (top1 == tgt_t).cpu().numpy()
                    for s0, s1, fd_i in step_slices:
                        if bool(np.all(eq_mask[s0:s1])):
                            ll_full_hits[li] += 1
                            ll_grp_hits[grp_code][li] += 1
                        if bool(eq_mask[fd_i]):
                            ll_first_digit_hits[li] += 1
            cap.clear()
            del inp, pred_pos_t, tgt_t, end_pos_t
            if (ti + 1) % 300 == 0 or (ti + 1) == len(traces_all):
                print(f"  [ITEM167_R1B:{model_tag} LL+CAP] {ti+1}/{len(traces_all)} ({time.time()-t_ll:.1f}s)", flush=True)
    finally:
        for hk in hooks:
            hk.remove()
    assert step_cursor == n_total_steps

    # 2) ACTIVATION PATCHING AT ASKED CHAIN'S 2ND STATEMENT (16:15 PT exact rule + self-patch ctrl == 0!)
    t_pt = time.time()
    fit_L4 = [tr for tr in traces_all if tr["group"] == "fit" and tr["length"] == 4][:n_patch_per_len]
    test_L6 = [tr for tr in traces_all if tr["group"] == "test_L6"][:n_patch_per_len]
    test_L8 = [tr for tr in traces_all if tr["group"] == "test_L8"][:n_patch_per_len]
    patch_buckets = []
    for L, bucket in [(4, fit_L4), (6, test_L6), (8, test_L8)]:
        assert len(bucket) >= 8
        d_perm = _build_asked_stmt2_disjoint_donors([b["item"] for b in bucket], seed=167100 + L)
        patch_buckets.append((L, bucket, d_perm))

    bucket_cache = []
    hooks_p = [
        layers[li].register_forward_hook(lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach()))
        for li in eval_layers
    ]
    try:
        for L, bucket, d_perm in patch_buckets:
            pref_end_ids, pref_eq_ids = [], []
            for tr in bucket:
                s_idx = int(tr["item"]["asked_stmt2_trace_idx"])
                sp = tr["spans"][s_idx]
                assert sp["chain_id"] == int(tr["item"]["asked_chain"]) and sp["chain_step_idx"] == 1
                fids = sp["full_ids"]
                pref_end_ids.append(fids[: int(sp["end_tok"]) + 1])
                pref_eq_ids.append(fids[: int(sp["eq_tok"]) + 1])

            def _cap_last_batched(prefs: list[list[int]]) -> dict[int, np.ndarray]:
                ml_b = max(len(x) for x in prefs)
                inp_b = torch.full((len(prefs), ml_b), pad_id, dtype=torch.long, device=dev)
                att_b = torch.zeros((len(prefs), ml_b), dtype=torch.long, device=dev)
                for bi, s in enumerate(prefs):
                    inp_b[bi, ml_b - len(s) :] = torch.tensor(s, dtype=torch.long, device=dev)
                    att_b[bi, ml_b - len(s) :] = 1
                cap.clear()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    PB._forward_hidden_only(model, inp_b, att_b)
                res_s = {li: cap[li][:, ml_b - 1, :].to(torch.float16).cpu().numpy() for li in eval_layers}
                cap.clear()
                del inp_b, att_b
                return res_s

            bucket_cache.append(
                {
                    "L": L,
                    "bucket": bucket,
                    "d_perm": d_perm,
                    "pref_end_ids": pref_end_ids,
                    "pref_eq_ids": pref_eq_ids,
                    "end_states": _cap_last_batched(pref_end_ids),
                    "eq_states": _cap_last_batched(pref_eq_ids),
                }
            )
    finally:
        for hk in hooks_p:
            hk.remove()

    def _run_batched_patched_gen(pref_list: list[list[int]], layer_idx: int | None, patch_vecs: np.ndarray | None, max_new_tokens: int) -> list[str]:
        bs = len(pref_list)
        ml = max(len(x) for x in pref_list)
        inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((bs, ml), dtype=torch.long, device=dev)
        for bi, s in enumerate(pref_list):
            inp[bi, ml - len(s) :] = torch.tensor(s, dtype=torch.long, device=dev)
            att[bi, ml - len(s) :] = 1

        hk = None
        if layer_idx is not None and patch_vecs is not None:
            pv_t = torch.from_numpy(patch_vecs).to(device=dev, dtype=torch.bfloat16)
            patched = [False]

            def _ph(_m, _i, out):
                if patched[0]:
                    return out
                if isinstance(out, tuple):
                    h = out[0]
                    if h.shape[1] == ml:
                        patched[0] = True
                        hn = h.clone()
                        hn[:, ml - 1, :] = pv_t.to(hn.dtype)
                        return (hn,) + out[1:]
                    return out
                if out.shape[1] == ml:
                    patched[0] = True
                    hn = out.clone()
                    hn[:, ml - 1, :] = pv_t.to(hn.dtype)
                    return hn
                return out

            hk = layers[layer_idx].register_forward_hook(_ph)

        sc = StoppingCriteriaList([_SuffixStopCriteria(tok, ml)])
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(
                    input_ids=inp, attention_mask=att, max_new_tokens=int(max_new_tokens),
                    do_sample=False, pad_token_id=pad_id, use_cache=True, stopping_criteria=sc,
                )
            return [tok.decode(g, skip_special_tokens=True) for g in gen[:, ml:].cpu().tolist()]
        finally:
            if hk is not None:
                hk.remove()
            del inp, att

    def _score_t1c_patch_continuations(bucket: list[dict[str, Any]], d_perm: list[int], cont_texts: list[str]) -> dict[str, int]:
        ask_tot = ask_don = ask_rec = 0
        unask_tot = unask_unch = 0
        fin_tot = fin_don = fin_rec = 0
        for bi, (tr, txt) in enumerate(zip(bucket, cont_texts)):
            it = tr["item"]
            don = bucket[d_perm[bi]]["item"]
            delta = int(don["asked_stmt2_val"]) - int(it["asked_stmt2_val"])
            assert delta != 0
            after_idx = int(it["asked_stmt2_trace_idx"])
            vmap, ans_p = _parse_t1c_suffix_values(txt, it, after_idx)
            for st in it["computed_steps"]:
                if st["trace_line_idx"] <= after_idx:
                    continue
                got = vmap.get(st["lhs"])
                if st["is_asked_chain"]:
                    ask_tot += 1
                    if got == int(st["val"]) + delta:
                        ask_don += 1
                    elif got == int(st["val"]):
                        ask_rec += 1
                else:
                    unask_tot += 1
                    if got == int(st["val"]):
                        unask_unch += 1
            fin_tot += 1
            if ans_p == int(it["answer"]) + delta:
                fin_don += 1
            elif ans_p == int(it["answer"]):
                fin_rec += 1
        return {
            "ask_tot": ask_tot, "ask_don": ask_don, "ask_rec": ask_rec,
            "unask_tot": unask_tot, "unask_unch": unask_unch,
            "fin_tot": fin_tot, "fin_don": fin_don, "fin_rec": fin_rec,
        }

    # Mandatory self-patch control (effect MUST be 0.0!)
    ctrl_layers = [eval_layers[len(eval_layers) // 4], eval_layers[len(eval_layers) // 2], eval_layers[(3 * len(eval_layers)) // 4]]
    self_patch_ctrl = {"checked_layers": ctrl_layers, "max_donor_follow_effect": 0.0, "exact_match_vs_unpatched": True}
    for bc in bucket_cache:
        L = bc["L"]
        max_nt = 28 * L + 20
        unp = _run_batched_patched_gen(bc["pref_end_ids"], None, None, max_nt)
        sc_u = _score_t1c_patch_continuations(bc["bucket"], bc["d_perm"], unp)
        for cl in ctrl_layers:
            sp_g = _run_batched_patched_gen(bc["pref_end_ids"], cl, bc["end_states"][cl], max_nt)
            sc_s = _score_t1c_patch_continuations(bc["bucket"], bc["d_perm"], sp_g)
            e_fin = abs(sc_s["fin_don"] - sc_u["fin_don"]) / float(max(1, sc_s["fin_tot"]))
            e_lat = abs(sc_s["ask_don"] - sc_u["ask_don"]) / float(max(1, sc_s["ask_tot"]))
            self_patch_ctrl["max_donor_follow_effect"] = max(self_patch_ctrl["max_donor_follow_effect"], e_fin, e_lat)
            if sp_g != unp:
                self_patch_ctrl["exact_match_vs_unpatched"] = False
            assert e_fin == 0.0 and e_lat == 0.0
    print(f"[ITEM167_R1B:{model_tag}] Self-patch control PASSED: max_effect={self_patch_ctrl['max_donor_follow_effect']:.5f} exact_match={self_patch_ctrl['exact_match_vs_unpatched']}", flush=True)

    patch_end_by_layer, patch_eq_by_layer = {}, {}
    for idx_l, li in enumerate(eval_layers):
        ae = {"ask_tot": 0, "ask_don": 0, "ask_rec": 0, "unask_tot": 0, "unask_unch": 0, "fin_tot": 0, "fin_don": 0, "fin_rec": 0}
        aq = dict(ae)
        for bc in bucket_cache:
            L = bc["L"]
            d_perm = bc["d_perm"]
            max_nt = 28 * L + 20
            g_e = _run_batched_patched_gen(bc["pref_end_ids"], li, bc["end_states"][li][d_perm], max_nt)
            g_q = _run_batched_patched_gen(bc["pref_eq_ids"], li, bc["eq_states"][li][d_perm], max_nt + 8)
            se = _score_t1c_patch_continuations(bc["bucket"], d_perm, g_e)
            sq = _score_t1c_patch_continuations(bc["bucket"], d_perm, g_q)
            for k in ae:
                ae[k] += se[k]
                aq[k] += sq[k]
        patch_end_by_layer[li] = {
            "later_asked_follow_donor": round(ae["ask_don"] / max(1, ae["ask_tot"]), 5),
            "later_asked_follow_recip": round(ae["ask_rec"] / max(1, ae["ask_tot"]), 5),
            "later_unasked_unchanged": round(ae["unask_unch"] / max(1, ae["unask_tot"]), 5),
            "final_follow_donor": round(ae["fin_don"] / max(1, ae["fin_tot"]), 5),
            "final_follow_recip": round(ae["fin_rec"] / max(1, ae["fin_tot"]), 5),
        }
        patch_eq_by_layer[li] = {
            "later_asked_follow_donor": round(aq["ask_don"] / max(1, aq["ask_tot"]), 5),
            "later_unasked_unchanged": round(aq["unask_unch"] / max(1, aq["unask_tot"]), 5),
            "final_follow_donor": round(aq["fin_don"] / max(1, aq["fin_tot"]), 5),
            "final_follow_recip": round(aq["fin_rec"] / max(1, aq["fin_tot"]), 5),
        }
        if (idx_l + 1) % 5 == 0 or (idx_l + 1) == len(eval_layers):
            print(
                f"  [ITEM167_R1B:{model_tag} PATCH L{li:2d}] end_tok: ask_don={patch_end_by_layer[li]['later_asked_follow_donor']:.3f} "
                f"fin_don={patch_end_by_layer[li]['final_follow_donor']:.3f} unask_unch={patch_end_by_layer[li]['later_unasked_unchanged']:.3f} | "
                f"pre_val: fin_don={patch_eq_by_layer[li]['final_follow_donor']:.3f} ({time.time()-t_pt:.1f}s)",
                flush=True,
            )

    del model, layers, norm_mod, lm_head, bucket_cache
    gc.collect()
    torch.cuda.empty_cache()

    # 3) PER-LAYER R1 LINEAR PROBE ON CPU (strictly computed step-end values)
    t_pr = time.time()
    layer_rows = []
    for li in eval_layers:
        pr = R1.run_cv_probe_with_permuted_control(probe_states[li], probe_y, probe_pids, n_folds=5, seed=167500 + li, n_boot=500)
        row = {
            "layer": int(li),
            "depth_pct": round(100.0 * li / float(n_layers - 1), 1),
            "logit_lens_full_val_top1": round(ll_full_hits[li] / max(1, n_total_steps), 5),
            "logit_lens_first_digit_top1": round(ll_first_digit_hits[li] / max(1, n_total_steps), 5),
            "logit_lens_fit_top1": round(ll_grp_hits[0][li] / max(1, ll_grp_steps[0]), 5),
            "logit_lens_test_L6_top1": round(ll_grp_hits[1][li] / max(1, ll_grp_steps[1]), 5),
            "logit_lens_test_L8_top1": round(ll_grp_hits[2][li] / max(1, ll_grp_steps[2]), 5),
            "patch_end_later_asked_follow_donor": patch_end_by_layer[li]["later_asked_follow_donor"],
            "patch_end_later_unasked_unchanged": patch_end_by_layer[li]["later_unasked_unchanged"],
            "patch_end_final_follow_donor": patch_end_by_layer[li]["final_follow_donor"],
            "patch_end_final_follow_recip": patch_end_by_layer[li]["final_follow_recip"],
            "patch_preval_later_asked_follow_donor": patch_eq_by_layer[li]["later_asked_follow_donor"],
            "patch_preval_later_unasked_unchanged": patch_eq_by_layer[li]["later_unasked_unchanged"],
            "patch_preval_final_follow_donor": patch_eq_by_layer[li]["final_follow_donor"],
            "probe_r2": pr["true_label"]["r2"],
            "probe_exact_round_acc": pr["true_label"]["exact_round_acc"],
            "probe_mae": pr["true_label"]["mae"],
            "probe_perm_r2": pr["permuted_label_control"]["r2"],
        }
        layer_rows.append(row)
        print(
            f"  [ITEM167_R1B:{model_tag} L{li:2d} ({row['depth_pct']:5.1f}%)] LL={row['logit_lens_full_val_top1']:.3f} | "
            f"PatchEnd(ask/fin/unask)={row['patch_end_later_asked_follow_donor']:.3f}/{row['patch_end_final_follow_donor']:.3f}/{row['patch_end_later_unasked_unchanged']:.3f} | "
            f"PatchPre(fin)={row['patch_preval_final_follow_donor']:.3f} | ProbeR2={row['probe_r2']:.3f} (perm={row['probe_perm_r2']:.3f})",
            flush=True,
        )

    del probe_states
    gc.collect()
    win_info = _locate_joint_window(layer_rows, window_size=len(default_window))
    rec_win = win_info["best_joint_window_layers"]
    return {
        "hf_id": hf_id,
        "rev_sha": rev_sha,
        "n_layers": n_layers,
        "eval_layers": eval_layers,
        "n_traces_logit_lens_and_probe": len(traces_all),
        "n_computed_step_end_tokens_total": n_total_steps,
        "self_patch_control": self_patch_ctrl,
        "per_layer_curves": layer_rows,
        "window_analysis": {
            "default_r2_window": list(default_window),
            **win_info,
            "differs_from_default_window": bool(tuple(rec_win) != tuple(default_window)),
            "recommended_r2_window": rec_win,
        },
        "elapsed_s": round(time.time() - t0, 1),
        "probe_elapsed_s": round(time.time() - t_pr, 1),
    }


def _self_test() -> None:
    ds = T1C.generate_item167_t1c_datasets()
    items = ds["test_by_len"][6][:20]
    d_perm = _build_asked_stmt2_disjoint_donors(items, seed=167106)
    assert all(d_perm[i] != i and items[d_perm[i]]["asked_stmt2_val"] != items[i]["asked_stmt2_val"] for i in range(len(items)))

    it = items[0]
    don = items[d_perm[0]]
    delta = int(don["asked_stmt2_val"]) - int(it["asked_stmt2_val"])
    after_idx = int(it["asked_stmt2_trace_idx"])
    fake = ["."]
    for st in it["computed_steps"]:
        if st["trace_line_idx"] > after_idx:
            v_use = int(st["val"]) + (delta if st["is_asked_chain"] else 0)
            fake.append(f"{st['lhs']} = {st['prev']} {st['op']} {st['const']} = {v_use}.")
    fake.append(f"Answer: {int(it['answer']) + delta}")
    vm, ans_p = _parse_t1c_suffix_values("\n".join(fake), it, after_idx)
    assert ans_p == int(it["answer"]) + delta
    for st in it["computed_steps"]:
        if st["trace_line_idx"] > after_idx:
            exp_v = int(st["val"]) + (delta if st["is_asked_chain"] else 0)
            assert vm[st["lhs"]] == exp_v

    syn_rows = [
        {"layer": ly, "logit_lens_full_val_top1": float(1.0 / (1.0 + np.exp(-(ly - 28.0) / 3.0))),
         "patch_end_final_follow_donor": float(np.exp(-0.5 * ((ly - 28.0) / 4.0) ** 2)),
         "patch_preval_final_follow_donor": float(np.exp(-0.5 * ((ly - 28.0) / 4.0) ** 2)),
         "probe_r2": float(1.0 / (1.0 + np.exp(-(ly - 22.0) / 3.0)))}
        for ly in range(0, 60, 2)
    ]
    w = _locate_joint_window(syn_rows, window_size=5)
    assert 26 <= w["best_joint_window_layers"][2] <= 32
    print(f"[ITEM167_R1B_T1C_SELF_TEST] PASS | asked_stmt2_donors=OK | suffix_parser=OK | syn_window={w['best_joint_window_layers']}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    ap = argparse.ArgumentParser(description="Item 167 R1b (T1c): locate step-tracking layers")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--r0-pack-npz", type=Path, default=repo_root.parent / "item167_t1c_out" / "item167_t1c_r0_teacher_pack_local.npz")
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item167_t1c_r1b_locate_step_layers_report.json")
    ap.add_argument("--n-patch-per-len", type=int, default=N_PATCH_PER_LENGTH)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    assert torch.cuda.is_available(), "CUDA GPU required for Item 167 R1b"
    dev = torch.device("cuda")
    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN") or None

    r0_pack_sha = _sha256_file(args.r0_pack_npz)
    pack = dict(np.load(args.r0_pack_npz, allow_pickle=False))
    ds = T1C.generate_item167_t1c_datasets()
    assert ds["manifest"]["sha256"]["fit"] == str(pack["fit_dataset_sha256"])

    res_31b = _run_model_r1b(TEACHER_HF_ID, "gemma4_31b_base", DEFAULT_TEACHER_WINDOW, ds, pack, hf_token, dev, args.n_patch_per_len)
    res_e4b = _run_model_r1b(STUDENT_HF_ID, "gemma4_e4b_base", DEFAULT_STUDENT_WINDOW, ds, pack, hf_token, dev, args.n_patch_per_len)

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "item": "item167_t1c_r1b_locate_step_tracking_layers",
        "source_directive": "REFEREE ADD-ON 16:10 PT + REFEREE CORRECTION 16:15 PT (T1c asked-chain stmt2 patching)",
        "student_training_performed": False,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "r0_pack_npz_name": args.r0_pack_npz.name,
        "r0_pack_npz_sha256": r0_pack_sha,
        "n_patch_per_length": int(args.n_patch_per_len),
        "patch_lengths": list(PATCH_LENGTHS),
        "teacher_gemma4_31b_base": res_31b,
        "student_gemma4_e4b_base": res_e4b,
        "r2_window_recommendation_before_r2": {
            "teacher_default": list(DEFAULT_TEACHER_WINDOW),
            "teacher_recommended": res_31b["window_analysis"]["recommended_r2_window"],
            "teacher_differs_from_default": res_31b["window_analysis"]["differs_from_default_window"],
            "student_default": list(DEFAULT_STUDENT_WINDOW),
            "student_recommended": res_e4b["window_analysis"]["recommended_r2_window"],
            "student_differs_from_default": res_e4b["window_analysis"]["differs_from_default_window"],
        },
        "elapsed_s": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_sha = _sha256_file(args.out_json)
    print(
        f"[ITEM167_R1B] DONE_OK json={args.out_json.name} sha={out_sha[:12]} | "
        f"31B_win={res_31b['window_analysis']['recommended_r2_window']} | "
        f"E4B_win={res_e4b['window_analysis']['recommended_r2_window']} | elapsed_s={report['elapsed_s']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
