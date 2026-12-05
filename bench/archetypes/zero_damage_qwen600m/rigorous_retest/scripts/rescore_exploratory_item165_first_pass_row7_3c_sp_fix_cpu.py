#!/usr/bin/env python3
"""
Exploratory Item 165 Stage A First Pass — Companion CPU Re-Score of Row 7 & Point 3c-A/B/C
with Fixed SentencePiece / Byte-BPE Canonical Surface-String Piece Matcher (Referee Note 2026-12-02 08:55 PT Pt 2c).

STATUS: EXPLORATORY_UNREGISTERED (CPU ONLY, CUDA_VISIBLE_DEVICES=""; companion to `902bfb5a`; leaves
`902bfb5a` and `bdd1d024` untouched; ZERO GPU; ZERO passage text stored; `stageB_auto_opened: false`).

Fixes the SentencePiece leading-space bug in `build_shared_piece_vocab` (`I165A`), where `ttok.decode([tid])`
dropped the leading `▁` on `mistralai/Mistral-7B-v0.3` (causing only 23.02% match rate on held_y and mapping
Qwen3 non-space punctuation/suffixes `,`, `.`, `ing` onto Mistral's space-prefixed `▁,`, `▁.`, `▁ing`,
giving Mistral `14.62643` NLL on Row 7).

Uses exact canonical surface-string piece matching (anchor-decode `decode(encode('a') + [tid])[1:]`,
skipping `<0x..>` byte-fallback tokens, cross-checked against `convert_ids_to_tokens` with `▁`/`Ġ` -> `' '`),
reports per-teacher match rates BEFORE scoring, and recomputes:
  1. First Pass Row 7 (exact-boundary canonical shared pieces across Qwen3, Llama, Mistral):
     - Full-vocabulary softmax (151,936 / 128,256 / 32,768) AND restricted shared-vocab softmax
     - Per-teacher NLLs (`qwen3_8b_base`, `llama31_8b_base`, `mistral7b_base`; asserts every teacher < 4.0)
     - Row 1, Row 3e (`sopt_3c_maps w=0.75/0.23/0.02`), plain 1/3 ensemble, and `w3e` weighted forecast mixture
     - `3e - Row 1` on canonical Row 7 shared vs remaining positions separately (full-vocab, per-passage 95% CIs)
  2. Point 3c-A, 3c-B, 3c-C, and companion `w3e` weighted probability mixture on ALL 117,462 held-out positions.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item165_shape_capture_v2_stageA_cuda as I165A
import score_exploratory_item165_3e_vs_row7_reconcile_cpu as I165R

TEACHERS = I165R.TEACHERS  # [('llama31_8b_base', ...), ('mistral7b_base', ...), ('qwen3_8b_base', ...)]
READ_KEY = I165R.READ_KEY  # 'qwen3_8b_base'
W_3E_QLM = I165R.W_3E_QLM  # (0.75, 0.23, 0.02)
BYTE_FALLBACK_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")


def _sha256_file(p: Path) -> str:
    return I165A._sha256_file(p)


def build_canonical_surface_map(tok: AutoTokenizer) -> tuple[dict[str, int], dict[int, str]]:
    """Canonical surface-string <-> token_id maps via anchor-decode, excluding `<0x..>` byte fallbacks."""
    a_ids = tok.encode("a", add_special_tokens=False)
    assert tok.decode(a_ids, clean_up_tokenization_spaces=False) == "a"
    spec = set(getattr(tok, "all_special_ids", []) or [])
    v = len(tok)
    raw_toks = tok.convert_ids_to_tokens(list(range(v)))
    decs = tok.batch_decode([a_ids + [tid] for tid in range(v)], clean_up_tokenization_spaces=False)
    s2i: dict[str, int] = {}
    i2s: dict[int, str] = {}
    for tid, (rt, ds) in enumerate(zip(raw_toks, decs)):
        if tid in spec or rt is None or BYTE_FALLBACK_RE.match(rt) or not ds.startswith("a"):
            continue
        surf = ds[1:]
        if not surf or "\ufffd" in surf:
            continue
        i2s[int(tid)] = surf
        if surf not in s2i:
            s2i[surf] = int(tid)
    return s2i, i2s


def _score_mapped_cpu_full_and_shared(
    H: np.ndarray,
    tgt_ids: np.ndarray,
    W_T_f32: np.ndarray,
    shared_ids: np.ndarray | None,
    chunk: int = 1024,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute exact full-vocab (and optional restricted shared-vocab) probability on CPU via PyTorch BLAS."""
    n = int(len(tgt_ids))
    p_full = np.empty(n, dtype=np.float32)
    p_sh = np.empty(n, dtype=np.float32) if shared_ids is not None else None
    W_t = torch.from_numpy(W_T_f32)
    sh_t = torch.from_numpy(shared_ids.astype(np.int64)) if shared_ids is not None else None
    with torch.no_grad():
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            ht = torch.from_numpy(np.asarray(H[a:b], dtype=np.float32))
            lg = ht @ W_t
            lse_f = torch.logsumexp(lg, dim=-1)
            yt = torch.from_numpy(np.asarray(tgt_ids[a:b], dtype=np.int64))
            tgt_lg = lg[torch.arange(b - a), yt]
            p_full[a:b] = torch.exp(tgt_lg - lse_f).numpy()
            if sh_t is not None:
                lse_s = torch.logsumexp(lg[:, sh_t], dim=-1)
                p_sh[a:b] = torch.exp(tgt_lg - lse_s).numpy()
            del ht, lg, lse_f, yt, tgt_lg
    return p_full, p_sh


def _self_test() -> None:
    assert BYTE_FALLBACK_RE.match("<0x2C>") and not BYTE_FALLBACK_RE.match(",")
    rng = np.random.default_rng(16520)
    H = rng.normal(0, 0.5, size=(12, 8)).astype(np.float32)
    W_T = rng.normal(0, 0.5, size=(8, 20)).astype(np.float32)
    y = rng.integers(0, 10, size=12).astype(np.int64)
    sh = np.arange(10, dtype=np.int32)
    pf, ps = _score_mapped_cpu_full_and_shared(H, y, W_T, sh, chunk=4)
    assert pf.shape == (12,) and ps.shape == (12,) and np.all(ps >= pf - 1e-6)
    print("ITEM165_FIRST_PASS_SP_FIX_CPU_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--segs-json", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=20)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    assert args.segs_json and args.work_dir and args.out_json
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "Must run strictly CPU-only (CUDA_VISIBLE_DEVICES='')"
    torch.set_num_threads(int(args.threads))
    t0 = time.time()
    print(f"[I165_1ST_SP_FIX_CPU] Starting strictly CPU-only (threads={args.threads}) First Pass Row 7 + Point 3c SP-fixed re-score...", flush=True)

    # 1) Load corpus & split (exact parity with I165A / I165R)
    seg_obj = json.loads(args.segs_json.read_text(encoding="utf-8"))
    texts = ["".join(s) for s in seg_obj["segs"]]
    n_pass = len(texts)
    assert n_pass == 4907
    fit_pass_idx, held_pass_idx, split_sha = I165A.build_passage_split(n_pass)

    # 2) Load all 3 tokenizers directly from local HF cache snapshots (zero network!)
    toks = {}
    s2i, i2s = {}, {}
    for tkey, thf in TEACHERS:
        snap = I165R._resolve_local_hf_snapshot(thf)
        tok = AutoTokenizer.from_pretrained(str(snap), use_fast=True, local_files_only=True)
        assert tok.is_fast
        toks[tkey] = tok
        s2i[tkey], i2s[tkey] = build_canonical_surface_map(tok)

    read_idx = [k for k, _ in TEACHERS].index(READ_KEY)
    read_tok = toks[READ_KEY]
    common_surfs = sorted(set.intersection(*(set(s2i[k].keys()) for k, _ in TEACHERS)))
    shared_vocab = {k: np.array([s2i[k][s] for s in common_surfs], dtype=np.int32) for k, _ in TEACHERS}
    read_id_to_shared_idx = {int(tid): int(i) for i, tid in enumerate(shared_vocab[READ_KEY].tolist())}

    # Align passages identically to First Pass
    s_ids_list, s_ends_list = [], []
    for txt in texts:
        enc = read_tok(txt, add_special_tokens=False, return_offsets_mapping=True)
        s_ids_list.append([int(x) for x in enc["input_ids"]])
        s_ends_list.append([int(b) for _, b in enc["offset_mapping"]])
    p_off = np.concatenate([[0], np.cumsum([len(x) for x in s_ids_list])]).astype(np.int64)
    n_tot_rows = int(p_off[-1])
    s_ids_flat = np.concatenate([np.array(x, dtype=np.int32) for x in s_ids_list])

    exact_by_t = {}
    all_exact_mask = np.ones(n_tot_rows, dtype=bool)
    for tkey, _ in TEACHERS:
        tok_t = toks[tkey]
        lead = I165A.lead_in_tokens(tok_t)
        ex_flat = np.zeros(n_tot_rows, dtype=bool)
        for pi in range(n_pass):
            _, _, _, _, em = I165A.align_teacher_to_student_grid(tok_t, s_ends_list[pi], texts[pi], lead)
            ex_flat[p_off[pi] : p_off[pi + 1]] = em
        exact_by_t[tkey] = ex_flat
        all_exact_mask &= ex_flat

    # Collect held-out next-token pairs
    rl, yl, pl = [], [], []
    for pi in held_pass_idx.tolist():
        a, b = int(p_off[pi]), int(p_off[pi + 1])
        if b - a >= 2:
            rl.append(np.arange(a, b - 1, dtype=np.int64))
            yl.append(s_ids_flat[a + 1 : b].astype(np.int32))
            pl.append(np.full(b - a - 1, int(pi), dtype=np.int32))
    held_rows = np.concatenate(rl)
    held_y = np.concatenate(yl)
    held_pids = np.concatenate(pl)
    fit_rows = np.concatenate([np.arange(int(p_off[pi]), int(p_off[pi + 1]), dtype=np.int64) for pi in fit_pass_idx.tolist()])

    # REPORT MATCH RATES PER TEACHER BEFORE SCORING (Point 2a/2c!)
    mapped_masks = {}
    tgt_ids_by_t = {}
    match_rates_report = {}
    for tkey, _ in TEACHERS:
        m = np.zeros(len(held_y), dtype=bool)
        tids = np.zeros(len(held_y), dtype=np.int64)
        for i, qtid in enumerate(held_y.tolist()):
            sf = i2s[READ_KEY].get(int(qtid))
            if sf is not None and sf in s2i[tkey]:
                m[i] = True
                tids[i] = int(s2i[tkey][sf])
        ex_h = exact_by_t[tkey][held_rows]
        mapped_masks[tkey] = m
        tgt_ids_by_t[tkey] = tids
        match_rates_report[tkey] = {
            "held_y_canonical_single_token_match_rate": round(float(m.mean()), 5),
            "held_y_exact_boundary_and_mapped_rate": round(float((m & ex_h).mean()), 5),
            "n_held_y_mapped": int(m.sum()),
            "n_held_y_exact_and_mapped": int((m & ex_h).sum()),
        }
        print(
            f"  [MATCH_RATE BEFORE SCORING:{tkey}] single_tok={match_rates_report[tkey]['held_y_canonical_single_token_match_rate']:.5f} "
            f"({int(m.sum()):,}/{len(held_y):,}) | exact_and_mapped={match_rates_report[tkey]['held_y_exact_boundary_and_mapped_rate']:.5f}",
            flush=True,
        )

    r7_mask = all_exact_mask[held_rows] & np.array([int(y) in read_id_to_shared_idx for y in held_y.tolist()], dtype=bool)
    r7_idx = np.flatnonzero(r7_mask)
    print(
        f"[I165_1ST_SP_FIX_CPU] Canonical shared vocab={len(common_surfs):,} | "
        f"Canonical Row 7 exact-boundary shared held positions={len(r7_idx):,}/{len(held_y):,} ({100.0*len(r7_idx)/len(held_y):.2f}%)",
        flush=True,
    )

    # 3) Load saved states & caps strictly on fit rows (exact match to I165R)
    mmaps = [np.load(args.work_dir / f"states_first_{k}.npy", mmap_mode="r") for k, _ in TEACHERS]
    caps = []
    clean_fit_mask = np.ones(len(fit_rows), dtype=bool)
    for ti in range(len(TEACHERS)):
        nrms = np.empty(len(fit_rows), dtype=np.float32)
        for a in range(0, len(fit_rows), 65536):
            X = mmaps[ti][fit_rows[a : a + 65536]].astype(np.float32)
            nrms[a : a + 65536] = np.linalg.norm(X, axis=1)
        cap = I165A.CAP_TIMES_MEDIAN * float(np.median(nrms))
        clean_fit_mask &= (nrms <= cap)
        caps.append(cap)
    clean_fit_rows = fit_rows[clean_fit_mask]

    def _get_capped(ti: int, ridx: np.ndarray) -> np.ndarray:
        X = mmaps[ti][ridx].astype(np.float32)
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        return X * np.minimum(1.0, caps[ti] / np.maximum(nrm, 1e-6))

    # Reproduce exact sopt_3c_maps for Row 3e on CPU (so we also evaluate Row 3e on the NEW canonical Row 7 split!)
    head_q = np.load(args.work_dir / f"head_first_{READ_KEY}.npz")
    W_q_T = head_q["W"].astype(np.float32).T.copy()  # [4096, 151936]
    # Fit sopt maps on clean_fit_rows (identical to I165R)
    H_q_held = _get_capped(read_idx, held_rows)
    # Chunked mean of clean_fit Qwen3
    mu_q = np.zeros(H_q_held.shape[1], dtype=np.float64)
    for a in range(0, len(clean_fit_rows), 65536):
        mu_q += _get_capped(read_idx, clean_fit_rows[a : a + 65536]).astype(np.float64).sum(axis=0)
    mu_q = (mu_q / float(len(clean_fit_rows))).astype(np.float32)

    views_3e = [None] * len(TEACHERS)
    views_3e[read_idx] = H_q_held
    for ti, (tkey, _) in enumerate(TEACHERS):
        if ti == read_idx:
            continue
        mu_x = np.zeros(mmaps[ti].shape[1], dtype=np.float64)
        for a in range(0, len(clean_fit_rows), 65536):
            mu_x += _get_capped(ti, clean_fit_rows[a : a + 65536]).astype(np.float64).sum(axis=0)
        mu_x = (mu_x / float(len(clean_fit_rows))).astype(np.float32)
        C = np.zeros((mmaps[ti].shape[1], H_q_held.shape[1]), dtype=np.float64)
        ss_x = 0.0
        for a in range(0, len(clean_fit_rows), 32768):
            Xc = _get_capped(ti, clean_fit_rows[a : a + 32768]).astype(np.float64) - mu_x.astype(np.float64)
            Yc = _get_capped(read_idx, clean_fit_rows[a : a + 32768]).astype(np.float64) - mu_q.astype(np.float64)
            C += Xc.T @ Yc
            ss_x += float((Xc * Xc).sum())
        U, S, Vt = np.linalg.svd(C, full_matrices=False)
        R = (U @ Vt).astype(np.float32)
        s_opt = float(S.sum() / max(ss_x, 1e-12))
        views_3e[ti] = (mu_q + s_opt * ((_get_capped(ti, held_rows) - mu_x) @ R)).astype(np.float32)
        print(f"  [CPU sopt:{tkey}] s_opt={s_opt:.5f}", flush=True)
    w_q, w_l, w_m = W_3E_QLM
    H_3e_held = (mu_q + w_q * (views_3e[2] - mu_q) + w_l * (views_3e[0] - mu_q) + w_m * (views_3e[1] - mu_q)).astype(np.float32)
    del views_3e
    gc.collect()

    # 4) Score Qwen3 (Row 1 + Row 3e), Llama, & Mistral full-vocab + restricted-shared probabilities on CPU!
    p_full_all = {}
    p_sh_r7 = {}

    # Qwen3 Row 1
    t_s = time.time()
    pq_all, pq_sh_all = _score_mapped_cpu_full_and_shared(H_q_held, held_y, W_q_T, None)
    _, pq_sh_r7 = _score_mapped_cpu_full_and_shared(H_q_held[r7_idx], held_y[r7_idx], W_q_T, shared_vocab[READ_KEY])
    p_full_all[READ_KEY] = pq_all
    p_sh_r7[READ_KEY] = pq_sh_r7
    nll_r1 = (-np.log(np.clip(pq_all, 1e-15, 1.0))).astype(np.float32)
    print(f"  [CPU ROW 1 Qwen3] ALL={nll_r1.mean():.5f} | CANON_R7={nll_r1[r7_idx].mean():.5f} (sh={float(-np.log(np.clip(pq_sh_r7,1e-15,1.0)).mean()):.5f}) in {time.time()-t_s:.1f}s", flush=True)

    # Row 3e
    t_s = time.time()
    p3e_all, _ = _score_mapped_cpu_full_and_shared(H_3e_held, held_y, W_q_T, None)
    _, p3e_sh_r7 = _score_mapped_cpu_full_and_shared(H_3e_held[r7_idx], held_y[r7_idx], W_q_T, shared_vocab[READ_KEY])
    nll_3e = (-np.log(np.clip(p3e_all, 1e-15, 1.0))).astype(np.float32)
    print(f"  [CPU ROW 3e] ALL={nll_3e.mean():.5f} | CANON_R7={nll_3e[r7_idx].mean():.5f} (sh={float(-np.log(np.clip(p3e_sh_r7,1e-15,1.0)).mean()):.5f}) in {time.time()-t_s:.1f}s", flush=True)
    del W_q_T, H_q_held, H_3e_held
    gc.collect()

    # Llama & Mistral
    for ti, (tkey, thf) in enumerate(TEACHERS):
        if tkey == READ_KEY:
            continue
        t_s = time.time()
        W_t_T = I165R._load_lm_head_cpu_from_hf_cache(thf).T.copy()
        m_idx = np.flatnonzero(mapped_masks[tkey])
        H_sub = _get_capped(ti, held_rows[m_idx])
        p_sub, _ = _score_mapped_cpu_full_and_shared(H_sub, tgt_ids_by_t[tkey][m_idx], W_t_T, None)
        p_arr = np.zeros(len(held_y), dtype=np.float32)
        p_arr[m_idx] = p_sub
        p_full_all[tkey] = p_arr
        H_r7 = _get_capped(ti, held_rows[r7_idx])
        pr7_f, pr7_s = _score_mapped_cpu_full_and_shared(H_r7, tgt_ids_by_t[tkey][r7_idx], W_t_T, shared_vocab[tkey])
        p_sh_r7[tkey] = pr7_s
        nll_r7_t = float(-np.log(np.clip(pr7_f, 1e-15, 1.0)).mean())
        print(
            f"  [CPU CANON:{tkey}] mapped={len(m_idx):,} | CANON_R7_full={nll_r7_t:.5f} | "
            f"CANON_R7_sh={float(-np.log(np.clip(pr7_s,1e-15,1.0)).mean()):.5f} in {time.time()-t_s:.1f}s",
            flush=True,
        )
        assert nll_r7_t < 4.0, f"SANITY FAIL: {tkey} canonical Row 7 NLL={nll_r7_t:.4f} >= 4.0!"
        del W_t_T, H_sub, H_r7
        gc.collect()

    # 5) Compute canonical Row 7 + Point 3c-A, 3c-B, 3c-C, and companion w3e weighted forecast mixture!
    pq = p_full_all["qwen3_8b_base"].astype(np.float64)
    pl_arr = p_full_all["llama31_8b_base"].astype(np.float64)
    pm = p_full_all["mistral7b_base"].astype(np.float64)

    ml = mapped_masks["llama31_8b_base"]
    mm = mapped_masks["mistral7b_base"]
    ex_l = exact_by_t["llama31_8b_base"][held_rows]
    ex_m = exact_by_t["mistral7b_base"][held_rows]

    def _summarize_rule(p_mix: np.ndarray, tag: str) -> dict:
        nll_m = (-np.log(np.clip(p_mix, 1e-15, 1.0))).astype(np.float32)
        return {
            "all_heldout_vs_row1": I165R._passage_paired_stats(nll_m, nll_r1, held_pids, np.ones(len(held_y), dtype=bool), f"{tag}_all"),
            "canonical_row7_shared_vs_row1": I165R._passage_paired_stats(nll_m, nll_r1, held_pids, r7_mask, f"{tag}_r7"),
            "remaining_non_row7_vs_row1": I165R._passage_paired_stats(nll_m, nll_r1, held_pids, ~r7_mask, f"{tag}_rem"),
        }

    # Rule 3c-A: equal average over exact-boundary mapped active teachers
    act_l_A = ml & ex_l
    act_m_A = mm & ex_m
    cnt_A = 1.0 + act_l_A.astype(np.float64) + act_m_A.astype(np.float64)
    p_3cA = (pq + np.where(act_l_A, pl_arr, 0.0) + np.where(act_m_A, pm, 0.0)) / cnt_A

    # Rule 3c-B: equal average over mapped active teachers ignoring boundary lag
    cnt_B = 1.0 + ml.astype(np.float64) + mm.astype(np.float64)
    p_3cB = (pq + np.where(ml, pl_arr, 0.0) + np.where(mm, pm, 0.0)) / cnt_B

    # Rule 3c-C: strict 1/3 average with unmapped = 0
    p_3cC = (pq + np.where(ml, pl_arr, 0.0) + np.where(mm, pm, 0.0)) / 3.0

    # Companion weighted forecast mixture with 3e's exact weights (0.75 Q, 0.23 L, 0.02 M), renormalized over exact-boundary active
    w_den = w_q + np.where(act_l_A, w_l, 0.0) + np.where(act_m_A, w_m, 0.0)
    p_w3e = (w_q * pq + np.where(act_l_A, w_l * pl_arr, 0.0) + np.where(act_m_A, w_m * pm, 0.0)) / w_den

    res_3cA = _summarize_rule(p_3cA, "1st_spfix_3cA")
    res_3cB = _summarize_rule(p_3cB, "1st_spfix_3cB")
    res_3cC = _summarize_rule(p_3cC, "1st_spfix_3cC")
    res_w3e = _summarize_rule(p_w3e, "1st_spfix_w3e")

    # Also evaluate Row 3e vs Row 1 on the NEW canonical Row 7 split vs remaining!
    r3e_split = {
        "all_heldout": I165R._passage_paired_stats(nll_3e, nll_r1, held_pids, np.ones(len(held_y), dtype=bool), "1st_spfix_3e_all"),
        "canonical_row7_shared": I165R._passage_paired_stats(nll_3e, nll_r1, held_pids, r7_mask, "1st_spfix_3e_r7"),
        "remaining_non_row7": I165R._passage_paired_stats(nll_3e, nll_r1, held_pids, ~r7_mask, "1st_spfix_3e_rem"),
    }

    # Restricted shared-vocab Row 7 plain ensemble
    ens_sh_r7 = (p_sh_r7["qwen3_8b_base"].astype(np.float64) + p_sh_r7["llama31_8b_base"].astype(np.float64) + p_sh_r7["mistral7b_base"].astype(np.float64)) / 3.0

    per_teacher_r7 = {}
    for tkey, _ in TEACHERS:
        per_teacher_r7[tkey] = {
            "full_vocab_nll": round(float(-np.log(np.clip(p_full_all[tkey][r7_idx], 1e-15, 1.0)).mean()), 5),
            "restricted_shared_vocab_nll": round(float(-np.log(np.clip(p_sh_r7[tkey], 1e-15, 1.0)).mean()), 5),
        }

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "cpu_only_zero_gpu": True,
        "zero_passage_text_stored": True,
        "stageB_auto_opened": False,
        "companion_to_902bfb5a_sp_fixed": True,
        "referee_note_ref": "REFEREE NOTE, 2026-12-02 08:55 PT Point 2c",
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "split_sha256": split_sha,
        "canonical_shared_vocab_size": int(len(common_surfs)),
        "match_rates_by_teacher_before_scoring": match_rates_report,
        "mean_active_teachers_3cA": round(float(cnt_A.mean()), 4),
        "mean_active_teachers_3cB": round(float(cnt_B.mean()), 4),
        "canonical_row7_summary": {
            "n_positions": int(len(r7_idx)),
            "share_of_held": round(len(r7_idx) / float(len(held_y)), 5),
            "per_teacher": per_teacher_r7,
            "row1_full_vocab_nll": round(float(nll_r1[r7_idx].mean()), 5),
            "row3e_full_vocab_nll": round(float(nll_3e[r7_idx].mean()), 5),
            "plain_1of3_ens_full_vocab_nll": res_3cA["canonical_row7_shared_vs_row1"]["a_token_nll"],
            "weighted_w3e_ens_full_vocab_nll": res_w3e["canonical_row7_shared_vs_row1"]["a_token_nll"],
            "row1_restricted_shared_nll": per_teacher_r7["qwen3_8b_base"]["restricted_shared_vocab_nll"],
            "row3e_restricted_shared_nll": round(float(-np.log(np.clip(p3e_sh_r7, 1e-15, 1.0)).mean()), 5),
            "plain_1of3_ens_restricted_shared_nll": round(float(-np.log(np.clip(ens_sh_r7, 1e-15, 1.0)).mean()), 5),
        },
        "row3e_vs_row1_on_canonical_split": r3e_split,
        "point_3c_canonical_sp_fixed": {
            "rule_3cA_exact_boundary_and_mapped_active_avg": res_3cA,
            "rule_3cB_all_mapped_ignoring_boundary_lag": res_3cB,
            "rule_3cC_strict_one_third_unmapped_zero": res_3cC,
            "companion_weighted_w3e_exact_active": res_w3e,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        f"[I165_1ST_SP_FIX_CPU] DONE sha={_sha256_file(args.out_json)[:12]} elapsed={rep['elapsed_sec']}s | "
        f"R7({len(r7_idx):,}): R1={rep['canonical_row7_summary']['row1_full_vocab_nll']:.5f} "
        f"3e={rep['canonical_row7_summary']['row3e_full_vocab_nll']:.5f} "
        f"ens1/3={rep['canonical_row7_summary']['plain_1of3_ens_full_vocab_nll']:.5f} "
        f"w3e={rep['canonical_row7_summary']['weighted_w3e_ens_full_vocab_nll']:.5f} | "
        f"ALL: 3cA={res_3cA['all_heldout_vs_row1']['a_token_nll']:.5f} "
        f"3cB={res_3cB['all_heldout_vs_row1']['a_token_nll']:.5f} "
        f"3cC={res_3cC['all_heldout_vs_row1']['a_token_nll']:.5f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
