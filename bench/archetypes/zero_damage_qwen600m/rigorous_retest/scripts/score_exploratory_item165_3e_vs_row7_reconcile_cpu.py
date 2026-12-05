#!/usr/bin/env python3
"""Exploratory Item 165 Stage A First Pass — CPU-Only Reconciliation of Row 3e vs. Row 7
(Referee Note 2026-12-02 07:50 PT Point 3a, 3b, 3c; Strictly CPU-Only `CUDA_VISIBLE_DEVICES=""`
from saved arrays on disk — ZERO GPU calls, ZERO passage text stored).

Reconciles why Row 3e (`sopt_3c_maps`, w=(0.75, 0.23, 0.02)) beat Row 1 overall (`2.26466` vs. `2.33356`,
`384/491` wins) while losing to Row 1 on Row 7's exact-boundary shared-piece positions (`1.35704` vs. `1.31710`):
  - 3a: Exact `3e minus Row 1` on (i) Row 7 exact-boundary shared-piece positions, (ii) remaining positions,
        and (iii) diagnostic breakdown of remaining positions (exact-boundary non-shared piece, lag-boundary,
        and passage-start `j==-1` read-ahead check), ALL under exact full-vocabulary (`151,936`-way) softmax,
        with per-passage win counts & 10,000-rep bootstrap 95% CIs.
        Also includes a diagnostic scalar norm-scaled Row 1 (`mu_q + s * (Q - mu_q)`) check to separate
        temperature/norm calibration from cross-teacher Llama/Mistral signal.
  - 3b: Confirms and prints BOTH full-vocabulary (`151,936`-way) and restricted shared-vocabulary softmax
        on Row 7's exact-boundary shared-piece positions, verifying exact parity with `task-25551.log`.
  - 3c: Scores the plain probability ensemble across ALL held-out Qwen3 positions (full vocabulary, mapping
        each teacher's exact full-vocab forecast onto Qwen3's 151,936 pieces via single-token string match)
        under three explicitly stated rules:
          * Rule 3c-A (exact-boundary + piece-mapped active teachers): average p_k(y_t) over teachers with
            exact boundary alignment AND a single-token match for y_t (Qwen3 always active; |A_t| in {1,2,3}).
          * Rule 3c-B (all piece-mapped teachers, ignoring boundary lag — alignment parity with state-space 3e):
            average p_k(y_t) over teachers with a single-token match for y_t at the exact aligned state row.
          * Rule 3c-C (equal 1/3 weight, unmapped pieces = 0.0): strict lower-bound equal 1/3 probability avg.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item165_shape_capture_v2_stageA_cuda as I165A
import run_exploratory_item165_stageA_companions_3cde_cuda as I165C

TEACHERS = I165A.FIRST_PASS_TEACHERS  # (llama31_8b_base, mistral7b_base, qwen3_8b_base)
READ_KEY = "qwen3_8b_base"
READ_HF = "Qwen/Qwen3-8B-Base"
W_3E_QLM = (0.75, 0.23, 0.02)  # exact weights printed in task-25551.log


def _sha256_file(p: Path) -> str:
    return I165A._sha256_file(p)


def _det_seed(tag: str) -> int:
    return I165A._det_seed(tag)


def _resolve_local_hf_snapshot(hf_id: str) -> Path:
    """Resolve local HF snapshot directory directly from HF cache (works even when README/LICENSE files aren't cached)."""
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    hub_dir = Path(os.environ.get("HF_HUB_CACHE", str(hf_home / "hub")))
    repo_dir = hub_dir / f"models--{hf_id.replace('/', '--')}"
    snaps_dir = repo_dir / "snapshots"
    if snaps_dir.is_dir():
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            rev = ref_main.read_text(encoding="utf-8").strip()
            cand = snaps_dir / rev
            if cand.is_dir() and ((cand / "model.safetensors.index.json").exists() or (cand / "model.safetensors").exists()):
                return cand
        for cand in sorted(snaps_dir.iterdir()):
            if cand.is_dir() and ((cand / "model.safetensors.index.json").exists() or (cand / "model.safetensors").exists()):
                return cand
    return Path(snapshot_download(hf_id, local_files_only=True))


def _load_lm_head_cpu_from_hf_cache(hf_id: str) -> np.ndarray:
    """Load ONLY `lm_head.weight` directly from local HF safetensors snapshot on CPU (zero full-model load)."""
    snap = _resolve_local_hf_snapshot(hf_id)
    idx_p = snap / "model.safetensors.index.json"
    if idx_p.exists():
        idx = json.loads(idx_p.read_text(encoding="utf-8"))
        wmap = idx["weight_map"]
        key = "lm_head.weight" if "lm_head.weight" in wmap else "model.embed_tokens.weight"
        sf_path = snap / wmap[key]
    else:
        sf_path = snap / "model.safetensors"
        key = "lm_head.weight"
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        t = f.get_tensor(key)
        return t.float().numpy()


def _passage_paired_stats(a_tok: np.ndarray, b_tok: np.ndarray, pass_ids: np.ndarray, mask: np.ndarray, tag: str) -> dict:
    """Compute token-level mean diff AND paired per-passage win counts & 10,000-rep bootstrap 95% CI on `mask`."""
    idx = np.flatnonzero(mask)
    n_tok = int(len(idx))
    if n_tok == 0:
        return {"n_tokens": 0, "n_passages": 0}
    at = a_tok[idx].astype(np.float64)
    bt = b_tok[idx].astype(np.float64)
    pids = pass_ids[idx]
    uniq_p = np.unique(pids)
    pa = np.empty(len(uniq_p), dtype=np.float64)
    pb = np.empty(len(uniq_p), dtype=np.float64)
    for j, pid in enumerate(uniq_p):
        m = (pids == pid)
        pa[j] = float(at[m].mean())
        pb[j] = float(bt[m].mean())
    diff = pa - pb
    rng = np.random.default_rng(_det_seed(f"165_reconcile|{tag}"))
    bidx = rng.integers(0, len(diff), size=(10000, len(diff)))
    bm = diff[bidx].mean(axis=1)
    lo, hi = float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))
    return {
        "n_tokens": n_tok,
        "token_share_of_held": round(n_tok / float(len(mask)), 5),
        "n_passages_with_tokens": int(len(uniq_p)),
        "a_token_nll": round(float(at.mean()), 5),
        "b_token_nll": round(float(bt.mean()), 5),
        "token_diff_a_minus_b": round(float(at.mean() - bt.mean()), 5),
        "a_wins_lower_loss": int((pa < pb).sum()),
        "b_wins_lower_loss": int((pb < pa).sum()),
        "ties": int((pa == pb).sum()),
        "a_win_share": round(float((pa < pb).mean()), 5),
        "passage_mean_diff_a_minus_b": round(float(diff.mean()), 5),
        "passage_diff_ci95": [round(lo, 5), round(hi, 5)],
        "ci_strictly_lt_0": bool(hi < 0.0),
        "ci_strictly_gt_0": bool(lo > 0.0),
    }


def _build_qwen_to_teacher_piece_map(q_tok, t_tok) -> np.ndarray:
    """Return int32 array `map_q2t` of length len(q_tok): `map_q2t[q_id] = t_id` if exact decoded piece
    string matches a single non-special token in `t_tok`, else `-1`."""
    t_spec = set(getattr(t_tok, "all_special_ids", []) or [])
    t_str_to_id: dict[str, int] = {}
    for tid in range(len(t_tok)):
        if tid in t_spec:
            continue
        s = t_tok.decode([tid], clean_up_tokenization_spaces=False)
        if not s or "\ufffd" in s:
            continue
        if s not in t_str_to_id:
            t_str_to_id[s] = tid

    q_spec = set(getattr(q_tok, "all_special_ids", []) or [])
    mp = np.full(len(q_tok) + 1024, -1, dtype=np.int32)
    for qid in range(len(q_tok)):
        if qid in q_spec:
            continue
        s = q_tok.decode([qid], clean_up_tokenization_spaces=False)
        if not s or "\ufffd" in s:
            continue
        if s in t_str_to_id:
            mp[qid] = t_str_to_id[s]
    return mp


def _eval_nll_cpu_per_row(states: np.ndarray, y: np.ndarray, W_t_cpu: torch.Tensor, b_cpu: torch.Tensor | None, batch_size: int = 512) -> tuple[float, np.ndarray]:
    n = len(y)
    per_row = np.empty(n, dtype=np.float32)
    with torch.no_grad():
        for a in range(0, n, batch_size):
            b = min(n, a + batch_size)
            h = torch.from_numpy(states[a:b].astype(np.float32))
            lg = h @ W_t_cpu
            if b_cpu is not None:
                lg = lg + b_cpu
            yt = torch.from_numpy(y[a:b].astype(np.int64))
            per_row[a:b] = F.cross_entropy(lg, yt, reduction="none").numpy()
    return float(per_row.mean()), per_row


def _eval_teacher_probs_cpu(states: np.ndarray, mapped_y: np.ndarray, W_t_cpu: torch.Tensor, batch_size: int = 512) -> np.ndarray:
    """Compute exact full-vocab teacher probability `p(mapped_y[i] | states[i])` where `mapped_y[i] >= 0`, else NaN."""
    n = len(mapped_y)
    probs = np.full(n, np.nan, dtype=np.float64)
    valid_idx = np.flatnonzero(mapped_y >= 0)
    with torch.no_grad():
        for a in range(0, len(valid_idx), batch_size):
            b = min(len(valid_idx), a + batch_size)
            sub = valid_idx[a:b]
            h = torch.from_numpy(states[sub].astype(np.float32))
            lg = h @ W_t_cpu
            lse = torch.logsumexp(lg, dim=-1)
            yt = torch.from_numpy(mapped_y[sub].astype(np.int64))
            tgt = lg[torch.arange(len(sub)), yt]
            probs[sub] = torch.exp(tgt - lse).double().numpy()
    return probs


def _self_test_cpu() -> None:
    rng = np.random.default_rng(16599)
    n = 400
    a = rng.uniform(1.0, 2.0, size=n)
    b = a + 0.15
    pids = np.repeat(np.arange(40), 10)
    m_shared = np.zeros(n, dtype=bool); m_shared[:100] = True
    st = _passage_paired_stats(a, b, pids, m_shared, "st")
    assert st["n_tokens"] == 100 and st["n_passages_with_tokens"] == 10
    assert st["ci_strictly_lt_0"] is True
    # Test CPU per-row NLL matches exact softmax
    H = rng.normal(size=(16, 8)).astype(np.float32)
    W = rng.normal(size=(32, 8)).astype(np.float32)
    y = rng.integers(0, 32, size=16).astype(np.int32)
    loss, pr = _eval_nll_cpu_per_row(H, y, torch.from_numpy(W.T.copy()), None, batch_size=5)
    probs = _eval_teacher_probs_cpu(H, y, torch.from_numpy(W.T.copy()), batch_size=5)
    assert np.max(np.abs(pr - (-np.log(probs)))) < 1e-5
    print("ITEM165_RECONCILE_3E_ROW7_CPU_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--segs-json", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()

    if args.self_test:
        _self_test_cpu()
        return

    assert args.segs_json is not None and args.work_dir is not None and args.out_json is not None
    assert not torch.cuda.is_available(), "Point 3 reconciliation MUST run strictly on CPU (CUDA_VISIBLE_DEVICES='')!"
    torch.set_num_threads(int(args.threads))
    dev = torch.device("cpu")
    t0 = time.time()
    print(f"[RECONCILE_CPU] Starting strictly CPU-only (threads={args.threads}) Point 3a/3b/3c reconciliation...", flush=True)

    seg_obj = json.loads(args.segs_json.read_text(encoding="utf-8"))
    texts = ["".join(s) for s in seg_obj["segs"]]
    n_pass = len(texts)
    assert n_pass == 4907
    fit_pass_idx, held_pass_idx, split_sha = I165A.build_passage_split(n_pass)

    read_tok = AutoTokenizer.from_pretrained(READ_HF, use_fast=True)
    s_ids_list, s_ends_list = [], []
    for txt in texts:
        enc = read_tok(txt, add_special_tokens=False, return_offsets_mapping=True)
        s_ids_list.append([int(x) for x in enc["input_ids"]])
        s_ends_list.append([int(b) for _, b in enc["offset_mapping"]])
    p_off = np.concatenate([[0], np.cumsum([len(x) for x in s_ids_list])]).astype(np.int64)
    n_tot_rows = int(p_off[-1])
    s_ids_flat = np.concatenate([np.array(x, dtype=np.int32) for x in s_ids_list])

    teacher_toks = {k: AutoTokenizer.from_pretrained(hf, use_fast=True) for k, hf in TEACHERS}
    shared_vocab = I165A.build_shared_piece_vocab(read_tok, teacher_toks)
    read_id_to_shared = np.full(len(read_tok) + 1024, -1, dtype=np.int32)
    read_id_to_shared[shared_vocab["_read"]] = np.arange(len(shared_vocab["_read"]), dtype=np.int32)

    # Per-teacher exact-boundary masks + passage-start read-ahead check (j == -1 where t_offs[0][1] > e)
    exact_masks = {}
    read_ahead_masks = {}
    all_exact_mask = np.ones(n_tot_rows, dtype=bool)
    for tkey, _thf in TEACHERS:
        tok_t = teacher_toks[tkey]
        lead = I165A.lead_in_tokens(tok_t)
        ex_flat = np.zeros(n_tot_rows, dtype=bool)
        ra_flat = np.zeros(n_tot_rows, dtype=bool)
        for pi in range(n_pass):
            enc_t = tok_t(texts[pi], add_special_tokens=False, return_offsets_mapping=True)
            t_offs = enc_t["offset_mapping"]
            j = -1
            a0 = int(p_off[pi])
            for loc_i, e in enumerate(s_ends_list[pi]):
                while j + 1 < len(t_offs) and t_offs[j + 1][1] <= e:
                    j += 1
                if j >= 0 and t_offs[j][1] == e:
                    ex_flat[a0 + loc_i] = True
                if j == -1 and t_offs[0][1] > e:
                    ra_flat[a0 + loc_i] = True
        exact_masks[tkey] = ex_flat
        read_ahead_masks[tkey] = ra_flat
        all_exact_mask &= ex_flat

    # Held-out next-token arrays + passage IDs
    held_rows_l, held_y_l, held_pid_l = [], [], []
    for pi in held_pass_idx.tolist():
        a, b = int(p_off[pi]), int(p_off[pi + 1])
        if b - a >= 2:
            held_rows_l.append(np.arange(a, b - 1, dtype=np.int64))
            held_y_l.append(s_ids_flat[a + 1 : b].astype(np.int32))
            held_pid_l.append(np.full(b - a - 1, int(pi), dtype=np.int32))
    held_rows = np.concatenate(held_rows_l)
    held_y = np.concatenate(held_y_l)
    held_pids = np.concatenate(held_pid_l)
    fit_rows = np.concatenate([np.arange(int(p_off[pi]), int(p_off[pi + 1]), dtype=np.int64) for pi in fit_pass_idx.tolist()])

    # Load saved memmaps & Qwen3 head from work_dir
    mmaps = [np.load(args.work_dir / f"states_first_{k}.npy", mmap_mode="r") for k, _ in TEACHERS]
    read_idx = [k for k, _ in TEACHERS].index(READ_KEY)
    head_d = np.load(args.work_dir / f"head_first_{READ_KEY}.npz")
    W_q = head_d["W"].astype(np.float32)
    b_q = head_d["b"].astype(np.float32) if bool(head_d["has_bias"].item()) else None
    d_read = int(W_q.shape[1])

    # Exact 5x-median caps on fit rows
    caps = []
    clean_fit_mask = np.ones(len(fit_rows), dtype=bool)
    for ti in range(len(TEACHERS)):
        nrms = np.empty(len(fit_rows), dtype=np.float32)
        for a in range(0, len(fit_rows), 65536):
            X = mmaps[ti][fit_rows[a : a + 65536]].astype(np.float32)
            nrms[a : a + 65536] = np.linalg.norm(X, axis=1)
        cap = I165A.CAP_TIMES_MEDIAN * float(np.median(nrms))
        caps.append(cap)
        clean_fit_mask &= (nrms <= cap)
    clean_fit_rows = fit_rows[clean_fit_mask]

    def _get_capped(ti: int, row_idx: np.ndarray) -> np.ndarray:
        X = mmaps[ti][row_idx].astype(np.float32)
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        return X * np.minimum(1.0, caps[ti] / np.maximum(nrm, 1e-6))

    # Fit exact sopt_3c_maps (Llama -> Qwen, Mistral -> Qwen) on clean_fit_rows on CPU!
    print(f"[RECONCILE_CPU] Fitting exact sopt_3c_maps on {len(clean_fit_rows):,} clean fit rows (CPU)...", flush=True)
    s_q = np.zeros(d_read, dtype=np.float64)
    for a in range(0, len(clean_fit_rows), 32768):
        s_q += _get_capped(read_idx, clean_fit_rows[a : a + 32768]).astype(np.float64).sum(axis=0)
    mu_q_all = (s_q / float(len(clean_fit_rows))).astype(np.float32).reshape(1, d_read)

    sopt_maps = {}
    for ti, (tkey, _thf) in enumerate(TEACHERS):
        if ti == read_idx:
            continue
        mp = I165C._fit_procrustes_sopt_single_pass(
            lambda a, b, t_=ti: _get_capped(t_, clean_fit_rows[a:b]),
            lambda a, b: _get_capped(read_idx, clean_fit_rows[a:b]),
            len(clean_fit_rows), d_read, d_read, dev, chunk=32768,
        )
        sopt_maps[tkey] = mp
        print(f"  [CPU sopt:{tkey}] s_opt={mp[3]:.5f}", flush=True)

    # Reconstruct exact Row 1, Row 3e (w=(0.75,0.23,0.02)), and diagnostic scalar-shrunk Row 1!
    r1_held = _get_capped(read_idx, held_rows)
    Ll_held = I165A._apply_map_np(_get_capped(0, held_rows), sopt_maps["llama31_8b_base"])
    Mm_held = I165A._apply_map_np(_get_capped(1, held_rows), sopt_maps["mistral7b_base"])
    wq, wl, wm = W_3E_QLM
    r3e_held = mu_q_all + wq * (r1_held - mu_q_all) + wl * (Ll_held - mu_q_all) + wm * (Mm_held - mu_q_all)

    # Effective norm ratio of 3e vs Row 1 (diagnostic: how much of 3e's gain is pure scalar temperature shrinkage?)
    dev_r1 = r1_held - mu_q_all
    dev_3e = r3e_held - mu_q_all
    s_eff = float(np.sqrt(np.mean(np.sum(dev_3e.astype(np.float64) ** 2, axis=1)) / np.mean(np.sum(dev_r1.astype(np.float64) ** 2, axis=1))))
    r1_shrunk_held = mu_q_all + s_eff * dev_r1
    print(f"[RECONCILE_CPU] Norm ratio RMS(dev_3e)/RMS(dev_r1) = {s_eff:.5f}", flush=True)

    # Score Row 1, Row 3e, and diagnostic scalar-shrunk Row 1 across ALL held-out tokens on CPU (full 151,936 vocab!)
    W_q_t = torch.from_numpy(W_q.T.copy())
    b_q_t = torch.from_numpy(b_q.copy()) if b_q is not None else None
    t_ev = time.time()
    r1_loss, r1_tok = _eval_nll_cpu_per_row(r1_held, held_y, W_q_t, b_q_t, batch_size=512)
    print(f"  [CPU FULL-VOCAB ROW 1] held={r1_loss:.5f} (log=2.33356) in {time.time()-t_ev:.1f}s", flush=True)
    t_ev = time.time()
    r3e_loss, r3e_tok = _eval_nll_cpu_per_row(r3e_held, held_y, W_q_t, b_q_t, batch_size=512)
    print(f"  [CPU FULL-VOCAB ROW 3e] held={r3e_loss:.5f} (log=2.26466) in {time.time()-t_ev:.1f}s", flush=True)
    t_ev = time.time()
    r1s_loss, r1s_tok = _eval_nll_cpu_per_row(r1_shrunk_held, held_y, W_q_t, b_q_t, batch_size=512)
    print(f"  [CPU DIAG ROW 1 SHRUNK s={s_eff:.4f}] held={r1s_loss:.5f} in {time.time()-t_ev:.1f}s", flush=True)

    # Also test scalar temperature calibration of Row 1 alone at s=0.75 (pure Qwen weight without Llama/Mistral!)
    r1_s75_loss, r1_s75_tok = _eval_nll_cpu_per_row(mu_q_all + 0.75 * dev_r1, held_y, W_q_t, b_q_t, batch_size=512)
    print(f"  [CPU DIAG ROW 1 SHRUNK s=0.7500] held={r1_s75_loss:.5f}", flush=True)

    # Partition masks on held_rows
    m_all = np.ones(len(held_rows), dtype=bool)
    m_all_exact = all_exact_mask[held_rows]
    m_y_shared = (read_id_to_shared[held_y] >= 0)
    m_r7_shared = m_all_exact & m_y_shared
    m_remaining = ~m_r7_shared
    # Sub-partitions of remaining positions
    m_exact_nonshared = m_all_exact & (~m_y_shared)
    m_lag_shared = (~m_all_exact) & m_y_shared
    m_lag_nonshared = (~m_all_exact) & (~m_y_shared)
    m_read_ahead = read_ahead_masks["llama31_8b_base"][held_rows] | read_ahead_masks["mistral7b_base"][held_rows]
    m_remaining_no_readahead = m_remaining & (~m_read_ahead)
    m_all_no_readahead = m_all & (~m_read_ahead)

    pt3a = {
        "all_heldout_positions": _passage_paired_stats(r3e_tok, r1_tok, held_pids, m_all, "3e_vs_r1_all"),
        "row7_exact_boundary_shared_positions": _passage_paired_stats(r3e_tok, r1_tok, held_pids, m_r7_shared, "3e_vs_r1_r7"),
        "remaining_positions_non_row7": _passage_paired_stats(r3e_tok, r1_tok, held_pids, m_remaining, "3e_vs_r1_rem"),
        "remaining_breakdown": {
            "exact_boundary_but_nonshared_next_piece": _passage_paired_stats(r3e_tok, r1_tok, held_pids, m_exact_nonshared, "3e_vs_r1_ex_nonsh"),
            "lag_boundary_and_shared_next_piece": _passage_paired_stats(r3e_tok, r1_tok, held_pids, m_lag_shared, "3e_vs_r1_lag_sh"),
            "lag_boundary_and_nonshared_next_piece": _passage_paired_stats(r3e_tok, r1_tok, held_pids, m_lag_nonshared, "3e_vs_r1_lag_nonsh"),
            "passage_start_j_minus1_read_ahead_rows": _passage_paired_stats(r3e_tok, r1_tok, held_pids, m_read_ahead, "3e_vs_r1_ra"),
            "remaining_excluding_passage_start_read_ahead": _passage_paired_stats(r3e_tok, r1_tok, held_pids, m_remaining_no_readahead, "3e_vs_r1_rem_nora"),
            "all_heldout_excluding_passage_start_read_ahead": _passage_paired_stats(r3e_tok, r1_tok, held_pids, m_all_no_readahead, "3e_vs_r1_all_nora"),
        },
        "diagnostic_norm_shrinkage_control": {
            "rms_ratio_dev3e_over_devr1": round(s_eff, 5),
            "row1_shrunk_s_eff_vs_row1_all": _passage_paired_stats(r1s_tok, r1_tok, held_pids, m_all, "r1s_vs_r1_all"),
            "row1_shrunk_s_eff_vs_row1_row7": _passage_paired_stats(r1s_tok, r1_tok, held_pids, m_r7_shared, "r1s_vs_r1_r7"),
            "row1_shrunk_s_eff_vs_row1_remaining": _passage_paired_stats(r1s_tok, r1_tok, held_pids, m_remaining, "r1s_vs_r1_rem"),
            "row3e_vs_row1_shrunk_s_eff_all": _passage_paired_stats(r3e_tok, r1s_tok, held_pids, m_all, "3e_vs_r1s_all"),
            "row3e_vs_row1_shrunk_s_eff_row7": _passage_paired_stats(r3e_tok, r1s_tok, held_pids, m_r7_shared, "3e_vs_r1s_r7"),
            "row3e_vs_row1_shrunk_s_eff_remaining": _passage_paired_stats(r3e_tok, r1s_tok, held_pids, m_remaining, "3e_vs_r1s_rem"),
            "row1_shrunk_s0p75_vs_row1_all": _passage_paired_stats(r1_s75_tok, r1_tok, held_pids, m_all, "r1s75_vs_r1_all"),
            "row3e_vs_row1_shrunk_s0p75_all": _passage_paired_stats(r3e_tok, r1_s75_tok, held_pids, m_all, "3e_vs_r1s75_all"),
        },
    }
    print(f"  [3a] ALL: 3e={pt3a['all_heldout_positions']['a_token_nll']} R1={pt3a['all_heldout_positions']['b_token_nll']} diff={pt3a['all_heldout_positions']['passage_mean_diff_a_minus_b']:+.5f} {pt3a['all_heldout_positions']['passage_diff_ci95']}", flush=True)
    print(f"  [3a] ROW7_SHARED: 3e={pt3a['row7_exact_boundary_shared_positions']['a_token_nll']} R1={pt3a['row7_exact_boundary_shared_positions']['b_token_nll']} diff={pt3a['row7_exact_boundary_shared_positions']['passage_mean_diff_a_minus_b']:+.5f} {pt3a['row7_exact_boundary_shared_positions']['passage_diff_ci95']}", flush=True)
    print(f"  [3a] REMAINING: 3e={pt3a['remaining_positions_non_row7']['a_token_nll']} R1={pt3a['remaining_positions_non_row7']['b_token_nll']} diff={pt3a['remaining_positions_non_row7']['passage_mean_diff_a_minus_b']:+.5f} {pt3a['remaining_positions_non_row7']['passage_diff_ci95']}", flush=True)
    print(f"  [3a DIAG] R1_shrunk(s={s_eff:.4f}): all={r1s_loss:.5f} | 3e vs R1_shrunk: all={pt3a['diagnostic_norm_shrinkage_control']['row3e_vs_row1_shrunk_s_eff_all']['passage_mean_diff_a_minus_b']:+.5f} {pt3a['diagnostic_norm_shrinkage_control']['row3e_vs_row1_shrunk_s_eff_all']['passage_diff_ci95']}", flush=True)

    # Point 3b: Verify BOTH full-vocab and restricted shared-vocab softmax on Row 7 positions
    r7_idx = np.flatnonzero(m_r7_shared)
    shared_read_t = torch.from_numpy(shared_vocab["_read"].astype(np.int64))
    r7_y_sh = read_id_to_shared[held_y[r7_idx]].astype(np.int64)

    def _r7_restricted_nll(states_h: np.ndarray) -> float:
        sub = states_h[r7_idx]
        s_sum = 0.0
        with torch.no_grad():
            for a in range(0, len(sub), 512):
                b = min(len(sub), a + 512)
                lg = torch.from_numpy(sub[a:b].astype(np.float32)) @ W_q_t
                if b_q_t is not None:
                    lg = lg + b_q_t
                ys = torch.from_numpy(r7_y_sh[a:b])
                s_sum += float(F.cross_entropy(lg[:, shared_read_t], ys, reduction="sum").item())
        return round(s_sum / float(len(sub)), 5)

    p_f_saved, p_s_saved = [], []
    per_t_r7_saved = {}
    for tkey, _thf in TEACHERS:
        d7 = np.load(args.work_dir / f"row7_first_{tkey}.npz")
        pf = np.clip(d7["p_full"].astype(np.float64), 1e-12, 1.0)
        ps = np.clip(d7["p_shared"].astype(np.float64), 1e-12, 1.0)
        p_f_saved.append(pf); p_s_saved.append(ps)
        per_t_r7_saved[tkey] = {
            "full_vocab_nll": round(float(-np.log(pf).mean()), 5),
            "restricted_shared_vocab_nll": round(float(-np.log(ps).mean()), 5),
        }
    pt3b = {
        "printed_row7_line_uses_full_vocabulary_softmax": True,
        "vocab_size_full": int(W_q.shape[0]),
        "vocab_size_restricted_shared": int(len(shared_vocab["_read"])),
        "n_row7_positions": int(len(r7_idx)),
        "row1_full_vocab_nll": round(float(r1_tok[r7_idx].mean()), 5),
        "row1_restricted_shared_nll": _r7_restricted_nll(r1_held),
        "row3e_full_vocab_nll": round(float(r3e_tok[r7_idx].mean()), 5),
        "row3e_restricted_shared_nll": _r7_restricted_nll(r3e_held),
        "plain_ensemble_full_vocab_nll": round(float(-np.log(np.mean(p_f_saved, axis=0)).mean()), 5),
        "plain_ensemble_restricted_shared_nll": round(float(-np.log(np.mean(p_s_saved, axis=0)).mean()), 5),
        "per_teacher_row7_positions": per_t_r7_saved,
    }
    del W_q_t, b_q_t, W_q, b_q

    # Point 3c: Plain probability ensemble scored on ALL held-out positions (full vocab, mapping Llama & Mistral -> Qwen3 pieces)
    print("[RECONCILE_CPU] Computing Point 3c (plain probability ensemble across ALL held-out positions, CPU)...", flush=True)
    p_qwen_all = np.exp(-r1_tok.astype(np.float64))  # exact full-vocab Qwen3 p(y_t)
    q2l = _build_qwen_to_teacher_piece_map(read_tok, teacher_toks["llama31_8b_base"])
    q2m = _build_qwen_to_teacher_piece_map(read_tok, teacher_toks["mistral7b_base"])
    y_l = q2l[held_y]
    y_m = q2m[held_y]
    print(f"  [3c] Single-token piece match rate on held_y: Llama={float((y_l>=0).mean()):.4f}, Mistral={float((y_m>=0).mean()):.4f}", flush=True)

    t_l = time.time()
    W_l = _load_lm_head_cpu_from_hf_cache("meta-llama/Llama-3.1-8B")
    p_llama_all = _eval_teacher_probs_cpu(_get_capped(0, held_rows), y_l, torch.from_numpy(W_l.T.copy()), batch_size=512)
    del W_l
    print(f"  [3c] Scored Llama full-vocab probs on {(y_l>=0).sum():,} mapped held positions in {time.time()-t_l:.1f}s", flush=True)

    t_m = time.time()
    W_m = _load_lm_head_cpu_from_hf_cache("mistralai/Mistral-7B-v0.3")
    p_mistral_all = _eval_teacher_probs_cpu(_get_capped(1, held_rows), y_m, torch.from_numpy(W_m.T.copy()), batch_size=512)
    del W_m
    print(f"  [3c] Scored Mistral full-vocab probs on {(y_m>=0).sum():,} mapped held positions in {time.time()-t_m:.1f}s", flush=True)

    ex_l = exact_masks["llama31_8b_base"][held_rows]
    ex_m = exact_masks["mistral7b_base"][held_rows]
    mp_l = (y_l >= 0)
    mp_m = (y_m >= 0)

    # Rule 3c-A: Average over active teachers that BOTH align cleanly (exact_end) AND have single-token match for y_t
    sum_A = p_qwen_all.copy()
    cnt_A = np.ones(len(held_rows), dtype=np.float64)
    act_l_A = ex_l & mp_l
    act_m_A = ex_m & mp_m
    sum_A[act_l_A] += p_llama_all[act_l_A]; cnt_A[act_l_A] += 1.0
    sum_A[act_m_A] += p_mistral_all[act_m_A]; cnt_A[act_m_A] += 1.0
    nll_3cA = -np.log(np.clip(sum_A / cnt_A, 1e-12, 1.0))

    # Rule 3c-B: Average over ALL piece-mapped teachers (ignoring boundary lag — alignment parity with state-space 3e)
    sum_B = p_qwen_all.copy()
    cnt_B = np.ones(len(held_rows), dtype=np.float64)
    sum_B[mp_l] += p_llama_all[mp_l]; cnt_B[mp_l] += 1.0
    sum_B[mp_m] += p_mistral_all[mp_m]; cnt_B[mp_m] += 1.0
    nll_3cB = -np.log(np.clip(sum_B / cnt_B, 1e-12, 1.0))

    # Rule 3c-C: Strict equal 1/3 weight everywhere, setting unmapped pieces to p=0.0
    pl_z = np.where(mp_l, p_llama_all, 0.0)
    pm_z = np.where(mp_m, p_mistral_all, 0.0)
    nll_3cC = -np.log(np.clip((p_qwen_all + pl_z + pm_z) / 3.0, 1e-12, 1.0))

    # Also check Qwen3-weighted probability mixture w=(0.75, 0.23, 0.02) on exact-boundary mapped teachers (for direct comparison with 3e!)
    num_w = 0.75 * p_qwen_all
    den_w = np.full(len(held_rows), 0.75, dtype=np.float64)
    num_w[act_l_A] += 0.23 * p_llama_all[act_l_A]; den_w[act_l_A] += 0.23
    num_w[act_m_A] += 0.02 * p_mistral_all[act_m_A]; den_w[act_m_A] += 0.02
    nll_3c_w3e_A = -np.log(np.clip(num_w / den_w, 1e-12, 1.0))

    pt3c = {
        "piece_mapping_rule": (
            "Each teacher k computes its exact full-vocabulary softmax (Qwen3 151,936; Llama 128,256; Mistral 32,768) "
            "from its aligned capped final-norm state. Teacher k's probability is mapped to Qwen3 piece y_t when y_t's "
            "exact decoded string matches a single non-special token in teacher k's vocabulary."
        ),
        "held_next_token_piece_match_shares": {
            "qwen3_8b_base": 1.0,
            "llama31_8b_base_mapped": round(float(mp_l.mean()), 5),
            "mistral7b_base_mapped": round(float(mp_m.mean()), 5),
            "llama31_exact_and_mapped": round(float(act_l_A.mean()), 5),
            "mistral7b_exact_and_mapped": round(float(act_m_A.mean()), 5),
            "mean_active_teachers_rule3cA": round(float(cnt_A.mean()), 4),
            "mean_active_teachers_rule3cB": round(float(cnt_B.mean()), 4),
        },
        "rule_3cA_exact_boundary_and_mapped_active_avg": {
            "rule": "Equal average of p_k(y_t) across teachers that BOTH align cleanly (exact_end) AND contain y_t as a single token (Qwen3 always active; |A_t| in {1,2,3}).",
            "all_heldout_vs_row1": _passage_paired_stats(nll_3cA, r1_tok, held_pids, m_all, "3cA_vs_r1_all"),
            "row7_shared_vs_row1": _passage_paired_stats(nll_3cA, r1_tok, held_pids, m_r7_shared, "3cA_vs_r1_r7"),
            "remaining_vs_row1": _passage_paired_stats(nll_3cA, r1_tok, held_pids, m_remaining, "3cA_vs_r1_rem"),
        },
        "rule_3cB_all_mapped_ignoring_boundary_lag": {
            "rule": "Equal average of p_k(y_t) across teachers containing y_t as a single token at their aligned state row (even when lagging the Qwen3 boundary, matching state-space Row 3e's alignment).",
            "all_heldout_vs_row1": _passage_paired_stats(nll_3cB, r1_tok, held_pids, m_all, "3cB_vs_r1_all"),
            "row7_shared_vs_row1": _passage_paired_stats(nll_3cB, r1_tok, held_pids, m_r7_shared, "3cB_vs_r1_r7"),
            "remaining_vs_row1": _passage_paired_stats(nll_3cB, r1_tok, held_pids, m_remaining, "3cB_vs_r1_rem"),
        },
        "rule_3cC_strict_equal_one_third_unmapped_zero": {
            "rule": "Equal 1/3 average (p_q + p_l + p_m)/3 over all held-out positions setting unmapped pieces to 0.0.",
            "all_heldout_vs_row1": _passage_paired_stats(nll_3cC, r1_tok, held_pids, m_all, "3cC_vs_r1_all"),
            "row7_shared_vs_row1": _passage_paired_stats(nll_3cC, r1_tok, held_pids, m_r7_shared, "3cC_vs_r1_r7"),
            "remaining_vs_row1": _passage_paired_stats(nll_3cC, r1_tok, held_pids, m_remaining, "3cC_vs_r1_rem"),
        },
        "companion_weighted_prob_mixture_w3e_ruleA": {
            "rule": "Probability mixture using Row 3e's exact weights (0.75 Qwen3, 0.23 Llama, 0.02 Mistral), renormalized over exact-boundary mapped active teachers.",
            "all_heldout_vs_row1": _passage_paired_stats(nll_3c_w3e_A, r1_tok, held_pids, m_all, "3cw_vs_r1_all"),
            "row7_shared_vs_row1": _passage_paired_stats(nll_3c_w3e_A, r1_tok, held_pids, m_r7_shared, "3cw_vs_r1_r7"),
            "remaining_vs_row1": _passage_paired_stats(nll_3c_w3e_A, r1_tok, held_pids, m_remaining, "3cw_vs_r1_rem"),
        },
    }
    print(f"  [3c-A] ALL={pt3c['rule_3cA_exact_boundary_and_mapped_active_avg']['all_heldout_vs_row1']['a_token_nll']:.5f} (vs R1 {r1_loss:.5f}) | ROW7={pt3c['rule_3cA_exact_boundary_and_mapped_active_avg']['row7_shared_vs_row1']['a_token_nll']:.5f} | REM={pt3c['rule_3cA_exact_boundary_and_mapped_active_avg']['remaining_vs_row1']['a_token_nll']:.5f}", flush=True)
    print(f"  [3c-B] ALL={pt3c['rule_3cB_all_mapped_ignoring_boundary_lag']['all_heldout_vs_row1']['a_token_nll']:.5f} | [3c-w3e-A] ALL={pt3c['companion_weighted_prob_mixture_w3e_ruleA']['all_heldout_vs_row1']['a_token_nll']:.5f} | ROW7={pt3c['companion_weighted_prob_mixture_w3e_ruleA']['row7_shared_vs_row1']['a_token_nll']:.5f}", flush=True)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "cpu_only_zero_gpu": True,
        "zero_passage_text_stored": True,
        "item": "Item 165 Stage A First Pass — Point 3 Reconciliation of Row 3e vs. Row 7 (Referee Note 2026-12-02 07:50 PT Points 3a, 3b, 3c)",
        "precision_comparison_note": "Saved states were extracted in bfloat16 CUDA; reconciliation scored strictly on CPU in float32.",
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "split_sha256": split_sha,
        "row3e_spec_reproduced": {"map_family": "sopt_3c_maps", "weights_q_l_m": list(W_3E_QLM)},
        "parity_check_vs_task_25551_log": {
            "row1_all_cpu": round(r1_loss, 5),
            "row1_all_log": 2.33356,
            "row3e_all_cpu": round(r3e_loss, 5),
            "row3e_all_log": 2.26466,
            "row1_row7_cpu": pt3b["row1_full_vocab_nll"],
            "row1_row7_log": 1.31710,
            "row3e_row7_cpu": pt3b["row3e_full_vocab_nll"],
            "row3e_row7_log": 1.35704,
            "plain_ens_row7_cpu": pt3b["plain_ensemble_full_vocab_nll"],
            "plain_ens_row7_log": 1.44784,
        },
        "point_3a_row3e_vs_row1_shared_vs_remaining": pt3a,
        "point_3b_row7_softmax_clarification": pt3b,
        "point_3c_plain_probability_ensemble_all_positions": pt3c,
        "stageB_auto_opened": False,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[RECONCILE_CPU] WROTE {args.out_json} sha256={_sha256_file(args.out_json)[:12]} elapsed={rep['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
