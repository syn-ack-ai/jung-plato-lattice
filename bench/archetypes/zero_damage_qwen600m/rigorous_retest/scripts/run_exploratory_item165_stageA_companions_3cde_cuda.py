#!/usr/bin/env python3
"""Exploratory Item 165 Stage A Companion Rows 3c, 3d, 3e + Row 7 + Rows 4/5
(ADDED AFTER SEEING ROW 3 — Referee Note 2026-12-01 22:15 PT Point 3;
NO STUDENT TRAINING; full 491 held-out passages; every map, scale, ridge strength,
and teacher weight fitted STRICTLY on fit-passage rows only; ZERO text stored).

Rows computed (explicitly labelled as ADDED AFTER SEEING ROW 3):
  - Row 1 (reference): Qwen3-8B-Base whole (`2.33356` on 491 held-out passages).
  - Row 3 (registered reference): Frobenius-scaled 10-round GPA (`4.20901`, `59/491` wins;
    Reading 1 DOES NOT HOLD; Stage B stays OFF by its own rule).
  - Row 3c: as Row 3 (10-round GPA + carry to Qwen3 frame), with each teacher's scale set
    by least squares `s_opt = sum(S) / ||Ac||_F^2` on fit rows (plus each teacher alone
    through its least-squares map into Qwen3's frame).
  - Row 3d: ridge linear map per teacher into Qwen3's frame in place of rotation+scale
    (ridge strength chosen per teacher on an 80/20 fit-passage split, refitted on all 4,416
    fit passages; equal-weight average across the 3 teachers + each teacher alone through
    its ridge map).
  - Row 3e: Qwen3-weighted combination `mu_q + w_q*(Q - mu_q) + w_l*(hat_L - mu_q) + w_m*(hat_M - mu_q)`
    with convex weights `(w_q, w_l, w_m)` (and map family 3c vs 3d) chosen strictly on the
    disjoint 20% fit-validation split (plus unconstrained positive-weight sensitivity check).
  - Row 7: plain probability ensemble on exact-boundary shared pieces (`24,778` positions)
    beside Row 1, Row 3, 3c, 3d, and 3e.
  - Rows 4 & 5: variance squeeze (`k in {384, 1024, 2560}`) and KL-fitted linear codec
    (`noise=0.5`, eval `0.0/0.25/0.5`) built on whichever of `{Row 3, Row 3c, Row 3d}` has
    lowest loss on the fit passages (`sm_rows`).

LOCKED READING (`22:15 PT Point 3`, verbatim):
  - `"a corrected combination beats one teacher"` if best of `{3c, 3d, 3e}` is below Row 1
    on held-out passages with a per-passage paired 95% CI clear of 0 (`hi < 0`);
  - `"It matches one teacher"` if within `0.05` of Row 1;
  - `"the combination is worse than one teacher on this text."` otherwise.
  Stage B is NEVER opened automatically (`stageB_auto_opened: false`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item165_shape_capture_v2_stageA_cuda as I165A

TEACHERS = I165A.FIRST_PASS_TEACHERS  # (llama, mistral, qwen3)
READ_KEY = "qwen3_8b_base"
READ_HF = "Qwen/Qwen3-8B-Base"
FIT_VAL_SEED = 1652027
FIT_VAL_FRAC = 0.20
RIDGE_REL_GRID = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)


def classify_companion_reading(best_name: str, best_held: float, row1_held: float, best_vs_row1_passages: dict) -> dict:
    """Verbatim locked reading rule from Referee Note 2026-12-01 22:15 PT Point 3."""
    ci_hi = float(best_vs_row1_passages["passage_diff_ci95"][1])
    diff_tok = float(best_held - row1_held)
    if (best_held < row1_held) and (ci_hi < 0.0):
        lbl = "a corrected combination beats one teacher"
    elif abs(diff_tok) <= 0.05:
        lbl = "It matches one teacher"
    else:
        lbl = "the combination is worse than one teacher on this text."
    return {
        "best_companion_row": best_name,
        "best_heldout_loss": round(float(best_held), 5),
        "row1_heldout_loss": round(float(row1_held), 5),
        "token_loss_diff_best_minus_row1": round(diff_tok, 5),
        "passage_mean_diff_best_minus_row1": best_vs_row1_passages["passage_mean_diff_row_minus_row1"],
        "passage_diff_ci95": best_vs_row1_passages["passage_diff_ci95"],
        "locked_reading_point3": lbl,
        "stageB_auto_opened": False,
    }


def _passage_wins_vs_row1(row_per_tok: np.ndarray, row1_per_tok: np.ndarray, pass_off: np.ndarray, tag: str) -> dict:
    n_p = len(pass_off) - 1
    p_r1 = np.array([row1_per_tok[pass_off[j] : pass_off[j + 1]].mean() for j in range(n_p)], dtype=np.float64)
    p_rx = np.array([row_per_tok[pass_off[j] : pass_off[j + 1]].mean() for j in range(n_p)], dtype=np.float64)
    diff = p_rx - p_r1
    rng = np.random.default_rng(_det_seed(f"165_comp|{tag}"))
    idx = rng.integers(0, n_p, size=(10000, n_p))
    bm = diff[idx].mean(axis=1)
    lo, hi = float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))
    return {
        "n_held_passages": int(n_p),
        "row_wins_lower_loss": int((p_rx < p_r1).sum()),
        "row1_wins_lower_loss": int((p_r1 < p_rx).sum()),
        "ties": int((p_rx == p_r1).sum()),
        "row_win_share": round(float((p_rx < p_r1).mean()), 5),
        "passage_mean_diff_row_minus_row1": round(float(diff.mean()), 5),
        "passage_diff_ci95": [round(lo, 5), round(hi, 5)],
        "sig_beats_row1": bool(hi < 0.0),
    }


def _fit_procrustes_sopt_single_pass(
    get_A,
    get_B,
    n_rows: int,
    d_a: int,
    d_b: int,
    dev: torch.device,
    chunk: int = 32768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact centered orthogonal Procrustes with LEAST-SQUARES scale `s_opt = sum(S) / ||Ac||_F^2`,
    accumulated in ONE single streaming pass (3x faster than 3-pass `s_frob`!) via exact
    centered covariance identity: sum((B - mu_b)^T (A - mu_a)) = sum(B^T A) - n * mu_b^T mu_a."""
    sum_a = torch.zeros(d_a, dtype=torch.float64, device=dev)
    sum_b = torch.zeros(d_b, dtype=torch.float64, device=dev)
    sq_a = 0.0
    ba_raw = torch.zeros((d_b, d_a), dtype=torch.float64, device=dev)
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        At = torch.from_numpy(get_A(a, b).astype(np.float32)).to(dev)
        Bt = torch.from_numpy(get_B(a, b).astype(np.float32)).to(dev)
        sum_a += At.double().sum(dim=0)
        sum_b += Bt.double().sum(dim=0)
        sq_a += float((At.double() ** 2).sum().item())
        ba_raw += (Bt.T @ At).double()
        del At, Bt
    n_f = float(n_rows)
    mu_a_t = sum_a / n_f
    mu_b_t = sum_b / n_f
    M_centered = (ba_raw - n_f * torch.outer(mu_b_t, mu_a_t)).cpu().numpy()
    norm_ac_sq = max(1e-12, sq_a - n_f * float((mu_a_t ** 2).sum().item()))
    mu_a = mu_a_t.cpu().numpy().reshape(1, d_a).astype(np.float32)
    mu_b = mu_b_t.cpu().numpy().reshape(1, d_b).astype(np.float32)
    del sum_a, sum_b, ba_raw, mu_a_t, mu_b_t

    U, Sval, Vt = np.linalg.svd(M_centered, full_matrices=False)
    R = (U @ Vt).astype(np.float32)
    s_opt = float(Sval.sum() / norm_ac_sq)
    return mu_a, mu_b, R, s_opt


def run_gpa_fit_sopt(
    get_views_fn,
    n_rows: int,
    dims: list[int],
    d_ref: int,
    dev: torch.device,
    n_rounds: int = I165A.GPA_ROUNDS,
    chunk: int = 32768,
) -> tuple[list[tuple], np.ndarray]:
    """Exact 10-round GPA matching Row 3 except using least-squares scale `s_opt` per teacher."""
    K = len(dims)
    C = np.empty((n_rows, d_ref), dtype=np.float16)
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        C[a:b] = get_views_fn(0, a, b).astype(np.float16)

    for rnd in range(n_rounds):
        maps = [
            _fit_procrustes_sopt_single_pass(
                lambda a, b, k_=k: get_views_fn(k_, a, b),
                lambda a, b: C[a:b].astype(np.float32),
                n_rows, dims[k], d_ref, dev, chunk=chunk,
            )
            for k in range(K)
        ]
        C_next = np.empty((n_rows, d_ref), dtype=np.float16)
        mean_acc = np.zeros(d_ref, dtype=np.float64)
        for a in range(0, n_rows, chunk):
            b = min(n_rows, a + chunk)
            comb = torch.zeros((b - a, d_ref), dtype=torch.float32, device=dev)
            for k in range(K):
                mu_a, mu_b, R, s = maps[k]
                At = torch.from_numpy(get_views_fn(k, a, b).astype(np.float32)).to(dev)
                comb += (torch.from_numpy(mu_b).to(dev) + float(s) * ((At - torch.from_numpy(mu_a).to(dev)) @ torch.from_numpy(R.T).to(dev))) / float(K)
                del At
            comb_np = comb.cpu().numpy()
            del comb
            C_next[a:b] = comb_np.astype(np.float16)
            mean_acc += comb_np.astype(np.float64).sum(axis=0)
        mu_c = (mean_acc / float(n_rows)).astype(np.float32).reshape(1, d_ref)
        sq_c = 0.0
        for a in range(0, n_rows, chunk):
            b = min(n_rows, a + chunk)
            Xc = C_next[a:b].astype(np.float32) - mu_c
            sq_c += float(np.sum(Xc.astype(np.float64) ** 2))
        rms_c = math.sqrt(sq_c / float(n_rows * d_ref))
        for a in range(0, n_rows, chunk):
            b = min(n_rows, a + chunk)
            C[a:b] = ((C_next[a:b].astype(np.float32) - mu_c) / rms_c).astype(np.float16)
        del C_next
        print(f"    [3c GPA s_opt rnd={rnd+1:2d}/{n_rounds}] rms_pre={rms_c:.5f}", flush=True)

    maps = [
        _fit_procrustes_sopt_single_pass(
            lambda a, b, k_=k: get_views_fn(k_, a, b),
            lambda a, b: C[a:b].astype(np.float32),
            n_rows, dims[k], d_ref, dev, chunk=chunk,
        )
        for k in range(K)
    ]
    avg_fit = np.empty((n_rows, d_ref), dtype=np.float16)
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        comb = torch.zeros((b - a, d_ref), dtype=torch.float32, device=dev)
        for k in range(K):
            mu_a, mu_b, R, s = maps[k]
            At = torch.from_numpy(get_views_fn(k, a, b).astype(np.float32)).to(dev)
            comb += (torch.from_numpy(mu_b).to(dev) + float(s) * ((At - torch.from_numpy(mu_a).to(dev)) @ torch.from_numpy(R.T).to(dev))) / float(K)
            del At
        avg_fit[a:b] = comb.cpu().numpy().astype(np.float16)
        del comb
    del C
    return maps, avg_fit


def _accum_centered_gram_and_cross(get_X, get_Y, n_rows: int, d_x: int, d_y: int, dev: torch.device, chunk: int = 32768):
    """Single-pass GPU accumulation of centered `(mu_x, mu_y, Xc^T Xc, Xc^T Yc)`."""
    sx = torch.zeros(d_x, dtype=torch.float64, device=dev)
    sy = torch.zeros(d_y, dtype=torch.float64, device=dev)
    xx = torch.zeros((d_x, d_x), dtype=torch.float64, device=dev)
    xy = torch.zeros((d_x, d_y), dtype=torch.float64, device=dev)
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        Xt = torch.from_numpy(get_X(a, b).astype(np.float32)).to(dev)
        Yt = torch.from_numpy(get_Y(a, b).astype(np.float32)).to(dev)
        sx += Xt.double().sum(dim=0)
        sy += Yt.double().sum(dim=0)
        xx += (Xt.T @ Xt).double()
        xy += (Xt.T @ Yt).double()
        del Xt, Yt
    n_f = float(n_rows)
    mx = sx / n_f
    my = sy / n_f
    G = (xx - n_f * torch.outer(mx, mx)).cpu().numpy()
    C = (xy - n_f * torch.outer(mx, my)).cpu().numpy()
    mu_x = mx.cpu().numpy().reshape(1, d_x).astype(np.float32)
    mu_y = my.cpu().numpy().reshape(1, d_y).astype(np.float32)
    del sx, sy, xx, xy, mx, my
    return mu_x, mu_y, G, C


def _solve_ridge_from_eig(evals: np.ndarray, evecs: np.ndarray, QtC: np.ndarray, lam: float) -> np.ndarray:
    """Exact closed-form ridge solution `W = Q diag(1 / (d + lam)) Q^T C`."""
    inv_d = 1.0 / (np.maximum(evals, 0.0) + float(lam))
    return (evecs * inv_d[None, :]) @ QtC


def _optimize_weights_on_fit_val(
    Q_v: np.ndarray,
    L_v: np.ndarray,
    M_v: np.ndarray,
    mu_q: np.ndarray,
    y_v: np.ndarray,
    W_t: torch.Tensor,
    b_t: torch.Tensor | None,
    dev: torch.device,
) -> dict:
    """Choose `(w_q, w_l, w_m)` strictly on `fit_val` next-token NLL (both simplex and unconstrained >=0)."""
    # Subsample up to 40,000 fit_val tokens for fast gradient optimization, then verify on ALL fit_val tokens
    rng = np.random.default_rng(FIT_VAL_SEED + 33)
    n_v = len(y_v)
    sub_idx = np.sort(rng.choice(n_v, size=min(40000, n_v), replace=False))

    dQ = (Q_v - mu_q).astype(np.float32)
    dL = (L_v - mu_q).astype(np.float32)
    dM = (M_v - mu_q).astype(np.float32)

    def _score_w(wq: float, wl: float, wm: float, use_all: bool = False) -> float:
        idx = np.arange(n_v) if use_all else sub_idx
        H = mu_q + wq * dQ[idx] + wl * dL[idx] + wm * dM[idx]
        loss, _ = I165A._eval_nll_through_head(H, y_v[idx], W_t, b_t, dev, batch_size=256)
        return float(loss)

    # 1) Coarse-to-fine grid on convex simplex (w_q + w_l + w_m = 1, w >= 0)
    best_simp = (1e9, (1.0, 0.0, 0.0))
    for w_other_tot in np.linspace(0.0, 0.80, 17):
        wq = round(1.0 - float(w_other_tot), 4)
        for frac_l in (0.0, 0.25, 0.5, 0.75, 1.0):
            wl = round(float(w_other_tot) * frac_l, 4)
            wm = round(float(w_other_tot) * (1.0 - frac_l), 4)
            loss = _score_w(wq, wl, wm, use_all=False)
            if loss < best_simp[0]:
                best_simp = (loss, (wq, wl, wm))
    # Fine refinement around best simplex point
    wq0, wl0, wm0 = best_simp[1]
    for dl in np.linspace(-0.08, 0.08, 9):
        for dm in np.linspace(-0.08, 0.08, 9):
            wl = max(0.0, wl0 + float(dl))
            wm = max(0.0, wm0 + float(dm))
            wq = 1.0 - wl - wm
            if wq < 0.0:
                continue
            loss = _score_w(wq, wl, wm, use_all=False)
            if loss < best_simp[0]:
                best_simp = (loss, (round(wq, 4), round(wl, 4), round(wm, 4)))
    wq_s, wl_s, wm_s = best_simp[1]
    simp_full_val = _score_w(wq_s, wl_s, wm_s, use_all=True)

    # 2) Unconstrained positive weights via fine coordinate search around simplex optimum
    best_unc = (best_simp[0], (wq_s, wl_s, wm_s))
    for scale_tot in (0.85, 0.92, 1.0, 1.08, 1.15, 1.25):
        for dl in (-0.06, 0.0, 0.06, 0.12):
            for dm in (-0.06, 0.0, 0.06, 0.12):
                wq = max(0.0, wq_s * scale_tot)
                wl = max(0.0, wl_s * scale_tot + dl)
                wm = max(0.0, wm_s * scale_tot + dm)
                loss = _score_w(wq, wl, wm, use_all=False)
                if loss < best_unc[0]:
                    best_unc = (loss, (round(wq, 4), round(wl, 4), round(wm, 4)))
    wq_u, wl_u, wm_u = best_unc[1]
    unc_full_val = _score_w(wq_u, wl_u, wm_u, use_all=True)

    qwen_only_val = _score_w(1.0, 0.0, 0.0, use_all=True)
    return {
        "qwen_only_fit_val_loss": round(qwen_only_val, 5),
        "simplex": {"weights_q_l_m": [wq_s, wl_s, wm_s], "fit_val_loss": round(simp_full_val, 5)},
        "unconstrained": {"weights_q_l_m": [wq_u, wl_u, wm_u], "fit_val_loss": round(unc_full_val, 5)},
    }


def _self_test_cpu() -> None:
    rng = np.random.default_rng(11)
    A = rng.normal(size=(300, 12)).astype(np.float32)
    Q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    B = (0.4 * (A @ Q.T) + 0.6 * rng.normal(size=(300, 12))).astype(np.float32)
    mu_a, mu_b, R, s_opt = _fit_procrustes_sopt_single_pass(
        lambda a, b: A[a:b], lambda a, b: B[a:b], 300, 12, 12, torch.device("cpu"), chunk=100
    )
    assert np.allclose(R.T @ R, np.eye(12), atol=1e-4) and 0.2 < s_opt < 0.7

    r_beat = classify_companion_reading("3e", 2.25, 2.33, {"passage_mean_diff_row_minus_row1": -0.08, "passage_diff_ci95": [-0.11, -0.05]})
    assert r_beat["locked_reading_point3"] == "a corrected combination beats one teacher" and not r_beat["stageB_auto_opened"]
    r_match = classify_companion_reading("3e", 2.35, 2.33, {"passage_mean_diff_row_minus_row1": 0.02, "passage_diff_ci95": [-0.01, 0.05]})
    assert r_match["locked_reading_point3"] == "It matches one teacher"
    r_worse = classify_companion_reading("3c", 2.50, 2.33, {"passage_mean_diff_row_minus_row1": 0.17, "passage_diff_ci95": [0.12, 0.22]})
    assert r_worse["locked_reading_point3"] == "the combination is worse than one teacher on this text."
    print("ITEM165_COMPANIONS_3CDE_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 165 Stage A Companion Rows 3c, 3d, 3e + Row 7 + Rows 4/5 (22:15 PT Pt 3)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--segs-json", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--stageA-first-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--codec-steps", type=int, default=I165A.CODEC_STEPS)
    args = ap.parse_args()

    if args.self_test:
        _self_test_cpu()
        return

    t_all = time.time()
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[I165_COMP] GPU={gpu_name} | script_sha={_sha256_file(Path(__file__))[:12]}", flush=True)

    seg_obj = json.loads(args.segs_json.read_text(encoding="utf-8"))
    texts = ["".join(s) for s in seg_obj["segs"]]
    n_pass = len(texts)
    assert n_pass == 4907
    fit_pass_idx, held_pass_idx, split_sha = I165A.build_passage_split(n_pass)
    held_pass_set = set(held_pass_idx.tolist())

    # Internal 80/20 split strictly INSIDE fit_pass_idx for ridge lambda & 3e weight selection
    rng_fv = np.random.default_rng(FIT_VAL_SEED)
    perm_f = rng_fv.permutation(fit_pass_idx)
    n_fval = int(round(len(fit_pass_idx) * FIT_VAL_FRAC))
    fval_pass_idx = np.sort(perm_f[:n_fval]).astype(np.int32)
    ftr_pass_idx = np.sort(perm_f[n_fval:]).astype(np.int32)
    assert len(set(ftr_pass_idx.tolist()) & set(fval_pass_idx.tolist())) == 0
    assert len(set(fval_pass_idx.tolist()) & held_pass_set) == 0

    read_tok = AutoTokenizer.from_pretrained(READ_HF, use_fast=True)
    teacher_toks = {k: AutoTokenizer.from_pretrained(hf, use_fast=True) for k, hf in TEACHERS}
    s_ids_list, s_ends_list = [], []
    for txt in texts:
        enc = read_tok(txt, add_special_tokens=False, return_offsets_mapping=True)
        s_ids_list.append([int(x) for x in enc["input_ids"]])
        s_ends_list.append([int(b) for _, b in enc["offset_mapping"]])
    p_off = np.concatenate([[0], np.cumsum([len(x) for x in s_ids_list])]).astype(np.int64)
    n_tot_rows = int(p_off[-1])
    s_ids_flat = np.concatenate([np.array(x, dtype=np.int32) for x in s_ids_list])

    # Shared piece vocab & exact Row 7 positions (matching 490283e9 bit-for-bit!)
    shared_vocab = I165A.build_shared_piece_vocab(read_tok, teacher_toks)
    n_shared_pieces = int(len(shared_vocab["_read"]))
    read_id_to_shared = np.full(len(read_tok) + 1024, -1, dtype=np.int32)
    read_id_to_shared[shared_vocab["_read"]] = np.arange(n_shared_pieces, dtype=np.int32)
    all_exact_mask = np.ones(n_tot_rows, dtype=bool)
    for tkey, _thf in TEACHERS:
        tok_t = teacher_toks[tkey]
        lead = I165A.lead_in_tokens(tok_t)
        ex_flat = np.zeros(n_tot_rows, dtype=bool)
        for pi in range(n_pass):
            _, _, _, _, em = I165A.align_teacher_to_student_grid(tok_t, s_ends_list[pi], texts[pi], lead)
            ex_flat[p_off[pi] : p_off[pi + 1]] = em
        all_exact_mask &= ex_flat

    def _build_next_tok_arrays(pass_idxs: np.ndarray):
        rl, yl, poff = [], [], [0]
        for pi in pass_idxs.tolist():
            a, b = int(p_off[pi]), int(p_off[pi + 1])
            if b - a >= 2:
                rl.append(np.arange(a, b - 1, dtype=np.int64))
                yl.append(s_ids_flat[a + 1 : b].astype(np.int32))
                poff.append(poff[-1] + (b - a - 1))
            else:
                poff.append(poff[-1])
        return np.concatenate(rl), np.concatenate(yl), np.array(poff, dtype=np.int64)

    held_rows, held_y, held_pass_off = _build_next_tok_arrays(held_pass_idx)
    sm_pass_idx = np.sort(np.random.default_rng(I165A.SPLIT_SEED + 7).choice(fit_pass_idx, size=500, replace=False)).astype(np.int32)
    sm_rows, sm_y, _ = _build_next_tok_arrays(sm_pass_idx)
    fval_rows, fval_y, _ = _build_next_tok_arrays(fval_pass_idx)

    fit_rows = np.concatenate([np.arange(int(p_off[pi]), int(p_off[pi + 1]), dtype=np.int64) for pi in fit_pass_idx.tolist()])
    ftr_rows = np.concatenate([np.arange(int(p_off[pi]), int(p_off[pi + 1]), dtype=np.int64) for pi in ftr_pass_idx.tolist()])

    # Load saved memmaps & Qwen3 output head
    mmaps = [np.load(args.work_dir / f"states_first_{k}.npy", mmap_mode="r") for k, _ in TEACHERS]
    read_idx = [k for k, _ in TEACHERS].index(READ_KEY)
    head_d = np.load(args.work_dir / f"head_first_{READ_KEY}.npz")
    W_head = head_d["W"].astype(np.float32)
    b_head = head_d["b"].astype(np.float32) if bool(head_d["has_bias"].item()) else None
    d_read = int(W_head.shape[1])
    W_t = torch.from_numpy(W_head.T.copy()).to(dev)
    b_t = torch.from_numpy(b_head.copy()).to(dev) if b_head is not None else None

    # Exact 5x-median caps on fit rows (verified 0 oversized in First Pass)
    caps = []
    clean_fit_mask = np.ones(len(fit_rows), dtype=bool)
    for ti in range(len(TEACHERS)):
        nrms = np.empty(len(fit_rows), dtype=np.float32)
        for a in range(0, len(fit_rows), 65536):
            nrms[a : a + 65536] = np.linalg.norm(mmaps[ti][fit_rows[a : a + 65536]].astype(np.float32), axis=1)
        cap = I165A.CAP_TIMES_MEDIAN * float(np.median(nrms))
        caps.append(cap)
        clean_fit_mask &= (nrms <= cap)
    clean_fit_rows = fit_rows[clean_fit_mask]
    assert len(clean_fit_rows) == len(fit_rows), f"Unexpected oversized rows: {len(fit_rows) - len(clean_fit_rows)}"

    def _get_capped(ti: int, row_idx: np.ndarray) -> np.ndarray:
        X = mmaps[ti][row_idx].astype(np.float32)
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        return X * np.minimum(1.0, caps[ti] / np.maximum(nrm, 1e-6))

    rms_list = [I165A._chunked_mean_and_rms(mmaps[ti], clean_fit_rows, caps[ti])[1] for ti in range(len(TEACHERS))]

    # Row 1 reference (Qwen3 whole)
    r1_held = _get_capped(read_idx, held_rows)
    r1_sm = _get_capped(read_idx, sm_rows)
    row1_loss, row1_per_row = I165A._eval_nll_through_head(r1_held, held_y, W_t, b_t, dev, batch_size=256, return_per_row=True)
    row1_fit_loss, _ = I165A._eval_nll_through_head(r1_sm, sm_y, W_t, b_t, dev, batch_size=256)
    print(f"[I165_COMP] ROW 1 held={row1_loss:.5f} fit={row1_fit_loss:.5f}", flush=True)

    # Load registered Row 3 reference if JSON exists
    reg_row3 = {"heldout_loss": 4.20901, "fit_sample_loss": 4.13302, "source": "registered_490283e9"}
    if args.stageA_first_json and args.stageA_first_json.exists():
        st_j = json.loads(args.stageA_first_json.read_text(encoding="utf-8"))
        reg_row3 = {
            "heldout_loss": st_j["rows"]["row3_combined_plain_equal_weight"]["heldout_loss"],
            "fit_sample_loss": st_j["rows"]["row3_combined_plain_equal_weight"]["fit_sample_loss"],
            "source_json": args.stageA_first_json.name,
            "source_sha256": _sha256_file(args.stageA_first_json),
        }

    # --- ROW 3c: 10-round GPA with least-squares scale s_opt ---
    print("[I165_COMP] === Computing Row 3c (10-round GPA with least-squares scale s_opt) ===", flush=True)
    read_clean_fp16 = np.empty((len(clean_fit_rows), d_read), dtype=np.float16)
    for a in range(0, len(clean_fit_rows), 32768):
        b = min(len(clean_fit_rows), a + 32768)
        read_clean_fp16[a:b] = _get_capped(read_idx, clean_fit_rows[a:b]).astype(np.float16)

    def _norm_clean_view(ti: int, a: int, b: int) -> np.ndarray:
        return _get_capped(ti, clean_fit_rows[a:b]) / float(rms_list[ti])

    maps_3c, avg_fit_3c = run_gpa_fit_sopt(_norm_clean_view, len(clean_fit_rows), [d_read] * len(TEACHERS), d_read, dev)
    m_to_read_3c = _fit_procrustes_sopt_single_pass(
        lambda a, b: avg_fit_3c[a:b].astype(np.float32),
        lambda a, b: read_clean_fp16[a:b].astype(np.float32),
        len(clean_fit_rows), d_read, d_read, dev,
    )

    def _build_3c_rows(row_idx: np.ndarray) -> np.ndarray:
        out = np.empty((len(row_idx), d_read), dtype=np.float32)
        for a in range(0, len(row_idx), 16384):
            b = min(len(row_idx), a + 16384)
            rviews = [_get_capped(ti, row_idx[a:b]) for ti in range(len(TEACHERS))]
            out[a:b] = I165A._apply_combined_chunk(rviews, rms_list, maps_3c, None, m_to_read_3c)
        return out

    r3c_held = _build_3c_rows(held_rows)
    r3c_sm = _build_3c_rows(sm_rows)
    r3c_loss, r3c_per_row = I165A._eval_nll_through_head(r3c_held, held_y, W_t, b_t, dev, batch_size=256, return_per_row=True)
    r3c_fit_loss, _ = I165A._eval_nll_through_head(r3c_sm, sm_y, W_t, b_t, dev, batch_size=256)
    r3c_wins = _passage_wins_vs_row1(r3c_per_row, row1_per_row, held_pass_off, "row3c")
    print(f"  [ROW 3c] held={r3c_loss:.5f} fit={r3c_fit_loss:.5f} gap={r3c_loss-r3c_fit_loss:+.5f} | wins={r3c_wins['row_wins_lower_loss']}/491 diff={r3c_wins['passage_mean_diff_row_minus_row1']:+.5f} {r3c_wins['passage_diff_ci95']}", flush=True)

    # Each teacher alone through its 3c least-squares map into Qwen3's frame (full fit AND ftr-only for 3e!)
    alone_3c = {READ_KEY: {"heldout_loss": round(row1_loss, 5), "fit_sample_loss": round(row1_fit_loss, 5), "s_opt": 1.0}}
    sopt_maps_full = {}
    sopt_maps_ftr = {}
    for ti, (tkey, _thf) in enumerate(TEACHERS):
        if ti == read_idx:
            continue
        mp_full = _fit_procrustes_sopt_single_pass(
            lambda a, b, t_=ti: _get_capped(t_, clean_fit_rows[a:b]),
            lambda a, b: read_clean_fp16[a:b].astype(np.float32),
            len(clean_fit_rows), d_read, d_read, dev,
        )
        sopt_maps_full[tkey] = mp_full
        h_he = I165A._apply_map_np(_get_capped(ti, held_rows), mp_full)
        h_sm = I165A._apply_map_np(_get_capped(ti, sm_rows), mp_full)
        l_he, _ = I165A._eval_nll_through_head(h_he, held_y, W_t, b_t, dev, batch_size=256)
        l_sm, _ = I165A._eval_nll_through_head(h_sm, sm_y, W_t, b_t, dev, batch_size=256)
        alone_3c[tkey] = {"heldout_loss": round(l_he, 5), "fit_sample_loss": round(l_sm, 5), "fit_gap": round(l_he - l_sm, 5), "s_opt": round(float(mp_full[3]), 5)}
        print(f"  [3c alone:{tkey}] held={l_he:.5f} fit={l_sm:.5f} s_opt={mp_full[3]:.5f}", flush=True)
        del h_he, h_sm
        # Also fit strictly on ftr_rows for zero-leakage 3e selection
        sopt_maps_ftr[tkey] = _fit_procrustes_sopt_single_pass(
            lambda a, b, t_=ti: _get_capped(t_, ftr_rows[a:b]),
            lambda a, b: _get_capped(read_idx, ftr_rows[a:b]),
            len(ftr_rows), d_read, d_read, dev,
        )

    # --- ROW 3d: Ridge linear map per teacher (strength chosen on 80/20 fit split) ---
    print("[I165_COMP] === Computing Row 3d (ridge linear map per teacher, lambda chosen on 80/20 fit split) ===", flush=True)
    ridge_maps_ftr = {}
    ridge_maps_full = {}
    ridge_tuning = {}
    alone_3d = {READ_KEY: {"heldout_loss": round(row1_loss, 5), "fit_sample_loss": round(row1_fit_loss, 5), "ridge_rel_lam": 0.0}}

    for ti, (tkey, _thf) in enumerate(TEACHERS):
        if ti == read_idx:
            continue
        mu_x_tr, mu_y_tr, G_tr, C_tr = _accum_centered_gram_and_cross(
            lambda a, b, t_=ti: _get_capped(t_, ftr_rows[a:b]),
            lambda a, b: _get_capped(read_idx, ftr_rows[a:b]),
            len(ftr_rows), d_read, d_read, dev,
        )
        ev_tr, Q_tr = np.linalg.eigh(G_tr)
        mean_ev_tr = float(np.maximum(ev_tr, 0.0).mean())
        QtC_tr = Q_tr.T @ C_tr
        X_fv = _get_capped(ti, fval_rows) - mu_x_tr

        curve = {}
        best_rel, best_vloss, best_W_tr = None, 1e9, None
        for rel in RIDGE_REL_GRID:
            lam = float(rel) * mean_ev_tr
            W_cand = _solve_ridge_from_eig(ev_tr, Q_tr, QtC_tr, lam).astype(np.float32)
            pred_fv = mu_y_tr + X_fv @ W_cand
            vloss, _ = I165A._eval_nll_through_head(pred_fv, fval_y, W_t, b_t, dev, batch_size=256)
            curve[str(rel)] = round(vloss, 5)
            if vloss < best_vloss:
                best_vloss = vloss
                best_rel = float(rel)
                best_W_tr = W_cand
            del pred_fv
        ridge_maps_ftr[tkey] = (mu_x_tr, mu_y_tr, best_W_tr)
        del ev_tr, Q_tr, QtC_tr, G_tr, C_tr, X_fv

        # Refit on ALL 4,416 fit passages using the selected relative strength best_rel * mean_ev_all
        mu_x_all, mu_y_all, G_all, C_all = _accum_centered_gram_and_cross(
            lambda a, b, t_=ti: _get_capped(t_, clean_fit_rows[a:b]),
            lambda a, b: read_clean_fp16[a:b].astype(np.float32),
            len(clean_fit_rows), d_read, d_read, dev,
        )
        ev_all, Q_all = np.linalg.eigh(G_all)
        mean_ev_all = float(np.maximum(ev_all, 0.0).mean())
        lam_all = best_rel * mean_ev_all
        W_all = _solve_ridge_from_eig(ev_all, Q_all, Q_all.T @ C_all, lam_all).astype(np.float32)
        ridge_maps_full[tkey] = (mu_x_all, mu_y_all, W_all)
        ridge_tuning[tkey] = {
            "chosen_rel_lambda": best_rel,
            "chosen_abs_lambda_full_fit": round(lam_all, 4),
            "best_fit_val_loss": round(best_vloss, 5),
            "fit_val_loss_curve": curve,
        }
        del ev_all, Q_all, G_all, C_all

        # Score teacher alone through its full-fit ridge map
        pred_he = mu_y_all + (_get_capped(ti, held_rows) - mu_x_all) @ W_all
        pred_sm = mu_y_all + (_get_capped(ti, sm_rows) - mu_x_all) @ W_all
        l_he, _ = I165A._eval_nll_through_head(pred_he, held_y, W_t, b_t, dev, batch_size=256)
        l_sm, _ = I165A._eval_nll_through_head(pred_sm, sm_y, W_t, b_t, dev, batch_size=256)
        alone_3d[tkey] = {"heldout_loss": round(l_he, 5), "fit_sample_loss": round(l_sm, 5), "fit_gap": round(l_he - l_sm, 5), "chosen_rel_lambda": best_rel}
        print(f"  [3d alone:{tkey}] rel_lam={best_rel} fit_val={best_vloss:.5f} | held={l_he:.5f} fit={l_sm:.5f}", flush=True)
        del pred_he, pred_sm

    def _build_3d_rows(row_idx: np.ndarray) -> np.ndarray:
        out = _get_capped(read_idx, row_idx) / 3.0
        for ti, (tkey, _thf) in enumerate(TEACHERS):
            if ti == read_idx:
                continue
            mx, my, Wk = ridge_maps_full[tkey]
            out += (my + (_get_capped(ti, row_idx) - mx) @ Wk) / 3.0
        return out

    r3d_held = _build_3d_rows(held_rows)
    r3d_sm = _build_3d_rows(sm_rows)
    r3d_loss, r3d_per_row = I165A._eval_nll_through_head(r3d_held, held_y, W_t, b_t, dev, batch_size=256, return_per_row=True)
    r3d_fit_loss, _ = I165A._eval_nll_through_head(r3d_sm, sm_y, W_t, b_t, dev, batch_size=256)
    r3d_wins = _passage_wins_vs_row1(r3d_per_row, row1_per_row, held_pass_off, "row3d")
    print(f"  [ROW 3d] held={r3d_loss:.5f} fit={r3d_fit_loss:.5f} gap={r3d_loss-r3d_fit_loss:+.5f} | wins={r3d_wins['row_wins_lower_loss']}/491 diff={r3d_wins['passage_mean_diff_row_minus_row1']:+.5f} {r3d_wins['passage_diff_ci95']}", flush=True)

    # --- ROW 3e: Qwen3-weighted (choose map family & weights strictly on fit_val) ---
    print("[I165_COMP] === Computing Row 3e (Qwen3-weighted; weights chosen strictly on fit_val) ===", flush=True)
    Q_fv = _get_capped(read_idx, fval_rows)
    mu_q_ftr = _get_capped(read_idx, ftr_rows[:65536]).mean(0, keepdims=True)  # exact mean below
    # Exact mu_q on ftr_rows & clean_fit_rows
    s_q = np.zeros(d_read, dtype=np.float64)
    for a in range(0, len(clean_fit_rows), 32768):
        s_q += read_clean_fp16[a : a + 32768].astype(np.float64).sum(axis=0)
    mu_q_all = (s_q / float(len(clean_fit_rows))).astype(np.float32).reshape(1, d_read)

    # Optimize weights on fit_val for BOTH 3c (s_opt) maps and 3d (ridge) maps
    L_fv_3c = I165A._apply_map_np(_get_capped(0, fval_rows), sopt_maps_ftr["llama31_8b_base"])
    M_fv_3c = I165A._apply_map_np(_get_capped(1, fval_rows), sopt_maps_ftr["mistral7b_base"])
    opt_3c = _optimize_weights_on_fit_val(Q_fv, L_fv_3c, M_fv_3c, sopt_maps_ftr["llama31_8b_base"][1], fval_y, W_t, b_t, dev)
    del L_fv_3c, M_fv_3c

    mx_l, my_l, Wl_tr = ridge_maps_ftr["llama31_8b_base"]
    mx_m, my_m, Wm_tr = ridge_maps_ftr["mistral7b_base"]
    L_fv_3d = my_l + (_get_capped(0, fval_rows) - mx_l) @ Wl_tr
    M_fv_3d = my_m + (_get_capped(1, fval_rows) - mx_m) @ Wm_tr
    opt_3d = _optimize_weights_on_fit_val(Q_fv, L_fv_3d, M_fv_3d, my_l, fval_y, W_t, b_t, dev)
    del Q_fv, L_fv_3d, M_fv_3d

    # Primary 3e uses whichever of (3c_simplex, 3d_simplex) had lower fit_val NLL; also evaluate unconstrained companion!
    use_3d_for_3e = bool(opt_3d["simplex"]["fit_val_loss"] <= opt_3c["simplex"]["fit_val_loss"])
    e_fam = "ridge_3d_maps" if use_3d_for_3e else "sopt_3c_maps"
    wq, wl, wm = (opt_3d if use_3d_for_3e else opt_3c)["simplex"]["weights_q_l_m"]
    wq_u, wl_u, wm_u = (opt_3d if use_3d_for_3e else opt_3c)["unconstrained"]["weights_q_l_m"]

    def _build_3e_rows(row_idx: np.ndarray, weights_qlm: tuple[float, float, float]) -> np.ndarray:
        aq, al, am = weights_qlm
        Qq = _get_capped(read_idx, row_idx)
        if use_3d_for_3e:
            mxl, myl, Wl = ridge_maps_full["llama31_8b_base"]
            mxm, mym, Wm = ridge_maps_full["mistral7b_base"]
            Ll = myl + (_get_capped(0, row_idx) - mxl) @ Wl
            Mm = mym + (_get_capped(1, row_idx) - mxm) @ Wm
        else:
            Ll = I165A._apply_map_np(_get_capped(0, row_idx), sopt_maps_full["llama31_8b_base"])
            Mm = I165A._apply_map_np(_get_capped(1, row_idx), sopt_maps_full["mistral7b_base"])
        return mu_q_all + aq * (Qq - mu_q_all) + al * (Ll - mu_q_all) + am * (Mm - mu_q_all)

    r3e_held = _build_3e_rows(held_rows, (wq, wl, wm))
    r3e_sm = _build_3e_rows(sm_rows, (wq, wl, wm))
    r3e_loss, r3e_per_row = I165A._eval_nll_through_head(r3e_held, held_y, W_t, b_t, dev, batch_size=256, return_per_row=True)
    r3e_fit_loss, _ = I165A._eval_nll_through_head(r3e_sm, sm_y, W_t, b_t, dev, batch_size=256)
    r3e_wins = _passage_wins_vs_row1(r3e_per_row, row1_per_row, held_pass_off, "row3e")
    print(f"  [ROW 3e ({e_fam}) w=({wq:.4f},{wl:.4f},{wm:.4f})] held={r3e_loss:.5f} fit={r3e_fit_loss:.5f} gap={r3e_loss-r3e_fit_loss:+.5f} | wins={r3e_wins['row_wins_lower_loss']}/491 diff={r3e_wins['passage_mean_diff_row_minus_row1']:+.5f} {r3e_wins['passage_diff_ci95']}", flush=True)

    r3e_unc_held = _build_3e_rows(held_rows, (wq_u, wl_u, wm_u))
    r3e_unc_loss, r3e_unc_per = I165A._eval_nll_through_head(r3e_unc_held, held_y, W_t, b_t, dev, batch_size=256, return_per_row=True)
    r3e_unc_wins = _passage_wins_vs_row1(r3e_unc_per, row1_per_row, held_pass_off, "row3e_unc")
    del r3e_unc_held, r3e_unc_per

    # --- ROW 7: Plain probability ensemble on exact-boundary shared pieces ---
    print("[I165_COMP] === Computing Row 7 (plain probability ensemble on shared pieces) ===", flush=True)
    r7_valid_mask = np.array(
        [bool(all_exact_mask[int(r)] and read_id_to_shared[int(y)] >= 0) for r, y in zip(held_rows.tolist(), held_y.tolist())],
        dtype=bool,
    )
    r7_held_pos_idx = np.flatnonzero(r7_valid_mask).astype(np.int64)
    r7_y_shared = read_id_to_shared[held_y[r7_held_pos_idx]].astype(np.int32)
    shared_read_t = torch.from_numpy(shared_vocab["_read"].astype(np.int64)).to(dev)

    p_full_list, p_shared_list, per_teacher_r7 = [], [], {}
    for tkey, _thf in TEACHERS:
        d7 = np.load(args.work_dir / f"row7_first_{tkey}.npz")
        pf = np.clip(d7["p_full"].astype(np.float64), 1e-12, 1.0)
        ps = np.clip(d7["p_shared"].astype(np.float64), 1e-12, 1.0)
        assert len(pf) == len(r7_held_pos_idx)
        p_full_list.append(pf)
        p_shared_list.append(ps)
        per_teacher_r7[tkey] = {
            "full_vocab_nll": round(float(-np.log(pf).mean()), 5),
            "shared_vocab_renorm_nll": round(float(-np.log(ps).mean()), 5),
        }
    ens_full_nll = round(float(-np.log(np.mean(p_full_list, axis=0)).mean()), 5)
    ens_shared_nll = round(float(-np.log(np.mean(p_shared_list, axis=0)).mean()), 5)

    def _eval_r7_pos(states_h: np.ndarray) -> dict:
        sub_s = states_h[r7_held_pos_idx]
        sub_yf = held_y[r7_held_pos_idx]
        f_sum = s_sum = 0.0
        with torch.no_grad():
            for a in range(0, len(sub_s), 256):
                b = min(len(sub_s), a + 256)
                h = torch.from_numpy(sub_s[a:b].astype(np.float32)).to(dev)
                lg = h @ W_t
                if b_t is not None:
                    lg = lg + b_t
                yf = torch.from_numpy(sub_yf[a:b].astype(np.int64)).to(dev)
                f_sum += float(F.cross_entropy(lg, yf, reduction="sum").item())
                ys = torch.from_numpy(r7_y_shared[a:b].astype(np.int64)).to(dev)
                s_sum += float(F.cross_entropy(lg[:, shared_read_t], ys, reduction="sum").item())
                del h, lg, yf, ys
        return {"full_vocab_nll": round(f_sum / float(len(sub_s)), 5), "shared_vocab_renorm_nll": round(s_sum / float(len(sub_s)), 5)}

    row7_res = {
        "n_shared_vocab_pieces": n_shared_pieces,
        "n_exact_boundary_shared_positions": int(len(r7_held_pos_idx)),
        "plain_ensemble_equal_3teachers": {"full_vocab_nll": ens_full_nll, "shared_vocab_renorm_nll": ens_shared_nll},
        "row1_same_positions": _eval_r7_pos(r1_held),
        "row3c_same_positions": _eval_r7_pos(r3c_held),
        "row3d_same_positions": _eval_r7_pos(r3d_held),
        "row3e_same_positions": _eval_r7_pos(r3e_held),
        "per_teacher_same_positions": per_teacher_r7,
    }
    print(f"  [ROW 7] full_vocab: ens={ens_full_nll} R1={row7_res['row1_same_positions']['full_vocab_nll']} 3c={row7_res['row3c_same_positions']['full_vocab_nll']} 3d={row7_res['row3d_same_positions']['full_vocab_nll']} 3e={row7_res['row3e_same_positions']['full_vocab_nll']}", flush=True)

    # --- ROWS 4 & 5 on whichever of {3, 3c, 3d} is LOWEST on FIT passages ---
    fit_candidates = {
        "row3_registered": float(reg_row3["fit_sample_loss"]),
        "row3c_sopt": float(r3c_fit_loss),
        "row3d_ridge": float(r3d_fit_loss),
    }
    winner_45 = min(fit_candidates, key=fit_candidates.get)
    print(f"[I165_COMP] === Rows 4 & 5 winner on FIT passages ({fit_candidates}) -> {winner_45} ===", flush=True)

    # Build full clean-fit matrix of winner_45 in Qwen3's frame for PCA + codec
    win_fit_fp16 = np.empty((len(clean_fit_rows), d_read), dtype=np.float16)
    if winner_45 == "row3c_sopt":
        for a in range(0, len(avg_fit_3c), 32768):
            b = min(len(avg_fit_3c), a + 32768)
            win_fit_fp16[a:b] = I165A._apply_map_np(avg_fit_3c[a:b], m_to_read_3c).astype(np.float16)
        win_sm, win_he = r3c_sm, r3c_held
    elif winner_45 == "row3d_ridge":
        mxl, myl, Wl = ridge_maps_full["llama31_8b_base"]
        mxm, mym, Wm = ridge_maps_full["mistral7b_base"]
        Wl_t = torch.from_numpy(Wl).to(dev)
        Wm_t = torch.from_numpy(Wm).to(dev)
        mxl_t, myl_t = torch.from_numpy(mxl).to(dev), torch.from_numpy(myl).to(dev)
        mxm_t, mym_t = torch.from_numpy(mxm).to(dev), torch.from_numpy(mym).to(dev)
        for a in range(0, len(clean_fit_rows), 16384):
            b = min(len(clean_fit_rows), a + 16384)
            q_c = torch.from_numpy(read_clean_fp16[a:b].astype(np.float32)).to(dev)
            l_c = myl_t + (torch.from_numpy(_get_capped(0, clean_fit_rows[a:b])).to(dev) - mxl_t) @ Wl_t
            m_c = mym_t + (torch.from_numpy(_get_capped(1, clean_fit_rows[a:b])).to(dev) - mxm_t) @ Wm_t
            win_fit_fp16[a:b] = ((q_c + l_c + m_c) / 3.0).cpu().numpy().astype(np.float16)
            del q_c, l_c, m_c
        del Wl_t, Wm_t, mxl_t, myl_t, mxm_t, mym_t
        win_sm, win_he = r3d_sm, r3d_held
    else:
        raise RuntimeError(f"Unexpected winner_45={winner_45}: registered Row 3 was lowest on fit?")

    del avg_fit_3c, read_clean_fp16
    gc.collect()
    torch.cuda.empty_cache()

    mu_w, ev_w, V_w = I165A._chunked_pca(win_fit_fp16, dev)
    C_tr_pca = np.empty_like(win_fit_fp16)
    for a in range(0, len(win_fit_fp16), 32768):
        b = min(len(win_fit_fp16), a + 32768)
        C_tr_pca[a:b] = ((win_fit_fp16[a:b].astype(np.float32) - mu_w) @ V_w).astype(np.float16)
    del win_fit_fp16
    C_sm_pca = ((win_sm - mu_w) @ V_w).astype(np.float32)
    C_he_pca = ((win_he - mu_w) @ V_w).astype(np.float32)

    row4_res, row5_res = {}, {}
    for k in I165A.CODEC_KS:
        V_k = V_w[:, :k]
        r4_he_l, _ = I165A._eval_nll_through_head(mu_w + C_he_pca[:, :k] @ V_k.T, held_y, W_t, b_t, dev, batch_size=256)
        r4_sm_l, _ = I165A._eval_nll_through_head(mu_w + C_sm_pca[:, :k] @ V_k.T, sm_y, W_t, b_t, dev, batch_size=256)
        row4_res[str(k)] = {
            "k": k,
            "variance_kept": round(float(ev_w[:k].sum() / max(1e-12, ev_w.sum())), 5),
            "heldout_loss": round(r4_he_l, 5),
            "fit_sample_loss": round(r4_sm_l, 5),
            "fit_vs_heldout_gap": round(r4_he_l - r4_sm_l, 5),
        }
        print(f"  [COMP ROW 4 ({winner_45}) k={k:4d}] held={r4_he_l:.5f} fit={r4_sm_l:.5f} var={row4_res[str(k)]['variance_kept']:.4f}", flush=True)

        r5_k, E_k, Dm_k = I165A._fit_and_eval_linear_codec(
            C_tr_pca, C_sm_pca, sm_y, C_he_pca, held_y, ev_w, V_w, mu_w, W_head, b_head,
            k=k, dev=dev, steps=args.codec_steps, batch=256,
        )
        row5_res[str(k)] = r5_k
        print(f"  [COMP ROW 5 ({winner_45}) k={k:4d}] held={r5_k['heldout_loss']:.5f} fit={r5_k['fit_sample_loss']:.5f} gap={r5_k['fit_vs_heldout_gap']:+.5f} (vs R4: {r5_k['heldout_loss'] - r4_he_l:+.5f})", flush=True)
        if k == 384:
            np.savez(args.work_dir / f"codec_first_companion_{winner_45}_k384.npz", E=E_k, Dm=Dm_k, V=V_w, mu_s=mu_w, evals=ev_w)

    # Locked Point 3 reading across {3c, 3d, 3e}
    cand_held = {
        "row3c_sopt": (r3c_loss, r3c_wins),
        "row3d_ridge": (r3d_loss, r3d_wins),
        "row3e_qwen_weighted": (r3e_loss, r3e_wins),
    }
    best_name = min(cand_held, key=lambda k: cand_held[k][0])
    reading_pt3 = classify_companion_reading(best_name, cand_held[best_name][0], row1_loss, cand_held[best_name][1])

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "added_after_seeing_row3": True,
        "no_student_training": True,
        "zero_passage_text_stored": True,
        "item": "Item 165 Stage A First Pass Companion Rows 3c, 3d, 3e + Row 7 + Rows 4/5 (ADDED AFTER SEEING ROW 3; Referee Note 2026-12-01 22:15 PT Point 3)",
        "precision_comparison_note": "All Item 165 teachers ran in bfloat16 CUDA; the mouse project used 4-bit MLX teachers.",
        "machine_gpu": gpu_name,
        "split_sha256": split_sha,
        "n_fit_passages": int(len(fit_pass_idx)),
        "n_fit_train_passages_internal": int(len(ftr_pass_idx)),
        "n_fit_val_passages_internal": int(len(fval_pass_idx)),
        "n_held_passages": int(len(held_pass_idx)),
        "n_held_next_token_rows": int(len(held_y)),
        "row1_reference_qwen3_whole": {"heldout_loss": round(row1_loss, 5), "fit_sample_loss": round(row1_fit_loss, 5)},
        "row3_registered_frob_reference": reg_row3,
        "companion_rows_added_after_seeing_row3": {
            "row3c_gpa_least_squares_scale": {
                "heldout_loss": round(r3c_loss, 5),
                "fit_sample_loss": round(r3c_fit_loss, 5),
                "fit_gap": round(r3c_loss - r3c_fit_loss, 5),
                "vs_row1_passages": r3c_wins,
                "m_to_read_s_opt": round(float(m_to_read_3c[3]), 5),
                "each_teacher_alone_through_3c_map": alone_3c,
            },
            "row3d_ridge_linear_map": {
                "heldout_loss": round(r3d_loss, 5),
                "fit_sample_loss": round(r3d_fit_loss, 5),
                "fit_gap": round(r3d_loss - r3d_fit_loss, 5),
                "vs_row1_passages": r3d_wins,
                "ridge_fit_val_selection": ridge_tuning,
                "each_teacher_alone_through_3d_map": alone_3d,
            },
            "row3e_qwen3_weighted": {
                "selected_map_family_on_fit_val": e_fam,
                "selected_simplex_weights_qwen_llama_mistral": [wq, wl, wm],
                "heldout_loss": round(r3e_loss, 5),
                "fit_sample_loss": round(r3e_fit_loss, 5),
                "fit_gap": round(r3e_loss - r3e_fit_loss, 5),
                "vs_row1_passages": r3e_wins,
                "unconstrained_sensitivity": {
                    "weights_qwen_llama_mistral": [wq_u, wl_u, wm_u],
                    "heldout_loss": round(r3e_unc_loss, 5),
                    "vs_row1_passages": r3e_unc_wins,
                },
                "fit_val_weight_search": {"sopt_3c_maps": opt_3c, "ridge_3d_maps": opt_3d},
                "each_teacher_alone_through_selected_map": alone_3d if use_3d_for_3e else alone_3c,
            },
        },
        "row7_plain_probability_ensemble": row7_res,
        "rows_4_and_5_on_lowest_fit_of_3_3c_3d": {
            "fit_sample_loss_candidates": {k: round(v, 5) for k, v in fit_candidates.items()},
            "selected_source_on_fit": winner_45,
            "row4_squeeze_by_variance": row4_res,
            "row5_fitted_linear_code_noise0p5": row5_res,
        },
        "locked_reading_point3": reading_pt3,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "elapsed_sec": round(time.time() - t_all, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[I165_COMP] WROTE {args.out_json.name} sha={_sha256_file(args.out_json)[:12]}", flush=True)
    print(f"[I165_COMP] READING='{reading_pt3['locked_reading_point3']}' best={best_name} ({reading_pt3['best_heldout_loss']} vs R1 {reading_pt3['row1_heldout_loss']})", flush=True)


if __name__ == "__main__":
    main()
