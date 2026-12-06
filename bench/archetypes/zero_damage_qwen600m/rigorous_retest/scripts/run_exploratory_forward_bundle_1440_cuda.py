#!/usr/bin/env python3
"""
Forward-Only Bundle 4a-4f (~14:25 / ~14:40 / ~14:45 / ~14:48 PT, paper/PR agent).

Primary look-up form: A3 (clean ending 'assert {name} == ', NO comment).
Zero training; one model loaded on GPU at a time; GPU strictly unloaded BEFORE CPU probes/shuffles.
Zero prompt/completion/code text stored in JSON.

Sub-reads:
  4a. PARITY FOLLOW-UP (0.6B untouched & S2_s101 on tune-400):
      Exact scoring path declaration; clg_fp32 vs bf16 model.logits vs float64 head matmul on the
      17/400 disagreeing items; tune-400 accuracy under all 3 paths for untouched and S2_s101.
  4b. ADDRESS MATCH (0.6B vs 1.7B, all 448 heads, screen_2a all_1280 & py_nr):
      Mean attention per head on (prev_tok, first_tok, newest_val, first_val); Pearson r & Spearman
      rho across matched (layer, head) addresses vs 1,000 full shuffles (+ 1,000 within-layer shuffles).
      Reading: SHARED_LAYOUT / INDEPENDENT_LAYOUT / PARTIAL.
  4c. SELF STEER BY SIZE (Qwen3-8B-Base S0 / S+ / S++ + 7 wording doses, py_nr 2a & 3a):
      Read L23H4, L24H23 (+ L29H11, L28H0, L28H23, L23H12) & accuracy; combine with committed 0.6B
      and 1.7B rows from 7ccc5c5 into one 3-size table; embed verified a3080870 head counts (0/3, 2/0, 9/0).
      Reading: SELF_STEERS_WITH_SIZE / NOT_ORDERED (pred: SELF_STEERS_WITH_SIZE).
  4d. ARBITER CEILING (S2 seeds 101-103, scope V1/V2 Python & prose):
      Share of items where >= 1 of {L19H4, L19H5, L20H14, L21H8} points at the right (outer) value;
      5-fold stratified-by-item linear probe classifying V1 vs V2 from states after L21 (22) & L22 (23).
  4e. DOUBLED BAND SWEEP (untouched 0.6B, 3-layer bands L1-L3..L25-L27 incl. L4-L6..L22-L24):
      compute_inc A3 / A2 / B any-token, lookup_3assign A3, and WT2 16k-token NLL.
  4f. ONE HEAD, HOW MANY JOBS (untouched 0.6B, census_confirm2 all 12 families, Forms A3, B, + A2):
      Zero pre-o_proj of L19H4, L19H5, L20H14, L21H8, L19 pair, 2 matched control heads (L19H0, L20H4),
      and matched pair (L19H0, L19H1), both all-positions and t_read-only.
      Reading: SHARED_HEADS_MANY_JOBS / ONE_JOB_EACH / MIXED (pred: SHARED_HEADS_MANY_JOBS).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
RIGOROUS_DIR = SCRIPT_DIR.parent
OUT_DIR_DEFAULT = RIGOROUS_DIR / "v4_reasoning_unlock"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_hint_autopick_and_mech_cuda as ham_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
REV_Q17 = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
REV_Q8B = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
CHOOSER_4 = ((19, 4), (19, 5), (20, 14), (21, 8))
HEADS_8B = ((23, 4), (24, 23), (29, 11), (28, 0), (28, 23), (23, 12))
FAMS_3 = ("lookup_2assign", "lookup_3assign", "compute_inc")
SHUFFLE_SEED = 20261281
N_SHUFFLES = 1000
PROBE_SEED = 20261282
BANDS_3L = ((1, 3), (4, 6), (7, 9), (10, 12), (13, 15), (16, 18), (19, 21), (22, 24), (25, 27))
JOBS_TARGETS: list[tuple[str, tuple[tuple[int, int], ...], bool]] = [
    ("L19H4", ((19, 4),), False),
    ("L19H5", ((19, 5),), False),
    ("L20H14", ((20, 14),), False),
    ("L21H8", ((21, 8),), False),
    ("L19_pair", ((19, 4), (19, 5)), False),
    ("CTRL_L19H0", ((19, 0),), True),
    ("CTRL_L20H4", ((20, 4),), True),
    ("CTRL_L19_pair", ((19, 0), (19, 1)), True),
]
WORDING_DOSE = (
    ("S0_none", None),
    ("final_value", "# final value of {n}"),
    ("current", "# current {n}"),
    ("latest", "# latest {n}"),
    ("bare_name", "# {n}"),
    ("neutral_check", "# check"),
    ("S_plusplus", "# final value of {n}"),
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    da = a - a.mean()
    db = b - b.mean()
    den = float(np.sqrt((da * da).sum() * (db * db).sum()))
    return 0.0 if den == 0.0 else float((da * db).sum() / den)


def spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr
    res = spearmanr(np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel())
    val = float(res.statistic)
    return 0.0 if np.isnan(val) else val


def shuffle_corr_test(
    mat_a: np.ndarray,  # (L, H)
    mat_b: np.ndarray,  # (L, H)
    rng: np.random.Generator,
    n_shuf: int = N_SHUFFLES,
) -> dict[str, Any]:
    L, H = mat_a.shape
    assert mat_b.shape == (L, H)
    va = mat_a.ravel().astype(np.float64)
    vb = mat_b.ravel().astype(np.float64)
    r_obs = pearson_r(va, vb)
    rho_obs = spearman_rho(va, vb)
    da = va - va.mean()
    na = float(np.sqrt((da * da).sum()))
    db = vb - vb.mean()
    nb = float(np.sqrt((db * db).sum()))
    full_rs = np.empty(n_shuf, dtype=np.float64)
    wl_rs = np.empty(n_shuf, dtype=np.float64)
    for k in range(n_shuf):
        p = rng.permutation(L * H)
        full_rs[k] = float(np.dot(da, db[p]) / (na * nb)) if (na * nb) > 0 else 0.0
        # Within-layer shuffle controlling for shared layer depth curve
        bw = np.empty_like(mat_b, dtype=np.float64)
        for li in range(L):
            bw[li] = mat_b[li, rng.permutation(H)]
        dw = bw.ravel() - bw.mean()
        nw = float(np.sqrt((dw * dw).sum()))
        wl_rs[k] = float(np.dot(da, dw) / (na * nw)) if (na * nw) > 0 else 0.0
    return {
        "pearson_r": round(r_obs, 5),
        "spearman_rho": round(rho_obs, 5),
        "full_shuffle_mean": round(float(full_rs.mean()), 5),
        "full_shuffle_min": round(float(full_rs.min()), 5),
        "full_shuffle_max": round(float(full_rs.max()), 5),
        "full_shuffle_p99": round(float(np.quantile(full_rs, 0.99)), 5),
        "above_full_p99": bool(r_obs > float(np.quantile(full_rs, 0.99))),
        "inside_full_range": bool(float(full_rs.min()) <= r_obs <= float(full_rs.max())),
        "within_layer_shuffle_mean": round(float(wl_rs.mean()), 5),
        "within_layer_shuffle_max": round(float(wl_rs.max()), 5),
        "within_layer_shuffle_p99": round(float(np.quantile(wl_rs, 0.99)), 5),
        "above_within_layer_p99": bool(r_obs > float(np.quantile(wl_rs, 0.99))),
        "ge_050_and_above_p99": bool(r_obs >= 0.50 and r_obs > float(np.quantile(full_rs, 0.99))),
    }


def score_address_match(res_by_m: dict[str, dict[str, Any]]) -> str:
    n_pass = sum(1 for v in res_by_m.values() if v["ge_050_and_above_p99"])
    n_inside = sum(1 for v in res_by_m.values() if v["inside_full_range"] and not v["above_full_p99"])
    if n_pass >= 3:
        return "SHARED_LAYOUT"
    if n_inside == len(res_by_m):
        return "INDEPENDENT_LAYOUT"
    return "PARTIAL"


def score_self_steer(s0_vals: tuple[float, float, float], lifts: tuple[float, float, float]) -> str:
    """SELF_STEERS_WITH_SIZE if no-hint newest rises (0.6 < 1.7 < 8) AND lift shrinks (0.6 > 1.7 > 8)."""
    rises = (s0_vals[0] < s0_vals[1] < s0_vals[2])
    shrinks = (lifts[0] > lifts[1] > lifts[2])
    return "SELF_STEERS_WITH_SIZE" if (rises and shrinks) else "NOT_ORDERED"


def score_jobs_reading(
    head_counts: dict[str, int],
    ctrl_counts: dict[str, int],
) -> str:
    c4 = [head_counts[h] for h in ("L19H4", "L19H5", "L20H14", "L21H8")]
    cc = [ctrl_counts[c] for c in ("CTRL_L19H0", "CTRL_L20H4")]
    if sum(x >= 4 for x in c4) >= 2 and all(x <= 1 for x in cc):
        return "SHARED_HEADS_MANY_JOBS"
    if all(x <= 2 for x in c4):
        return "ONE_JOB_EACH"
    return "MIXED"


def eval_parity_3paths(
    model: Any,
    id_lists: list[list[int]],
    ans_t: np.ndarray,
    d10_tids: list[int],
    pad_id: int,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Compare clg_fp32 (fp32 head matmul), bf16 model.logits (bf16 head matmul), and fp64 head matmul."""
    import torch
    device = next(model.parameters()).device
    N = len(id_lists)
    W_bf16 = model.lm_head.weight.detach()
    W_fp32 = W_bf16.float()
    d10_tc = torch.tensor(d10_tids, dtype=torch.long, device=device)

    ft_fp32 = np.empty(N, dtype=np.int32)
    ft_bf16 = np.empty(N, dtype=np.int32)
    d10_fp32 = np.empty((N, 10), dtype=np.float32)
    d10_bf16 = np.empty((N, 10), dtype=np.float32)
    h_last_bf16_list: list[Any] = []

    with torch.inference_mode():
        for s0 in range(0, N, batch_size):
            sub = id_lists[s0 : s0 + batch_size]
            bs = len(sub)
            ml = max(len(x) for x in sub)
            inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((bs, ml), dtype=torch.long, device=device)
            for j, x in enumerate(sub):
                inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                am[j, : len(x)] = 1
            last = torch.tensor([len(x) - 1 for x in sub], dtype=torch.long, device=device)
            h_post = model.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
            hl = h_post[torch.arange(bs, device=device), last]  # (bs, D) bf16 ALREADY post-norm!
            h_last_bf16_list.append(hl.cpu())

            lg_bf = model.lm_head(h_post)[torch.arange(bs, device=device), last]
            lg_f32 = (hl.float() @ W_fp32.T)
            ft_bf16[s0 : s0 + bs] = lg_bf.argmax(dim=-1).cpu().numpy().astype(np.int32)
            ft_fp32[s0 : s0 + bs] = lg_f32.argmax(dim=-1).cpu().numpy().astype(np.int32)
            d10_bf16[s0 : s0 + bs] = lg_bf.index_select(1, d10_tc).float().cpu().numpy()
            d10_fp32[s0 : s0 + bs] = lg_f32.index_select(1, d10_tc).cpu().numpy()

    # Exact float64 matmul on ALL items for d10, and FULL vocab for every disagreeing item (plus 10-item check)
    h_all = torch.cat(h_last_bf16_list, dim=0)  # (N, D) bf16 on CPU
    W_d10_f64 = W_bf16.index_select(0, d10_tc).cpu().double()
    d10_f64 = (h_all.double() @ W_d10_f64.T).numpy()

    disagree_full = [int(i) for i in np.where(ft_fp32 != ft_bf16)[0]]
    disagree_d10 = [int(i) for i in np.where(np.argmax(d10_fp32, axis=1) != np.argmax(d10_bf16, axis=1))[0]]

    W_full_f64 = W_bf16.cpu().double()
    ft_f64_dis = {}
    fp32_matches_f64 = 0
    bf16_matches_f64 = 0
    neither_matches_f64 = 0
    margins_f64 = []
    for idx in disagree_full:
        row64 = (h_all[idx].double() @ W_full_f64.T).numpy()
        t64 = int(np.argmax(row64))
        s2 = np.partition(row64, -2)[-2:]
        margins_f64.append(float(s2[1] - s2[0]))
        ft_f64_dis[idx] = t64
        if int(ft_fp32[idx]) == t64:
            fp32_matches_f64 += 1
        elif int(ft_bf16[idx]) == t64:
            bf16_matches_f64 += 1
        else:
            neither_matches_f64 += 1

    # Also verify ft_f64 across ALL N (fast on GPU in tiny chunks or reuse agreement!)
    ft_f64 = ft_fp32.copy()
    for idx, t64 in ft_f64_dis.items():
        ft_f64[idx] = t64
    # Check d10 fp32 vs fp64 across ALL 400
    d10_fp32_eq_f64_all = int((np.argmax(d10_fp32, axis=1) == np.argmax(d10_f64, axis=1)).sum())
    d10_bf16_eq_f64_all = int((np.argmax(d10_bf16, axis=1) == np.argmax(d10_f64, axis=1)).sum())
    d10_dis_fp32_match = sum(1 for i in disagree_d10 if int(np.argmax(d10_fp32[i])) == int(np.argmax(d10_f64[i])))
    d10_dis_bf16_match = sum(1 for i in disagree_d10 if int(np.argmax(d10_bf16[i])) == int(np.argmax(d10_f64[i])))

    del W_full_f64, W_fp32
    return {
        "n_items": N,
        "batch_size": batch_size,
        "max_abs_diff_d10_fp32_vs_bf16": round(float(np.max(np.abs(d10_fp32 - d10_bf16))), 6),
        "max_abs_diff_d10_fp32_vs_fp64": round(float(np.max(np.abs(d10_fp32.astype(np.float64) - d10_f64))), 8),
        "max_abs_diff_d10_bf16_vs_fp64": round(float(np.max(np.abs(d10_bf16.astype(np.float64) - d10_f64))), 6),
        "full_vocab_agree_count": N - len(disagree_full),
        "full_vocab_disagree_count": len(disagree_full),
        "full_vocab_disagree_indices": disagree_full,
        "on_disagree_full_fp32_matches_fp64": fp32_matches_f64,
        "on_disagree_full_bf16_matches_fp64": bf16_matches_f64,
        "on_disagree_full_neither_matches_fp64": neither_matches_f64,
        "on_disagree_full_fp64_top1_top2_margin_max": round(max(margins_f64), 6) if margins_f64 else 0.0,
        "on_disagree_full_fp64_top1_top2_margin_median": round(float(np.median(margins_f64)), 6) if margins_f64 else 0.0,
        "d10_disagree_count": len(disagree_d10),
        "d10_disagree_fp32_matches_fp64": d10_dis_fp32_match,
        "d10_disagree_bf16_matches_fp64": d10_dis_bf16_match,
        "d10_all400_fp32_matches_fp64": d10_fp32_eq_f64_all,
        "d10_all400_bf16_matches_fp64": d10_bf16_eq_f64_all,
        "tune400_acc_any_fp32": round(float((ft_fp32 == ans_t).mean()), 5),
        "tune400_acc_any_bf16": round(float((ft_bf16 == ans_t).mean()), 5),
        "tune400_acc_any_fp64_on_disagree": round(float((ft_f64 == ans_t).mean()), 5),
    }


def capture_states_l21_l22(
    model: Any,
    id_lists: list[list[int]],
    pad_id: int,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Capture t_read hidden states after L21 (state 22) and after L22 (state 23) as float32."""
    import torch
    device = next(model.parameters()).device
    N = len(id_lists)
    D = int(model.config.hidden_size)
    s22 = np.empty((N, D), dtype=np.float32)
    s23 = np.empty((N, D), dtype=np.float32)
    buf: dict[int, Any] = {}
    h21 = model.model.layers[21].register_forward_hook(lambda _m, _i, out: buf.__setitem__(21, out[0] if isinstance(out, tuple) else out))
    h22 = model.model.layers[22].register_forward_hook(lambda _m, _i, out: buf.__setitem__(22, out[0] if isinstance(out, tuple) else out))
    try:
        with torch.inference_mode():
            for s0 in range(0, N, batch_size):
                sub = id_lists[s0 : s0 + batch_size]
                bs = len(sub)
                ml = max(len(x) for x in sub)
                inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((bs, ml), dtype=torch.long, device=device)
                for j, x in enumerate(sub):
                    inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                    am[j, : len(x)] = 1
                last = torch.tensor([len(x) - 1 for x in sub], dtype=torch.long, device=device)
                bi = torch.arange(bs, device=device)
                _ = model.model(input_ids=inp, attention_mask=am, use_cache=False)
                s22[s0 : s0 + bs] = buf[21][bi, last].float().cpu().numpy()
                s23[s0 : s0 + bs] = buf[22][bi, last].float().cpu().numpy()
                buf.clear()
    finally:
        h21.remove()
        h22.remove()
    return s22, s23


def run_5fold_v1v2_probe(X: np.ndarray, y: np.ndarray, seed: int) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    preds = np.empty_like(y)
    for tr, te in skf.split(X, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0, random_state=seed))
        clf.fit(X[tr], y[tr])
        preds[te] = clf.predict(X[te])
    return round(float((preds == y).mean()), 5)


def run_cross_v1v2_probe(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, seed: int) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0, random_state=seed))
    clf.fit(X_tr, y_tr)
    return round(float((clf.predict(X_te) == y_te).mean()), 5)


def mode_self_test() -> None:
    t0 = time.time()
    rng = np.random.default_rng(42)
    a = rng.normal(size=(28, 16))
    r_same = shuffle_corr_test(a, a + 0.1 * rng.normal(size=(28, 16)), rng, n_shuf=50)
    assert r_same["ge_050_and_above_p99"] is True
    assert score_address_match({"m1": r_same, "m2": r_same, "m3": r_same, "m4": r_same}) == "SHARED_LAYOUT"
    assert score_self_steer((0.2, 0.5, 0.7), (0.3, 0.2, 0.05)) == "SELF_STEERS_WITH_SIZE"
    assert score_self_steer((0.2, 0.5, 0.7), (0.16, 0.31, 0.05)) == "NOT_ORDERED"
    assert score_jobs_reading({"L19H4": 1, "L19H5": 5, "L20H14": 4, "L21H8": 2}, {"CTRL_L19H0": 0, "CTRL_L20H4": 1}) == "SHARED_HEADS_MANY_JOBS"
    assert score_jobs_reading({"L19H4": 1, "L19H5": 2, "L20H14": 2, "L21H8": 0}, {"CTRL_L19H0": 0, "CTRL_L20H4": 0}) == "ONE_JOB_EACH"
    assert score_jobs_reading({"L19H4": 1, "L19H5": 5, "L20H14": 2, "L21H8": 0}, {"CTRL_L19H0": 0, "CTRL_L20H4": 0}) == "MIXED"
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")

    hf_hub = Path(args.hf_hub_dir)
    ckpt_dir = Path(args.ckpt_dir)
    data_dir = Path(args.data_dir)
    out_p = Path(args.out_json)
    ham_rep_p = OUT_DIR_DEFAULT / "exploratory_hint_autopick_and_mech_report.json"
    fb_rep_p = OUT_DIR_DEFAULT / "exploratory_5model_forward_bundle_report.json"

    snap_06 = hf_hub / f"models--Qwen--Qwen3-0.6B-Base/snapshots/{REV_Q06}"
    snap_17 = hf_hub / f"models--Qwen--Qwen3-1.7B-Base/snapshots/{REV_Q17}"
    snap_8b = hf_hub / f"models--Qwen--Qwen3-8B-Base/snapshots/{REV_Q8B}"

    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    tok_17 = AutoTokenizer.from_pretrained(str(snap_17), local_files_only=True)
    tok_8b = AutoTokenizer.from_pretrained(str(snap_8b), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    all_d10 = d10_tids.tolist()

    # Exact frozen datasets (matching ham_mod / bnd_mod / fb_mod)
    print("[INIT] Building frozen datasets (CPU) ...", flush=True)
    tu_items = rt_mod.base_mod.generate_lookup_dataset(seed=rt_mod.SEED_REPAIR_TUNE, n_per_cell=rt_mod.N_PER_CELL_TUNE)
    tu_ids = [tok.encode(x["prompt"], add_special_tokens=True) for x in tu_items]
    tu_ans_t = np.array([int(d10_tids[int(x["ans_val"])]) for x in tu_items], dtype=np.int32)

    s2_all = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3_all = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    s2_py_nr = [x for x in s2_all if x["layout"] == "python_assign" and not x["is_recent"]]
    s3_py_nr = [x for x in s3_all if x["layout"] == "python_assign" and not x["is_recent"]]

    # Verify identical tokenization across 0.6B, 1.7B, 8B on sample prompts
    for p_chk in (s2_py_nr[0]["prompt"], s2_all[-1]["prompt"], s3_py_nr[0]["prompt"]):
        assert tok.encode(p_chk, add_special_tokens=True) == tok_17.encode(p_chk, add_special_tokens=True)
        assert tok.encode(p_chk, add_special_tokens=True) == tok_8b.encode(p_chk, add_special_tokens=True)

    def _loc_s2(its: list[dict[str, Any]], prompt_override: list[str] | None = None):
        ps = prompt_override if prompt_override is not None else [x["prompt"] for x in its]
        ids = [tok.encode(p, add_special_tokens=True) for p in ps]
        pn, pf, pp, p0 = [], [], [], []
        for it, p, ii in zip(its, ps, ids):
            off = p.find(it["prompt"].split("\n")[0])
            assert off >= 0
            sl = it["spans"][int(it["k_ans"])]
            ss = it["spans"][int(it["stale_stmt_idxs"][0])]
            pn.append(fb_mod.locate_single_char_tok(tok, p, off + int(sl["val_s"]), off + int(sl["val_e"]), str(it["ans_val"])))
            pf.append(fb_mod.locate_single_char_tok(tok, p, off + int(ss["val_s"]), off + int(ss["val_e"]), str(it["stale_vals"][0])))
            pp.append(len(ii) - 2)
            p0.append(0)
        ans_t = np.array([int(d10_tids[int(x["ans_val"])]) for x in its], dtype=np.int32)
        return ids, ans_t, {"prev_tok": pp, "first_tok": p0, "newest_val": pn, "first_val": pf}

    def _loc_s3(its: list[dict[str, Any]], prompt_override: list[str] | None = None):
        ps = prompt_override if prompt_override is not None else [x["prompt"] for x in its]
        ids = [tok.encode(p, add_special_tokens=True) for p in ps]
        pn, pm, pf = [], [], []
        for it, p in zip(its, ps):
            off = p.find(it["prompt"].split("\n")[0])
            assert off >= 0
            sl = it["spans"][int(it["k_ans"])]
            s_idxs = sorted(int(k) for k in it["stale_stmt_idxs"])
            s_first, s_mid = it["spans"][s_idxs[0]], it["spans"][s_idxs[1]]
            pn.append(fb_mod.locate_single_char_tok(tok, p, off + int(sl["val_s"]), off + int(sl["val_e"]), str(it["ans_val"])))
            pf.append(fb_mod.locate_single_char_tok(tok, p, off + int(s_first["val_s"]), off + int(s_first["val_e"]), str(it["val_first"])))
            pm.append(fb_mod.locate_single_char_tok(tok, p, off + int(s_mid["val_s"]), off + int(s_mid["val_e"]), str(it["val_mid"])))
        ans_t = np.array([int(d10_tids[int(x["ans_val"])]) for x in its], dtype=np.int32)
        return ids, ans_t, pn, pm, pf

    s2_all_ids, _, s2_all_pos = _loc_s2(s2_all)
    py_nr_mask = np.array([x["layout"] == "python_assign" and not x["is_recent"] for x in s2_all], dtype=bool)

    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    rw = gc_mod.generate_census_dataset(seed=20261266, n_per_form=160)
    prior_c = {it["prompt"] for sp in (cd, cc, rw) for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in sp[f][fm]}
    c2 = gc_mod.generate_census_dataset(seed=bnd_mod.SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior_c)
    scope_ds = fb_mod.generate_scope_v1_v2(
        fb_mod.SEED_SCOPE, fb_mod.N_SCOPE_PER_CELL,
        {it["prompt"] for sp in (cd, cc) for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in sp[f][fm]}
        | {it["prompt"] for f in FAMS_3 for fm in ("A", "B") for it in rw[f][fm]},
    )
    wt2_lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text())

    # Build c2 prompt bundle for 4f (all 12 families, A3/A, B, and A2 for FAMS_3)
    c2_prompts, c2_slices = [], {}
    all_cls_set: set[int] = set(all_d10)
    for fam in gc_mod.FAMILIES_12:
        for fm in ("A", "B"):
            for cs in c2[fam][fm][0]["classes_str"]:
                all_cls_set.add(int(tok.encode(str(cs), add_special_tokens=False)[0]))
    all_cls = sorted(all_cls_set)
    for fam in gc_mod.FAMILIES_12:
        # Primary form: A3 for FAMS_3, A for remaining 9
        its_a = c2[fam]["A"]
        ps_a3 = [cw_mod.to_form_a3(x["prompt"]) if fam in FAMS_3 else x["prompt"] for x in its_a]
        i0 = len(c2_prompts); c2_prompts.extend(ps_a3)
        c2_slices[f"{fam}:A3"] = (i0, len(c2_prompts), np.array([int(tok.encode(str(x["ans_str"]), add_special_tokens=False)[0]) for x in its_a], dtype=np.int32))
        if fam in FAMS_3:
            ps_a2 = [cw_mod.to_form_a2(x["prompt"]) for x in its_a]
            i0 = len(c2_prompts); c2_prompts.extend(ps_a2)
            c2_slices[f"{fam}:A2"] = (i0, len(c2_prompts), np.array([int(tok.encode(str(x["ans_str"]), add_special_tokens=False)[0]) for x in its_a], dtype=np.int32))
        its_b = c2[fam]["B"]
        i0 = len(c2_prompts); c2_prompts.extend([x["prompt"] for x in its_b])
        c2_slices[f"{fam}:B"] = (i0, len(c2_prompts), np.array([int(tok.encode(str(x["ans_str"]), add_special_tokens=False)[0]) for x in its_b], dtype=np.int32))
    c2_ids = [tok.encode(p, add_special_tokens=True) for p in c2_prompts]

    # Build 4e doubled band prompts
    e_cells = {}
    for key, src, tr_fn in (
        ("compute_inc_A3", c2["compute_inc"]["A"], cw_mod.to_form_a3),
        ("compute_inc_A2", c2["compute_inc"]["A"], cw_mod.to_form_a2),
        ("compute_inc_B",  c2["compute_inc"]["B"], lambda s: s),
        ("lookup_3assign_A3", c2["lookup_3assign"]["A"], cw_mod.to_form_a3),
        ("lookup_2assign_A3", c2["lookup_2assign"]["A"], cw_mod.to_form_a3),
    ):
        ids_k = [tok.encode(tr_fn(x["prompt"]), add_special_tokens=True) for x in src]
        ans_k = np.array([int(tok.encode(str(x["ans_str"]), add_special_tokens=False)[0]) for x in src], dtype=np.int32)
        e_cells[key] = (ids_k, ans_k)

    # Build 4d scope items + outer token positions
    sc_cells = {}
    for var in ("V1", "V2"):
        for fm in ("A", "B"):
            its = scope_ds[var][fm]
            ids_k = [tok.encode(x["prompt"], add_special_tokens=True) for x in its]
            ans_k = np.array([int(tok.encode(str(x["ans_str"]), add_special_tokens=False)[0]) for x in its], dtype=np.int32)
            out_pos = [fb_mod.locate_single_char_tok(tok, x["prompt"], x["outer_span"][0], x["outer_span"][1], x["ans_str"]) for x in its]
            sc_cells[f"{var}_{fm}"] = (ids_k, ans_k, out_pos)

    # =========================================================================
    # GPU PHASE 1: Qwen3-0.6B-Base (4a, 4b_06, 4e, 4f, 4d)
    # =========================================================================
    print("\n==================== [GPU 1] Qwen3-0.6B-Base (4a, 4b_06, 4e, 4f, 4d) ====================", flush=True)
    m06 = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    m06.eval()
    base_sd_06 = {k: v.detach().cpu().clone() for k, v in m06.state_dict().items()}

    # Startup logit parity assert
    with torch.inference_mode():
        chk = tu_ids[:8]; ml = max(len(x) for x in chk)
        ic = torch.full((8, ml), pad_id, dtype=torch.long, device=device)
        ac = torch.zeros((8, ml), dtype=torch.long, device=device)
        for j, x in enumerate(chk):
            ic[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device); ac[j, : len(x)] = 1
        rl = m06(input_ids=ic, attention_mask=ac, use_cache=False).logits
        lc = torch.tensor([len(x) - 1 for x in chk], dtype=torch.long, device=device)
        rd10 = rl[torch.arange(8, device=device), lc].index_select(1, torch.tensor(all_d10, device=device)).float().cpu().numpy()
    _, c10 = bnd_mod.eval_final_fp32_batched(m06, chk, pad_id, all_d10, batch_size=8)
    assert float(np.max(np.abs(c10 - rd10))) < 0.25

    # --- 4a: PARITY FOLLOW-UP (untouched & S2_s101 on tune-400) ---
    p4a_unt = eval_parity_3paths(m06, tu_ids, tu_ans_t, all_d10, pad_id, batch_size=32)
    print(f"  [4a untouched] dis_full={p4a_unt['full_vocab_disagree_count']} (fp32==f64:{p4a_unt['on_disagree_full_fp32_matches_fp64']}, bf16==f64:{p4a_unt['on_disagree_full_bf16_matches_fp64']}) acc fp32={p4a_unt['tune400_acc_any_fp32']} bf16={p4a_unt['tune400_acc_any_bf16']}", flush=True)

    # Also match ham_mod batch_size=64 check if different from 32
    p4a_unt_bs64 = eval_parity_3paths(m06, tu_ids, tu_ans_t, all_d10, pad_id, batch_size=64)
    print(f"  [4a untouched bs64] dis_full={p4a_unt_bs64['full_vocab_disagree_count']} (fp32==f64:{p4a_unt_bs64['on_disagree_full_fp32_matches_fp64']}, bf16==f64:{p4a_unt_bs64['on_disagree_full_bf16_matches_fp64']}) acc fp32={p4a_unt_bs64['tune400_acc_any_fp32']} bf16={p4a_unt_bs64['tune400_acc_any_bf16']}", flush=True)

    # --- 4b (0.6B): all 448 heads on screen_2a (1280 items) ---
    att_06 = fb_mod.qwen3_screen_all_heads_targets(m06, s2_all_ids, s2_all_pos, pad_id, batch_size=64)
    m06_all = {k: v.mean(axis=2) for k, v in att_06.items()}              # (28, 16)
    m06_pynr = {k: v[:, :, py_nr_mask].mean(axis=2) for k, v in att_06.items()}
    del att_06
    print(f"  [4b 0.6B] L19H5 py_nr new={m06_pynr['newest_val'][19,5]:.4f} first={m06_pynr['first_val'][19,5]:.4f}", flush=True)

    # --- 4e: DOUBLED BAND SWEEP (untouched 0.6B) ---
    # Quick loop=None parity check
    chk_lp = ham_mod.eval_loop_single_token(m06, e_cells["compute_inc_A3"][0][:16], pad_id, None, batch_size=16)
    chk_base, _ = bnd_mod.eval_final_fp32_batched(m06, e_cells["compute_inc_A3"][0][:16], pad_id, all_d10, batch_size=16)
    assert np.array_equal(chk_lp, chk_base), "Loop parity failed!"

    wt2_base_16k = ham_mod.eval_wt2_nll_carry_and_loop(m06, tok, wt2_lines, mode="carry", alpha=0.0)
    band_rows: list[dict[str, Any]] = []
    base_e = {}
    for ck, (ik, ak) in e_cells.items():
        pr_b = ham_mod.eval_loop_single_token(m06, ik, pad_id, None, batch_size=32)
        base_e[ck] = round(float((pr_b == ak).mean()), 5)
    for lo, hi in BANDS_3L:
        w_b = ham_mod.eval_wt2_nll_carry_and_loop(m06, tok, wt2_lines, mode="loop", loop_range=(lo, hi))
        sc_b = {}
        for ck, (ik, ak) in e_cells.items():
            pr_k = ham_mod.eval_loop_single_token(m06, ik, pad_id, (lo, hi), batch_size=32)
            sc_b[ck] = round(float((pr_k == ak).mean()), 5)
        band_rows.append({
            "band": f"L{lo}-L{hi}",
            "lo": lo,
            "hi": hi,
            "wt2_nll_16k": round(float(w_b), 5),
            "dWT2": round(float(w_b - wt2_base_16k), 5),
            "scores": sc_b,
            "delta_vs_base": {ck: round(sc_b[ck] - base_e[ck], 5) for ck in sc_b},
        })
        print(f"  [4e L{lo:2d}-L{hi:2d}] dWT2={w_b-wt2_base_16k:+.4f} cInc A3={sc_b['compute_inc_A3']:.3f} A2={sc_b['compute_inc_A2']:.3f} B={sc_b['compute_inc_B']:.3f} l3A3={sc_b['lookup_3assign_A3']:.3f}", flush=True)

    # --- 4f: ONE HEAD, HOW MANY JOBS (untouched 0.6B, c2 all 12 fams, A3/B/+A2) ---
    ft_c2_base, _ = bnd_mod.eval_final_fp32_batched(m06, c2_ids, pad_id, all_cls, batch_size=64)
    base_c2_sc = {k: round(float((ft_c2_base[i0:i1] == at).mean()), 5) for k, (i0, i1, at) in c2_slices.items()}
    base_c2_pool = {f: round(0.5 * (base_c2_sc[f"{f}:A3"] + base_c2_sc[f"{f}:B"]), 5) for f in gc_mod.FAMILIES_12}

    jobs_out: dict[str, Any] = {"baseline_A3_B": base_c2_sc, "baseline_pooled_A3_B": base_c2_pool, "modes": {}}
    for mode_nm, all_pos in (("all_positions", True), ("t_read_only", False)):
        m_res: dict[str, Any] = {}
        hc_pool, cc_pool = {}, {}
        hc_eith, cc_eith = {}, {}
        for tname, htuple, is_ctrl in JOBS_TARGETS:
            with rt_mod.mean_ablate_o_proj(m06, htuple, means_by_h=None, all_positions=all_pos, pad_id=pad_id, device=device, dtype=torch.bfloat16):
                ft_ab, _ = bnd_mod.eval_final_fp32_batched(m06, c2_ids, pad_id, all_cls, batch_size=64)
            sc_ab = {k: round(float((ft_ab[i0:i1] == at).mean()), 5) for k, (i0, i1, at) in c2_slices.items()}
            d_form = {k: round(sc_ab[k] - base_c2_sc[k], 5) for k in sc_ab}
            d_pool = {f: round(0.5 * (sc_ab[f"{f}:A3"] + sc_ab[f"{f}:B"]) - base_c2_pool[f], 5) for f in gc_mod.FAMILIES_12}
            moved_pool = {f: d_pool[f] for f in gc_mod.FAMILIES_12 if abs(d_pool[f]) >= 0.10}
            moved_either = {
                f: {"dA3": d_form[f"{f}:A3"], "dB": d_form[f"{f}:B"], **({"dA2": d_form[f"{f}:A2"]} if f in FAMS_3 else {})}
                for f in gc_mod.FAMILIES_12
                if max(abs(d_form[f"{f}:A3"]), abs(d_form[f"{f}:B"])) >= 0.10
            }
            m_res[tname] = {
                "heads": [f"L{l}H{h}" for l, h in htuple],
                "is_control": is_ctrl,
                "n_moved_pooled_ge_010": len(moved_pool),
                "moved_pooled_ge_010": moved_pool,
                "n_moved_either_form_ge_010": len(moved_either),
                "moved_either_form_ge_010": moved_either,
                "delta_pooled_A3_B": d_pool,
                "delta_per_form": d_form,
            }
            if tname in ("L19H4", "L19H5", "L20H14", "L21H8"):
                hc_pool[tname] = len(moved_pool); hc_eith[tname] = len(moved_either)
            elif tname in ("CTRL_L19H0", "CTRL_L20H4"):
                cc_pool[tname] = len(moved_pool); cc_eith[tname] = len(moved_either)
        rd_pool = score_jobs_reading(hc_pool, cc_pool)
        rd_eith = score_jobs_reading(hc_eith, cc_eith)
        jobs_out["modes"][mode_nm] = {
            "reading_pooled_A3_B": rd_pool,
            "reading_either_form_A3_or_B": rd_eith,
            "head_counts_pooled": hc_pool,
            "ctrl_counts_pooled": cc_pool,
            "head_counts_either_form": hc_eith,
            "ctrl_counts_either_form": cc_eith,
            "by_target": m_res,
        }
        print(f"  [4f {mode_nm:13s}] pool={rd_pool} ({hc_pool} ctrl={cc_pool}) | either={rd_eith} ({hc_eith} ctrl={cc_eith})", flush=True)

    # --- 4d + 4a(S2_s101): S2 seeds 101..103 on scope V1/V2 ---
    s2_probe_states: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    s2_ptr_ceiling: dict[str, dict[str, Any]] = {}
    p4a_s2_s101 = None
    for sd in (101, 102, 103):
        tag = f"S2_s{sd}"
        rt_mod.apply_saved_delta(m06, base_sd_06, ckpt_dir / f"delta_S2_L19_KV2_s{sd}.pt")
        m06.eval()
        if sd == 101:
            p4a_s2_s101 = eval_parity_3paths(m06, tu_ids, tu_ans_t, all_d10, pad_id, batch_size=32)
            print(f"  [4a S2_s101  ] dis_full={p4a_s2_s101['full_vocab_disagree_count']} (fp32==f64:{p4a_s2_s101['on_disagree_full_fp32_matches_fp64']}, bf16==f64:{p4a_s2_s101['on_disagree_full_bf16_matches_fp64']}) acc fp32={p4a_s2_s101['tune400_acc_any_fp32']} bf16={p4a_s2_s101['tune400_acc_any_bf16']}", flush=True)
        s2_probe_states[tag] = {}
        s2_ptr_ceiling[tag] = {}
        for ck, (ik, ak, opos) in sc_cells.items():
            pr_l = ham_mod.capture_selected_heads_full_probs(m06, ik, CHOOSER_4, pad_id, batch_size=32)
            ft_s, _ = bnd_mod.eval_final_fp32_batched(m06, ik, pad_id, all_d10, batch_size=32)
            n_it = len(ik)
            hit_tok = np.zeros((4, n_it), dtype=bool)
            hit_pos = np.zeros((4, n_it), dtype=bool)
            for i in range(n_it):
                for hi in range(4):
                    ap = int(np.argmax(pr_l[i][hi]))
                    hit_pos[hi, i] = (ap == opos[i])
                    hit_tok[hi, i] = (int(ik[i][ap]) == int(ak[i]))
            s2_ptr_ceiling[tag][ck] = {
                "said_any": round(float((ft_s == ak).mean()), 5),
                "any_of_4_tok_match": round(float(hit_tok.any(axis=0).mean()), 5),
                "any_of_4_exact_pos_match": round(float(hit_pos.any(axis=0).mean()), 5),
                "per_head_tok_match": {f"L{l}H{h}": round(float(hit_tok[hi].mean()), 5) for hi, (l, h) in enumerate(CHOOSER_4)},
                "per_head_exact_pos_match": {f"L{l}H{h}": round(float(hit_pos[hi].mean()), 5) for hi, (l, h) in enumerate(CHOOSER_4)},
            }
            s2_probe_states[tag][ck] = capture_states_l21_l22(m06, ik, pad_id, batch_size=32)
        print(f"  [4d {tag}] union_tok: V1_A={s2_ptr_ceiling[tag]['V1_A']['any_of_4_tok_match']:.3f} V2_A={s2_ptr_ceiling[tag]['V2_A']['any_of_4_tok_match']:.3f} V1_B={s2_ptr_ceiling[tag]['V1_B']['any_of_4_tok_match']:.3f} V2_B={s2_ptr_ceiling[tag]['V2_B']['any_of_4_tok_match']:.3f}", flush=True)

    del m06, base_sd_06
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # GPU PHASE 2: Qwen3-1.7B-Base (4b_17)
    # =========================================================================
    print("\n==================== [GPU 2] Qwen3-1.7B-Base (4b_17) ====================", flush=True)
    m17 = AutoModelForCausalLM.from_pretrained(str(snap_17), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    m17.eval()
    att_17 = fb_mod.qwen3_screen_all_heads_targets(m17, s2_all_ids, s2_all_pos, pad_id, batch_size=48)
    m17_all = {k: v.mean(axis=2) for k, v in att_17.items()}
    m17_pynr = {k: v[:, :, py_nr_mask].mean(axis=2) for k, v in att_17.items()}
    del att_17, m17
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  [4b 1.7B] L19H5 py_nr new={m17_pynr['newest_val'][19,5]:.4f} first={m17_pynr['first_val'][19,5]:.4f}", flush=True)

    # =========================================================================
    # GPU PHASE 3: Qwen3-8B-Base (4c SELF STEER BY SIZE)
    # =========================================================================
    print("\n==================== [GPU 3] Qwen3-8B-Base (4c SELF STEER BY SIZE) ====================", flush=True)
    m8 = AutoModelForCausalLM.from_pretrained(str(snap_8b), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    m8.eval()
    hint_8b: dict[str, Any] = {"heads": [f"L{l}H{h}" for l, h in HEADS_8B], "s2_py_nr": {}, "s3_py_nr": {}}
    for sk, its in (("s2_py_nr", s2_py_nr), ("s3_py_nr", s3_py_nr)):
        for cname, tmpl in WORDING_DOSE:
            add_hdr = (cname == "S_plusplus")
            ps = [ham_mod.add_comment_before_assert(x["prompt"], x["query_ent"], tmpl, add_header=add_hdr) for x in its]
            if sk == "s2_py_nr":
                ids, ans_t, pdict = _loc_s2(its, ps)
                pn, pf, pm = pdict["newest_val"], pdict["first_val"], None
            else:
                ids, ans_t, pn, pm, pf = _loc_s3(its, ps)
            ft1, _ = bnd_mod.eval_final_fp32_batched(m8, ids, pad_id, all_d10, batch_size=16)
            pr_l = ham_mod.capture_selected_heads_full_probs(m8, ids, HEADS_8B, pad_id, batch_size=16)
            per_h = {}
            for hi, (l_, h_) in enumerate(HEADS_8B):
                rh = {
                    "newest": round(float(np.mean([pr_l[i][hi, pn[i]] for i in range(len(its))])), 5),
                    "first":  round(float(np.mean([pr_l[i][hi, pf[i]] for i in range(len(its))])), 5),
                }
                if pm is not None:
                    rh["mid"] = round(float(np.mean([pr_l[i][hi, pm[i]] for i in range(len(its))])), 5)
                per_h[f"L{l_}H{h_}"] = rh
            acc = round(float((ft1 == ans_t).mean()), 5)
            hint_8b[sk][cname] = {"acc_any": acc, "per_head": per_h}
            if cname in ("S0_none", "final_value", "S_plusplus", "bare_name"):
                print(f"  [4c 8B {sk} {cname:12s}] acc={acc:.4f} L23H4={per_h['L23H4']['newest']:.4f} L24H23={per_h['L24H23']['newest']:.4f}", flush=True)

    # STRICT RULE (b): UNLOAD GPU COMPLETELY BEFORE CPU SHUFFLES & 5-FOLD PROBES!
    del m8
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # CPU PHASE: 4b 1,000-shuffle correlations & 4d 5-fold V1/V2 probes
    # =========================================================================
    print("\n==================== [CPU] 4b SHUFFLES & 4d 5-FOLD PROBES (GPU EMPTY) ====================", flush=True)
    rng_s = np.random.default_rng(SHUFFLE_SEED)
    measures = ("prev_tok", "first_tok", "newest_val", "first_val")
    res_4b_all = {m: shuffle_corr_test(m06_all[m], m17_all[m], rng_s, N_SHUFFLES) for m in measures}
    res_4b_pynr = {m: shuffle_corr_test(m06_pynr[m], m17_pynr[m], rng_s, N_SHUFFLES) for m in measures}
    read_4b_all = score_address_match(res_4b_all)
    read_4b_pynr = score_address_match(res_4b_pynr)
    print(f"  [4b all_1280] {read_4b_all} | " + " ".join(f"{m}:r={res_4b_all[m]['pearson_r']:.3f}(p99={res_4b_all[m]['full_shuffle_p99']:.3f},wl={res_4b_all[m]['within_layer_shuffle_p99']:.3f})" for m in measures), flush=True)
    print(f"  [4b py_nr   ] {read_4b_pynr} | " + " ".join(f"{m}:r={res_4b_pynr[m]['pearson_r']:.3f}" for m in measures), flush=True)

    probe_4d: dict[str, Any] = {}
    for sd in (101, 102, 103):
        tag = f"S2_s{sd}"
        probe_4d[tag] = {}
        for st_idx, st_nm in ((0, "after_L21_state22"), (1, "after_L22_state23")):
            xa_1 = s2_probe_states[tag]["V1_A"][st_idx]
            xa_2 = s2_probe_states[tag]["V2_A"][st_idx]
            xb_1 = s2_probe_states[tag]["V1_B"][st_idx]
            xb_2 = s2_probe_states[tag]["V2_B"][st_idx]
            Xa = np.vstack([xa_1, xa_2]); ya = np.array([0]*len(xa_1) + [1]*len(xa_2))
            Xb = np.vstack([xb_1, xb_2]); yb = np.array([0]*len(xb_1) + [1]*len(xb_2))
            Xp = np.vstack([Xa, Xb]); yp = np.concatenate([ya, yb])
            probe_4d[tag][st_nm] = {
                "python_5fold": run_5fold_v1v2_probe(Xa, ya, PROBE_SEED + sd),
                "prose_5fold":  run_5fold_v1v2_probe(Xb, yb, PROBE_SEED + sd + 10),
                "pooled_5fold": run_5fold_v1v2_probe(Xp, yp, PROBE_SEED + sd + 20),
                "cross_py_to_prose": run_cross_v1v2_probe(Xa, ya, Xb, yb, PROBE_SEED + sd),
                "cross_prose_to_py": run_cross_v1v2_probe(Xb, yb, Xa, ya, PROBE_SEED + sd),
            }
    probe_4d_mean = {
        st_nm: {
            k: round(float(np.mean([probe_4d[f"S2_s{sd}"][st_nm][k] for sd in (101, 102, 103)])), 5)
            for k in ("python_5fold", "prose_5fold", "pooled_5fold", "cross_py_to_prose", "cross_prose_to_py")
        }
        for st_nm in ("after_L21_state22", "after_L22_state23")
    }
    ptr_4d_mean = {
        ck: {
            "said_any": round(float(np.mean([s2_ptr_ceiling[f"S2_s{sd}"][ck]["said_any"] for sd in (101, 102, 103)])), 5),
            "any_of_4_tok_match": round(float(np.mean([s2_ptr_ceiling[f"S2_s{sd}"][ck]["any_of_4_tok_match"] for sd in (101, 102, 103)])), 5),
            "any_of_4_exact_pos_match": round(float(np.mean([s2_ptr_ceiling[f"S2_s{sd}"][ck]["any_of_4_exact_pos_match"] for sd in (101, 102, 103)])), 5),
        }
        for ck in ("V1_A", "V2_A", "V1_B", "V2_B")
    }
    print(f"  [4d probe 3s mean] {probe_4d_mean}", flush=True)

    # Combine 4c unified 3-size table with committed 7ccc5c5 report
    ham_rep = json.loads(ham_rep_p.read_text())
    fb_rep = json.loads(fb_rep_p.read_text())
    h06 = ham_rep["hint_through_choosers"]["qwen06b"]
    h17 = ham_rep["hint_through_choosers"]["qwen17b"]
    table_4c: dict[str, Any] = {}
    verdicts_4c: dict[str, str] = {}
    for sk in ("s2_py_nr", "s3_py_nr"):
        rows_sz = {}
        for mnm, hsrc, hname in (
            ("0.6B_L19H5",  h06, "L19H5"),
            ("1.7B_L19H5",  h17, "L19H5"),
            ("1.7B_L18H2",  h17, "L18H2"),
            ("8B_L23H4",    hint_8b, "L23H4"),
            ("8B_L24H23",   hint_8b, "L24H23"),
        ):
            s0 = hsrc[sk]["S0_none"]
            sp = hsrc[sk]["final_value"]
            spp = hsrc[sk]["S_plusplus"]
            rows_sz[mnm] = {
                "acc_S0": s0["acc_any"],
                "acc_S_plus": sp["acc_any"],
                "d_acc_S_plus": round(sp["acc_any"] - s0["acc_any"], 5),
                "acc_S_plusplus": spp["acc_any"],
                "d_acc_S_plusplus": round(spp["acc_any"] - s0["acc_any"], 5),
                "new_S0": s0["per_head"][hname]["newest"],
                "new_S_plus": sp["per_head"][hname]["newest"],
                "d_new_S_plus": round(sp["per_head"][hname]["newest"] - s0["per_head"][hname]["newest"], 5),
                "new_S_plusplus": spp["per_head"][hname]["newest"],
                "d_new_S_plusplus": round(spp["per_head"][hname]["newest"] - s0["per_head"][hname]["newest"], 5),
            }
        table_4c[sk] = rows_sz
        for h8 in ("8B_L23H4", "8B_L24H23"):
            for lvl in ("S_plus", "S_plusplus"):
                s0_t = (rows_sz["0.6B_L19H5"]["new_S0"], rows_sz["1.7B_L19H5"]["new_S0"], rows_sz[h8]["new_S0"])
                lf_t = (rows_sz["0.6B_L19H5"][f"d_new_{lvl}"], rows_sz["1.7B_L19H5"][f"d_new_{lvl}"], rows_sz[h8][f"d_new_{lvl}"])
                verdicts_4c[f"{sk}_{h8}_{lvl}"] = score_self_steer(s0_t, lf_t)

    bm = fb_rep["item4_home_across_sizes_null_and_gemma4"]["by_model"]
    stored_counts = {
        mk: {
            "total_heads": bm[mk]["n_total_heads"],
            "newest_ge_050": bm[mk]["latest_val_ge_050"]["n_heads_ge_thr"],
            "first_ge_050": bm[mk]["stale_val_ge_050"]["n_heads_ge_thr"],
            "either_ge_050": bm[mk]["either_val_ge_050"]["n_heads_ge_thr"],
        }
        for mk in ("qwen06b", "qwen17b", "qwen8b")
    }

    report = {
        "status": "OK",
        "authority_ref": "AUTHOR'S NOTE 2026-12-06 ~14:25 / ~14:40 / ~14:45 / ~14:48 PT (paper/PR agent)",
        "primary_form_note": "A3 (clean ending 'assert {name} == ', no comment) is primary; A2 reported alongside.",
        "shared_address_caveat": "Qwen3-0.6B-Base and Qwen3-1.7B-Base share head addresses and are not counted as independent.",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "ref_report_shas": {"7ccc5c5_ham": sha256_file(ham_rep_p), "a3080870_5model": sha256_file(fb_rep_p)},
        "item4a_parity_followup": {
            "scoring_path_one_liner": "Single-token accuracy in BOUNDARY (3af7d4b), 7ccc5c5, and b7675fe uses eval_final_fp32_batched (bf16 post-norm last_hidden_state cast to fp32 x fp32 lm_head.weight); training CE/KL and greedy generation (R1, R2 2c, HE, MBPP) use model(...).logits (bf16 matmul).",
            "untouched_bs32": p4a_unt,
            "untouched_bs64": p4a_unt_bs64,
            "S2_s101_bs32": p4a_s2_s101,
        },
        "item4b_address_match_06b_vs_17b": {
            "n_heads": 448,
            "n_shuffles": N_SHUFFLES,
            "shuffle_seed": SHUFFLE_SEED,
            "reading_all_1280": read_4b_all,
            "reading_py_nr_160": read_4b_pynr,
            "all_1280": res_4b_all,
            "py_nr_160": res_4b_pynr,
        },
        "item4c_self_steer_by_size": {
            "prediction": "SELF_STEERS_WITH_SIZE",
            "verdicts": verdicts_4c,
            "unified_3size_table": table_4c,
            "qwen8b_full_7cond": hint_8b,
            "stored_a3080870_ge_050_counts": stored_counts,
        },
        "item4d_arbiter_ceiling_S2": {
            "pointer_union_3seed_mean": ptr_4d_mean,
            "pointer_union_per_seed": s2_ptr_ceiling,
            "linear_probe_V1_vs_V2_3seed_mean": probe_4d_mean,
            "linear_probe_V1_vs_V2_per_seed": probe_4d,
        },
        "item4e_doubled_band_sweep_untouched_06b": {
            "wt2_base_16k": round(float(wt2_base_16k), 5),
            "base_scores": base_e,
            "bands": band_rows,
        },
        "item4f_one_head_how_many_jobs_untouched_06b": {
            "prediction": "SHARED_HEADS_MANY_JOBS",
            "diagnostic_note": "Zero-ablation diagnostic only; never a repair.",
            **jobs_out,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    r_sha = sha256_file(out_p)
    print("\n==================== SUMMARY ====================", flush=True)
    print(f"  4b ADDRESS MATCH: all_1280={read_4b_all} | py_nr={read_4b_pynr}", flush=True)
    print(f"  4c SELF STEER   : {verdicts_4c}", flush=True)
    print(f"  4d ARBITER (3s) : ptr_V1A={ptr_4d_mean['V1_A']['any_of_4_tok_match']:.3f} V1B={ptr_4d_mean['V1_B']['any_of_4_tok_match']:.3f} | probe_L21 py={probe_4d_mean['after_L21_state22']['python_5fold']:.3f} pr={probe_4d_mean['after_L21_state22']['prose_5fold']:.3f}", flush=True)
    print(f"  4f MANY JOBS    : all_pos={jobs_out['modes']['all_positions']['reading_pooled_A3_B']} (eith={jobs_out['modes']['all_positions']['reading_either_form_A3_or_B']}) | t_read={jobs_out['modes']['t_read_only']['reading_pooled_A3_B']} (eith={jobs_out['modes']['t_read_only']['reading_either_form_A3_or_B']})", flush=True)
    print(f"[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={r_sha}) in {report['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default=str(Path.home() / ".cache/huggingface/hub"))
    ap.add_argument("--ckpt-dir", default=str(Path.home() / "systemone/saved_livesync_ckpts/chooser_retrain"))
    ap.add_argument("--data-dir", default=str(Path.home() / "systemone/saved_livesync_ckpts/dreamer_data_backup/data"))
    ap.add_argument("--out-json", default=str(OUT_DIR_DEFAULT / "exploratory_forward_bundle_1440_report.json"))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
