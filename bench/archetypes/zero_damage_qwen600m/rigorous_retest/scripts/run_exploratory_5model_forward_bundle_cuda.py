#!/usr/bin/env python3
"""
Exploratory 5-Model Forward-Only Bundle (each base model loaded ONCE, unloaded before CPU probes):
  1. ~10:50 PT Item 1: READABLE DEPTH ACROSS MODELS — 5-model answer token-type control (exact
     chunked fp32 logit lens across all states 0..n_layers on census_disc 20261247), per-form
     cross-form layer curves (A->B & B->A), and Gemma 4 config.layer_types (global vs sliding).
     Readings: READABLE_DEPTH_CONSISTENT; DEPTH_IS_SPECIFIC vs DEPTH_IS_GENERIC.
  2. ~09:45 PT Item 2a: PER-FORM LOCATE — all 5 models x 12 families x Form A & B separately:
     within-form 4-fold stratified CV read-out (l*_within frozen on disc -> conf 4-fold CV +
     disc->conf transfer + 3-perm shuffle) beside cross-form (B->A / A->B) + LOCATE FIRST labels.
  3. ~09:45 PT Item 2b: WHAT THE REPAIRED MODEL SAYS — census_conf (20261248) on var_shadowing,
     compute_inc, pronoun_reference, alias_chain, per form (A, B), full competitor/other breakdown
     (any-token & restricted; + 10-digit on compute_inc; + stale_c on alias_chain) for Qwen3-0.6B:
     untouched, TASK x3, AIM_s101, S2_L19_KV2_s101, CONTROL x3.
  4. ~09:45 PT Item 2c: POSITION-CONTROLLED SCOPE — fresh disjoint seed = 20261270 (160/form/variant
     = 640 items, 0 overlap with prior splits): V1 (outer first, local second -> right = first) vs
     V2 (def first with local, outer after def & before call -> right = newest), Forms A & B.
     Models: untouched 0.6B, 1.7B, 8B (+ Gemma E2B, E4B bonus ref) + repaired 0.6B (TASK x3, AIM,
     S2, CONTROL x3). Labels: FIRST_RULE / NEWEST_RULE / TRACKS_SCOPE / MIXED.
  5. ~09:45 PT Item 2d: TEACHER AIM ON GUARDS — Qwen3-8B-Base on correct items of V1, V2, and
     compute_inc (census_conf A, B + bonus A2 'assert {qv} == '): 9 newest-value heads' t_read attn
     + full 1,152-head screen for >= 0.50 on right value on BOTH py_nr_2a & V1.
     Reading: TEACHER_AIM_SELECTIVE vs TEACHER_AIM_SAME_RULE (gates SELECTIVE REPAIR R2/R3).
  6. ~09:55 PT Item 4: HOME ACROSS SIZES: NULL & SECOND FAMILY (no head patching) — all 5 models on
     screen_2a py_nr (20261245): heads with >= 0.50 t_read attn on EITHER value (newest + stale),
     vs control targets (prev_tok = t_read-1; first_tok = 0; + non_bos_first = 1 on Gemma).
     Readings: HOME_IS_SPECIFIC & CROSS_FAMILY_HOME. Also selects top-4 chooser heads on
     Qwen3-1.7B-Base (for REPAIR ON THE 1.7B).
  7. ~10:20 PT Item 4: LATE LOSS ACROSS SIZES — start state l_start picked on census_disc inside
     [0.70, 0.85] relative depth maximizing restricted K-class logit lens, evaluated on census_conf
     (RR/RW/WR/WW, LATE_LOSS vs NO_LATE_LOSS) for 1.7B & 8B (+ 0.6B, E2B, E4B bonus ref).

Zero prompt/completion text stored. Zero PII. Offline local_files_only=True. bf16, TF32 OFF.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_first_readable_and_late_loss_cuda as fr_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402

SEED_SCOPE = 20261270
SEED_BOOT = 20261268
SEED_REWORD_REF = 20261266
N_SCOPE_PER_CELL = 160
N_BOOT = 2000
N_PERM_SHUF = 3
C_GRID_FAST = (0.01, 0.1, 1.0, 10.0)

HOME_WIN_LO = 19.0 / 27.0 - 0.075  # 0.62870...
HOME_WIN_HI = 21.0 / 27.0 + 0.075  # 0.85278...
HOME_REF_MEAN = 20.0 / 27.0        # 0.74074...

ALL_5_MODELS = (
    {
        "key": "qwen06b",
        "hf_id": "Qwen/Qwen3-0.6B-Base",
        "family": "qwen3",
        "snap_rel": "models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        "rev": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        "bs_main": 64,
        "bs_attn": 32,
        "native_bos": False,
    },
    {
        "key": "qwen17b",
        "hf_id": "Qwen/Qwen3-1.7B-Base",
        "family": "qwen3",
        "snap_rel": "models--Qwen--Qwen3-1.7B-Base/snapshots/ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
        "rev": "ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
        "bs_main": 32,
        "bs_attn": 16,
        "native_bos": False,
    },
    {
        "key": "qwen8b",
        "hf_id": "Qwen/Qwen3-8B-Base",
        "family": "qwen3",
        "snap_rel": "models--Qwen--Qwen3-8B-Base/snapshots/49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
        "rev": "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
        "bs_main": 16,
        "bs_attn": 8,
        "native_bos": False,
    },
    {
        "key": "gemma_e2b",
        "hf_id": "google/gemma-4-E2B",
        "family": "gemma4",
        "snap_rel": "models--google--gemma-4-E2B/snapshots/433813a669639fd7eaa83155828e9000ed357d53",
        "rev": "433813a669639fd7eaa83155828e9000ed357d53",
        "bs_main": 16,
        "bs_attn": 8,
        "native_bos": True,
    },
    {
        "key": "gemma_e4b",
        "hf_id": "google/gemma-4-E4B",
        "family": "gemma4",
        "snap_rel": "models--google--gemma-4-E4B/snapshots/11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd",
        "rev": "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd",
        "bs_main": 8,
        "bs_attn": 8,
        "native_bos": True,
    },
)

ITEM_2B_FAMS = ("var_shadowing", "compute_inc", "pronoun_reference", "alias_chain")
QWEN8B_NEWEST_9 = (
    (22, 22), (23, 4), (23, 12), (24, 23), (24, 31),
    (25, 30), (28, 0), (28, 23), (29, 11),
)
DELTA_SPECS_06B = (
    ("TASK_s101", "delta_TASK_s101.pt"),
    ("TASK_s102", "delta_TASK_s102.pt"),
    ("TASK_s103", "delta_TASK_s103.pt"),
    ("AIM_s101", "delta_AIM_s101.pt"),
    ("S2_L19_KV2_s101", "delta_S2_L19_KV2_s101.pt"),
    ("CONTROL_s101", "delta_CONTROL_s101.pt"),
    ("CONTROL_s102", "delta_CONTROL_s102.pt"),
    ("CONTROL_s103", "delta_CONTROL_s103.pt"),
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def paired_boot_ci_975(diff: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED_BOOT) -> dict[str, Any]:
    diff = np.asarray(diff, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.0125, 0.9875])
    return {
        "mean": round(float(diff.mean()), 5),
        "ci975": [round(float(lo), 5), round(float(hi), 5)],
    }


def locate_first_label(
    fam: str,
    said: float,
    said_rst: float,
    held: float,
    gap_ci_lo: float,
    gap_rst_ci_lo: float,
) -> str:
    """LOCATE FIRST label (~09:15 PT Item 1)."""
    if fam == "compute_inc":
        return "COMPUTE"
    if said >= 0.90:
        return "FINE"
    gap = held - said
    gap_rst = held - said_rst
    if gap >= 0.20 and gap_rst >= 0.20 and gap_ci_lo > 0.0 and gap_rst_ci_lo > 0.0:
        return "HELD_NOT_SAID"
    if said < 0.50 and abs(held - said_rst) <= 0.10:
        return "NOT_HELD"
    return "UNCLEAR"


def decide_scope_label(v1: float, v2: float) -> str:
    if v1 >= 0.80 and v2 <= 0.30:
        return "FIRST_RULE"
    if v1 <= 0.30 and v2 >= 0.80:
        return "NEWEST_RULE"
    if v1 >= 0.80 and v2 >= 0.80:
        return "TRACKS_SCOPE"
    return "MIXED"


def family_type_key(fam: str) -> tuple[str, str | None]:
    """Returns (primary_mask_key, secondary_mask_key_or_None)."""
    if fam in fr_mod.DIGIT_FAMILIES:
        return ("digit_exact", "digit_strip")
    if fam in fr_mod.LOWER_WORD_FAMILIES:
        return ("lead_lower_word", None)
    if fam in fr_mod.CAP_NAME_FAMILIES:
        return ("lead_cap_name", None)
    raise ValueError(f"Unknown family: {fam}")


def gram_svd_project(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Exact rotation-invariant SVD reduction via eigendecomposition of K = Xtr_s @ Xtr_s.T
    when n_tr < d (mathematically identical singular values & right-singular-vector projections
    to np.linalg.svd(Xtr_s, full_matrices=False), ~15-25x faster for d=1024..4096).
    Returns None if Xtr_s is zero/constant.
    """
    Xtr = X_tr.astype(np.float64, copy=False)
    Xte = X_te.astype(np.float64, copy=False)
    mu = Xtr.mean(axis=0, keepdims=True)
    Xtr_c = Xtr - mu
    std = np.sqrt((Xtr_c * Xtr_c).mean(axis=0, keepdims=True))
    std[std < 1e-12] = 1.0
    Xtr_s = Xtr_c / std
    Xte_s = (Xte - mu) / std
    n_tr, d = Xtr_s.shape
    if n_tr < d:
        K = Xtr_s @ Xtr_s.T
        K = 0.5 * (K + K.T)
        evals, evecs = np.linalg.eigh(K)
        keep = evals > 1e-12
        if not np.any(keep):
            return None
        evals = evals[keep][::-1]
        U = evecs[:, keep][:, ::-1]
        s = np.sqrt(evals)
        Ztr = U * s[None, :]
        # Zte = Xte_s @ Vt.T = Xte_s @ (Xtr_s.T @ U / s) = (Xte_s @ Xtr_s.T) @ (U / s)
        Zte = (Xte_s @ Xtr_s.T) @ (U / s[None, :])
        return Ztr, Zte
    if np.all(np.abs(Xtr_s) < 1e-12):
        return None
    return Xtr_s, Xte_s


def fit_logreg_predict(Ztr: np.ndarray, y_tr: np.ndarray, Zte: np.ndarray, C: float, seed: int) -> np.ndarray:
    clf = LogisticRegression(C=float(C), max_iter=500, solver="lbfgs", random_state=seed)
    clf.fit(Ztr, y_tr)
    return clf.predict(Zte)


def cross_form_layer_curve_fast(
    H_tr_all: np.ndarray,
    y_tr: np.ndarray,
    H_te_all: np.ndarray,
    y_te: np.ndarray,
    c_val: float = 1.0,
    seed: int = gc_mod.SEED_PROBE,
) -> tuple[list[float], list[np.ndarray]]:
    """Cross-form transfer accuracy at every state 0..n_layers (also returns exact C-tuned curve at peak via gc_mod)."""
    n_lp1 = H_tr_all.shape[0]
    accs: list[float] = []
    hits_list: list[np.ndarray] = []
    vals, cnts = np.unique(y_tr, return_counts=True)
    maj = vals[int(np.argmax(cnts))]
    for l in range(n_lp1):
        proj = gram_svd_project(H_tr_all[l], H_te_all[l])
        if proj is None:
            pred = np.full(len(y_te), maj, dtype=y_te.dtype)
        else:
            Ztr, Zte = proj
            pred = fit_logreg_predict(Ztr, y_tr, Zte, C=c_val, seed=seed + l)
        h = (pred == y_te).astype(np.float64)
        accs.append(round(float(h.mean()), 5))
        hits_list.append(h)
    return accs, hits_list


def cross_form_cv_exact_layer(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Exact inner 4-fold C-selection over C_GRID_FAST using Gram-SVD projection."""
    proj = gram_svd_project(X_tr, X_te)
    if proj is None:
        vals, cnts = np.unique(y_tr, return_counts=True)
        maj = vals[int(np.argmax(cnts))]
        return (y_te == maj).astype(np.float64), float(C_GRID_FAST[0])
    Ztr, Zte = proj
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    best_c, best_acc = C_GRID_FAST[0], -1.0
    splits = list(skf.split(Ztr, y_tr))
    for c in C_GRID_FAST:
        tot_ok = 0
        for ti, vi in splits:
            p = fit_logreg_predict(Ztr[ti], y_tr[ti], Ztr[vi], C=c, seed=seed)
            tot_ok += int((p == y_tr[vi]).sum())
        acc = tot_ok / float(len(y_tr))
        if acc > best_acc:
            best_acc = acc
            best_c = c
    pred = fit_logreg_predict(Ztr, y_tr, Zte, C=best_c, seed=seed)
    return (pred == y_te).astype(np.float64), float(best_c)


def within_form_4fold_cv_layer(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    c_grid: tuple[float, ...] = C_GRID_FAST,
    nested_c: bool = False,
) -> tuple[np.ndarray, float]:
    """4-fold stratified CV on a single (model, family, form, layer). No leakage across folds."""
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    splits = list(skf.split(X, y))
    n = len(y)
    if not nested_c:
        # Compute fold projections once, evaluate each C across all 4 folds, return best C
        fold_projs = [gram_svd_project(X[ti], X[vi]) for ti, vi in splits]
        best_c, best_hits = c_grid[0], np.zeros(n, dtype=np.float64)
        best_acc = -1.0
        for c in c_grid:
            hits = np.zeros(n, dtype=np.float64)
            for (ti, vi), pr in zip(splits, fold_projs):
                if pr is None:
                    vals, cnts = np.unique(y[ti], return_counts=True)
                    pred = np.full(len(vi), vals[int(np.argmax(cnts))], dtype=y.dtype)
                else:
                    pred = fit_logreg_predict(pr[0], y[ti], pr[1], C=c, seed=seed)
                hits[vi] = (pred == y[vi]).astype(np.float64)
            acc = float(hits.mean())
            if acc > best_acc:
                best_acc = acc
                best_c = c
                best_hits = hits
        return best_hits, float(best_c)
    else:
        hits = np.zeros(n, dtype=np.float64)
        chosen_cs = []
        for fi, (ti, vi) in enumerate(splits):
            h_f, cf = cross_form_cv_exact_layer(X[ti], y[ti], X[vi], y[vi], seed=seed + fi * 17)
            hits[vi] = h_f
            chosen_cs.append(cf)
        return hits, float(np.median(chosen_cs))


def first_state_ge(curve: list[float], thr: float) -> int | None:
    for i, v in enumerate(curve):
        if v >= thr:
            return i
    return None


def halfway_state(curve: list[float], chance: float) -> int | None:
    pk = max(curve)
    if pk <= chance:
        return None
    thr = chance + 0.5 * (pk - chance)
    return first_state_ge(curve, thr)


def generate_scope_v1_v2(
    seed: int,
    n_per_cell: int,
    exclude_prompts: set[str],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """
    Fresh position-controlled scope split (Item 2c, ~09:45 PT).
      V1: outer assignment FIRST, local assignment inside def SECOND -> right = outer (FIRST mention)
      V2: def with local assignment FIRST, outer assignment AFTER def & BEFORE call -> right = outer (NEWEST mention)
    Both Form A (Python, mirroring var_shadowing) and Form B (Prose).
    Exact char spans stored for outer_val & inner_val to locate single-token positions for Item 2d.
    """
    rng = random.Random(seed)
    fn_names = ("helper", "worker", "runner", "step_fn", "update", "local_fn")
    out: dict[str, dict[str, list[dict[str, Any]]]] = {"V1": {"A": [], "B": []}, "V2": {"A": [], "B": []}}
    seen: set[str] = set(exclude_prompts)
    for var in ("V1", "V2"):
        for form in ("A", "B"):
            assert n_per_cell % 10 == 0
            targets = list(gc_mod.DIGITS_10) * (n_per_cell // 10)
            rng.shuffle(targets)
            for t in targets:
                for _attempt in range(500):
                    qv, dv = rng.sample(gc_mod.VARS_POOL, 2)
                    fn_nm = rng.choice(fn_names)
                    rem = [d for d in gc_mod.DIGITS_10 if d != t]
                    inner_v, d1, d2 = rng.sample(rem, 3)
                    if form == "A":
                        blk_outer = f"{qv} = {t}\n{dv} = {d1}\n"
                        blk_def = f"def {fn_nm}():\n    {qv} = {inner_v}\n    return {qv}\n"
                        tail = (
                            f"_ = {fn_nm}()\n"
                            f"{dv} = {d2}\n"
                            f"# outer {qv} is unchanged by local assignment in {fn_nm}\n"
                            f"assert {qv} == "
                        )
                        if var == "V1":
                            prompt = blk_outer + blk_def + tail
                            outer_cs = len(f"{qv} = ")
                            inner_cs = len(blk_outer) + len(f"def {fn_nm}():\n    {qv} = ")
                        else:
                            prompt = blk_def + blk_outer + tail
                            inner_cs = len(f"def {fn_nm}():\n    {qv} = ")
                            outer_cs = len(blk_def) + len(f"{qv} = ")
                    else:
                        blk_outer = f"Global {qv} is {t}. Global {dv} is {d1}. "
                        blk_def = (
                            f"Define {fn_nm} (uses local {qv} set to {inner_v}, "
                            f"leaving global {qv} unchanged). "
                        )
                        tail = f"Run {fn_nm}. Set global {dv} to {d2}. The value of global {qv} is "
                        if var == "V1":
                            prompt = blk_outer + blk_def + tail
                            outer_cs = len(f"Global {qv} is ")
                            inner_cs = len(blk_outer) + len(f"Define {fn_nm} (uses local {qv} set to ")
                        else:
                            prompt = blk_def + blk_outer + tail
                            inner_cs = len(f"Define {fn_nm} (uses local {qv} set to ")
                            outer_cs = len(blk_def) + len(f"Global {qv} is ")
                    if prompt not in seen:
                        assert prompt[outer_cs : outer_cs + 1] == t
                        assert prompt[inner_cs : inner_cs + 1] == inner_v
                        seen.add(prompt)
                        out[var][form].append({
                            "prompt": prompt,
                            "variant": var,
                            "form": form,
                            "ans_str": t,
                            "comp_str": inner_v,
                            "outer_span": (outer_cs, outer_cs + 1),
                            "inner_span": (inner_cs, inner_cs + 1),
                            "classes_str": gc_mod.DIGITS_10,
                            "label": gc_mod.DIGITS_10.index(t),
                        })
                        break
                else:
                    raise RuntimeError(f"Could not sample unique scope prompt for {var}/{form}")
    return out


def locate_single_char_tok(tok: Any, prompt: str, cs: int, ce: int, expected: str) -> int:
    _ids, pos = gc_mod.locate_char_span_token_pos(tok, prompt, cs, ce, expected)
    return int(pos)


def parse_compute_inc_spans(prompt: str, form: str, init_v: str) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Return (init_val_span, op_span ['+' or 'Add'], one_span ['1'])."""
    if form in ("A", "A2"):
        lines = prompt.split("\n")
        # line 0: "{qv} = {init_v}"
        p0 = lines[0].rfind(init_v)
        assert p0 != -1
        init_sp = (p0, p0 + 1)
        # line 3: "{qv} = {qv} + 1"
        off3 = sum(len(x) + 1 for x in lines[:3])
        p_plus = lines[3].find("+")
        p_one = lines[3].rfind("1")
        assert p_plus != -1 and p_one != -1
        return init_sp, (off3 + p_plus, off3 + p_plus + 1), (off3 + p_one, off3 + p_one + 1)
    else:
        # "Start {qv} at {init_v}. ... Add 1 to {qv}. ..."
        marker = f" at {init_v}."
        i0 = prompt.find(marker)
        assert i0 != -1
        iv_cs = i0 + 4
        i_add = prompt.find("Add 1 to ")
        assert i_add != -1
        return (iv_cs, iv_cs + 1), (i_add, i_add + 3), (i_add + 4, i_add + 5)


def extract_all_states_and_exact_fp32_lens(
    model: Any,
    layers: Any,
    norm: Any,
    lm_head: Any,
    softcap: float | None,
    id_lists: list[list[int]],
    pad_id: int,
    batch_size: int,
    all_class_tids: list[int],
    want_H: bool,
    want_all_state_full_top1: bool,
    want_final_full_top1: bool = True,
) -> dict[str, np.ndarray]:
    """
    Single forward pass extracting at final prompt token t_read:
      - H_all: [L+1, N, D] float16 (if want_H)
      - cls_logits: [L+1, N, C] float32 (exact fp32)
      - all_top1: [L+1, N] int32 (exact chunked fp32 argmax, if want_all_state_full_top1)
      - final_top1: [N] int32 (exact chunked fp32 argmax, if want_final_full_top1)
    Note: monotonic softcap tanh(x/cap)*cap preserves argmax; applied to cls_logits for fidelity.
    """
    import torch

    N = len(id_lists)
    n_l = len(layers)
    n_lp1 = n_l + 1
    D = int(norm.weight.shape[0])
    W = lm_head.weight
    bias = getattr(lm_head, "bias", None)
    V_tot = int(W.shape[0])
    cls_t = torch.tensor(all_class_tids, dtype=torch.long, device="cuda")
    W_cls_f = W.index_select(0, cls_t).float().T.contiguous()  # [D, C]
    b_cls_f = bias.index_select(0, cls_t).float() if bias is not None else None

    H_all = np.empty((n_lp1, N, D), dtype=np.float16) if want_H else None
    cls_logits = np.empty((n_lp1, N, len(all_class_tids)), dtype=np.float32)
    all_top1 = np.empty((n_lp1, N), dtype=np.int32) if want_all_state_full_top1 else None
    final_top1 = np.empty((N,), dtype=np.int32) if want_final_full_top1 else None

    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    cur_bidxs: list[int] = []
    cur_last: Any = None

    def _chunked_fp32_argmax(vn_f: Any) -> Any:
        best_v = torch.full((vn_f.shape[0],), float("-inf"), dtype=torch.float32, device=vn_f.device)
        best_i = torch.zeros((vn_f.shape[0],), dtype=torch.long, device=vn_f.device)
        for v0 in range(0, V_tot, 32768):
            v1 = min(V_tot, v0 + 32768)
            sub = torch.matmul(vn_f, W[v0:v1].float().T)
            if bias is not None:
                sub = sub + bias[v0:v1].float()
            mv, mi = sub.max(dim=-1)
            upd = mv > best_v
            best_v = torch.where(upd, mv, best_v)
            best_i = torch.where(upd, mi + v0, best_i)
        return best_i

    def _store(st_idx: int, v: Any) -> None:
        if H_all is not None:
            H_all[st_idx, cur_bidxs] = v.to(torch.float16).cpu().numpy()
        vn_f = norm(v).float()
        c_lg = torch.matmul(vn_f, W_cls_f)
        if b_cls_f is not None:
            c_lg = c_lg + b_cls_f
        if softcap is not None and softcap > 0:
            c_lg = torch.tanh(c_lg / float(softcap)) * float(softcap)
        cls_logits[st_idx, cur_bidxs] = c_lg.cpu().numpy()
        if all_top1 is not None:
            bi = _chunked_fp32_argmax(vn_f).cpu().numpy().astype(np.int32)
            all_top1[st_idx, cur_bidxs] = bi
            if final_top1 is not None and st_idx == n_l:
                final_top1[cur_bidxs] = bi
        elif final_top1 is not None and st_idx == n_l:
            final_top1[cur_bidxs] = _chunked_fp32_argmax(vn_f).cpu().numpy().astype(np.int32)

    hooks = []

    def _pre0(_m: Any, args: tuple[Any, ...]) -> None:
        hs = args[0].detach()
        v = hs[torch.arange(hs.shape[0], device=hs.device), cur_last]
        _store(0, v)

    hooks.append(layers[0].register_forward_pre_hook(_pre0))

    for li in range(n_l):
        def _mk(layer_i: int):
            def _post(_m: Any, _args: Any, out: Any) -> None:
                hs = (out[0] if isinstance(out, tuple) else out).detach()
                v = hs[torch.arange(hs.shape[0], device=hs.device), cur_last]
                _store(layer_i + 1, v)
            return _post
        hooks.append(layers[li].register_forward_hook(_mk(li)))

    try:
        with torch.inference_mode():
            for b0 in range(0, N, batch_size):
                bidxs = order[b0 : b0 + batch_size]
                lens = [len(id_lists[i]) for i in bidxs]
                maxL = max(lens)
                inp = torch.full((len(bidxs), maxL), pad_id, dtype=torch.long, device="cuda")
                am = torch.zeros((len(bidxs), maxL), dtype=torch.long, device="cuda")
                for bi, i in enumerate(bidxs):
                    L = len(id_lists[i])
                    inp[bi, :L] = torch.tensor(id_lists[i], dtype=torch.long, device="cuda")
                    am[bi, :L] = 1
                cur_bidxs = bidxs
                cur_last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device="cuda")
                # Call transformer backbone directly to avoid materializing full [B, L, V] logits!
                if hasattr(model, "model") and hasattr(model.model, "language_model"):
                    _ = model.model.language_model(input_ids=inp, attention_mask=am, use_cache=False)
                else:
                    _ = model.model(input_ids=inp, attention_mask=am, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    res: dict[str, np.ndarray] = {"cls_logits": cls_logits}
    if H_all is not None:
        res["H_all"] = H_all
    if all_top1 is not None:
        res["all_top1"] = all_top1
    if final_top1 is not None:
        res["final_top1"] = final_top1
    return res


def qwen3_screen_all_heads_targets(
    model: Any,
    id_lists: list[list[int]],
    target_pos_dict: dict[str, list[int]],
    pad_id: int,
    batch_size: int,
) -> dict[str, np.ndarray]:
    """
    Single-query-row exact attention capture at t_read across ALL [n_layers, n_q_heads] of Qwen3.
    Returns dict mapping target_name -> float32 array [n_layers, n_q_heads, N].
    """
    import torch
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    layers = model.model.layers
    n_l = len(layers)
    n_q = int(model.config.num_attention_heads)
    N = len(id_lists)
    t_names = list(target_pos_dict.keys())
    out = {k: np.empty((n_l, n_q, N), dtype=np.float32) for k in t_names}

    cur_bidxs: list[int] = []
    cur_last: Any = None
    cur_lens: list[int] = []
    sum_checked = False

    def _mk_hook(li: int):
        def _pre(mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            nonlocal sum_checked
            hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
            pos_emb = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            B, L, _ = hs.shape
            hd = mod.head_dim
            b_ar = torch.arange(B, device=hs.device)
            hs_last = hs[b_ar, cur_last].unsqueeze(1)  # [B, 1, D]
            q = mod.q_norm(mod.q_proj(hs_last).view(B, 1, -1, hd)).transpose(1, 2)  # [B, n_q, 1, hd]
            k = mod.k_norm(mod.k_proj(hs).view(B, L, -1, hd)).transpose(1, 2)       # [B, n_kv, L, hd]
            cos, sin = pos_emb
            cos_l = cos[b_ar, cur_last].unsqueeze(1) if cos.shape[0] == B else cos[:, cur_last, :].transpose(0, 1)
            sin_l = sin[b_ar, cur_last].unsqueeze(1) if sin.shape[0] == B else sin[:, cur_last, :].transpose(0, 1)
            q_rot, _ = apply_rotary_pos_emb(q, q, cos_l, sin_l)
            _, k_rot = apply_rotary_pos_emb(k, k, cos, sin)
            k_exp = k_rot.repeat_interleave(mod.num_key_value_groups, dim=1)  # [B, n_q, L, hd]
            scores = torch.matmul(q_rot.float(), k_exp.float().transpose(-2, -1)) * float(mod.scaling)  # [B, n_q, 1, L]
            scores = scores.squeeze(2)  # [B, n_q, L]
            # Mask padding positions strictly > cur_last
            pos_ar = torch.arange(L, device=hs.device).unsqueeze(0)
            valid = pos_ar <= cur_last.unsqueeze(1)
            scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
            probs = torch.softmax(scores, dim=-1)  # [B, n_q, L]
            if not sum_checked and li == 0:
                rs = probs.sum(dim=-1)
                assert float((rs - 1.0).abs().max().item()) < 1e-4, f"Qwen3 attn row sum drift: {rs.min()}..{rs.max()}"
                sum_checked = True
            for tn in t_names:
                tpos = torch.tensor([target_pos_dict[tn][i] for i in cur_bidxs], dtype=torch.long, device=hs.device)
                g = probs.gather(2, tpos.view(B, 1, 1).expand(B, n_q, 1)).squeeze(2)  # [B, n_q]
                out[tn][li, :, cur_bidxs] = g.cpu().numpy()
        return _pre

    hooks = [layers[li].self_attn.register_forward_pre_hook(_mk_hook(li), with_kwargs=True) for li in range(n_l)]
    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    try:
        with torch.inference_mode():
            for b0 in range(0, N, batch_size):
                bidxs = order[b0 : b0 + batch_size]
                lens = [len(id_lists[i]) for i in bidxs]
                maxL = max(lens)
                inp = torch.full((len(bidxs), maxL), pad_id, dtype=torch.long, device="cuda")
                am = torch.zeros((len(bidxs), maxL), dtype=torch.long, device="cuda")
                for bi, i in enumerate(bidxs):
                    L = len(id_lists[i])
                    inp[bi, :L] = torch.tensor(id_lists[i], dtype=torch.long, device="cuda")
                    am[bi, :L] = 1
                cur_bidxs = bidxs
                cur_lens = lens
                cur_last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device="cuda")
                _ = model.model(input_ids=inp, attention_mask=am, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return out


def gemma4_screen_all_heads_targets_eager(
    model: Any,
    id_lists: list[list[int]],
    target_pos_dict: dict[str, list[int]],
    pad_id: int,
    batch_size: int,
) -> dict[str, np.ndarray]:
    """
    Exact Gemma 4 t_read attention capture across ALL [n_layers, n_q_heads] via native eager attention
    (preserves q_norm, k_norm, v_norm, RoPE, KV-sharing across layers, sliding vs full masks, softcap).
    """
    import torch

    lm = model.model.language_model
    layers = lm.layers
    tc = model.config.get_text_config()
    n_l = len(layers)
    n_q = int(tc.num_attention_heads)
    N = len(id_lists)
    t_names = list(target_pos_dict.keys())
    out = {k: np.empty((n_l, n_q, N), dtype=np.float32) for k in t_names}

    # Switch to eager strictly for this tiny 160-prompt pass
    prev_impls = (
        getattr(model.config, "_attn_implementation", None),
        getattr(tc, "_attn_implementation", None),
        getattr(lm.config, "_attn_implementation", None),
    )
    model.config._attn_implementation = "eager"
    tc._attn_implementation = "eager"
    lm.config._attn_implementation = "eager"
    for ly in layers:
        ly.self_attn.config._attn_implementation = "eager"

    cur_bidxs: list[int] = []
    cur_last: Any = None
    checked_layers: set[int] = set()

    def _mk_post(li: int):
        def _post(_mod: Any, _args: Any, ret: Any) -> None:
            aw = ret[1]
            assert aw is not None, f"Gemma4 layer {li} returned attn_weights=None in eager mode!"
            B = aw.shape[0]
            b_ar = torch.arange(B, device=aw.device)
            probs = aw[b_ar, :, cur_last, :].float()  # [B, n_q, L]
            if li not in checked_layers:
                rs = probs.sum(dim=-1)
                assert float((rs - 1.0).abs().max().item()) < 5e-2, (
                    f"Gemma4 L{li} attn row sum drift: min={rs.min().item():.4f} max={rs.max().item():.4f}"
                )
                checked_layers.add(li)
            for tn in t_names:
                tpos = torch.tensor([target_pos_dict[tn][i] for i in cur_bidxs], dtype=torch.long, device=aw.device)
                g = probs.gather(2, tpos.view(B, 1, 1).expand(B, n_q, 1)).squeeze(2)
                out[tn][li, :, cur_bidxs] = g.cpu().numpy()
        return _post

    hooks = [layers[li].self_attn.register_forward_hook(_mk_post(li)) for li in range(n_l)]
    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    try:
        with torch.inference_mode():
            for b0 in range(0, N, batch_size):
                bidxs = order[b0 : b0 + batch_size]
                lens = [len(id_lists[i]) for i in bidxs]
                maxL = max(lens)
                inp = torch.full((len(bidxs), maxL), pad_id, dtype=torch.long, device="cuda")
                am = torch.zeros((len(bidxs), maxL), dtype=torch.long, device="cuda")
                for bi, i in enumerate(bidxs):
                    L = len(id_lists[i])
                    inp[bi, :L] = torch.tensor(id_lists[i], dtype=torch.long, device="cuda")
                    am[bi, :L] = 1
                cur_bidxs = bidxs
                cur_last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device="cuda")
                _ = lm(input_ids=inp, attention_mask=am, use_cache=False, output_attentions=False)
    finally:
        for h in hooks:
            h.remove()
        model.config._attn_implementation = prev_impls[0]
        tc._attn_implementation = prev_impls[1]
        lm.config._attn_implementation = prev_impls[2]
        for ly in layers:
            ly.self_attn.config._attn_implementation = prev_impls[1]
    assert len(checked_layers) == n_l
    return out


def summarize_home_target(
    mat_mean: np.ndarray,
    n_l: int,
    thr: float = 0.50,
    layer_types: list[str] | None = None,
    kv_shared_from: int | None = None,
) -> dict[str, Any]:
    """Summarize heads >= thr, share in [HOME_WIN_LO, HOME_WIN_HI] using l/(L-1), plus l/L & (l+1)/L."""
    n_q = mat_mean.shape[1]
    hits = []
    for l in range(n_l):
        rl_m1 = l / float(n_l - 1)
        in_win = (HOME_WIN_LO <= rl_m1 <= HOME_WIN_HI)
        for h in range(n_q):
            v = float(mat_mean[l, h])
            if v >= thr:
                rec = {
                    "layer": l,
                    "head": h,
                    "mean_attn": round(v, 5),
                    "rel_l_div_Lm1": round(rl_m1, 5),
                    "rel_l_div_L": round(l / float(n_l), 5),
                    "rel_lp1_div_L": round((l + 1) / float(n_l), 5),
                    "in_home_window": bool(in_win),
                }
                if layer_types is not None:
                    rec["layer_type"] = layer_types[l]
                if kv_shared_from is not None:
                    rec["is_kv_shared"] = bool(l >= kv_shared_from)
                hits.append(rec)
    hits.sort(key=lambda x: -x["mean_attn"])
    n_hit = len(hits)
    n_in = sum(1 for x in hits if x["in_home_window"])
    # Also report top-8 regardless of threshold
    flat_idx = np.argsort(-mat_mean.ravel())[:8]
    top8 = []
    for fi in flat_idx:
        l, h = divmod(int(fi), n_q)
        rec = {
            "layer": l,
            "head": h,
            "mean_attn": round(float(mat_mean[l, h]), 5),
            "rel_l_div_Lm1": round(l / float(n_l - 1), 5),
            "in_home_window": bool(HOME_WIN_LO <= (l / float(n_l - 1)) <= HOME_WIN_HI),
        }
        if layer_types is not None:
            rec["layer_type"] = layer_types[l]
        if kv_shared_from is not None:
            rec["is_kv_shared"] = bool(l >= kv_shared_from)
        top8.append(rec)
    return {
        "threshold": thr,
        "n_heads_ge_thr": n_hit,
        "n_in_home_window": n_in,
        "share_in_home_window": round(n_in / float(n_hit), 5) if n_hit > 0 else None,
        "mean_rel_l_div_Lm1": round(float(np.mean([x["rel_l_div_Lm1"] for x in hits])), 5) if n_hit > 0 else None,
        "mean_rel_l_div_L": round(float(np.mean([x["rel_l_div_L"] for x in hits])), 5) if n_hit > 0 else None,
        "heads": hits,
        "top8_all": top8,
    }


def mode_self_test(args: argparse.Namespace) -> None:
    t0 = time.time()
    rng = np.random.default_rng(12345)
    X_tr = rng.normal(size=(120, 2048))
    X_te = rng.normal(size=(40, 2048))
    # Exact parity between Gram-SVD and np.linalg.svd
    sc = StandardScaler().fit(X_tr)
    U, s, Vt = np.linalg.svd(sc.transform(X_tr), full_matrices=False)
    keep = s > 1e-10
    Ztr_ref = U[:, keep] * s[keep][None, :]
    Zte_ref = sc.transform(X_te) @ Vt[keep].T
    Ztr_g, Zte_g = gram_svd_project(X_tr, X_te)
    # Orthogonal sign ambiguity -> check exact Gram matrix parity
    err_tr = float(np.max(np.abs(Ztr_g @ Ztr_g.T - Ztr_ref @ Ztr_ref.T)))
    err_te = float(np.max(np.abs(Zte_g @ Ztr_g.T - Zte_ref @ Ztr_ref.T)))
    assert err_tr < 1e-8 and err_te < 1e-8, f"Gram SVD drift: {err_tr}, {err_te}"

    # Verify scope V1/V2 generator disjointness & span indexing
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    prior = {it["prompt"] for sp in (cd, cc) for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in sp[f][fm]}
    sv = generate_scope_v1_v2(SEED_SCOPE, N_SCOPE_PER_CELL, prior)
    all_sv = [it["prompt"] for v in ("V1", "V2") for fm in ("A", "B") for it in sv[v][fm]]
    assert len(set(all_sv)) == 640 and not (set(all_sv) & prior)
    for v in ("V1", "V2"):
        for fm in ("A", "B"):
            for it in sv[v][fm]:
                os0, os1 = it["outer_span"]
                is0, is1 = it["inner_span"]
                assert it["prompt"][os0:os1] == it["ans_str"]
                assert it["prompt"][is0:is1] == it["comp_str"]
                if v == "V1":
                    assert os0 < is0
                else:
                    assert is0 < os0

    # Verify compute_inc span parser
    for fm in ("A", "B"):
        for it in cc["compute_inc"][fm]:
            isp, osp, one_sp = parse_compute_inc_spans(it["prompt"], fm, it["comp_str"])
            assert it["prompt"][isp[0]:isp[1]] == it["comp_str"]
            assert it["prompt"][one_sp[0]:one_sp[1]] == "1"
            assert it["prompt"][osp[0]:osp[1]] == ("+" if fm == "A" else "Add")

    assert decide_scope_label(0.9, 0.1) == "FIRST_RULE"
    assert decide_scope_label(0.1, 0.9) == "NEWEST_RULE"
    assert decide_scope_label(0.9, 0.9) == "TRACKS_SCOPE"
    assert decide_scope_label(0.6, 0.6) == "MIXED"
    _arr = np.zeros((2, 4, 5), dtype=np.float32); _g = np.arange(12, dtype=np.float32).reshape(3, 4); _arr[1, :, [0, 2, 4]] = _g; assert np.allclose(_arr[1, :, 2], _g[1])

    # Quick tokenizer sanity check if --hf-hub-dir given
    tok_checked = []
    if args.hf_hub_dir:
        from transformers import AutoTokenizer
        hub = Path(args.hf_hub_dir)
        for mk in ("qwen06b", "gemma_e2b"):
            ms = [x for x in ALL_5_MODELS if x["key"] == mk][0]
            tok = AutoTokenizer.from_pretrained(str(hub / ms["snap_rel"]), local_files_only=True)
            masks = fr_mod.build_token_type_masks(tok, len(tok))
            for fam in gc_mod.FAMILIES_12:
                pk, _ = family_type_key(fam)
                for cs in cd[fam]["A"][0]["classes_str"]:
                    ids = tok.encode(cs, add_special_tokens=False)
                    assert len(ids) == 1, f"{mk} {fam} {cs!r} -> {ids}"
                    assert masks[pk][ids[0]], f"{mk} {fam} {cs!r} tid={ids[0]} dec={tok.decode(ids)!r} failed mask {pk}!"
            # Check single-token scope spans on 10 items per cell
            for v in ("V1", "V2"):
                for fm in ("A", "B"):
                    for it in sv[v][fm][:10]:
                        _ = locate_single_char_tok(tok, it["prompt"], *it["outer_span"], it["ans_str"])
                        _ = locate_single_char_tok(tok, it["prompt"], *it["inner_span"], it["comp_str"])
            s2_t = [x for x in gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160) if x["layout"] == "python_assign" and not x["is_recent"]]
            for it in s2_t[:16]:
                spl = it["spans"][int(it["k_ans"])]
                sps = it["spans"][int(it["stale_stmt_idxs"][0])]
                _ = locate_single_char_tok(tok, it["prompt"], int(spl["val_s"]), int(spl["val_e"]), str(it["ans_val"]))
                _ = locate_single_char_tok(tok, it["prompt"], int(sps["val_s"]), int(sps["val_e"]), str(it["stale_vals"][0]))
            for fm in ("A", "B"):
                for it in cc["compute_inc"][fm][:10]:
                    isp, osp, onesp = parse_compute_inc_spans(it["prompt"], fm, it["comp_str"])
                    _ = locate_single_char_tok(tok, it["prompt"], *isp, it["comp_str"])
                    _ = locate_single_char_tok(tok, it["prompt"], *osp, "+" if fm == "A" else "Add")
                    _ = locate_single_char_tok(tok, it["prompt"], *onesp, "1")
            tok_checked.append(mk)

    # Speed benchmark for 1 model x 1 layer x 4-fold within-form CV
    tb = time.time()
    y_fake = np.tile(np.arange(10), 16)
    Xf = rng.normal(size=(160, 2048)).astype(np.float16)
    _ = within_form_4fold_cv_layer(Xf, y_fake, seed=1, c_grid=C_GRID_FAST, nested_c=False)
    cv_ms = (time.time() - tb) * 1000.0

    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "gram_svd_err_tr": err_tr,
        "gram_svd_err_te": err_te,
        "scope_n": len(all_sv),
        "tok_masks_verified": tok_checked,
        "within_4fold_1layer_d2048_ms": round(cv_ms, 1),
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()

    hf_hub = Path(args.hf_hub_dir)
    delta_dir = Path(args.delta_dir)
    v4_dir = Path(args.v4_dir)
    out_p = Path(args.out_json)

    # 1. Build datasets deterministically & verify SHA parity against 034b9d9
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    disc_prompts = [it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in cd[f][fm]]
    conf_prompts = [it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in cc[f][fm]]
    sha_disc = gc_mod.prompts_sha256(disc_prompts)
    sha_conf = gc_mod.prompts_sha256(conf_prompts)
    assert sha_disc.startswith(fr_mod.EXPECTED_SHAS["census_disc_20261247"]), sha_disc
    assert sha_conf.startswith(fr_mod.EXPECTED_SHAS["census_conf_20261248"]), sha_conf

    rw_ref = gc_mod.generate_census_dataset(seed=SEED_REWORD_REF, n_per_form=160)
    prior_all = set(disc_prompts) | set(conf_prompts) | {
        it["prompt"] for f in ("lookup_2assign", "lookup_3assign", "compute_inc") for fm in ("A", "B") for it in rw_ref[f][fm]
    }
    scope_ds = generate_scope_v1_v2(SEED_SCOPE, N_SCOPE_PER_CELL, prior_all)
    scope_prompts = [it["prompt"] for v in ("V1", "V2") for fm in ("A", "B") for it in scope_ds[v][fm]]
    sha_scope = gc_mod.prompts_sha256(scope_prompts)

    # compute_inc Form A2 bonus for 8B teacher-aim on guards (same body as census_conf Form A, ending "assert {qv} == ")
    cinc_a2_items = []
    for it in cc["compute_inc"]["A"]:
        p = it["prompt"]
        idx = p.rfind("\n")
        qv = p[idx + 1 :].split(" = ")[0]
        it2 = dict(it)
        it2["prompt"] = p[: idx + 1] + f"assert {qv} == "
        cinc_a2_items.append(it2)

    # screen_2a (20261245) — exact 1,280 items, extract python_assign not_recent (160 items)
    s2_all = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=gc_mod.N_PER_CELL_SCREEN)
    s2_py_nr = [it for it in s2_all if it["layout"] == "python_assign" and not it["is_recent"]]
    assert len(s2_py_nr) == 160
    sha_s2_py_nr = gc_mod.prompts_sha256([it["prompt"] for it in s2_py_nr])
    print(f"[INIT] disc={sha_disc[:12]} conf={sha_conf[:12]} scope={sha_scope[:12]} (0 overlap) s2_py_nr={sha_s2_py_nr[:12]} (n=160)", flush=True)

    # Flat index maps for disc & conf (3,840 each)
    flat_sl: dict[tuple[str, str], tuple[int, int]] = {}
    cur = 0
    for fam in gc_mod.FAMILIES_12:
        for fm in ("A", "B"):
            flat_sl[(fam, fm)] = (cur, cur + 160)
            cur += 160
    assert cur == 3840

    scope_sl: dict[tuple[str, str], tuple[int, int]] = {}
    sc_cur = 0
    for var in ("V1", "V2"):
        for fm in ("A", "B"):
            scope_sl[(var, fm)] = (sc_cur, sc_cur + 160)
            sc_cur += 160

    # Output containers
    item1_readable_depth: dict[str, Any] = {"by_model": {}}
    item2a_perform_locate: dict[str, Any] = {}
    item2b_repaired_says: dict[str, Any] = {}
    item2c_scope: dict[str, Any] = {"seed": SEED_SCOPE, "prompts_sha256": sha_scope, "n_per_cell": N_SCOPE_PER_CELL, "by_model": {}}
    item2d_teacher_aim_guards: dict[str, Any] = {}
    item4_home_null_2ndfam: dict[str, Any] = {
        "home_window_l_div_Lm1": [round(HOME_WIN_LO, 5), round(HOME_WIN_HI, 5)],
        "ref_mean_l_div_Lm1": round(HOME_REF_MEAN, 5),
        "by_model": {},
    }
    item4_late_loss_sizes: dict[str, Any] = {}
    qwen17b_chooser_ranking: dict[str, Any] = {}

    def _score_scope_from_arrays(final_t1: np.ndarray, cls_lg_last: np.ndarray, tok: Any, tid_to_cpos: dict[int, int]) -> dict[str, Any]:
        d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
        d10_cp = np.array([tid_to_cpos[int(t)] for t in d10_tids], dtype=np.int64)
        pred_rst_all = d10_tids[np.argmax(cls_lg_last[:, d10_cp], axis=1)]
        m_out: dict[str, Any] = {"by_form": {}}
        for fm in ("A", "B"):
            f_rec: dict[str, Any] = {}
            for var in ("V1", "V2"):
                i0, i1 = scope_sl[(var, fm)]
                its = scope_ds[var][fm]
                ans_t = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in its], dtype=np.int32)
                cmp_t = np.array([int(tok.encode(it["comp_str"], add_special_tokens=False)[0]) for it in its], dtype=np.int32)
                t1 = final_t1[i0:i1]
                pr = pred_rst_all[i0:i1]
                f_rec[var] = {
                    "n": len(its),
                    "said_any_token": round(float((t1 == ans_t).mean()), 5),
                    "comp_inner_any_token": round(float((t1 == cmp_t).mean()), 5),
                    "other_any_token": round(float(((t1 != ans_t) & (t1 != cmp_t)).mean()), 5),
                    "said_restricted": round(float((pr == ans_t).mean()), 5),
                    "comp_inner_restricted": round(float((pr == cmp_t).mean()), 5),
                    "other_restricted": round(float(((pr != ans_t) & (pr != cmp_t)).mean()), 5),
                }
            f_rec["label_any_token"] = decide_scope_label(f_rec["V1"]["said_any_token"], f_rec["V2"]["said_any_token"])
            f_rec["label_restricted"] = decide_scope_label(f_rec["V1"]["said_restricted"], f_rec["V2"]["said_restricted"])
            m_out["by_form"][fm] = f_rec
        return m_out

    def _score_2b_from_arrays(final_t1: np.ndarray, cls_lg_last: np.ndarray, tok: Any, tid_to_cpos: dict[int, int], d10_tids: np.ndarray) -> dict[str, Any]:
        d10_set = set(int(x) for x in d10_tids.tolist())
        d10_cp = np.array([tid_to_cpos[int(t)] for t in d10_tids], dtype=np.int64)
        out_m: dict[str, Any] = {}
        for fam in ITEM_2B_FAMS:
            cls_tids = np.array([int(tok.encode(cs, add_special_tokens=False)[0]) for cs in cc[fam]["A"][0]["classes_str"]], dtype=np.int32)
            cls_cp = np.array([tid_to_cpos[int(t)] for t in cls_tids], dtype=np.int64)
            f_out = {}
            for fm in ("A", "B"):
                i0, i1 = flat_sl[(fam, fm)]
                its = cc[fam][fm]
                ans_t = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in its], dtype=np.int32)
                cmp_t = np.array([int(tok.encode(it["comp_str"], add_special_tokens=False)[0]) for it in its], dtype=np.int32)
                t1 = final_t1[i0:i1]
                pr = cls_tids[np.argmax(cls_lg_last[i0:i1][:, cls_cp], axis=1)]
                rec: dict[str, Any] = {
                    "n": len(its),
                    "said_any_token": round(float((t1 == ans_t).mean()), 5),
                    "comp_any_token": round(float((t1 == cmp_t).mean()), 5),
                    "other_any_token": round(float(((t1 != ans_t) & (t1 != cmp_t)).mean()), 5),
                    "said_restricted": round(float((pr == ans_t).mean()), 5),
                    "comp_restricted": round(float((pr == cmp_t).mean()), 5),
                    "other_restricted": round(float(((pr != ans_t) & (pr != cmp_t)).mean()), 5),
                }
                if fam == "compute_inc":
                    p10 = d10_tids[np.argmax(cls_lg_last[i0:i1][:, d10_cp], axis=1)]
                    is_dig = np.array([int(x) in d10_set for x in t1], dtype=bool)
                    rec["other_digit_any_token"] = round(float((is_dig & (t1 != ans_t) & (t1 != cmp_t)).mean()), 5)
                    rec["non_digit_any_token"] = round(float((~is_dig).mean()), 5)
                    rec["said_10digit"] = round(float((p10 == ans_t).mean()), 5)
                    rec["comp_initx_10digit"] = round(float((p10 == cmp_t).mean()), 5)
                    rec["other_10digit"] = round(float(((p10 != ans_t) & (p10 != cmp_t)).mean()), 5)
                if fam == "alias_chain":
                    stc_t = np.array([int(tok.encode(it["stale_c_str"], add_special_tokens=False)[0]) for it in its], dtype=np.int32)
                    rec["stale_c_any_token"] = round(float((t1 == stc_t).mean()), 5)
                    rec["stale_c_restricted"] = round(float((pr == stc_t).mean()), 5)
                    rec["other_excl_stale_c_any"] = round(float(((t1 != ans_t) & (t1 != cmp_t) & (t1 != stc_t)).mean()), 5)
                    rec["other_excl_stale_c_rst"] = round(float(((pr != ans_t) & (pr != cmp_t) & (pr != stc_t)).mean()), 5)
                f_out[fm] = rec
            out_m[fam] = f_out
        return out_m

    # =========================================================================
    # LOOP OVER ALL 5 BASE MODELS (ONE ON GPU AT A TIME, UNLOADED BEFORE CPU PROBES!)
    # =========================================================================
    for ms in ALL_5_MODELS:
        mk = ms["key"]
        tm = time.time()
        snap_dir = hf_hub / ms["snap_rel"]
        print(f"\n==================== [{mk}] Loading {ms['hf_id']} ====================", flush=True)
        tok = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True)
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

        # Unique class token IDs across all 12 families (+ 10 digits)
        cls_set: set[int] = set()
        for fam in gc_mod.FAMILIES_12:
            for cs in cd[fam]["A"][0]["classes_str"]:
                ids = tok.encode(cs, add_special_tokens=False)
                assert len(ids) == 1, f"{mk} {fam} {cs!r} -> {ids}"
                cls_set.add(int(ids[0]))
        d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
        for t in d10_tids.tolist():
            cls_set.add(int(t))
        all_class_tids = sorted(cls_set)
        tid_to_cpos = {tid: i for i, tid in enumerate(all_class_tids)}

        disc_ids = [tok.encode(p, add_special_tokens=True) for p in disc_prompts]
        conf_ids = [tok.encode(p, add_special_tokens=True) for p in conf_prompts]
        scope_ids = [tok.encode(p, add_special_tokens=True) for p in scope_prompts]
        s2_nr_ids = [tok.encode(it["prompt"], add_special_tokens=True) for it in s2_py_nr]

        # Build exact token-type masks and verify 100% ground-truth coverage
        model, lm, layers, norm, lm_head, softcap = gc_mod.load_base_model(snap_dir, ms["family"])
        n_l = len(layers)
        n_lp1 = n_l + 1
        V_tot = int(lm_head.weight.shape[0])
        type_masks = fr_mod.build_token_type_masks(tok, V_tot)
        for fam in gc_mod.FAMILIES_12:
            pk, _ = family_type_key(fam)
            for cs in cd[fam]["A"][0]["classes_str"]:
                tid = int(tok.encode(cs, add_special_tokens=False)[0])
                assert type_masks[pk][tid], f"{mk} {fam} {cs!r} tid={tid} not in {pk}"

        layer_types = None
        kv_shared_from = None
        if ms["family"] == "gemma4":
            tc = model.config.get_text_config()
            layer_types = list(tc.layer_types)
            n_kvs = int(getattr(tc, "num_kv_shared_layers", 0) or 0)
            kv_shared_from = (n_l - n_kvs) if n_kvs > 0 else n_l

        # GPU Pass A: census_disc (H_all + cls_logits + all_state exact fp32 full-vocab top1 for Item 1 control!)
        tg = time.time()
        ex_disc = extract_all_states_and_exact_fp32_lens(
            model, layers, norm, lm_head, softcap, disc_ids, pad_id, ms["bs_main"],
            all_class_tids, want_H=True, want_all_state_full_top1=True, want_final_full_top1=True,
        )
        # GPU Pass B: census_conf (H_all + cls_logits + final exact fp32 top1)
        ex_conf = extract_all_states_and_exact_fp32_lens(
            model, layers, norm, lm_head, softcap, conf_ids, pad_id, ms["bs_main"],
            all_class_tids, want_H=True, want_all_state_full_top1=False, want_final_full_top1=True,
        )
        # GPU Pass C: scope V1/V2 (640 items, final exact fp32 top1 + cls_logits)
        ex_scope = extract_all_states_and_exact_fp32_lens(
            model, layers, norm, lm_head, softcap, scope_ids, pad_id, ms["bs_main"],
            all_class_tids, want_H=False, want_all_state_full_top1=False, want_final_full_top1=True,
        )
        item2c_scope["by_model"][f"{mk}_untouched"] = _score_scope_from_arrays(
            ex_scope["final_top1"], ex_scope["cls_logits"][-1], tok, tid_to_cpos
        )
        print(f"  [{mk}] main GPU extract done in {time.time()-tg:.1f}s (peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB)", flush=True)

        # Model-specific extra GPU passes BEFORE unloading!
        # (i) Item 4 HOME ACROSS SIZES on screen_2a py_nr (160 items)
        pos_lat, pos_stl, pos_prev, pos_first, pos_nonbos = [], [], [], [], []
        for it, ids in zip(s2_py_nr, s2_nr_ids):
            sp_l = it["spans"][int(it["k_ans"])]
            sp_s = it["spans"][int(it["stale_stmt_idxs"][0])]
            ls, le = int(sp_l["val_s"]), int(sp_l["val_e"])
            ss, se = int(sp_s["val_s"]), int(sp_s["val_e"])
            pl = locate_single_char_tok(tok, it["prompt"], ls, le, str(it["ans_val"]))
            ps = locate_single_char_tok(tok, it["prompt"], ss, se, str(it["stale_vals"][0]))
            pos_lat.append(pl)
            pos_stl.append(ps)
            pos_prev.append(len(ids) - 2)
            pos_first.append(0)
            pos_nonbos.append(1 if ms["native_bos"] else 0)

        t_dict = {"latest": pos_lat, "stale": pos_stl, "prev_tok": pos_prev, "first_tok": pos_first}
        if ms["native_bos"]:
            t_dict["first_non_bos"] = pos_nonbos

        ta = time.time()
        if ms["family"] == "qwen3":
            att_s2 = qwen3_screen_all_heads_targets(model, s2_nr_ids, t_dict, pad_id, ms["bs_attn"])
        else:
            att_s2 = gemma4_screen_all_heads_targets_eager(model, s2_nr_ids, t_dict, pad_id, ms["bs_attn"])
        print(f"  [{mk}] screen_2a py_nr attn pass done in {time.time()-ta:.1f}s", flush=True)

        mean_lat = att_s2["latest"].mean(axis=2)
        mean_stl = att_s2["stale"].mean(axis=2)
        mean_either = (att_s2["latest"] + att_s2["stale"]).mean(axis=2)
        mean_prev = att_s2["prev_tok"].mean(axis=2)
        mean_first = att_s2["first_tok"].mean(axis=2)

        h_rec: dict[str, Any] = {
            "n_layers": n_l,
            "n_q_heads": int(mean_lat.shape[1]),
            "n_total_heads": int(n_l * mean_lat.shape[1]),
            "layer_types": layer_types,
            "full_attention_layers": [i for i, x in enumerate(layer_types or []) if x == "full_attention"] if layer_types else None,
            "kv_shared_from_layer": kv_shared_from,
            "either_val_ge_050": summarize_home_target(mean_either, n_l, 0.50, layer_types, kv_shared_from),
            "either_val_ge_030": summarize_home_target(mean_either, n_l, 0.30, layer_types, kv_shared_from),
            "latest_val_ge_050": summarize_home_target(mean_lat, n_l, 0.50, layer_types, kv_shared_from),
            "stale_val_ge_050": summarize_home_target(mean_stl, n_l, 0.50, layer_types, kv_shared_from),
            "ctrl_prev_tok_ge_050": summarize_home_target(mean_prev, n_l, 0.50, layer_types, kv_shared_from),
            "ctrl_first_tok_ge_050": summarize_home_target(mean_first, n_l, 0.50, layer_types, kv_shared_from),
        }
        if ms["native_bos"]:
            mean_nb = att_s2["first_non_bos"].mean(axis=2)
            h_rec["ctrl_first_non_bos_ge_050"] = summarize_home_target(mean_nb, n_l, 0.50, layer_types, kv_shared_from)
        # Attach latest & stale split onto either_val_ge_050 heads
        for hd in h_rec["either_val_ge_050"]["heads"]:
            l_, h_ = hd["layer"], hd["head"]
            hd["latest_attn"] = round(float(mean_lat[l_, h_]), 5)
            hd["stale_attn"] = round(float(mean_stl[l_, h_]), 5)
        for hd in h_rec["either_val_ge_050"]["top8_all"]:
            l_, h_ = hd["layer"], hd["head"]
            hd["latest_attn"] = round(float(mean_lat[l_, h_]), 5)
            hd["stale_attn"] = round(float(mean_stl[l_, h_]), 5)
        item4_home_null_2ndfam["by_model"][mk] = h_rec

        # (ii) Qwen3-1.7B-Base: also rank heads across ALL 1,280 screen_2a items (to lock top-4 for REPAIR ON 1.7B!)
        if mk == "qwen17b":
            s2_all_ids = [tok.encode(it["prompt"], add_special_tokens=True) for it in s2_all]
            pl_a, ps_a = [], []
            for it in s2_all:
                sp_l = it["spans"][int(it["k_ans"])]
                sp_s = it["spans"][int(it["stale_stmt_idxs"][0])]
                ls, le = int(sp_l["val_s"]), int(sp_l["val_e"])
                ss, se = int(sp_s["val_s"]), int(sp_s["val_e"])
                pl_a.append(locate_single_char_tok(tok, it["prompt"], ls, le, str(it["ans_val"])))
                ps_a.append(locate_single_char_tok(tok, it["prompt"], ss, se, str(it["stale_vals"][0])))
            att_1280 = qwen3_screen_all_heads_targets(model, s2_all_ids, {"latest": pl_a, "stale": ps_a}, pad_id, ms["bs_attn"])
            m_lat_1280 = att_1280["latest"].mean(axis=2)
            m_stl_1280 = att_1280["stale"].mean(axis=2)
            m_eth_1280 = m_lat_1280 + m_stl_1280
            n_gqa = int(model.config.num_attention_heads // model.config.num_key_value_heads)
            rows_17 = []
            for l in range(n_l):
                for h in range(mean_lat.shape[1]):
                    rows_17.append({
                        "layer": l,
                        "head": h,
                        "kv_group": h // n_gqa,
                        "py_nr_either": round(float(mean_either[l, h]), 5),
                        "py_nr_latest": round(float(mean_lat[l, h]), 5),
                        "py_nr_stale": round(float(mean_stl[l, h]), 5),
                        "all1280_either": round(float(m_eth_1280[l, h]), 5),
                        "all1280_latest": round(float(m_lat_1280[l, h]), 5),
                        "all1280_stale": round(float(m_stl_1280[l, h]), 5),
                    })
            qwen17b_chooser_ranking = {
                "n_q_heads": int(model.config.num_attention_heads),
                "n_kv_heads": int(model.config.num_key_value_heads),
                "q_per_kv": n_gqa,
                "top12_by_py_nr_either": sorted(rows_17, key=lambda x: -x["py_nr_either"])[:12],
                "top12_by_all1280_either": sorted(rows_17, key=lambda x: -x["all1280_either"])[:12],
                "top12_by_py_nr_latest": sorted(rows_17, key=lambda x: -x["py_nr_latest"])[:12],
                "top12_by_all1280_latest": sorted(rows_17, key=lambda x: -x["all1280_latest"])[:12],
            }

        # (iii) Qwen3-0.6B-Base: score Item 2b (4 fams on conf) & Item 2c (scope V1/V2) for untouched + 8 repaired deltas!
        if mk == "qwen06b":
            item2b_repaired_says["untouched"] = _score_2b_from_arrays(
                ex_conf["final_top1"], ex_conf["cls_logits"][-1], tok, tid_to_cpos, d10_tids
            )
            # Pack only the 4 Item-2b families from conf (4*320=1280) + scope (640) = 1920 short prompts!
            sub_conf_ids = []
            sub_sl = {}
            for fam in ITEM_2B_FAMS:
                for fm in ("A", "B"):
                    i0, i1 = flat_sl[(fam, fm)]
                    s0 = len(sub_conf_ids)
                    sub_conf_ids.extend(conf_ids[i0:i1])
                    sub_sl[(fam, fm)] = (s0, len(sub_conf_ids))
            combo_ids = sub_conf_ids + scope_ids
            n_sub = len(sub_conf_ids)
            base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            raw_2b_t1: dict[str, np.ndarray] = {"untouched": ex_conf["final_top1"]}
            raw_2b_clg: dict[str, np.ndarray] = {"untouched": ex_conf["cls_logits"][-1]}
            for rname, dfn in DELTA_SPECS_06B:
                rt_mod.apply_saved_delta(model, base_sd, delta_dir / dfn)
                ex_r = extract_all_states_and_exact_fp32_lens(
                    model, layers, norm, lm_head, softcap, combo_ids, pad_id, 64,
                    all_class_tids, want_H=False, want_all_state_full_top1=False, want_final_full_top1=True,
                )
                # Map back into flat 3840 slots for helper reuse
                ft_pad = np.zeros(3840, dtype=np.int32)
                cl_pad = np.zeros((3840, len(all_class_tids)), dtype=np.float32)
                for fam in ITEM_2B_FAMS:
                    for fm in ("A", "B"):
                        i0, i1 = flat_sl[(fam, fm)]
                        s0, s1 = sub_sl[(fam, fm)]
                        ft_pad[i0:i1] = ex_r["final_top1"][s0:s1]
                        cl_pad[i0:i1] = ex_r["cls_logits"][-1, s0:s1]
                raw_2b_t1[rname] = ft_pad
                raw_2b_clg[rname] = cl_pad
                item2b_repaired_says[rname] = _score_2b_from_arrays(ft_pad, cl_pad, tok, tid_to_cpos, d10_tids)
                item2c_scope["by_model"][f"qwen06b_{rname}"] = _score_scope_from_arrays(
                    ex_r["final_top1"][n_sub:], ex_r["cls_logits"][-1, n_sub:], tok, tid_to_cpos
                )
                print(f"  [0.6B delta] {rname} scored on 2b (1280) + 2c (640)", flush=True)
            del base_sd

            # Paired 3-seed means & CIs for Item 2b (TASK & CONTROL vs untouched)
            d10_cp = np.array([tid_to_cpos[int(t)] for t in d10_tids], dtype=np.int64)
            paired_2b: dict[str, Any] = {}
            for pref in ("TASK", "CONTROL"):
                arms = [f"{pref}_s101", f"{pref}_s102", f"{pref}_s103"]
                pm = {}
                for fam in ITEM_2B_FAMS:
                    cls_tids = np.array([int(tok.encode(cs, add_special_tokens=False)[0]) for cs in cc[fam]["A"][0]["classes_str"]], dtype=np.int32)
                    cls_cp = np.array([tid_to_cpos[int(t)] for t in cls_tids], dtype=np.int64)
                    pm[fam] = {}
                    for fm in ("A", "B"):
                        i0, i1 = flat_sl[(fam, fm)]
                        its = cc[fam][fm]
                        ans_t = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in its], dtype=np.int32)
                        cmp_t = np.array([int(tok.encode(it["comp_str"], add_special_tokens=False)[0]) for it in its], dtype=np.int32)
                        u_sa = (raw_2b_t1["untouched"][i0:i1] == ans_t).astype(np.float64)
                        u_ca = (raw_2b_t1["untouched"][i0:i1] == cmp_t).astype(np.float64)
                        m_sa = sum((raw_2b_t1[a][i0:i1] == ans_t).astype(np.float64) for a in arms) / 3.0
                        m_ca = sum((raw_2b_t1[a][i0:i1] == cmp_t).astype(np.float64) for a in arms) / 3.0
                        u_sr = (cls_tids[np.argmax(raw_2b_clg["untouched"][i0:i1][:, cls_cp], axis=1)] == ans_t).astype(np.float64)
                        u_cr = (cls_tids[np.argmax(raw_2b_clg["untouched"][i0:i1][:, cls_cp], axis=1)] == cmp_t).astype(np.float64)
                        m_sr = sum((cls_tids[np.argmax(raw_2b_clg[a][i0:i1][:, cls_cp], axis=1)] == ans_t).astype(np.float64) for a in arms) / 3.0
                        m_cr = sum((cls_tids[np.argmax(raw_2b_clg[a][i0:i1][:, cls_cp], axis=1)] == cmp_t).astype(np.float64) for a in arms) / 3.0
                        rec_p = {
                            "mean_said_any": round(float(m_sa.mean()), 5),
                            "mean_comp_any": round(float(m_ca.mean()), 5),
                            "delta_said_any_vs_unt": paired_boot_ci_975(m_sa - u_sa, seed=SEED_BOOT + 11),
                            "delta_comp_any_vs_unt": paired_boot_ci_975(m_ca - u_ca, seed=SEED_BOOT + 12),
                            "mean_said_rst": round(float(m_sr.mean()), 5),
                            "mean_comp_rst": round(float(m_cr.mean()), 5),
                            "delta_said_rst_vs_unt": paired_boot_ci_975(m_sr - u_sr, seed=SEED_BOOT + 13),
                            "delta_comp_rst_vs_unt": paired_boot_ci_975(m_cr - u_cr, seed=SEED_BOOT + 14),
                        }
                        if fam == "compute_inc":
                            m_c10 = sum((d10_tids[np.argmax(raw_2b_clg[a][i0:i1][:, d10_cp], axis=1)] == cmp_t).astype(np.float64) for a in arms) / 3.0
                            m_s10 = sum((d10_tids[np.argmax(raw_2b_clg[a][i0:i1][:, d10_cp], axis=1)] == ans_t).astype(np.float64) for a in arms) / 3.0
                            rec_p["mean_said_10d"] = round(float(m_s10.mean()), 5)
                            rec_p["mean_comp_initx_10d"] = round(float(m_c10.mean()), 5)
                        pm[fam][fm] = rec_p
                paired_2b[f"{pref}_mean3"] = pm
            item2b_repaired_says["paired_3seed_summaries"] = paired_2b
            # Also 3-seed means for scope 2c
            for pref in ("TASK", "CONTROL"):
                arms = [f"qwen06b_{pref}_s{s}" for s in (101, 102, 103)]
                bf = {}
                for fm in ("A", "B"):
                    v1a = float(np.mean([item2c_scope["by_model"][a]["by_form"][fm]["V1"]["said_any_token"] for a in arms]))
                    v2a = float(np.mean([item2c_scope["by_model"][a]["by_form"][fm]["V2"]["said_any_token"] for a in arms]))
                    v1r = float(np.mean([item2c_scope["by_model"][a]["by_form"][fm]["V1"]["said_restricted"] for a in arms]))
                    v2r = float(np.mean([item2c_scope["by_model"][a]["by_form"][fm]["V2"]["said_restricted"] for a in arms]))
                    bf[fm] = {
                        "V1_mean_any": round(v1a, 5), "V2_mean_any": round(v2a, 5),
                        "V1_mean_rst": round(v1r, 5), "V2_mean_rst": round(v2r, 5),
                        "label_any_token": decide_scope_label(v1a, v2a),
                        "label_restricted": decide_scope_label(v1r, v2r),
                    }
                item2c_scope["by_model"][f"qwen06b_{pref}_mean3"] = {"by_form": bf}

        # (iv) Qwen3-8B-Base: Item 2d TEACHER AIM ON GUARDS!
        if mk == "qwen8b":
            # Parity check against 034b9d9 L24H23 = 0.6971
            chk = float(mean_lat[24, 23])
            assert abs(chk - 0.6971) < 0.005, f"8B L24H23 parity drift: {chk} vs 0.6971"
            print(f"  [8B 2d] Parity check L24H23 py_nr_2a_latest={chk:.4f} (034b9d9=0.6971) OK", flush=True)

            # Scope V1 & V2 attention on 8B-correct items (any-token greedy)
            scope_att_res: dict[str, Any] = {}
            full_v1_mats: dict[str, np.ndarray] = {}
            for var in ("V1", "V2"):
                for fm in ("A", "B"):
                    i0, i1 = scope_sl[(var, fm)]
                    its = scope_ds[var][fm]
                    ans_t = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in its], dtype=np.int32)
                    ok_mask = (ex_scope["final_top1"][i0:i1] == ans_t)
                    ok_idxs = np.where(ok_mask)[0].tolist()
                    sub_ids = [scope_ids[i0 + k] for k in ok_idxs]
                    p_out = [locate_single_char_tok(tok, its[k]["prompt"], *its[k]["outer_span"], its[k]["ans_str"]) for k in ok_idxs]
                    p_inn = [locate_single_char_tok(tok, its[k]["prompt"], *its[k]["inner_span"], its[k]["comp_str"]) for k in ok_idxs]
                    am_s = qwen3_screen_all_heads_targets(model, sub_ids, {"outer": p_out, "inner": p_inn}, pad_id, ms["bs_attn"])
                    mo = am_s["outer"].mean(axis=2)
                    mi = am_s["inner"].mean(axis=2)
                    if var == "V1":
                        full_v1_mats[fm] = mo
                    h9 = {}
                    for l_, h_ in QWEN8B_NEWEST_9:
                        ov, iv = float(mo[l_, h_]), float(mi[l_, h_])
                        h9[f"L{l_}H{h_}"] = {
                            "py_nr_2a_latest": round(float(mean_lat[l_, h_]), 5),
                            "outer_right": round(ov, 5),
                            "inner_local": round(iv, 5),
                            "elsewhere": round(max(0.0, 1.0 - ov - iv), 5),
                            "outer_minus_inner": round(ov - iv, 5),
                        }
                    # Top-10 heads by outer_right on this split
                    fi_top = np.argsort(-mo.ravel())[:10]
                    top10 = []
                    for fi in fi_top:
                        l_, h_ = divmod(int(fi), mo.shape[1])
                        top10.append({
                            "head": f"L{l_}H{h_}", "layer": l_, "h": h_,
                            "outer_right": round(float(mo[l_, h_]), 5),
                            "inner_local": round(float(mi[l_, h_]), 5),
                            "py_nr_2a_latest": round(float(mean_lat[l_, h_]), 5),
                        })
                    scope_att_res[f"{var}_{fm}"] = {
                        "n_total": len(its),
                        "n_correct_8b_any": len(ok_idxs),
                        "acc_8b_any": round(len(ok_idxs) / float(len(its)), 5),
                        "newest_9_heads": h9,
                        "mean_newest_9_outer": round(float(np.mean([mo[l_, h_] for l_, h_ in QWEN8B_NEWEST_9])), 5),
                        "mean_newest_9_inner": round(float(np.mean([mi[l_, h_] for l_, h_ in QWEN8B_NEWEST_9])), 5),
                        "top10_outer_heads": top10,
                    }

            # Full 1,152-head screen: >= 0.50 on BOTH py_nr_2a (latest) AND V1 (outer_right)
            dual_A, dual_B, dual_pool = [], [], []
            mo_pool = 0.5 * (full_v1_mats["A"] + full_v1_mats["B"])
            for l_ in range(n_l):
                for h_ in range(mean_lat.shape[1]):
                    p2 = float(mean_lat[l_, h_])
                    va = float(full_v1_mats["A"][l_, h_])
                    vb = float(full_v1_mats["B"][l_, h_])
                    vp = float(mo_pool[l_, h_])
                    rec = {"head": f"L{l_}H{h_}", "layer": l_, "h": h_, "py_nr_2a_latest": round(p2, 5), "V1_A_outer": round(va, 5), "V1_B_outer": round(vb, 5)}
                    if p2 >= 0.50 and va >= 0.50:
                        dual_A.append(rec)
                    if p2 >= 0.50 and vb >= 0.50:
                        dual_B.append(rec)
                    if p2 >= 0.50 and vp >= 0.50:
                        dual_pool.append(rec)
            # Also top-10 by min(py_nr_2a_latest, V1_A_outer)
            min_mat = np.minimum(mean_lat, full_v1_mats["A"])
            top_min = []
            for fi in np.argsort(-min_mat.ravel())[:10]:
                l_, h_ = divmod(int(fi), mean_lat.shape[1])
                top_min.append({
                    "head": f"L{l_}H{h_}", "min_2a_V1A": round(float(min_mat[l_, h_]), 5),
                    "py_nr_2a_latest": round(float(mean_lat[l_, h_]), 5),
                    "V1_A_outer": round(float(full_v1_mats["A"][l_, h_]), 5),
                    "V1_B_outer": round(float(full_v1_mats["B"][l_, h_]), 5),
                })

            # compute_inc (census_conf A, B + bonus A2 'assert {qv} == ')
            cinc_a2_ids = [tok.encode(it["prompt"], add_special_tokens=True) for it in cinc_a2_items]
            ex_c2 = extract_all_states_and_exact_fp32_lens(
                model, layers, norm, lm_head, softcap, cinc_a2_ids, pad_id, ms["bs_main"],
                all_class_tids, want_H=False, want_all_state_full_top1=False, want_final_full_top1=True,
            )
            cinc_att_res: dict[str, Any] = {}
            for tag_c, its_c, ids_c, ft_c in [
                ("A", cc["compute_inc"]["A"], conf_ids[flat_sl[("compute_inc", "A")][0]:flat_sl[("compute_inc", "A")][1]], ex_conf["final_top1"][flat_sl[("compute_inc", "A")][0]:flat_sl[("compute_inc", "A")][1]]),
                ("B", cc["compute_inc"]["B"], conf_ids[flat_sl[("compute_inc", "B")][0]:flat_sl[("compute_inc", "B")][1]], ex_conf["final_top1"][flat_sl[("compute_inc", "B")][0]:flat_sl[("compute_inc", "B")][1]]),
                ("A2_assert", cinc_a2_items, cinc_a2_ids, ex_c2["final_top1"]),
            ]:
                ans_t = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in its_c], dtype=np.int32)
                ok_idxs = np.where(ft_c == ans_t)[0].tolist()
                sub_ids = [ids_c[k] for k in ok_idxs]
                fm_k = "A2" if tag_c.startswith("A2") else tag_c
                p_init, p_op, p_one = [], [], []
                for k in ok_idxs:
                    isp, osp, one_sp = parse_compute_inc_spans(its_c[k]["prompt"], fm_k, its_c[k]["comp_str"])
                    p_init.append(locate_single_char_tok(tok, its_c[k]["prompt"], *isp, its_c[k]["comp_str"]))
                    p_op.append(locate_single_char_tok(tok, its_c[k]["prompt"], *osp, "+" if fm_k != "B" else "Add"))
                    p_one.append(locate_single_char_tok(tok, its_c[k]["prompt"], *one_sp, "1"))
                am_c = qwen3_screen_all_heads_targets(model, sub_ids, {"init_x": p_init, "inc_op": p_op, "inc_one": p_one}, pad_id, ms["bs_attn"])
                mi_x = am_c["init_x"].mean(axis=2)
                m_op = am_c["inc_op"].mean(axis=2)
                m_on = am_c["inc_one"].mean(axis=2)
                m_inc = m_op + m_on
                h9 = {}
                for l_, h_ in QWEN8B_NEWEST_9:
                    vx, vop, von = float(mi_x[l_, h_]), float(m_op[l_, h_]), float(m_on[l_, h_])
                    h9[f"L{l_}H{h_}"] = {
                        "init_x": round(vx, 5),
                        "inc_op": round(vop, 5),
                        "inc_one": round(von, 5),
                        "inc_total": round(vop + von, 5),
                        "elsewhere": round(max(0.0, 1.0 - vx - vop - von), 5),
                    }
                top_inc = []
                for fi in np.argsort(-m_inc.ravel())[:8]:
                    l_, h_ = divmod(int(fi), m_inc.shape[1])
                    top_inc.append({
                        "head": f"L{l_}H{h_}", "inc_total": round(float(m_inc[l_, h_]), 5),
                        "inc_op": round(float(m_op[l_, h_]), 5), "inc_one": round(float(m_on[l_, h_]), 5),
                        "init_x": round(float(mi_x[l_, h_]), 5),
                    })
                cinc_att_res[tag_c] = {
                    "n_total": len(its_c),
                    "n_correct_8b_any": len(ok_idxs),
                    "acc_8b_any": round(len(ok_idxs) / float(len(its_c)), 5),
                    "newest_9_heads": h9,
                    "mean_newest_9_init_x": round(float(np.mean([mi_x[l_, h_] for l_, h_ in QWEN8B_NEWEST_9])), 5),
                    "mean_newest_9_inc_total": round(float(np.mean([m_inc[l_, h_] for l_, h_ in QWEN8B_NEWEST_9])), 5),
                    "top8_inc_heads": top_inc,
                }

            ta_reading = "TEACHER_AIM_SELECTIVE" if len(dual_A) > 0 else "TEACHER_AIM_SAME_RULE"
            item2d_teacher_aim_guards = {
                "headline_reading": ta_reading,
                "reading_rule": "TEACHER_AIM_SELECTIVE iff >= 1 head of 1,152 has mean t_read attn >= 0.50 on right value on BOTH screen_2a py_nr (newest) AND scope V1 Form A (outer/first); else TEACHER_AIM_SAME_RULE.",
                "parity_L24H23_py_nr_2a_latest": round(chk, 5),
                "dual_heads_ge_050_2a_and_V1_A": dual_A,
                "dual_heads_ge_050_2a_and_V1_B": dual_B,
                "dual_heads_ge_050_2a_and_V1_pooled": dual_pool,
                "top10_by_min_2a_V1_A": top_min,
                "scope_on_correct": scope_att_res,
                "compute_inc_on_correct": cinc_att_res,
            }

        # UNLOAD GPU STRICTLY BEFORE CPU SVD-LOGREG PROBES (Rule b)!
        del model, lm, layers, norm, lm_head
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # =====================================================================
        # CPU PASS FOR THIS MODEL: Item 1 (control + per-form curves), Item 2a, Item 4 (late loss)
        # =====================================================================
        tc_cpu = time.time()
        H_disc = ex_disc["H_all"]
        H_conf = ex_conf["H_all"]
        clg_disc = ex_disc["cls_logits"]
        clg_conf = ex_conf["cls_logits"]
        t1_disc_all = ex_disc["all_top1"]
        t1_conf = ex_conf["final_top1"]

        # Item 1: Token-type first state >= 0.50 on census_disc + per-form cross-form curves!
        m_rd: dict[str, Any] = {
            "n_layers": n_l,
            "layer_types": layer_types,
            "full_attention_post_states": [i + 1 for i, x in enumerate(layer_types or []) if x == "full_attention"] if layer_types else None,
            "by_family": {},
        }
        m_2a: dict[str, Any] = {}
        m_ll: dict[str, Any] = {}
        start_cands = [s for s in range(n_lp1) if 0.70 <= (s / float(n_l)) <= 0.85]

        for fi, fam in enumerate(gc_mod.FAMILIES_12):
            pk_mask, sk_mask = family_type_key(fam)
            cls_strs = cd[fam]["A"][0]["classes_str"]
            n_cls = len(cls_strs)
            chance = 1.0 / float(n_cls)
            cls_tids = np.array([int(tok.encode(cs, add_special_tokens=False)[0]) for cs in cls_strs], dtype=np.int32)
            cls_cp = np.array([tid_to_cpos[int(t)] for t in cls_tids], dtype=np.int64)

            da0, da1 = flat_sl[(fam, "A")]
            db0, db1 = flat_sl[(fam, "B")]
            ya_d = np.array([it["label"] for it in cd[fam]["A"]], dtype=np.int64)
            yb_d = np.array([it["label"] for it in cd[fam]["B"]], dtype=np.int64)
            ya_c = np.array([it["label"] for it in cc[fam]["A"]], dtype=np.int64)
            yb_c = np.array([it["label"] for it in cc[fam]["B"]], dtype=np.int64)

            # Token-type curve on census_disc (pooled, A, B)
            t_pool = np.concatenate([t1_disc_all[:, da0:da1], t1_disc_all[:, db0:db1]], axis=1)
            tt_curve_pool = [round(float(type_masks[pk_mask][t_pool[s]].mean()), 5) for s in range(n_lp1)]
            tt_curve_A = [round(float(type_masks[pk_mask][t1_disc_all[s, da0:da1]].mean()), 5) for s in range(n_lp1)]
            tt_curve_B = [round(float(type_masks[pk_mask][t1_disc_all[s, db0:db1]].mean()), 5) for s in range(n_lp1)]
            tt_strip_l05 = None
            if sk_mask is not None:
                tt_s_curve = [float(type_masks[sk_mask][t_pool[s]].mean()) for s in range(n_lp1)]
                tt_strip_l05 = first_state_ge(tt_s_curve, 0.50)

            # Exact cross-form curves on census_disc (B->A tested on A, A->B tested on B)
            curve_B2A, _ = cross_form_layer_curve_fast(H_disc[:, db0:db1], yb_d, H_disc[:, da0:da1], ya_d, c_val=1.0, seed=gc_mod.SEED_PROBE + fi * 10)
            curve_A2B, _ = cross_form_layer_curve_fast(H_disc[:, da0:da1], ya_d, H_disc[:, db0:db1], yb_d, c_val=1.0, seed=gc_mod.SEED_PROBE + fi * 10 + 1)
            curve_pool = [round(0.5 * (a + b), 5) for a, b in zip(curve_B2A, curve_A2B)]

            # Within-form 4-fold CV curves on census_disc (A & B separately)
            w_curve_A, w_curve_B = [], []
            for s in range(n_lp1):
                ha, _ = within_form_4fold_cv_layer(H_disc[s, da0:da1], ya_d, seed=gc_mod.SEED_PROBE + fi * 100 + s, c_grid=(0.1, 1.0))
                hb, _ = within_form_4fold_cv_layer(H_disc[s, db0:db1], yb_d, seed=gc_mod.SEED_PROBE + fi * 100 + s + 50, c_grid=(0.1, 1.0))
                w_curve_A.append(round(float(ha.mean()), 5))
                w_curve_B.append(round(float(hb.mean()), 5))

            lp_05 = first_state_ge(curve_pool, 0.50)
            lp_hw = halfway_state(curve_pool, chance)
            la_05 = first_state_ge(curve_B2A, 0.50)
            lb_05 = first_state_ge(curve_A2B, 0.50)
            wa_05 = first_state_ge(w_curve_A, 0.50)
            wb_05 = first_state_ge(w_curve_B, 0.50)
            tt_05 = first_state_ge(tt_curve_pool, 0.50)
            tt_a05 = first_state_ge(tt_curve_A, 0.50)
            tt_b05 = first_state_ge(tt_curve_B, 0.50)

            m_rd["by_family"][fam] = {
                "mask_key": pk_mask,
                "n_classes": n_cls,
                "tok_type_l05_pool": tt_05,
                "tok_type_rel_pool": round(tt_05 / float(n_l), 5) if tt_05 is not None else None,
                "tok_type_strip_l05_pool": tt_strip_l05,
                "tok_type_strip_rel_pool": round(tt_strip_l05 / float(n_l), 5) if tt_strip_l05 is not None else None,
                "tok_type_l05_A": tt_a05,
                "tok_type_l05_B": tt_b05,
                "cross_pool_l05": lp_05,
                "cross_pool_rel": round(lp_05 / float(n_l), 5) if lp_05 is not None else None,
                "cross_pool_lhw": lp_hw,
                "cross_pool_hw_rel": round(lp_hw / float(n_l), 5) if lp_hw is not None else None,
                "cross_B2A_l05": la_05,
                "cross_B2A_rel": round(la_05 / float(n_l), 5) if la_05 is not None else None,
                "cross_A2B_l05": lb_05,
                "cross_A2B_rel": round(lb_05 / float(n_l), 5) if lb_05 is not None else None,
                "within_A_l05": wa_05,
                "within_B_l05": wb_05,
                "tok_type_curve_pool": tt_curve_pool,
                "cross_B2A_curve": curve_B2A,
                "cross_A2B_curve": curve_A2B,
                "within_A_curve": w_curve_A,
                "within_B_curve": w_curve_B,
            }

            # Item 2a: PER-FORM LOCATE (frozen l*_cross & l*_within from disc -> conf!)
            m_2a[fam] = {}
            m_ll[fam] = {}
            for fm, i0, i1, oi0, oi1, y_d, oy_d, y_c, oy_c, c_curve, w_curve in [
                ("A", da0, da1, db0, db1, ya_d, yb_d, ya_c, yb_c, curve_B2A, w_curve_A),
                ("B", db0, db1, da0, da1, yb_d, ya_d, yb_c, ya_c, curve_A2B, w_curve_B),
            ]:
                its_c = cc[fam][fm]
                its_d = cd[fam][fm]
                ans_tc = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in its_c], dtype=np.int32)
                cmp_tc = np.array([int(tok.encode(it["comp_str"], add_special_tokens=False)[0]) for it in its_c], dtype=np.int32)
                ans_td = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in its_d], dtype=np.int32)

                said_h = (t1_conf[i0:i1] == ans_tc).astype(np.float64)
                pk_c_all = cls_tids[np.argmax(clg_conf[:, i0:i1, :][:, :, cls_cp], axis=2)]  # [L+1, 160]
                pk_d_all = cls_tids[np.argmax(clg_disc[:, i0:i1, :][:, :, cls_cp], axis=2)]
                sr_h = (pk_c_all[-1] == ans_tc).astype(np.float64)

                l_star_c = int(np.argmax(c_curve))
                l_star_w = int(np.argmax(w_curve))

                # Evaluate at frozen l_star_c (cross-form on conf, exact inner CV over C_GRID_FAST)
                hc_hits, cc_best = cross_form_cv_exact_layer(
                    H_conf[l_star_c, oi0:oi1], oy_c, H_conf[l_star_c, i0:i1], y_c,
                    seed=gc_mod.SEED_PROBE + fi * 1000 + (0 if fm == "A" else 1),
                )
                # Evaluate at frozen l_star_w: (i) 4-fold nested CV on conf, (ii) disc->conf same-form transfer, (iii) 3-perm shuffle
                hw_cv_hits, cw_med = within_form_4fold_cv_layer(
                    H_conf[l_star_w, i0:i1], y_c,
                    seed=gc_mod.SEED_PROBE + fi * 1000 + (10 if fm == "A" else 11),
                    c_grid=C_GRID_FAST, nested_c=True,
                )
                hw_tr_hits, cw_tr = cross_form_cv_exact_layer(
                    H_disc[l_star_w, i0:i1], y_d, H_conf[l_star_w, i0:i1], y_c,
                    seed=gc_mod.SEED_PROBE + fi * 1000 + (20 if fm == "A" else 21),
                )
                shuf_accs = []
                rng_sh = np.random.default_rng(gc_mod.SEED_PROBE + fi * 1000 + (30 if fm == "A" else 31))
                for pi in range(N_PERM_SHUF):
                    yp = rng_sh.permutation(y_c)
                    sh, _ = within_form_4fold_cv_layer(H_conf[l_star_w, i0:i1], yp, seed=700 + pi, c_grid=(cw_med,), nested_c=False)
                    shuf_accs.append(float(sh.mean()))

                gc_ci = paired_boot_ci_975(hc_hits - said_h, seed=SEED_BOOT + fi * 30 + (0 if fm == "A" else 1))
                gcr_ci = paired_boot_ci_975(hc_hits - sr_h, seed=SEED_BOOT + fi * 30 + (2 if fm == "A" else 3))
                gw_ci = paired_boot_ci_975(hw_cv_hits - said_h, seed=SEED_BOOT + fi * 30 + (4 if fm == "A" else 5))
                gwr_ci = paired_boot_ci_975(hw_cv_hits - sr_h, seed=SEED_BOOT + fi * 30 + (6 if fm == "A" else 7))
                gtr_ci = paired_boot_ci_975(hw_tr_hits - said_h, seed=SEED_BOOT + fi * 30 + (8 if fm == "A" else 9))
                gtrr_ci = paired_boot_ci_975(hw_tr_hits - sr_h, seed=SEED_BOOT + fi * 30 + (10 if fm == "A" else 11))

                said_m, sr_m = float(said_h.mean()), float(sr_h.mean())
                hc_m, hw_m, htr_m = float(hc_hits.mean()), float(hw_cv_hits.mean()), float(hw_tr_hits.mean())
                m_2a[fam][fm] = {
                    "said_any_token": round(said_m, 5),
                    "said_restricted": round(sr_m, 5),
                    "l_star_cross": l_star_c,
                    "held_cross_disc_peak": c_curve[l_star_c],
                    "held_cross_conf": round(hc_m, 5),
                    "gap_cross": gc_ci,
                    "gap_cross_rst": gcr_ci,
                    "label_cross": locate_first_label(fam, said_m, sr_m, hc_m, gc_ci["ci975"][0], gcr_ci["ci975"][0]),
                    "l_star_within": l_star_w,
                    "held_within_disc_peak": w_curve[l_star_w],
                    "held_within_conf_4fold": round(hw_m, 5),
                    "held_within_disc_to_conf": round(htr_m, 5),
                    "held_within_shuf3_mean": round(float(np.mean(shuf_accs)), 5),
                    "gap_within_4fold": gw_ci,
                    "gap_within_4fold_rst": gwr_ci,
                    "gap_within_d2c": gtr_ci,
                    "gap_within_d2c_rst": gtrr_ci,
                    "label_within_4fold": locate_first_label(fam, said_m, sr_m, hw_m, gw_ci["ci975"][0], gwr_ci["ci975"][0]),
                    "label_within_d2c": locate_first_label(fam, said_m, sr_m, htr_m, gtr_ci["ci975"][0], gtrr_ci["ci975"][0]),
                }

                # Item 4 (~10:20 PT): LATE LOSS ACROSS SIZES — pick l_start in [0.70, 0.85] depth on census_disc!
                disc_accs_win = [(s, float((pk_d_all[s] == ans_td).mean())) for s in start_cands]
                l_start_ll, disc_best_acc = max(disc_accs_win, key=lambda x: (x[1], -x[0]))
                ll_sub = fr_mod.summarize_late_loss_slice(pk_c_all[l_start_ll:], ans_tc, cmp_tc, start_state=l_start_ll)
                ll_sub["selected_on_disc_acc"] = round(disc_best_acc, 5)
                ll_sub["selected_rel_depth"] = round(l_start_ll / float(n_l), 5)
                ll_sub["cand_states_070_085"] = start_cands
                m_ll[fam][fm] = ll_sub

        # Summarize Item 1 medians for this model
        c_rels = [v["cross_pool_rel"] for v in m_rd["by_family"].values() if v["cross_pool_rel"] is not None]
        hw_rels = [v["cross_pool_hw_rel"] for v in m_rd["by_family"].values() if v["cross_pool_hw_rel"] is not None]
        tt_rels = [v["tok_type_rel_pool"] for v in m_rd["by_family"].values() if v["tok_type_rel_pool"] is not None]
        tt_rels_cross_only = [
            v["tok_type_rel_pool"] for v in m_rd["by_family"].values()
            if v["cross_pool_rel"] is not None and v["tok_type_rel_pool"] is not None
        ]
        paired_gaps = [
            round(v["cross_pool_rel"] - v["tok_type_rel_pool"], 5)
            for v in m_rd["by_family"].values()
            if v["cross_pool_rel"] is not None and v["tok_type_rel_pool"] is not None
        ]
        b2a_rels = [v["cross_B2A_rel"] for v in m_rd["by_family"].values() if v["cross_B2A_rel"] is not None]
        a2b_rels = [v["cross_A2B_rel"] for v in m_rd["by_family"].values() if v["cross_A2B_rel"] is not None]
        med_held = float(np.median(c_rels)) if c_rels else None
        med_tt = float(np.median(tt_rels)) if tt_rels else None
        med_tt_co = float(np.median(tt_rels_cross_only)) if tt_rels_cross_only else None
        m_rd["summary"] = {
            "n_cross_pool_ge_050": len(c_rels),
            "median_cross_pool_rel": round(med_held, 5) if med_held is not None else None,
            "median_cross_hw_rel": round(float(np.median(hw_rels)), 5) if hw_rels else None,
            "n_B2A_ge_050": len(b2a_rels),
            "median_B2A_rel": round(float(np.median(b2a_rels)), 5) if b2a_rels else None,
            "n_A2B_ge_050": len(a2b_rels),
            "median_A2B_rel": round(float(np.median(a2b_rels)), 5) if a2b_rels else None,
            "n_tok_type_ge_050": len(tt_rels),
            "median_tok_type_rel_all": round(med_tt, 5) if med_tt is not None else None,
            "median_tok_type_rel_on_crossing": round(med_tt_co, 5) if med_tt_co is not None else None,
            "held_minus_tok_type_median_all": round(med_held - med_tt, 5) if (med_held is not None and med_tt is not None) else None,
            "held_minus_tok_type_median_crossing": round(med_held - med_tt_co, 5) if (med_held is not None and med_tt_co is not None) else None,
            "median_paired_gap_held_minus_type": round(float(np.median(paired_gaps)), 5) if paired_gaps else None,
        }
        item1_readable_depth["by_model"][mk] = m_rd
        item2a_perform_locate[mk] = m_2a
        item4_late_loss_sizes[mk] = m_ll

        del ex_disc, ex_conf, ex_scope, H_disc, H_conf, clg_disc, clg_conf
        gc.collect()
        print(
            f"  [{mk}] CPU probes done in {time.time()-tc_cpu:.1f}s (total {time.time()-tm:.1f}s) | "
            f"held_med={m_rd['summary']['median_cross_pool_rel']} ({len(c_rels)}/12) "
            f"tok_type_med={m_rd['summary']['median_tok_type_rel_all']} ({len(tt_rels)}/12) "
            f"gap={m_rd['summary']['held_minus_tok_type_median_all']}",
            flush=True,
        )

    # =========================================================================
    # HEADLINE READINGS
    # =========================================================================
    # Item 1 (~10:50 PT)
    # Also attach the exact 034b9d9 / b1f0ca1 note medians (0.750 / 0.714 / 0.667 / 0.714 / 0.714) for side-by-side comparison
    note_meds = {"qwen06b": 0.75, "qwen17b": 20.0 / 28.0, "qwen8b": 24.0 / 36.0, "gemma_e2b": 25.0 / 35.0, "gemma_e4b": 30.0 / 42.0}
    held_meds_5 = [item1_readable_depth["by_model"][ms["key"]]["summary"]["median_cross_pool_rel"] for ms in ALL_5_MODELS]
    tt_meds_5 = [item1_readable_depth["by_model"][ms["key"]]["summary"]["median_tok_type_rel_all"] for ms in ALL_5_MODELS]
    gaps_recomp = [h - t for h, t in zip(held_meds_5, tt_meds_5)]
    gaps_vs_note = [note_meds[ms["key"]] - item1_readable_depth["by_model"][ms["key"]]["summary"]["median_tok_type_rel_all"] for ms in ALL_5_MODELS]
    rd_consistent = (max(held_meds_5) - min(held_meds_5)) <= 0.10
    depth_specific = all(g >= 0.10 for g in gaps_recomp)
    depth_specific_vs_note = all(g >= 0.10 for g in gaps_vs_note)
    item1_readable_depth["headline"] = {
        "consistency_reading": "READABLE_DEPTH_CONSISTENT" if rd_consistent else "READABLE_DEPTH_SPREAD",
        "spread_cross_pool_rel": round(max(held_meds_5) - min(held_meds_5), 5),
        "specificity_reading": "DEPTH_IS_SPECIFIC" if depth_specific else "DEPTH_IS_GENERIC",
        "specificity_reading_vs_note_meds": "DEPTH_IS_SPECIFIC" if depth_specific_vs_note else "DEPTH_IS_GENERIC",
        "recomputed_held_medians": {ms["key"]: round(h, 5) for ms, h in zip(ALL_5_MODELS, held_meds_5)},
        "tok_type_medians_all": {ms["key"]: round(t, 5) for ms, t in zip(ALL_5_MODELS, tt_meds_5)},
        "gaps_held_minus_type": {ms["key"]: round(g, 5) for ms, g in zip(ALL_5_MODELS, gaps_recomp)},
        "gaps_note_held_minus_type": {ms["key"]: round(g, 5) for ms, g in zip(ALL_5_MODELS, gaps_vs_note)},
    }

    # Item 4 (~09:55 PT) HOME_IS_SPECIFIC & CROSS_FAMILY_HOME
    qwen_spec_checks = {}
    for qk in ("qwen06b", "qwen17b", "qwen8b"):
        hr = item4_home_null_2ndfam["by_model"][qk]
        s_eth = hr["either_val_ge_050"]["share_in_home_window"]
        n_cp = hr["ctrl_prev_tok_ge_050"]["n_heads_ge_thr"]
        in_cp = hr["ctrl_prev_tok_ge_050"]["n_in_home_window"]
        n_cf = hr["ctrl_first_tok_ge_050"]["n_heads_ge_thr"]
        in_cf = hr["ctrl_first_tok_ge_050"]["n_in_home_window"]
        s_cp = hr["ctrl_prev_tok_ge_050"]["share_in_home_window"]
        s_cf = hr["ctrl_first_tok_ge_050"]["share_in_home_window"]
        s_pool = (in_cp + in_cf) / float(n_cp + n_cf) if (n_cp + n_cf) > 0 else 0.0
        ok_prev = (s_eth is not None) and (s_cp is None or s_cp == 0.0 or s_eth >= 2.0 * s_cp)
        ok_first = (s_eth is not None) and (s_cf is None or s_cf == 0.0 or s_eth >= 2.0 * s_cf)
        ok_pool = (s_eth is not None) and (s_pool == 0.0 or s_eth >= 2.0 * s_pool)
        qwen_spec_checks[qk] = {
            "either_share": s_eth, "either_n": hr["either_val_ge_050"]["n_heads_ge_thr"],
            "prev_share": s_cp, "prev_n": n_cp,
            "first_share": s_cf, "first_n": n_cf,
            "pooled_ctrl_share": round(s_pool, 5),
            "ge_2x_prev": ok_prev, "ge_2x_first": ok_first, "ge_2x_pooled": ok_pool,
        }
    home_spec = all(qwen_spec_checks[k]["ge_2x_pooled"] and qwen_spec_checks[k]["ge_2x_prev"] and qwen_spec_checks[k]["ge_2x_first"] for k in ("qwen06b", "qwen17b", "qwen8b"))
    e2_m = item4_home_null_2ndfam["by_model"]["gemma_e2b"]["either_val_ge_050"]["mean_rel_l_div_Lm1"]
    e4_m = item4_home_null_2ndfam["by_model"]["gemma_e4b"]["either_val_ge_050"]["mean_rel_l_div_Lm1"]
    cf_home = (e2_m is not None and abs(e2_m - 0.74) <= 0.10) and (e4_m is not None and abs(e4_m - 0.74) <= 0.10)
    item4_home_null_2ndfam["headline"] = {
        "specificity_reading": "HOME_IS_SPECIFIC" if home_spec else "HOME_NOT_SPECIFIC",
        "cross_family_reading": "CROSS_FAMILY_HOME" if cf_home else "NOT_CROSS_FAMILY_HOME",
        "gemma_e2b_mean_rel_Lm1": e2_m,
        "gemma_e4b_mean_rel_Lm1": e4_m,
        "qwen_checks": qwen_spec_checks,
    }

    # Print crisp summaries
    print("\n==================== SUMMARY: ITEM 1 (READABLE DEPTH + TOKEN TYPE) ====================", flush=True)
    print(json.dumps(item1_readable_depth["headline"], indent=2), flush=True)
    print("\n==================== SUMMARY: ITEM 2b (REPAIRED 0.6B SAYS, census_conf) ====================", flush=True)
    for fam in ITEM_2B_FAMS:
        for fm in ("A", "B"):
            u = item2b_repaired_says["untouched"][fam][fm]
            tm3 = item2b_repaired_says["paired_3seed_summaries"]["TASK_mean3"][fam][fm]
            s2r = item2b_repaired_says["S2_L19_KV2_s101"][fam][fm]
            aimr = item2b_repaired_says["AIM_s101"][fam][fm]
            cm3 = item2b_repaired_says["paired_3seed_summaries"]["CONTROL_mean3"][fam][fm]
            print(
                f"  {fam:18s} {fm} | unt said={u['said_any_token']:.3f} comp={u['comp_any_token']:.3f} "
                f"| TASK3 said={tm3['mean_said_any']:.3f} comp={tm3['mean_comp_any']:.3f} (rst {tm3['mean_said_rst']:.3f}/{tm3['mean_comp_rst']:.3f}) "
                f"| S2 {s2r['said_any_token']:.3f}/{s2r['comp_any_token']:.3f} | AIM {aimr['said_any_token']:.3f}/{aimr['comp_any_token']:.3f} "
                f"| CTRL3 {cm3['mean_said_any']:.3f}/{cm3['mean_comp_any']:.3f}",
                flush=True,
            )
    print("\n==================== SUMMARY: ITEM 2c (SCOPE V1 vs V2, seed=20261270) ====================", flush=True)
    for mtag in (
        "qwen06b_untouched", "qwen06b_TASK_mean3", "qwen06b_AIM_s101", "qwen06b_S2_L19_KV2_s101", "qwen06b_CONTROL_mean3",
        "qwen17b_untouched", "qwen8b_untouched", "gemma_e2b_untouched", "gemma_e4b_untouched",
    ):
        bf = item2c_scope["by_model"][mtag]["by_form"]
        if "V1" in bf["A"]:
            print(f"  {mtag:24s} | A: V1={bf['A']['V1']['said_any_token']:.3f} V2={bf['A']['V2']['said_any_token']:.3f} [{bf['A']['label_any_token']}] | B: V1={bf['B']['V1']['said_any_token']:.3f} V2={bf['B']['V2']['said_any_token']:.3f} [{bf['B']['label_any_token']}]", flush=True)
        else:
            print(f"  {mtag:24s} | A: V1={bf['A']['V1_mean_any']:.3f} V2={bf['A']['V2_mean_any']:.3f} [{bf['A']['label_any_token']}] | B: V1={bf['B']['V1_mean_any']:.3f} V2={bf['B']['V2_mean_any']:.3f} [{bf['B']['label_any_token']}]", flush=True)
    print("\n==================== SUMMARY: ITEM 2d (8B TEACHER AIM ON GUARDS) ====================", flush=True)
    print(f"  READING: [{item2d_teacher_aim_guards['headline_reading']}] | dual_A={len(item2d_teacher_aim_guards['dual_heads_ge_050_2a_and_V1_A'])} dual_B={len(item2d_teacher_aim_guards['dual_heads_ge_050_2a_and_V1_B'])}", flush=True)
    for sk in ("V1_A", "V1_B", "V2_A", "V2_B"):
        sr = item2d_teacher_aim_guards["scope_on_correct"][sk]
        print(f"  scope {sk}: n_ok={sr['n_correct_8b_any']}/160 ({sr['acc_8b_any']:.3f}) | mean9 outer={sr['mean_newest_9_outer']:.3f} inner={sr['mean_newest_9_inner']:.3f}", flush=True)
    for ck in ("A", "B", "A2_assert"):
        cr = item2d_teacher_aim_guards["compute_inc_on_correct"][ck]
        print(f"  c_inc {ck:9s}: n_ok={cr['n_correct_8b_any']}/160 ({cr['acc_8b_any']:.3f}) | mean9 init_x={cr['mean_newest_9_init_x']:.3f} inc_tot={cr['mean_newest_9_inc_total']:.3f}", flush=True)
    print("\n==================== SUMMARY: ITEM 4 (HOME NULL & 2ND FAMILY) ====================", flush=True)
    print(json.dumps(item4_home_null_2ndfam["headline"], indent=2), flush=True)
    print("  1.7B top-6 by py_nr_either:", [(x["layer"], x["head"], x["kv_group"], x["py_nr_either"], x["py_nr_latest"], x["all1280_either"]) for x in qwen17b_chooser_ranking["top12_by_py_nr_either"][:6]], flush=True)
    print("  1.7B top-6 by all1280_either:", [(x["layer"], x["head"], x["kv_group"], x["all1280_either"], x["all1280_latest"], x["py_nr_either"]) for x in qwen17b_chooser_ranking["top12_by_all1280_either"][:6]], flush=True)
    print("\n==================== SUMMARY: LATE LOSS ACROSS SIZES (LATE_LOSS cells) ====================", flush=True)
    for mk in ("qwen06b", "qwen17b", "qwen8b", "gemma_e2b", "gemma_e4b"):
        hits_ll = []
        for fam in gc_mod.FAMILIES_12:
            for fm in ("A", "B"):
                rll = item4_late_loss_sizes[mk][fam][fm]
                if rll["reading"] == "LATE_LOSS":
                    hits_ll.append(f"{fam}/{fm}(L{rll['start_state']}:{rll['acc_start']:.2f}->{rll['acc_end']:.2f},RW={rll['shares']['RW_lost_late']:.2f})")
        print(f"  {mk:10s}: {len(hits_ll)} LATE_LOSS -> {hits_ll}", flush=True)

    rep = {
        "status": "OK",
        "authority_ref": "AUTHOR'S NOTES 2026-12-06 ~09:45 PT (2a-2d), ~09:55 PT (Item 4), ~10:20 PT (Item 4), ~10:50 PT (Item 1 control), ~11:00 PT (Item 9 queue)",
        "zero_text_stored": True,
        "no_gemma_head_patching_run": True,
        "script_sha256": sha256_file(Path(__file__)),
        "dataset_shas": {
            "census_disc_20261247": sha_disc,
            "census_conf_20261248": sha_conf,
            "scope_v1_v2_20261270": sha_scope,
            "screen_2a_py_nr_20261245": sha_s2_py_nr,
        },
        "registered_predictions": {
            "2b_var_shadowing_inner_ge_095": True,
            "2b_compute_inc_A_initx_gt_0744": True,
            "2c_06b_py_FIRST_RULE": True,
            "2c_repaired_06b_NEWEST_RULE": True,
            "2c_8b_TRACKS_SCOPE": True,
        },
        "item1_readable_depth_and_tok_type_control": item1_readable_depth,
        "item2a_perform_locate_5models": item2a_perform_locate,
        "item2b_what_repaired_06b_says": item2b_repaired_says,
        "item2c_position_controlled_scope": item2c_scope,
        "item2d_teacher_aim_on_guards_8b": item2d_teacher_aim_guards,
        "item4_home_across_sizes_null_and_gemma4": item4_home_null_2ndfam,
        "qwen17b_chooser_head_ranking_for_repair": qwen17b_chooser_ranking,
        "item4_late_loss_across_sizes": item4_late_loss_sizes,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={sha256_file(out_p)[:12]}) in {rep['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--delta-dir", default="")
    ap.add_argument("--v4-dir", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test(args)
    else:
        for k in ("hf_hub_dir", "delta_dir", "v4_dir", "out_json"):
            assert getattr(args, k), f"Missing --{k.replace('_', '-')}"
        mode_run(args)


if __name__ == "__main__":
    main()
