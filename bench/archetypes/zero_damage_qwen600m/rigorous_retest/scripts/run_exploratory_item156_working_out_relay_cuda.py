#!/usr/bin/env python3
"""
Exploratory Item 156 (Working-Out Transplant Step 2, 2026-11-30 22:57 PT) — Live Candidate-Token Working-Out Relay
on Base Models (+ Referee Addition 2f: One Chat Row `gemma-4-31B-it -> gemma-4-E4B-it` in Raw Format, Exception 6a).

STATUS: EXPLORATORY_UNREGISTERED (Guess to test; NO training; pre-committed BEFORE running; zero ARN text stored
in repo/JSON/logs; stdout emits allow-listed `[ITEM156 ...]` lines only).
ATTRIBUTION: Uses whitened Procrustes & multi-layer band relay inspired by "Plato's Imprint" (Vernij, Divergent Labs,
MIT licence, github.com/divergentlabsxyz/platos-imprint), cited beside Items 71, 135, 140, 141.

IRON RULE:
  - Patches/relays ONLY at candidate (option-block) tokens inside each model's comparison window (verified by assert).
  - NEVER touches tail tokens (`Answer: Option`) or final position.
  - Fits layer maps ONLY on separate fit ARN items; evaluates ONLY on strictly 3-story-disjoint held-out ARN items
    (zero query/first_choice/second_choice story overlap with any fit item, verified by assert).

Exact Specification (Steps 2a-2f):
  - Donor: `gemma4_31b_base` (`google/gemma-4-31B`, base) -> Recipients: `gemma4_e4b_base` first (same tokenizer),
    then `qwen3_06b_base`, `qwen35_9b_base`, optional `llama31_8b_base` (char-offset word-end alignment).
    Plus Referee 2f chat row (Exception 6a): `gemma4_31b` (`gemma-4-31B-it`) -> `gemma4_e4b` (`gemma-4-E4B-it`) raw.
  - Maps: `plain_rotation` (Procrustes) and `whitened_procrustes` (`alpha=0.5, gamma=0.02`).
  - Band variants: `K in {1, 4, 8, full_window}` contiguous layers covering comparison window;
    `depth_matched` (donor window -> recipient window) and `late_to_band` (donor late 60-75% -> recipient window).
  - Controls: `untouched`, `self_relay` (ceiling), `diff_ref_donor` (donor run with different reference passage,
    same candidates & order — must hurt), `shuffled_donor` (item-permuted donor).
  - Measures: held-out ARN accuracy by all 4 partitions, total, surface slope, 2x2 `(untouched R/W) x (donor R/W)`
    recipient-correctness table, 10k paired item-bootstrap 95% CIs, and locked reading rule 2e.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np
import torch
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import run_exploratory_item150_anchor_swap_comparison_stage_cuda as I150

PARTITIONS = ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def build_strict_3story_disjoint_arn_split(rows: list[dict], target_fit_frac: float = 0.25) -> tuple[np.ndarray, np.ndarray, dict]:
    """Deterministic fit / held-out ARN split where NONE of the three stories (`query_narrative`, `first_choice`,
    `second_choice`) of any held-out item appears anywhere in any fit item (verified by assert)."""
    N = len(rows)
    assert N == 1095
    by_prov = {}
    for i, r in enumerate(rows):
        pv = r["proverb"].strip().lower()
        by_prov.setdefault(pv, []).append(i)
    # Deterministic proverb ordering sorted by hash so all partitions are balanced across fit & test
    provs = sorted(by_prov.keys(), key=lambda p: hashlib.sha256(f"strict3story|{p}".encode()).hexdigest())
    k_fit = max(1, int(round(len(provs) * target_fit_frac)))
    fit_idx = sorted(i for p in provs[:k_fit] for i in by_prov[p])
    fit_stories = set()
    for i in fit_idx:
        for col in ("query", "analogy", "distractor"):
            fit_stories.add(rows[i][col].strip().lower())

    test_idx = []
    for p in provs[k_fit:]:
        for i in by_prov[p]:
            if all(rows[i][col].strip().lower() not in fit_stories for col in ("query", "analogy", "distractor")):
                test_idx.append(i)
    test_idx.sort()

    # Hard verification of strict 3-story disjointness
    test_stories = {rows[i][col].strip().lower() for i in test_idx for col in ("query", "analogy", "distractor")}
    assert len(fit_stories & test_stories) == 0, "3-story leakage detected!"
    fit_provs = {rows[i]["proverb"].strip().lower() for i in fit_idx}
    test_provs = {rows[i]["proverb"].strip().lower() for i in test_idx}
    assert len(fit_provs & test_provs) == 0, "Proverb leakage detected!"

    part_fit = {p: sum(1 for i in fit_idx if rows[i]["category"] == p) for p in PARTITIONS}
    part_test = {p: sum(1 for i in test_idx if rows[i]["category"] == p) for p in PARTITIONS}
    meta = {
        "rule": "strict_zero_3story_overlap_between_fit_and_test",
        "n_total": N,
        "n_fit": len(fit_idx),
        "n_test_strict_disjoint": len(test_idx),
        "n_dropped_cross_cut": N - len(fit_idx) - len(test_idx),
        "fit_by_partition": part_fit,
        "test_by_partition": part_test,
        "zero_3story_overlap_verified": True,
        "split_sha256": hashlib.sha256(
            (",".join(map(str, fit_idx)) + "|" + ",".join(map(str, test_idx))).encode()
        ).hexdigest(),
    }
    return np.array(fit_idx, dtype=np.int32), np.array(test_idx, dtype=np.int32), meta


def _fit_plain_rotation(X: np.ndarray, Y: np.ndarray, chunk: int = 8192) -> dict:
    """Centered orthogonal Procrustes with scalar norm match (X: [n, dx], Y: [n, dy]), chunked for low RAM."""
    N, dx = X.shape
    dy = Y.shape[1]
    sx = np.zeros(dx, dtype=np.float64)
    sy = np.zeros(dy, dtype=np.float64)
    for i in range(0, N, chunk):
        sx += X[i : i + chunk].astype(np.float64).sum(axis=0)
        sy += Y[i : i + chunk].astype(np.float64).sum(axis=0)
    mu_x = sx / float(N)
    mu_y = sy / float(N)
    M = np.zeros((dx, dy), dtype=np.float64)
    denom = 0.0
    for i in range(0, N, chunk):
        xc = X[i : i + chunk].astype(np.float64) - mu_x[None, :]
        yc = Y[i : i + chunk].astype(np.float64) - mu_y[None, :]
        M += xc.T @ yc
        denom += float(np.sum(xc * xc))
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt  # [dx, dy] orthonormal columns/rows
    scale = float(np.sum(S) / max(1e-12, denom))
    return {"kind": "plain_rotation", "mu_x": mu_x.astype(np.float32), "mu_y": mu_y.astype(np.float32), "W": (scale * R).astype(np.float32)}


def _fit_whitened_procrustes(X: np.ndarray, Y: np.ndarray, alpha: float = 0.5, gamma: float = 0.02, chunk: int = 8192) -> dict:
    """Plato's Imprint whitened Procrustes (`alpha=0.5, gamma=0.02`):
       Z_x = (X - mu_x) C_x^{-alpha}, Z_y = (Y - mu_y) C_y^{-alpha};
       R = argmax_R <Z_x R, Z_y>; W = C_x^{-alpha} R C_y^{+alpha}.
       Computed via chunked covariance + eigh (algebraically identical to full-matrix SVD, <2e-14 diff, ~0.6 GB peak RAM)."""
    N, dx = X.shape
    dy = Y.shape[1]
    sx = np.zeros(dx, dtype=np.float64)
    sy = np.zeros(dy, dtype=np.float64)
    for i in range(0, N, chunk):
        sx += X[i : i + chunk].astype(np.float64).sum(axis=0)
        sy += Y[i : i + chunk].astype(np.float64).sum(axis=0)
    mu_x = sx / float(N)
    mu_y = sy / float(N)

    Cx = np.zeros((dx, dx), dtype=np.float64)
    Cy = np.zeros((dy, dy), dtype=np.float64)
    Mxy = np.zeros((dx, dy), dtype=np.float64)
    for i in range(0, N, chunk):
        xc = X[i : i + chunk].astype(np.float64) - mu_x[None, :]
        yc = Y[i : i + chunk].astype(np.float64) - mu_y[None, :]
        Cx += xc.T @ xc
        Cy += yc.T @ yc
        Mxy += xc.T @ yc
    denom = float(max(1, N - 1))
    Cx /= denom
    Cy /= denom

    def _mat_pows(C: np.ndarray, p_neg: float, p_pos: float, n_rows: int):
        lam, V = np.linalg.eigh(C)
        lam = np.maximum(lam, 0.0)
        k_eff = min(n_rows, C.shape[0])
        tr_mean = float(np.sum(lam) / max(1, k_eff))
        reg = gamma * max(1e-8, tr_mean)
        lam_sh = (1.0 - gamma) * lam + reg
        C_neg = (V * (lam_sh ** p_neg)[None, :]) @ V.T
        C_pos = (V * (lam_sh ** p_pos)[None, :]) @ V.T
        return C_neg, C_pos

    Cx_neg, _ = _mat_pows(Cx, -alpha, alpha, N)
    Cy_neg, Cy_pos = _mat_pows(Cy, -alpha, alpha, N)
    U, _, Vt_r = np.linalg.svd(Cx_neg @ Mxy @ Cy_neg, full_matrices=False)
    R = U @ Vt_r  # [dx, dy]
    W = Cx_neg @ R @ Cy_pos
    return {"kind": "whitened_procrustes", "alpha": alpha, "gamma": gamma, "mu_x": mu_x.astype(np.float32), "mu_y": mu_y.astype(np.float32), "W": W.astype(np.float32)}


def _apply_map(X: np.ndarray, m: dict) -> np.ndarray:
    return ((X.astype(np.float32) - m["mu_x"][None, :]) @ m["W"] + m["mu_y"][None, :]).astype(np.float32)


def _paired_boot_diff_ci(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": int(n),
        "obs": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
    }


def _select_band_layers(win_lo: int, win_hi: int, K: int, n_layers: int) -> list[int]:
    """Select K contiguous layers centered inside [win_lo, win_hi] (or full window if K <= 0)."""
    full = list(range(max(0, win_lo), min(n_layers - 1, win_hi) + 1))
    if K <= 0 or K >= len(full):
        return full
    mid = (full[0] + full[-1]) // 2
    st = max(0, min(n_layers - K, mid - K // 2))
    return list(range(st, st + K))


def _load_window_from_item150(item150_json: Path | None, mkey: str, n_layers: int) -> tuple[int, int, str]:
    if item150_json is not None and item150_json.exists():
        d = json.loads(item150_json.read_text(encoding="utf-8"))
        models_d = d.get("models", {})
        lookup_key = mkey if mkey in models_d else (f"{mkey}_base" if f"{mkey}_base" in models_d else None)
        m = models_d.get(lookup_key) if lookup_key else None
        if m:
            r5 = m.get("native", {}).get("reading_5e") if isinstance(m.get("native"), dict) else None
            if isinstance(r5, dict) and "comparison_window_layers" in r5:
                lo, hi = int(r5["comparison_window_layers"][0]), int(r5["comparison_window_layers"][1])
                if lookup_key != mkey:
                    src = "item150_base_pair_window"
                else:
                    src = "item150_localized" if bool(r5.get("clear_rise")) else "item150_fallback_20_50pct"
                return lo, hi, src
            w = m.get("recommended_comparison_window", {})
            lo = int(w.get("layer_start", max(1, int(round(0.20 * (n_layers - 1))))))
            hi = int(w.get("layer_end", min(n_layers - 2, int(round(0.50 * (n_layers - 1))))))
            src = "item150_localized" if m.get("clear_rise") else "item150_fallback_20_50pct"
            return lo, hi, src
    return max(1, int(round(0.20 * (n_layers - 1)))), min(n_layers - 2, int(round(0.50 * (n_layers - 1)))), "default_fallback_20_50pct"


def _prepare_prompt_and_option_positions(tok, prompt_text: str, opt_char_start: int, opt_char_end: int, exact_all_opt_tokens: bool, nl_prefix: bool) -> tuple[list[int], list[int]]:
    """Encode prompt with native BOS (+ optional newline prefix) and return (ids, candidate_token_indices).
    If `exact_all_opt_tokens=True` (same tokenizer), returns EVERY token inside the option block;
    otherwise returns deterministic word-end tokens inside the option block via char offsets."""
    txt = ("\n" + prompt_text) if nl_prefix else prompt_text
    shift_c = 1 if nl_prefix else 0
    c_start = opt_char_start + shift_c
    c_end = opt_char_end + shift_c
    native_bos, bos_id, _, _, _ = PB._detect_native_bos_85(tok)
    enc = tok(txt, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(x) for x in enc["input_ids"]]
    offs = list(enc["offset_mapping"])
    t_shift = 0
    if native_bos and bos_id is not None:
        ids = [int(bos_id)] + ids
        t_shift = 1

    # Tail starts right after opt_char_end; NEVER include any token >= tail_start or final token!
    tail_first_tok = len(ids) - 1
    cand_toks = []
    for ti, (cs, ce) in enumerate(offs):
        if cs >= c_end:
            tail_first_tok = min(tail_first_tok, ti + t_shift)
        elif ce > c_start and ce <= c_end:
            cand_toks.append((ti + t_shift, cs, ce))

    if exact_all_opt_tokens:
        pos = [t for t, _, _ in cand_toks]
    else:
        # Word-end tokens inside [c_start, c_end]
        pos = []
        for idx_k, (t, cs, ce) in enumerate(cand_toks):
            nxt_ch = txt[ce] if ce < len(txt) else " "
            if (not nxt_ch.isalnum()) or (idx_k == len(cand_toks) - 1):
                pos.append(t)
    # IRON RULE HARD ASSERT: strictly inside option block, NEVER tail or final position!
    assert len(pos) >= 2, f"Too few candidate positions ({len(pos)})"
    assert max(pos) < tail_first_tok and max(pos) < len(ids) - 1, "IRON RULE VIOLATION: tail or final token touched!"
    return ids, pos


def _make_prompt_with_spans(anchor: str, cand_a: str, cand_b: str) -> tuple[str, int, int]:
    prefix = (
        "Read the reference passage and the two candidate passages below. "
        "Which candidate shares the same underlying structure or pattern as the reference passage, "
        "Option A or Option B?\n\n"
        f"Reference: {anchor}\n\n"
    )
    opt_block = f"Option A: {cand_a}\n\nOption B: {cand_b}"
    tail = "\n\nAnswer: Option"
    return prefix + opt_block + tail, len(prefix), len(prefix) + len(opt_block)


@torch.no_grad()
def _capture_candidate_states_and_score(model, layers, tok_A: int, tok_B: int, prompts: list[tuple[list[int], list[int]]], needed_layers: list[int], dev) -> tuple[dict[int, list[np.ndarray]], np.ndarray]:
    """Run B=1 exact forward passes (zero padding bleed!) capturing fp16 states ONLY at candidate token positions
    plus A-minus-B logit diffs at final position."""
    model.eval()
    uniq_l = sorted(set(needed_layers))
    out_states = {li: [] for li in uniq_l}
    diffs = np.empty(len(prompts), dtype=np.float64)
    cap = {}
    hooks = [
        layers[li].register_forward_hook(lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach()))
        for li in uniq_l
    ]
    try:
        for pi, (ids, pos) in enumerate(prompts):
            cap.clear()
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
            diffs[pi] = float(lg[tok_A].item() - lg[tok_B].item())
            pos_t = torch.tensor(pos, dtype=torch.long, device=dev)
            for li in uniq_l:
                out_states[li].append(cap[li][0, pos_t, :].to(torch.float16).cpu().numpy())
            cap.clear()
            del inp
    finally:
        for hk in hooks:
            hk.remove()
    return out_states, diffs


@torch.no_grad()
def _run_relayed_eval(model, layers, tok_A: int, tok_B: int, prompts: list[tuple[list[int], list[int]]],
                      rec_layers: list[int], repl_by_layer: dict[int, list[np.ndarray]], dev) -> np.ndarray:
    """Run B=1 forward passes replacing recipient candidate-token states ONLY at `rec_layers` and `pos`."""
    model.eval()
    diffs = np.empty(len(prompts), dtype=np.float64)
    cur = {"pi": 0, "pos_t": None}

    def _make_hook(li: int):
        def _hook(_m, _i, out):
            pi = cur["pi"]
            pos_t = cur["pos_t"]
            arr = repl_by_layer[li][pi]
            if isinstance(out, tuple):
                h = out[0].clone()
                h[0, pos_t, :] = torch.from_numpy(arr).to(device=h.device, dtype=h.dtype)
                return (h,) + out[1:]
            h = out.clone()
            h[0, pos_t, :] = torch.from_numpy(arr).to(device=h.device, dtype=h.dtype)
            return h
        return _hook

    hooks = [layers[li].register_forward_hook(_make_hook(li)) for li in rec_layers]
    try:
        for pi, (ids, pos) in enumerate(prompts):
            cur["pi"] = pi
            cur["pos_t"] = torch.tensor(pos, dtype=torch.long, device=dev)
            assert int(cur["pos_t"].max().item()) < len(ids) - 1, "IRON RULE VIOLATION in hook!"
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
            diffs[pi] = float(lg[tok_A].item() - lg[tok_B].item())
            del inp
    finally:
        for hk in hooks:
            hk.remove()
    return diffs


def _score_pair_margins(diffs_ab_ba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ab = diffs_ab_ba[0::2]
    ba = diffs_ab_ba[1::2]
    margins = 0.5 * (ab - ba)
    hits = (margins > 0.0).astype(np.float64)
    return margins, hits


def _summarize_condition(hits: np.ndarray, cats: np.ndarray, base_hits: np.ndarray, donor_hits: np.ndarray,
                         diff_ref_hits: np.ndarray | None, shuf_hits: np.ndarray | None, tag: str) -> dict:
    masks = {p: (cats == p) for p in PARTITIONS}
    out = {
        "by_partition": {p: round(float(hits[masks[p]].mean()), 5) for p in PARTITIONS},
        "total": round(float(hits.mean()), 5),
        "surface_slope": round(float(hits[masks["near_vs_far"]].mean() - hits[masks["far_vs_near"]].mean()), 5),
        "vs_untouched": {
            p: _paired_boot_diff_ci(hits[masks[p]], base_hits[masks[p]], _det_seed(f"156|{tag}|u|{p}")) for p in PARTITIONS
        },
        "vs_untouched_total": _paired_boot_diff_ci(hits, base_hits, _det_seed(f"156|{tag}|u|tot")),
    }
    if diff_ref_hits is not None:
        out["vs_diff_ref_donor"] = {
            p: _paired_boot_diff_ci(hits[masks[p]], diff_ref_hits[masks[p]], _det_seed(f"156|{tag}|dr|{p}")) for p in PARTITIONS
        }
        out["vs_diff_ref_donor_total"] = _paired_boot_diff_ci(hits, diff_ref_hits, _det_seed(f"156|{tag}|dr|tot"))
    if shuf_hits is not None:
        out["vs_shuffled_donor"] = {
            p: _paired_boot_diff_ci(hits[masks[p]], shuf_hits[masks[p]], _det_seed(f"156|{tag}|sh|{p}")) for p in PARTITIONS
        }
        out["vs_shuffled_donor_total"] = _paired_boot_diff_ci(hits, shuf_hits, _det_seed(f"156|{tag}|sh|tot"))

    # 2x2 breakdown: (untouched right/wrong) x (donor right/wrong) -> recipient end correctness
    grid = {}
    for ur, ul in ((1, "untouched_right"), (0, "untouched_wrong")):
        for dr, dl in ((1, "donor_right"), (0, "donor_wrong")):
            m = (base_hits == ur) & (donor_hits == dr)
            grid[f"{ul}__{dl}"] = {"n": int(m.sum()), "recipient_acc": (round(float(hits[m].mean()), 5) if m.sum() > 0 else None)}
    out["quadrant_2x2"] = grid

    # Reading rule 2e
    if diff_ref_hits is not None and shuf_hits is not None:
        ok = (
            out["vs_untouched"]["far_vs_near"]["sig_gt_0"]
            and out["vs_untouched"]["far_vs_far"]["sig_gt_0"]
            and out["vs_diff_ref_donor"]["far_vs_near"]["sig_gt_0"]
            and out["vs_diff_ref_donor"]["far_vs_far"]["sig_gt_0"]
            and out["vs_shuffled_donor"]["far_vs_near"]["sig_gt_0"]
            and out["vs_shuffled_donor"]["far_vs_far"]["sig_gt_0"]
        )
        out["reading_2e"] = "the recipient can use the donor's working-out" if ok else "no working-out relay gain shown"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", type=str, default="gemma4_31b_base")
    ap.add_argument("--recipient", type=str, default="gemma4_e4b_base")
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--item150-report-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--newline-prefix-recipient", action="store_true")
    ap.add_argument("--ks", type=str, default="1,4,8,0", help="0 means full_window")
    args = ap.parse_args()

    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    # Load verified ARN rows (1,095) and build strict 3-story-disjoint fit/test split
    rows_raw = []
    with args.arn_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            al = r["analogy_level"].strip().lower()
            ds = r["distractor_similarity"].strip().lower()
            cat = I150.CAT_MAP[(al, ds)]
            q = r["query_narrative"].strip()
            c1, c2 = r["first_choice"].strip(), r["second_choice"].strip()
            corr = int(str(r["correct_answer"]).strip())
            a_txt, d_txt = (c1, c2) if corr == 1 else (c2, c1)
            rows_raw.append({"proverb": r["proverb"].strip(), "category": cat, "query": q, "analogy": a_txt, "distractor": d_txt})
    assert len(rows_raw) == 1095
    fit_idx, test_idx, split_meta = build_strict_3story_disjoint_arn_split(rows_raw, target_fit_frac=0.25)
    print(
        f"[ITEM156] donor={args.donor} -> recipient={args.recipient} | strict 3-story split: fit={len(fit_idx)} test={len(test_idx)} (dropped={split_meta['n_dropped_cross_cut']})",
        flush=True,
    )

    same_tok = (args.donor.startswith("gemma4_") and args.recipient.startswith("gemma4_"))

    # Build deterministic different-reference donor prompts for test_idx (different proverb & query, same candidates & order)
    diff_ref_map = {}
    for pos_i, ti in enumerate(test_idx):
        p_cur = rows_raw[ti]["proverb"].lower()
        cand_j = test_idx[(pos_i + 1) % len(test_idx)]
        step = 1
        while rows_raw[cand_j]["proverb"].lower() == p_cur and step < len(test_idx):
            step += 1
            cand_j = test_idx[(pos_i + step) % len(test_idx)]
        diff_ref_map[int(ti)] = rows_raw[int(cand_j)]["query"]

    def _build_all_prompts_for_tok(tok, nl_pref: bool):
        fit_p, test_p, diffref_p = [], [], []
        for idx_list, bucket, use_diff_ref in ((fit_idx, fit_p, False), (test_idx, test_p, False), (test_idx, diffref_p, True)):
            for i in idx_list:
                r = rows_raw[int(i)]
                anc = diff_ref_map[int(i)] if use_diff_ref else r["query"]
                for ca, cb in ((r["analogy"], r["distractor"]), (r["distractor"], r["analogy"])):
                    ptxt, cs, ce = _make_prompt_with_spans(anc, ca, cb)
                    bucket.append(_prepare_prompt_and_option_positions(tok, ptxt, cs, ce, exact_all_opt_tokens=same_tok, nl_prefix=nl_pref))
        return fit_p, test_p, diffref_p

    # ---- STAGE 1: LOAD DONOR, CAPTURE CANDIDATE STATES AT NEEDED LAYERS, UNLOAD ----
    d_repo = PB.MODEL_REGISTRY[args.donor]
    r_repo = PB.MODEL_REGISTRY[args.recipient]
    print(f"[ITEM156] loading donor {args.donor} ({d_repo})...", flush=True)
    d_model, d_tok, d_rev = PB._load_model_bf16(d_repo, hf_token=hf_token)
    d_dev = next(d_model.parameters()).device
    d_layers, _ = PB._find_decoder_layers_and_embed(d_model)
    d_nl = len(d_layers)
    d_A = d_tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    d_B = d_tok.encode("Answer: Option B", add_special_tokens=False)[-1]

    d_win_lo, d_win_hi, d_win_src = _load_window_from_item150(args.item150_report_json, args.donor, d_nl)
    d_late_lo = int(round(0.60 * (d_nl - 1)))
    d_late_hi = int(round(0.75 * (d_nl - 1)))
    d_needed = sorted(set(list(range(d_win_lo, d_win_hi + 1)) + list(range(d_late_lo, d_late_hi + 1))))

    d_fit_p, d_test_p, d_diffref_p = _build_all_prompts_for_tok(d_tok, nl_pref=False)
    d_fit_st, _ = _capture_candidate_states_and_score(d_model, d_layers, d_A, d_B, d_fit_p, d_needed, d_dev)
    d_test_st, d_test_diffs = _capture_candidate_states_and_score(d_model, d_layers, d_A, d_B, d_test_p, d_needed, d_dev)
    d_dr_st, _ = _capture_candidate_states_and_score(d_model, d_layers, d_A, d_B, d_diffref_p, d_needed, d_dev)
    _, donor_test_hits = _score_pair_margins(d_test_diffs)
    test_cats = np.array([rows_raw[int(i)]["category"] for i in test_idx])
    print(f"[ITEM156] donor {args.donor} test_tot={donor_test_hits.mean():.4f} window=[L{d_win_lo}..L{d_win_hi}] ({d_win_src})", flush=True)
    del d_model, d_layers, d_tok
    gc.collect()
    torch.cuda.empty_cache()

    # ---- STAGE 2: LOAD RECIPIENT, CAPTURE BASELINE & SELF-RELAY STATES, RUN SWEEP ----
    print(f"[ITEM156] loading recipient {args.recipient} ({r_repo})...", flush=True)
    r_model, r_tok, r_rev = PB._load_model_bf16(r_repo, hf_token=hf_token)
    r_dev = next(r_model.parameters()).device
    r_layers, _ = PB._find_decoder_layers_and_embed(r_model)
    r_nl = len(r_layers)
    r_A = r_tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    r_B = r_tok.encode("Answer: Option B", add_special_tokens=False)[-1]

    r_win_lo, r_win_hi, r_win_src = _load_window_from_item150(args.item150_report_json, args.recipient, r_nl)
    r_needed = list(range(r_win_lo, r_win_hi + 1))

    r_fit_p, r_test_p, _ = _build_all_prompts_for_tok(r_tok, nl_pref=args.newline_prefix_recipient)
    # Verify exact or aligned token counts per prompt
    if same_tok:
        for pi in range(len(r_fit_p)):
            assert len(r_fit_p[pi][1]) == len(d_fit_p[pi][1]), f"Same-tokenizer fit len mismatch at {pi}"
        for pi in range(len(r_test_p)):
            assert len(r_test_p[pi][1]) == len(d_test_p[pi][1]), f"Same-tokenizer test len mismatch at {pi}"

    r_fit_st, _ = _capture_candidate_states_and_score(r_model, r_layers, r_A, r_B, r_fit_p, r_needed, r_dev)
    r_test_st, r_test_diffs = _capture_candidate_states_and_score(r_model, r_layers, r_A, r_B, r_test_p, r_needed, r_dev)
    _, base_test_hits = _score_pair_margins(r_test_diffs)
    print(
        f"[ITEM156] recipient {args.recipient} untouched test_tot={base_test_hits.mean():.4f} "
        f"fvn={base_test_hits[test_cats=='far_vs_near'].mean():.4f} fvf={base_test_hits[test_cats=='far_vs_far'].mean():.4f} "
        f"window=[L{r_win_lo}..L{r_win_hi}] ({r_win_src})",
        flush=True,
    )

    # Helper to align donor array list to recipient prompt positions when tokenizers differ (resample by word-end index)
    def _align_prompt_arrays(d_arrs: list[np.ndarray], r_prompts: list[tuple[list[int], list[int]]]) -> list[np.ndarray]:
        if same_tok:
            return d_arrs
        out = []
        for da, (_, rpos) in zip(d_arrs, r_prompts):
            nr = len(rpos)
            nd = len(da)
            if nr == nd:
                out.append(da)
            else:
                # Monotone proportional index alignment across word-ends inside the option block
                idx = np.clip(np.round(np.linspace(0, nd - 1, nr)).astype(int), 0, nd - 1)
                out.append(da[idx])
        return out

    ks = [int(x.strip()) for x in args.ks.split(",") if x.strip()]
    shuf_rng = np.random.default_rng(_det_seed(f"156|shuf|{args.donor}|{args.recipient}"))
    shuf_item_perm = shuf_rng.permutation(len(test_idx))
    # Ensure no fixed points on shuffled control
    for ii in range(len(shuf_item_perm)):
        if shuf_item_perm[ii] == ii:
            nxt = (ii + 1) % len(shuf_item_perm)
            shuf_item_perm[ii], shuf_item_perm[nxt] = shuf_item_perm[nxt], shuf_item_perm[ii]

    results = {}
    map_cache = {}
    eval_cache = {}
    for source_mode in ("depth_matched", "late_to_band"):
        src_lo, src_hi = (d_win_lo, d_win_hi) if source_mode == "depth_matched" else (d_late_lo, d_late_hi)
        for K in ks:
            k_tag = "full_window" if K <= 0 else f"K{K}"
            r_band = _select_band_layers(r_win_lo, r_win_hi, K, r_nl)
            # Pair each recipient band layer with proportional donor layer in [src_lo, src_hi]
            if len(r_band) == 1:
                d_band = [int(round(0.5 * (src_lo + src_hi)))]
            else:
                d_band = [int(round(src_lo + (src_hi - src_lo) * (j / float(len(r_band) - 1)))) for j in range(len(r_band))]

            for map_kind in ("plain_rotation", "whitened_procrustes"):
                ckey = f"{source_mode}__{k_tag}__{map_kind}"
                sig = (tuple(r_band), tuple(d_band), map_kind)
                if sig in eval_cache:
                    results[ckey] = eval_cache[sig]
                    s_don = results[ckey]["donor_relay"]
                    s_dr = results[ckey]["diff_ref_donor_control"]
                    s_sh = results[ckey]["shuffled_donor_control"]
                    s_sf = results[ckey]["self_relay_ceiling"]
                    print(
                        f"[ITEM156] {ckey:42s} | don_tot={s_don['total']:.4f} (fvn={s_don['by_partition']['far_vs_near']:.4f} fvf={s_don['by_partition']['far_vs_far']:.4f}) "
                        f"| dr={s_dr['total']:.4f} sh={s_sh['total']:.4f} self={s_sf['total']:.4f} | {s_don['reading_2e']} (cached identical band)",
                        flush=True,
                    )
                    continue
                repl_donor, repl_dr, repl_shuf, repl_self = {}, {}, {}, {}
                for rl, dl in zip(r_band, d_band):
                    mk = (rl, dl, map_kind)
                    ms = ("self", rl, map_kind)
                    if mk not in map_cache or ms not in map_cache:
                        X_fit = np.concatenate(_align_prompt_arrays(d_fit_st[dl], r_fit_p), axis=0)
                        Y_fit = np.concatenate(r_fit_st[rl], axis=0)
                        if mk not in map_cache:
                            map_cache[mk] = _fit_plain_rotation(X_fit, Y_fit) if map_kind == "plain_rotation" else _fit_whitened_procrustes(X_fit, Y_fit, alpha=0.5, gamma=0.02)
                        if ms not in map_cache:
                            map_cache[ms] = _fit_plain_rotation(Y_fit, Y_fit) if map_kind == "plain_rotation" else _fit_whitened_procrustes(Y_fit, Y_fit, alpha=0.5, gamma=0.02)
                        del X_fit, Y_fit
                        gc.collect()
                    mp = map_cache[mk]
                    mp_self = map_cache[ms]

                    d_te_al = _align_prompt_arrays(d_test_st[dl], r_test_p)
                    d_dr_al = _align_prompt_arrays(d_dr_st[dl], r_test_p)
                    repl_donor[rl] = [_apply_map(a, mp).astype(np.float16) for a in d_te_al]
                    repl_dr[rl] = [_apply_map(a, mp).astype(np.float16) for a in d_dr_al]
                    # Shuffled donor control: draw candidate states from permuted item (resampled to recipient prompt length)
                    sh_list = []
                    for pi in range(len(r_test_p)):
                        item_i = pi // 2
                        ord_j = pi % 2
                        src_pi = int(shuf_item_perm[item_i]) * 2 + ord_j
                        da = d_test_st[dl][src_pi]
                        nr = len(r_test_p[pi][1])
                        idx = np.clip(np.round(np.linspace(0, len(da) - 1, nr)).astype(int), 0, len(da) - 1)
                        sh_list.append(_apply_map(da[idx], mp).astype(np.float16))
                    repl_shuf[rl] = sh_list
                    repl_self[rl] = [_apply_map(a, mp_self).astype(np.float16) for a in r_test_st[rl]]

                _, h_don = _score_pair_margins(_run_relayed_eval(r_model, r_layers, r_A, r_B, r_test_p, r_band, repl_donor, r_dev))
                _, h_dr = _score_pair_margins(_run_relayed_eval(r_model, r_layers, r_A, r_B, r_test_p, r_band, repl_dr, r_dev))
                _, h_sh = _score_pair_margins(_run_relayed_eval(r_model, r_layers, r_A, r_B, r_test_p, r_band, repl_shuf, r_dev))
                _, h_sf = _score_pair_margins(_run_relayed_eval(r_model, r_layers, r_A, r_B, r_test_p, r_band, repl_self, r_dev))
                del repl_donor, repl_dr, repl_shuf, repl_self
                gc.collect()

                s_don = _summarize_condition(h_don, test_cats, base_test_hits, donor_test_hits, h_dr, h_sh, f"{ckey}|don")
                s_dr = _summarize_condition(h_dr, test_cats, base_test_hits, donor_test_hits, None, None, f"{ckey}|dr")
                s_sh = _summarize_condition(h_sh, test_cats, base_test_hits, donor_test_hits, None, None, f"{ckey}|sh")
                s_sf = _summarize_condition(h_sf, test_cats, base_test_hits, donor_test_hits, None, None, f"{ckey}|sf")
                rec_entry = {
                    "recipient_band_layers": r_band,
                    "donor_band_layers": d_band,
                    "donor_relay": s_don,
                    "diff_ref_donor_control": s_dr,
                    "shuffled_donor_control": s_sh,
                    "self_relay_ceiling": s_sf,
                }
                results[ckey] = rec_entry
                eval_cache[sig] = rec_entry
                print(
                    f"[ITEM156] {ckey:42s} | don_tot={s_don['total']:.4f} (fvn={s_don['by_partition']['far_vs_near']:.4f} fvf={s_don['by_partition']['far_vs_far']:.4f}) "
                    f"| dr={s_dr['total']:.4f} sh={s_sh['total']:.4f} self={s_sf['total']:.4f} | {s_don['reading_2e']}",
                    flush=True,
                )

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": f"Item 156 — Working-Out Step 2 Live Candidate-Token Relay ({args.donor} -> {args.recipient})",
        "attribution": "Whitened Procrustes & multi-layer band relay inspired by Plato's Imprint (Vernij, Divergent Labs, MIT licence).",
        "iron_rule_verified": "Candidate option-block tokens ONLY inside comparison window; zero tail/final tokens touched; strict 3-story disjoint fit/test split.",
        "donor": args.donor,
        "donor_repo": d_repo,
        "donor_hf_revision_sha": d_rev,
        "donor_window": {"layer_start": d_win_lo, "layer_end": d_win_hi, "source": d_win_src},
        "recipient": args.recipient,
        "recipient_repo": r_repo,
        "recipient_hf_revision_sha": r_rev,
        "recipient_window": {"layer_start": r_win_lo, "layer_end": r_win_hi, "source": r_win_src},
        "same_tokenizer_exact_alignment": same_tok,
        "newline_prefix_recipient": bool(args.newline_prefix_recipient),
        "fallback_caveat_D3": (
            "Steps 2-3 then move story descriptions, not a located comparing step."
            if ("fallback" in d_win_src or "fallback" in r_win_src)
            else None
        ),
        "strict_3story_split": split_meta,
        "untouched_recipient_test": {
            "by_partition": {p: round(float(base_test_hits[test_cats == p].mean()), 5) for p in PARTITIONS},
            "total": round(float(base_test_hits.mean()), 5),
            "surface_slope": round(float(base_test_hits[test_cats == "near_vs_far"].mean() - base_test_hits[test_cats == "far_vs_near"].mean()), 5),
        },
        "donor_test": {
            "by_partition": {p: round(float(donor_test_hits[test_cats == p].mean()), 5) for p in PARTITIONS},
            "total": round(float(donor_test_hits.mean()), 5),
            "surface_slope": round(float(donor_test_hits[test_cats == "near_vs_far"].mean() - donor_test_hits[test_cats == "far_vs_near"].mean()), 5),
        },
        "donor_minus_recipient_gap_test": {
            "far_vs_near": round(float(donor_test_hits[test_cats == "far_vs_near"].mean() - base_test_hits[test_cats == "far_vs_near"].mean()), 5),
            "far_vs_far": round(float(donor_test_hits[test_cats == "far_vs_far"].mean() - base_test_hits[test_cats == "far_vs_far"].mean()), 5),
            "total": round(float(donor_test_hits.mean() - base_test_hits.mean()), 5),
        },
        "conditions": results,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM156] ALL_DONE out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
