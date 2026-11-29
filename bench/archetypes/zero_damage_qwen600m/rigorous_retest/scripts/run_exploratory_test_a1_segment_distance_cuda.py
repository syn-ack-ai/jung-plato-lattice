"""Exploratory Test A, Step A1 (Evaluation-Only): Signed Distance to Segment End & Concentration Ratio.

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution.
Queue position: strictly AFTER Stage 1 report, Tier 1, Output-KD control, and ce_plus_jpl / ce_plus_shuf.
One change per arm: never combine Test A and Test B.

Uses ONLY already-saved adapters in canonical FP32 under `verify_lora_toggle_guard`:
  - Stage 1 saved adapters (5 seeds 101..105): `pure_jpl_all4_mega_4d`, `pure_shuf_all4_mega_4d`,
    `plain_ce_all4_norm054_matched`, evaluated on `held_myth`, `wikitext2`, `code_eval`,
    `modern_natural_prose`, and `brand_new_unfamiliar` (segmented with the exact All-4 prose segmenter!).
  - Exp 257 saved adapters (5 seeds 101..105): `true_stratified_r3` and `shuffle_within_domain` in BOTH
    `a_all_on` (as trained) and `b_zero_L15_20` (post-hoc configuration), evaluated on
    `held_gut_unseen_books`, `wikitext2`, and `dev_code` (segmented with `plato_data.segment_passage`,
    and ALSO cross-checked with the All-4 segmenter on `held_gut_unseen_books`!).

For every scored target position `t` (predicting `ids[t+1]` from `ids[:t+1]`):
  - Let `B` be the sorted list of segment-end target indices in the passage (where `ids[b+1]` is the
    last token of a segment — i.e., `b = pt - 1` for every segment-end token index `pt >= 1`).
  - Let `d = t - b*` be the signed distance from scored token `t` to its nearest segment-end token `b*`
    (breaking exact ties toward negative `d`, i.e., approaching the segment end; `d = 0` is the
    segment-end token itself, `d = +1` is the first token immediately after it).
  - Bins (exhaustive & mutually exclusive):
      `d_eq_0`       (d == 0)
      `d_eq_p1`      (d == +1)
      `d_neg1_to_4`  (-4 <= d <= -1)
      `d_pos2_to_4`  (+2 <= d <= +4)
      `d_abs_5_to_8` (5 <= |d| <= 8)
      `d_beyond_8`   (|d| > 8)
  - Reports per-bin `true - shuf` (mean `Δcv2` nats/token AND exact share of total `true - shuf` gain).
  - Concentration ratio:
      `CR = (share of total true - shuf gain inside |d| <= 4) / (share of scored tokens inside |d| <= 4)`
    with a 10,000-draw paired passage/group bootstrap 95% CI.

Locked Rule A1:
  Supports the hypothesis ONLY IF `concentration_ratio >= 2.0` with 95% CI excluding `1.0` for the
  `true - shuf` gain on `held_myth` (Stage 1) OR `held_gut_unseen_books` (Exp 257).
  If not, STOP Test A (do NOT run A2) and record the null in full.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
OUT_DIR = ROOT / "results_phase_a_isolation"
S1_ADAPTER_DIR = OUT_DIR / "adapters"
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
EXP257_DIR = ROOT.parent / "exp257_rigorous"
EXP257_ADAPTER_DIR = EXP257_DIR / "results_cancellation_diag" / "adapters"
FLUENT_DIR = ROOT.parent / "fluent"
for p in (str(ROOT), str(EXP258_DIR), str(EXP257_DIR), str(FLUENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev  # noqa: E402
import recipe_rigorous as rec  # noqa: E402
import run_dev_code_cuda as base258  # noqa: E402
import run_exploratory_bias_gain_radial_and_e1_cuda as ex  # noqa: E402
import run_exploratory_middle_network_cuda as mid  # noqa: E402
import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402

SEEDS = s1.SEEDS
BINS = (
    ("d_eq_0", lambda d: d == 0),
    ("d_eq_p1", lambda d: d == 1),
    ("d_neg1_to_4", lambda d: -4 <= d <= -1),
    ("d_pos2_to_4", lambda d: 2 <= d <= 4),
    ("d_abs_5_to_8", lambda d: 5 <= abs(d) <= 8),
    ("d_beyond_8", lambda d: abs(d) > 8),
)


def segment_all4_style(text: str):
    """Exact All-4 World Myth / Formal Logic sentence-packing segmenter (`> 34` words, up to 9 segs)."""
    text_s = text.strip()
    if not text_s:
        return [text]
    sents = re.split(r"(?<=[.!?;:])\s+", text_s)
    segs, cur = [], ""
    for s in sents:
        if not s:
            continue
        piece = s if not cur else (" " + s)
        if cur and len((cur + piece).split()) > 34 and len(segs) < 9:
            segs.append(cur + " ")
            cur = s
        else:
            cur = (cur + " " + s).strip() if cur else s
    if cur:
        segs.append(cur)
    return segs if segs else [text_s]


def segment_exp257_style(text: str, n_pts: int = 6):
    """Exact `plato_data.py:segment_passage(text, n_pts=6)` segmenter used by Exp 257."""
    text_s = text.strip()
    if not text_s:
        return [text]
    cands = [m.end() for m in re.finditer(r"(?:[.!?;:]|\n)\s+", text_s)]
    if len(cands) < n_pts:
        cands = sorted(set(cands) | {m.end() for m in re.finditer(r",\s+", text_s)})
    L = len(text_s)
    if not cands:
        cands = [m.end() for m in re.finditer(r"\s+", text_s)]
    chosen = []
    for k in range(1, n_pts):
        tgt = int(round(L * k / n_pts))
        best = min(cands, key=lambda c: abs(c - tgt)) if cands else tgt
        if 15 <= best <= L - 15 and (not chosen or best - chosen[-1] >= 15):
            chosen.append(best)
    chosen.append(L)
    segs, prev = [], 0
    for pos in chosen:
        if pos > prev:
            segs.append(text_s[prev:pos])
            prev = pos
    return segs if segs else [text_s]


def segment_end_target_positions(ids: list, tok, style: str):
    """Return sorted target positions `t in 0..len(ids)-2` (where `ids[t+1]` is a segment-end token)."""
    pieces = [tok.decode([int(tid)], clean_up_tokenization_spaces=False) for tid in ids]
    full_text = "".join(pieces)
    if not full_text.strip():
        return [len(ids) - 2] if len(ids) >= 2 else []

    segs = segment_all4_style(full_text) if style == "all4" else segment_exp257_style(full_text)
    lead = len(full_text) - len(full_text.lstrip())
    cum_char_ends = []
    acc = lead
    for sg in segs:
        acc += len(sg)
        cum_char_ends.append(acc)

    # Map each token index `k` in `0..len(ids)-1` to its character end offset
    tok_ends = []
    pos = 0
    for s in pieces:
        pos += len(s)
        tok_ends.append(pos)

    end_targets = []
    for ce in cum_char_ends:
        # Exact last token overlapping `ce` (token index k >= 1 => target position t = k - 1)
        k_match = None
        for k, te in enumerate(tok_ends):
            if te >= ce:
                k_match = k
                break
        if k_match is None:
            k_match = len(ids) - 1
        if k_match >= 1:
            t_idx = k_match - 1
            if not end_targets or t_idx > end_targets[-1]:
                end_targets.append(t_idx)
    if not end_targets and len(ids) >= 2:
        end_targets = [len(ids) - 2]
    return end_targets


def compute_signed_distances_for_set(seqs, groups, tok, style: str):
    """Compute signed distance `d` to nearest segment-end token for every scored token across `seqs`."""
    uniq_g = sorted(set(groups))
    g_to_i = {g: i for i, g in enumerate(uniq_g)}
    dists = []
    items = []
    for ids, grp in zip(seqs, groups):
        L = len(ids) - 1
        gi = g_to_i[grp]
        ends = np.array(segment_end_target_positions(ids, tok, style), dtype=np.int64)
        ts = np.arange(L, dtype=np.int64)
        # Signed distance t - b* minimizing |t - b|, breaking ties toward negative d (approaching boundary)
        diff_mat = ts[:, None] - ends[None, :]  # (L, n_ends)
        abs_mat = np.abs(diff_mat)
        min_abs = abs_mat.min(axis=1, keepdims=True)
        # Prefer negative diff on exact tie by adding small penalty +0.1 to positive ties
        tie_score = abs_mat + np.where(diff_mat > 0, 0.1, 0.0)
        best_j = np.argmin(tie_score, axis=1)
        d_vec = diff_mat[np.arange(L), best_j]
        dists.append(d_vec)
        items.append(np.full(L, gi, dtype=np.int32))
    return np.concatenate(dists, axis=0), np.concatenate(items, axis=0), len(uniq_g)


def summarize_distance_bins(delta_nll_5seeds: list, dists: np.ndarray, items: np.ndarray, n_items: int, n_boot: int = 10000, seed: int = 2026):
    """Analyze signed-distance bin breakdown & concentration ratio for a 5-seed delta-NLL array
    (NEGATIVE delta_nll = improvement; gain = -delta_nll!)."""
    arr = np.asarray(delta_nll_5seeds, dtype=np.float64)  # (5, N_tok)
    gain_5 = -arr  # positive = arm beats reference (e.g., true beats shuf!)
    gain_mean = gain_5.mean(axis=0)  # (N_tok,)
    n_tok = int(len(dists))
    tot_gain = float(gain_mean.sum())

    in4_mask = np.abs(dists) <= 4
    tok_share_in4 = float(in4_mask.mean())
    gain_in4 = float(gain_mean[in4_mask].sum())
    gain_share_in4 = (gain_in4 / tot_gain) if abs(tot_gain) > 1e-9 else None
    cr_obs = (gain_share_in4 / tok_share_in4) if (gain_share_in4 is not None and tok_share_in4 > 1e-9) else None

    # 10k group/item bootstrap CI on Concentration Ratio & per-bin mean gain!
    item_tot_gain = np.bincount(items, weights=gain_mean, minlength=n_items)
    item_in4_gain = np.bincount(items[in4_mask], weights=gain_mean[in4_mask], minlength=n_items)
    item_tot_tok = np.bincount(items, minlength=n_items).astype(np.float64)
    item_in4_tok = np.bincount(items[in4_mask], minlength=n_items).astype(np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_items, size=(n_boot, n_items))
    b_tot_g = item_tot_gain[idx].sum(axis=1)
    b_in4_g = item_in4_gain[idx].sum(axis=1)
    b_tok_sh = item_in4_tok[idx].sum(axis=1) / np.maximum(1.0, item_tot_tok[idx].sum(axis=1))
    valid = (np.abs(b_tot_g) > 1e-6) & (b_tok_sh > 1e-6)
    cr_boots = (b_in4_g[valid] / b_tot_g[valid]) / b_tok_sh[valid]
    cr_lo, cr_hi = np.percentile(cr_boots, [2.5, 97.5]) if len(cr_boots) > 100 else (None, None)

    # Per-seed concentration ratio too
    seed_crs = []
    for si in range(arr.shape[0]):
        tg = float(gain_5[si].sum())
        ig = float(gain_5[si, in4_mask].sum())
        if abs(tg) > 1e-9:
            seed_crs.append((ig / tg) / tok_share_in4)

    by_bin = {}
    for bname, fn in BINS:
        m = np.array([fn(int(d)) for d in dists], dtype=bool)
        cnt = int(m.sum())
        if cnt == 0:
            by_bin[bname] = {"n_tokens": 0}
            continue
        seed_means = [float(arr[si, m].mean()) for si in range(arr.shape[0])]
        # Item-grouped delta sums inside bin
        it_s = np.bincount(items[m], weights=-gain_mean[m], minlength=n_items)
        it_t = np.bincount(items[m], minlength=n_items).astype(np.float64)
        b_bin = it_s[idx].sum(axis=1) / np.maximum(1.0, it_t[idx].sum(axis=1))
        blo, bhi = np.percentile(b_bin, [2.5, 97.5])
        by_bin[bname] = {
            "n_tokens": cnt,
            "frac_tokens": round(cnt / max(1, n_tok), 6),
            "mean_delta_cv2_neg_is_gain": s1.sample_stats(seed_means),
            "item_boot_ci95": [round(float(blo), 6), round(float(bhi), 6)],
            "share_of_total_gain": round(float(gain_mean[m].sum() / tot_gain), 5) if abs(tot_gain) > 1e-9 else None,
        }

    return {
        "n_tokens": n_tok,
        "n_items": int(n_items),
        "total_mean_delta_cv2_neg_is_gain": s1.sample_stats([float(arr[si].mean()) for si in range(arr.shape[0])]),
        "share_tokens_inside_abs_d_le_4": round(tok_share_in4, 6),
        "share_gain_inside_abs_d_le_4": round(gain_share_in4, 6) if gain_share_in4 is not None else None,
        "concentration_ratio": {
            "obs": round(float(cr_obs), 5) if cr_obs is not None else None,
            "boot_ci95": [round(float(cr_lo), 5), round(float(cr_hi), 5)] if cr_lo is not None else None,
            "excludes_1": bool(cr_lo is not None and (cr_lo > 1.0 or cr_hi < 1.0)),
            "passes_rule_ge_2_and_ci_gt_1": bool(cr_obs is not None and cr_obs >= 2.0 and cr_lo is not None and cr_lo > 1.0),
            "per_seed": s1.sample_stats(seed_crs) if seed_crs else None,
        },
        "by_bin": by_bin,
    }


def main():
    t0 = time.time()
    s1_path = OUT_DIR / "phase_a_isolation_stage1_report.json"
    ref_path = OUT_DIR / "stage1_ref_cache.json"
    assert s1_path.exists() and ref_path.exists(), f"Requires completed Stage 1 report & ref cache in {OUT_DIR}!"
    ref = json.loads(ref_path.read_text())

    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(s1.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(CACHE / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    sets = s1.load_all_5_sets(tok, base258.EXP257_DATA, paths["plato_dir"], d_c, d_m_eval)
    held_gut_unseen = mid.load_held_gut_unseen_books(tok, paths, d_c)

    model = AutoModelForCausalLM.from_pretrained(s1.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, sets["held_myth"][0], pad_id, dev)

    # Precompute signed distances on all evaluated sets
    s1_eval_sets = {
        "held_myth": sets["held_myth"],
        "wikitext2": sets["wikitext2"],
        "code_eval": sets["code_eval"],
        "modern_natural_prose": sets["modern_natural_prose"],
        "brand_new_unfamiliar": sets["brand_new_unfamiliar"],
    }
    e257_eval_sets = {
        "held_gut_unseen_books": held_gut_unseen,
        "wikitext2": sets["wikitext2"],
        "dev_code": sets["code_eval"],
    }

    dist_s1 = {sn: compute_signed_distances_for_set(sq, gr, tok, style="all4") for sn, (sq, gr) in s1_eval_sets.items()}
    dist_e257 = {sn: compute_signed_distances_for_set(sq, gr, tok, style="exp257") for sn, (sq, gr) in e257_eval_sets.items()}
    # Cross-check: also compute exp257 segmenter on held_myth and all4 segmenter on held_gut_unseen_books
    dist_gut_all4 = compute_signed_distances_for_set(held_gut_unseen[0], held_gut_unseen[1], tok, style="all4")

    # Helper: compute exact cv2_T on a set & collect per-token cv2 NLL (`-log p(y_t; T_fold)`)
    def eval_per_tok_cv2_nll(seqs, groups, wrappers, b_sc, cond_fn=None, is_e257=False):
        if is_e257:
            # Compute cv2_T in FP32
            uniq_g = sorted(set(groups))
            g_to_i = {g: i for i, g in enumerate(uniq_g)}
            n_it = len(uniq_g)
            nT = len(s1.T_GRID)
            mat = np.zeros((n_it, nT), dtype=np.float64)
            itok = np.zeros(n_it, dtype=np.int64)
            with torch.no_grad():
                for s0 in range(0, len(seqs), 4):
                    batch = seqs[s0 : s0 + 4]
                    bg = groups[s0 : s0 + 4]
                    ml = max(len(x) for x in batch)
                    inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
                    att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
                    for bi, ids in enumerate(batch):
                        inp[bi, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev); att[bi, :len(ids)] = 1
                    lg_m = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                    for bi, (ids, grp) in enumerate(zip(batch, bg)):
                        L = len(ids) - 1; gi = g_to_i[grp]; itok[gi] += L
                        lg = lg_m[bi, :L].float(); tgt = inp[bi, 1 : L + 1]
                        tlg = lg.gather(1, tgt.unsqueeze(1)).squeeze(1)
                        for ti, T in enumerate(s1.T_GRID):
                            invT = 1.0 / T
                            mat[gi, ti] += float((torch.logsumexp(lg * invT, dim=-1) - tlg * invT).sum().item())
                    del lg_m, inp, att
            folds = np.array([i % 2 for i in range(n_it)], dtype=np.int32)
            cv2_T = [s1.T_GRID[int(np.argmin(mat[folds != f].sum(axis=0) / max(1, int(itok[folds != f].sum()))))] for f in (0, 1)]
        else:
            r = s1.eval_set_multi_configs_fp32(model, wrappers, b_sc, seqs, groups, pad_id, dev, [("c", cond_fn)], batch_size=4, need_kl=False)["c"]
            cv2_T = r["cv2_T"]
            for tag, li, _, _, w in wrappers:
                sc = float(cond_fn(li))
                w.enabled = sc != 0.0
                if w.enabled:
                    w.scale = b_sc[tag] * sc
        lp = s1.collect_per_token_logp_scaled(model, seqs, groups, cv2_T, pad_id, dev, batch_size=8)
        return -lp, cv2_T

    # 1. Base per-token cv2 NLL
    base_nll = {}
    for sn, (sq, gr) in {**s1_eval_sets, "held_gut_unseen_books": held_gut_unseen}.items():
        base_nll[sn], _ = eval_per_tok_cv2_nll(sq, gr, [], {}, is_e257=True)
    base_nll["dev_code"] = base_nll["code_eval"]

    toggle_guards = {}
    # 2. Stage 1 saved adapters (`pure_jpl`, `pure_shuf`, `plain_ce_norm054`)
    s1_arms = ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d", "plain_ce_all4_norm054_matched")
    s1_tok_nll = {a: {sn: [] for sn in s1_eval_sets} for a in s1_arms}
    wrappers_s1 = s1.attach_lora_wrappers(model, rank=16)
    try:
        for sd in SEEDS:
            for a in s1_arms:
                st = torch.load(S1_ADAPTER_DIR / f"{a}_s{sd}.pt", map_location="cpu", weights_only=True)
                b_sc = s1.load_adapter_into_wrappers(wrappers_s1, st, dev)
                toggle_guards[f"s1:{a}_s{sd}"] = s1.verify_lora_toggle_guard(model, wrappers_s1, b_sc, guard_tuple, dev, label=f"A1_S1:{a}_s{sd}")
                for sn, (sq, gr) in s1_eval_sets.items():
                    nll_v, _ = eval_per_tok_cv2_nll(sq, gr, wrappers_s1, b_sc, cond_fn=lambda li: 1.0, is_e257=False)
                    s1_tok_nll[a][sn].append(nll_v)
                del st
    finally:
        s1.detach_lora_wrappers(wrappers_s1)

    # 3. Exp 257 saved adapters (`true`, `shuf` x `a_all_on` [as trained] & `b_zero_L15_20` [post hoc])
    e257_arms = ("true_stratified_r3", "shuffle_within_domain")
    e257_conds = ("a_all_on", "b_zero_L15_20")
    e257_tok_nll = {a: {cn: {sn: [] for sn in e257_eval_sets} for cn in e257_conds} for a in e257_arms}
    wrappers_e257 = mid.attach_exp257_wrappers(model, rank=24)
    try:
        for sd in SEEDS:
            for a in e257_arms:
                st = torch.load(EXP257_ADAPTER_DIR / f"{a}_s{sd}.pt", map_location="cpu", weights_only=True)
                for cn in e257_conds:
                    mid.load_exp257_state(wrappers_e257, st, dev, cond=cn)
                    toggle_guards[f"e257:{a}_{cn}_s{sd}"] = mid.verify_exp257_toggle_guard(model, wrappers_e257, guard_tuple, dev, label=f"A1_E257:{a}_{cn}_s{sd}")
                    for sn, (sq, gr) in e257_eval_sets.items():
                        nll_v, _ = eval_per_tok_cv2_nll(sq, gr, wrappers_e257, {}, is_e257=True)
                        e257_tok_nll[a][cn][sn].append(nll_v)
                del st
    finally:
        mid.detach_wrappers(wrappers_e257)

    # 4. Assemble signed-distance breakdowns & Concentration Ratios
    s1_out = {}
    for sn in s1_eval_sets:
        dists, items, n_it = dist_s1[sn]
        s1_out[sn] = {
            "true_minus_shuf": summarize_distance_bins(
                [t - s for t, s in zip(s1_tok_nll["pure_jpl_all4_mega_4d"][sn], s1_tok_nll["pure_shuf_all4_mega_4d"][sn])],
                dists, items, n_it, seed=3100,
            ),
            "pure_jpl_minus_base": summarize_distance_bins(
                [t - base_nll[sn] for t in s1_tok_nll["pure_jpl_all4_mega_4d"][sn]],
                dists, items, n_it, seed=3200,
            ),
            "plain_ce_norm054_minus_base": summarize_distance_bins(
                [c - base_nll[sn] for c in s1_tok_nll["plain_ce_all4_norm054_matched"][sn]],
                dists, items, n_it, seed=3300,
            ),
        }

    e257_out = {}
    for cn in e257_conds:
        e257_out[cn] = {"label_note": "as_trained" if cn == "a_all_on" else "post_hoc_configuration", "by_set": {}}
        for sn in e257_eval_sets:
            dists, items, n_it = dist_e257[sn]
            e257_out[cn]["by_set"][sn] = {
                "true_minus_shuf": summarize_distance_bins(
                    [t - s for t, s in zip(e257_tok_nll["true_stratified_r3"][cn][sn], e257_tok_nll["shuffle_within_domain"][cn][sn])],
                    dists, items, n_it, seed=4100,
                ),
                "true_minus_base": summarize_distance_bins(
                    [t - base_nll[sn] for t in e257_tok_nll["true_stratified_r3"][cn][sn]],
                    dists, items, n_it, seed=4200,
                ),
            }
            if sn == "held_gut_unseen_books":
                d2, i2, n2 = dist_gut_all4
                e257_out[cn]["by_set"][sn]["true_minus_shuf_all4_segmenter_crosscheck"] = summarize_distance_bins(
                    [t - s for t, s in zip(e257_tok_nll["true_stratified_r3"][cn][sn], e257_tok_nll["shuffle_within_domain"][cn][sn])],
                    d2, i2, n2, seed=4300,
                )

    # Locked Rule A1 decision call
    p_myth = s1_out["held_myth"]["true_minus_shuf"]["concentration_ratio"]["passes_rule_ge_2_and_ci_gt_1"]
    p_gut_a = e257_out["a_all_on"]["by_set"]["held_gut_unseen_books"]["true_minus_shuf"]["concentration_ratio"]["passes_rule_ge_2_and_ci_gt_1"]
    p_gut_b = e257_out["b_zero_L15_20"]["by_set"]["held_gut_unseen_books"]["true_minus_shuf"]["concentration_ratio"]["passes_rule_ge_2_and_ci_gt_1"]
    a1_passes = bool(p_myth or p_gut_a or p_gut_b)

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "step": "Test_A_Step_A1_segment_end_distance_and_concentration",
        "stage1_module_sha256": hashlib.sha256(Path(s1.__file__).read_bytes()).hexdigest(),
        "toggle_guards_verified_all": all(v["verified"] for v in toggle_guards.values()),
        "toggle_guards_count": len(toggle_guards),
        "stage1_arms": s1_out,
        "exp257_arms": e257_out,
        "locked_rule_a1_verdict": {
            "stage1_held_myth_passes": p_myth,
            "exp257_a_all_on_held_gut_unseen_passes": p_gut_a,
            "exp257_b_zero_L15_20_held_gut_unseen_passes": p_gut_b,
            "passes_rule_a1_proceed_to_a2": a1_passes,
            "decision": "PASS_PROCEED_TO_A2" if a1_passes else "NULL_STOP_TEST_A_DO_NOT_RUN_A2",
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "exploratory_test_a1_segment_distance_report.json"
    out_p.write_text(json.dumps(report, separators=(",", ":")))
    print(f"\n[DONE A1] decision={report['locked_rule_a1_verdict']['decision']} | saved {out_p} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
