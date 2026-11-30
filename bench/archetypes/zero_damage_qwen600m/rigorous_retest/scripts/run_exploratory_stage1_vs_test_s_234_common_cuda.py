r"""Exploratory Like-for-Like Comparison — Stage 1 Trained Adapters vs. Test S (and Spec 5b) on 234 Common Passages
PLUS Item 43 Token-Sliced Reporting (A1 Preceding-Read Distance Bins & Formal-Logic Conclusion Tokens).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note on fabe136 Item 1 + Pre-Run Amendment Item 43; committed BEFORE running).
Evaluation only in canonical FP32 under `verify_lora_toggle_guard`.
Queue: strictly AFTER Test S commits (and includes Spec 5b k=512/1024 cells when `--spec5b-report` &
`--donors-wide-npz` are supplied), on the first GPU free after its locked items, BEFORE the HARD STOP review.

Protocol (Referee Note on fabe136 Items 1a–1g + Item 43a–43c):
  1a. Passage set: exact 234 passages shared by Test S `world_myth_eval_380` and Stage 1 `held_myth`.
      Asserts strict disjointness from ALL 4,907 All-4 training passages AND from ALL Test S fitting passages
      (`world_myth_train`); records all 234 passage IDs and their sorted SHA-256 digest.
  1b. Scoring: Test S scoring EXACTLY (`cv2` and `raw` NLL strictly on tokens `t >= pts[0]`, 10,000-draw paired
      group-bootstrap over passages).
  1c. Stage 1 side: `pure_jpl_all4_mega_4d`, `pure_shuf_all4_mega_4d`, `plain_ce_all4_wt2_matched`,
      `plain_ce_all4_norm054_matched`, plus post hoc switching `only_G1_L2_8` for `pure_jpl` and `pure_shuf`,
      across all 5 seeds (`101..105`) loaded strictly from saved Stage 1 adapters under `verify_lora_toggle_guard`
      (verifying exact zero-diff off-state on every adapter load).
  1d. Test S side (and Spec 5b k in {512, 1024} when supplied per 1g): re-tabulates committed Test S cells on
      the exact same 234 passages (blocks `6, 8, 14`; `alpha in {0.25, 0.5, 1.0}`; Procrustes + one scale primary
      and Ridge secondary; donors `GPA_5Fam`, train-selected `best_single`, `mapped_mean_5`; true and shuffled).
  1e–1f. Side-by-side summary labelled INFORMATIVE AND NOT A BOUND.
  43a. Token-sliced reporting by A1 distance bin from the nearest preceding clause-end read (`dp = target_pos - max(pt <= target_pos)`):
       `d_0` (`dp == 0`), `d_plus1` (`dp == 1`), `d_plus2_to_plus4` (`2 <= dp <= 4`), `d_plus5_and_beyond` (`dp >= 5`),
       for `base`, `pure_jpl`, `pure_shuf`, `plain_ce_norm054`, `plain_ce_wt2`, and the swap cells on the same passages
       (both `world_myth_234_common` and `formal_logic_eval_295`).
  43b. On `formal_logic_eval_295` (asserted disjoint from All-4 train and Test S logic train): conclusion tokens vs.
       all other tokens (plus `non_conclusion_in_marked_passages`), defined mechanically pre-run via
       `CONCLUSION_MARKER_RX` (`therefore|hence|thus|consequently|ergo|it follows( that)?|follows that|we conclude( that)?|it is concluded( that)?`,
       case-insensitive) -> tokens strictly after the marker (skipping trailing `[ ,:\t]`) up to the next sentence-ending
       punctuation `(?:[.!?;](?=\s|$|[\"'\)\]])|\n\n)` or passage end (`6,879 / 64,020` scored tokens = `10.75%` across
       `178 / 295` passages; locked bitmask SHA-256 `7a1675500afd6166c06b72fb618fba883f884a8b68521675a8f8c37b6bc638fd`).
  43c. For every slice: `pure_jpl - pure_shuf`, `plain_ce - base` (both `norm054` and `wt2`), and the ratio
       `(pure_jpl - pure_shuf) / (plain_ce - base)` with exact 10k paired group-bootstrap 95% CIs, PLUS paired
       `share(slice) - share(all_tokens)` 95% CIs answering the pre-stated descriptive question (no claim rests on it;
       does not replace the census as the relational measure).
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
EXP263_DIR = SCRIPT_DIR if (SCRIPT_DIR / "cache").exists() else SCRIPT_DIR.parent
for p in (str(SCRIPT_DIR), str(EXP263_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_exploratory_test_s_swap_ceiling_cuda as ts  # noqa: E402
import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402
import run_exploratory_spec5b_wide_swap_cuda as s5b  # noqa: E402

MODEL_ID = ts.MODEL_ID
SEEDS = (101, 102, 103, 104, 105)
DEPTHS = ts.DEPTHS
DEPTH_TO_BLOCK = ts.DEPTH_TO_BLOCK
ALPHAS = ts.ALPHAS
TEACHERS_5 = ts.TEACHERS_5
STAGE1_ARMS = (
    ("pure_jpl_all4_mega_4d", "all_on", "trained_all_on"),
    ("pure_shuf_all4_mega_4d", "all_on", "trained_all_on"),
    ("plain_ce_all4_wt2_matched", "all_on", "trained_all_on"),
    ("plain_ce_all4_norm054_matched", "all_on", "trained_all_on"),
    ("pure_jpl_all4_mega_4d", "only_G1_L2_8", "post_hoc_switching"),
    ("pure_shuf_all4_mega_4d", "only_G1_L2_8", "post_hoc_switching"),
)
STAGE1_ARMS_LOGIC = (
    ("pure_jpl_all4_mega_4d", "all_on", "trained_all_on"),
    ("pure_shuf_all4_mega_4d", "all_on", "trained_all_on"),
    ("plain_ce_all4_wt2_matched", "all_on", "trained_all_on"),
    ("plain_ce_all4_norm054_matched", "all_on", "trained_all_on"),
)

# Item 43b locked mechanical conclusion-marker rule (committed strictly before scoring)
CONCLUSION_MARKER_PATTERN = (
    r"\b(?:therefore|hence|thus|consequently|ergo|"
    r"it\s+follows(?:\s+that)?|follows\s+that|"
    r"we\s+conclude(?:\s+that)?|it\s+is\s+concluded(?:\s+that)?)\b"
)
CONCLUSION_SENT_END_PATTERN = r"(?:[.!?;](?=\s|$|[\"'\)\]])|\n\n)"
CONCLUSION_MARKER_RX = re.compile(CONCLUSION_MARKER_PATTERN, flags=re.IGNORECASE)
CONCLUSION_SENT_END_RX = re.compile(CONCLUSION_SENT_END_PATTERN)
EXPECTED_FL_CONCLUSION_MASK_SHA256 = "7a1675500afd6166c06b72fb618fba883f884a8b68521675a8f8c37b6bc638fd"

PREC_BIN_NAMES = ("d_0", "d_plus1", "d_plus2_to_plus4", "d_plus5_and_beyond")


def _build_preceding_read_slice_masks(seqs: list, pts_list: list) -> dict:
    """Item 43a: For each passage, build boolean masks over scored target positions `t+1` (`t >= pts[0]`)
    by distance `dp = target_pos - max(pt <= target_pos)` from the nearest preceding clause-end read."""
    out = {k: [] for k in ("all_tokens",) + PREC_BIN_NAMES}
    for seq, pts in zip(seqs, pts_list):
        L = len(seq)
        first_pt = int(pts[0])
        L_sc = max(0, (L - 1) - first_pt)
        if L_sc == 0:
            for k in out:
                out[k].append(np.zeros(0, dtype=bool))
            continue
        pts_arr = np.asarray(pts, dtype=np.int32)
        tpos = np.arange(first_pt + 1, L, dtype=np.int32)
        # For each target pos >= pts[0]+1, find largest pt <= pos
        idx_right = np.searchsorted(pts_arr, tpos, side="right") - 1
        dp = tpos - pts_arr[idx_right]
        out["all_tokens"].append(np.ones(L_sc, dtype=bool))
        out["d_0"].append(dp == 0)
        out["d_plus1"].append(dp == 1)
        out["d_plus2_to_plus4"].append((dp >= 2) & (dp <= 4))
        out["d_plus5_and_beyond"].append(dp >= 5)
    return out


def _build_formal_logic_conclusion_slices(seqs: list, pts_list: list, tok) -> tuple:
    """Item 43b: Locked mechanical conclusion-clause mask on formal_logic_eval_295 decoded token IDs."""
    conc_masks, other_masks, non_conc_in_marked = [], [], []
    mask_bits = []
    n_pass_hit = 0
    for seq, pts in zip(seqs, pts_list):
        L = len(seq)
        first_pt = int(pts[0])
        L_sc = max(0, (L - 1) - first_pt)
        if L_sc == 0:
            z = np.zeros(0, dtype=bool)
            conc_masks.append(z)
            other_masks.append(z)
            non_conc_in_marked.append(z)
            continue
        pieces = [tok.decode([tid], clean_up_tokenization_spaces=False) for tid in seq]
        offs = []
        pos = 0
        for pc in pieces:
            offs.append((pos, pos + len(pc)))
            pos += len(pc)
        txt = "".join(pieces)
        spans = []
        for m in CONCLUSION_MARKER_RX.finditer(txt):
            cs = m.end()
            while cs < len(txt) and txt[cs] in " ,:\t":
                cs += 1
            se = CONCLUSION_SENT_END_RX.search(txt, cs)
            ce = se.end() if se else len(txt)
            if ce > cs:
                spans.append((cs, ce))
        cm = np.zeros(L_sc, dtype=bool)
        for k_i, t in enumerate(range(first_pt, L - 1)):
            a, b = offs[t + 1]
            if any(a < ce and b > cs for cs, ce in spans):
                cm[k_i] = True
                mask_bits.append("1")
            else:
                mask_bits.append("0")
        has_hit = bool(cm.any())
        if has_hit:
            n_pass_hit += 1
        conc_masks.append(cm)
        other_masks.append(~cm)
        non_conc_in_marked.append((~cm) if has_hit else np.zeros(L_sc, dtype=bool))
    sha = hashlib.sha256("".join(mask_bits).encode("utf-8")).hexdigest()
    meta = {
        "rule_marker_regex": CONCLUSION_MARKER_PATTERN,
        "rule_sentence_end_regex": CONCLUSION_SENT_END_PATTERN,
        "n_passages_total": len(seqs),
        "n_passages_with_conclusion_tokens": int(n_pass_hit),
        "n_conclusion_tokens": int(sum(int(m.sum()) for m in conc_masks)),
        "n_other_tokens": int(sum(int(m.sum()) for m in other_masks)),
        "n_non_conclusion_tokens_in_marked_passages": int(sum(int(m.sum()) for m in non_conc_in_marked)),
        "conclusion_mask_sha256": sha,
    }
    return {
        "conclusion_tokens": conc_masks,
        "all_other_tokens": other_masks,
        "non_conclusion_in_marked_passages": non_conc_in_marked,
    }, meta


def _eval_with_slices_fp32(
    model,
    seqs: list,
    pts_list: list,
    slice_masks: dict,
    pad_id: int,
    dev,
    batch_size: int = 8,
    block_idx: int = None,
    ev_pts_off: np.ndarray = None,
    mu_S_t=None,
    V_S_t=None,
    patch_mode: str = "no_patch",
    u_donor_ev: np.ndarray = None,
    alpha: float = 1.0,
) -> dict:
    """Exact Test S FP32 evaluator (`t >= pts[0]`, exact `ts.T_GRID` 2-fold `cv2`) that simultaneously aggregates
    per-passage `cv2` and `raw` NLL sums + token counts over EVERY named token slice in `slice_masks`."""
    model.eval()
    n_pass = len(seqs)
    t_grid = ts.T_GRID
    nT = len(t_grid)
    ti_raw = t_grid.index(1.0)
    s_names = list(slice_masks.keys())
    nS = len(s_names)

    item_nll = np.zeros((n_pass, nT), dtype=np.float64)
    item_tok = np.zeros(n_pass, dtype=np.int64)
    sl_nll_grid = np.zeros((nS, n_pass, nT), dtype=np.float64)
    sl_tok = np.zeros((nS, n_pass), dtype=np.int64)

    u_donor_t = torch.from_numpy(u_donor_ev).to(dev, dtype=torch.float32) if u_donor_ev is not None else None
    cur_batch_meta = {}

    def _hook(_mod, _inp, out):
        if patch_mode == "no_patch":
            return out
        is_tup = isinstance(out, tuple)
        h_all = out[0] if is_tup else out
        h_mod = h_all.clone()
        for bi, (pi, pts) in enumerate(cur_batch_meta["items"]):
            p0 = int(ev_pts_off[pi])
            pts_t = torch.tensor(pts, dtype=torch.long, device=dev)
            h_p = h_mod[bi, pts_t, :]
            h_c = h_p - mu_S_t
            u_s = h_c @ V_S_t
            h_par = u_s @ V_S_t.T
            h_perp = h_c - h_par
            if patch_mode == "donor":
                u_d = u_donor_t[p0 : p0 + len(pts)]
                u_new = (1.0 - alpha) * u_s + alpha * u_d
                h_new = mu_S_t + (u_new @ V_S_t.T) + h_perp
            else:
                raise ValueError(f"Unsupported patch_mode: {patch_mode}")
            h_mod[bi, pts_t, :] = h_new
        return (h_mod,) + out[1:] if is_tup else h_mod

    hk = model.model.layers[block_idx].register_forward_hook(_hook) if patch_mode != "no_patch" else None
    try:
        with torch.no_grad():
            for s0 in range(0, n_pass, batch_size):
                s1_ed = min(n_pass, s0 + batch_size)
                b_pis = list(range(s0, s1_ed))
                b_seqs = [seqs[pi] for pi in b_pis]
                b_pts = [pts_list[pi] for pi in b_pis]
                cur_batch_meta["items"] = list(zip(b_pis, b_pts))
                ml = max(len(x) for x in b_seqs)
                inp = torch.full((len(b_pis), ml), pad_id, dtype=torch.long, device=dev)
                att = torch.zeros((len(b_pis), ml), dtype=torch.long, device=dev)
                for bi, ids in enumerate(b_seqs):
                    inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                    att[bi, : len(ids)] = 1
                lg_b = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                for bi, pi in enumerate(b_pis):
                    ids = b_seqs[bi]
                    t0 = int(b_pts[bi][0])
                    L_sc = (len(ids) - 1) - t0
                    if L_sc <= 0:
                        continue
                    item_tok[pi] = L_sc
                    lg = lg_b[bi, t0 : len(ids) - 1, :].float()
                    tgt = inp[bi, t0 + 1 : len(ids)]
                    tgt_lg = lg.gather(1, tgt.unsqueeze(1)).squeeze(1)
                    b_masks = [torch.from_numpy(slice_masks[sn][pi]).to(dev) for sn in s_names]
                    for si, bm in enumerate(b_masks):
                        sl_tok[si, pi] = int(bm.sum().item())
                    for ti, T in enumerate(t_grid):
                        invT = 1.0 / T
                        nv = torch.logsumexp(lg * invT, dim=-1) - tgt_lg * invT
                        item_nll[pi, ti] = float(nv.sum().item())
                        for si, bm in enumerate(b_masks):
                            if sl_tok[si, pi] > 0:
                                sl_nll_grid[si, pi, ti] = float(nv[bm].sum().item())
                del lg_b, inp, att
    finally:
        if hk is not None:
            hk.remove()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    folds = np.array([i % 2 for i in range(n_pass)], dtype=np.int32)
    fold_T = []
    item_cv2 = np.zeros(n_pass, dtype=np.float64)
    sl_cv2 = np.zeros((nS, n_pass), dtype=np.float64)
    for f in (0, 1):
        tr_m, te_m = folds != f, folds == f
        best_ti = int(np.argmin(item_nll[tr_m].sum(axis=0) / max(1, int(item_tok[tr_m].sum()))))
        fold_T.append(float(t_grid[best_ti]))
        item_cv2[te_m] = item_nll[te_m, best_ti]
        sl_cv2[:, te_m] = sl_nll_grid[:, te_m, best_ti]

    item_raw = item_nll[:, ti_raw].copy()
    sl_raw = sl_nll_grid[:, :, ti_raw].copy()
    tot_tok = max(1, int(item_tok.sum()))
    return {
        "n_passages": n_pass,
        "n_tokens": int(item_tok.sum()),
        "nll_T1": round(float(item_raw.sum() / tot_tok), 6),
        "cv2_nll": round(float(item_cv2.sum() / tot_tok), 6),
        "cv2_T_by_fold": fold_T,
        "item_cv2_sum": item_cv2,
        "item_raw_sum": item_raw,
        "item_tok": item_tok,
        "slices": {
            sn: {
                "cv2_sum": sl_cv2[si],
                "raw_sum": sl_raw[si],
                "tok": sl_tok[si],
                "n_tokens": int(sl_tok[si].sum()),
                "cv2_nll": round(float(sl_cv2[si].sum() / max(1, int(sl_tok[si].sum()))), 6),
                "nll_T1": round(float(sl_raw[si].sum() / max(1, int(sl_tok[si].sum()))), 6),
            }
            for si, sn in enumerate(s_names)
        },
    }


def _paired_group_boot_ratio_and_share_diff(
    jpl_sl: np.ndarray,
    shuf_sl: np.ndarray,
    ce_sl: np.ndarray,
    base_sl: np.ndarray,
    tok_sl: np.ndarray,
    jpl_all: np.ndarray,
    shuf_all: np.ndarray,
    ce_all: np.ndarray,
    base_all: np.ndarray,
    tok_all: np.ndarray,
    n_boot: int = 10000,
    seed: int = 4300,
) -> dict:
    """Item 43c: Exact 10k paired group-bootstrap 95% CI for:
       - alignment_gain = (pure_jpl - pure_shuf)
       - plain_ce_gain  = (plain_ce - base)
       - share_ratio    = (pure_jpl - pure_shuf) / (plain_ce - base)
       - share_diff_vs_all_tokens = share_ratio(slice) - share_ratio(all_tokens)
    All computed inside the exact same passage-level bootstrap draws."""
    G = len(tok_all)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))

    def _obs_and_boot(j_a, s_a, c_a, b_a, t_a):
        num_v = np.asarray(j_a, dtype=np.float64) - np.asarray(s_a, dtype=np.float64)
        den_v = np.asarray(c_a, dtype=np.float64) - np.asarray(b_a, dtype=np.float64)
        tv = np.asarray(t_a, dtype=np.float64)
        tot_t = max(1.0, float(tv.sum()))
        obs_num = float(num_v.sum() / tot_t)
        obs_den = float(den_v.sum() / tot_t)
        obs_rat = float(obs_num / obs_den) if abs(obs_den) > 1e-12 else float("nan")
        bt = np.maximum(1.0, tv[idx].sum(axis=1))
        b_num = num_v[idx].sum(axis=1) / bt
        b_den = den_v[idx].sum(axis=1) / bt
        valid = (tv[idx].sum(axis=1) > 0) & (b_den < -1e-6)
        b_rat = np.where(valid, b_num / np.where(valid, b_den, -1.0), np.nan)
        return obs_num, obs_den, obs_rat, b_rat, valid

    on_s, od_s, or_s, br_s, val_s = _obs_and_boot(jpl_sl, shuf_sl, ce_sl, base_sl, tok_sl)
    _, _, or_a, br_a, val_a = _obs_and_boot(jpl_all, shuf_all, ce_all, base_all, tok_all)

    v_s_vals = br_s[val_s]
    if len(v_s_vals) >= 100:
        r_lo, r_hi = np.percentile(v_s_vals, [2.5, 97.5])
        rat_ci = [round(float(r_lo), 4), round(float(r_hi), 4)]
    else:
        rat_ci = [None, None]

    val_both = val_s & val_a
    diff_vals = (br_s - br_a)[val_both]
    obs_diff = (or_s - or_a) if (np.isfinite(or_s) and np.isfinite(or_a)) else None
    if len(diff_vals) >= 100 and obs_diff is not None:
        d_lo, d_hi = np.percentile(diff_vals, [2.5, 97.5])
        diff_ci = [round(float(d_lo), 4), round(float(d_hi), 4)]
        diff_excl0 = bool(d_lo > 0.0 or d_hi < 0.0)
        sig_larger = bool(d_lo > 0.0)
    else:
        diff_ci = [None, None]
        diff_excl0 = False
        sig_larger = False

    return {
        "n_groups_with_tokens": int((np.asarray(tok_sl) > 0).sum()),
        "n_tokens": int(np.asarray(tok_sl).sum()),
        "pure_jpl_minus_pure_shuf": ts.paired_group_boot_nll_diff(jpl_sl, shuf_sl, tok_sl, n_boot=n_boot, seed=seed + 1),
        "plain_ce_minus_base": ts.paired_group_boot_nll_diff(ce_sl, base_sl, tok_sl, n_boot=n_boot, seed=seed + 2),
        "ratio_jpl_shuf_over_plain_ce_base": round(or_s, 4) if np.isfinite(or_s) else None,
        "ratio_ci95": rat_ci,
        "n_valid_ratio_draws": int(val_s.sum()),
        "share_diff_slice_minus_all_tokens": round(obs_diff, 4) if obs_diff is not None else None,
        "share_diff_ci95": diff_ci,
        "share_diff_excludes_zero": diff_excl0,
        "slice_share_sig_larger_than_all_tokens": sig_larger,
        "n_valid_share_diff_draws": int(val_both.sum()),
    }


def _set_group_active(wrappers, base_scales: dict, mode: str):
    """Toggle LoRA groups (`all_on` vs post hoc `only_G1_L2_8`, blocks 2..8 only)."""
    for tag, li, _, _, wr in wrappers:
        wr.scale = float(base_scales[tag])
        if mode == "all_on":
            wr.enabled = True
        elif mode == "only_G1_L2_8":
            wr.enabled = bool(2 <= int(li) <= 8)
        else:
            raise ValueError(f"Unknown toggle mode: {mode}")


def _find_234_common_and_logic_passages(dt256: dict, tok, cache_dir: Path, exp258_dir: Path, plato_dir: Path, exp257_data: Path):
    """Identify the exact 234 shared world_myth passages AND the 295 formal_logic_eval passages,
    asserting strict disjointness from ALL 4,907 All-4 training passages and Test S training splits."""
    wm_ev_if, wm_ev_io = dt256["wm_ev_ids_flat"], dt256["wm_ev_ids_off"]
    wm_ev_pf, wm_ev_po = dt256["wm_ev_pts_flat"], dt256["wm_ev_pts_off"]
    wm_tr_if, wm_tr_io = dt256["wm_tr_ids_flat"], dt256["wm_tr_ids_off"]
    n_ev = len(wm_ev_io) - 1
    n_tr = len(wm_tr_io) - 1

    ev_seqs_380 = [wm_ev_if[int(wm_ev_io[i]) : int(wm_ev_io[i + 1])].astype(np.int64)[:512].tolist() for i in range(n_ev)]
    ev_pts_380 = [
        np.clip(wm_ev_pf[int(wm_ev_po[i]) : int(wm_ev_po[i + 1])].astype(np.int64), 0, len(ev_seqs_380[i]) - 1).tolist()
        for i in range(n_ev)
    ]
    wm_tr_set = {tuple(wm_tr_if[int(wm_tr_io[i]) : int(wm_tr_io[i + 1])].astype(np.int64)[:512].tolist()) for i in range(n_tr)}

    d_c = dict(np.load(exp258_dir / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(cache_dir / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    sets = s1.load_all_5_sets(tok, exp257_data, plato_dir, d_c, d_m_eval)
    hm_seqs, _hm_grps = sets["held_myth"]
    hm_set = {tuple(int(x) for x in s[:512]) for s in hm_seqs}

    d_all4 = dict(np.load(cache_dir / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    a4_if, a4_io = d_all4["tr_ids_flat"], d_all4["tr_ids_off"]
    all4_tr_set = {tuple(a4_if[int(a4_io[i]) : int(a4_io[i + 1])].astype(np.int64)[:512].tolist()) for i in range(len(a4_io) - 1)}

    ev_pt_groups = [str(x) for x in dt256["wm_ev_pt_groups"].tolist()]
    ev_pass_ids = [ev_pt_groups[int(wm_ev_po[i])] for i in range(n_ev)]

    common_indices, common_ids = [], []
    for i, seq in enumerate(ev_seqs_380):
        t_seq = tuple(seq)
        if t_seq in hm_set:
            assert t_seq not in all4_tr_set, f"LEAK: common passage {ev_pass_ids[i]} found in All-4 train!"
            assert t_seq not in wm_tr_set, f"LEAK: common passage {ev_pass_ids[i]} found in Test S world_myth train!"
            common_indices.append(i)
            common_ids.append(ev_pass_ids[i])

    assert len(common_indices) == 234, f"Expected exact 234 shared passages, found {len(common_indices)}!"
    ids_sha256 = hashlib.sha256("\n".join(sorted(common_ids)).encode("utf-8")).hexdigest()

    # Formal Logic eval 295 (Item 43b) — assert strict disjointness from All-4 train & Test S logic train
    lg_ev_if, lg_ev_io = dt256["lg_ev_ids_flat"], dt256["lg_ev_ids_off"]
    lg_ev_pf, lg_ev_po = dt256["lg_ev_pts_flat"], dt256["lg_ev_pts_off"]
    lg_tr_if, lg_tr_io = dt256["lg_tr_ids_flat"], dt256["lg_tr_ids_off"]
    n_lg_ev = len(lg_ev_io) - 1
    n_lg_tr = len(lg_tr_io) - 1
    lg_ev_seqs = [lg_ev_if[int(lg_ev_io[i]) : int(lg_ev_io[i + 1])].astype(np.int64)[:512].tolist() for i in range(n_lg_ev)]
    lg_ev_pts = [
        np.clip(lg_ev_pf[int(lg_ev_po[i]) : int(lg_ev_po[i + 1])].astype(np.int64), 0, len(lg_ev_seqs[i]) - 1).tolist()
        for i in range(n_lg_ev)
    ]
    lg_tr_set = {tuple(lg_tr_if[int(lg_tr_io[i]) : int(lg_tr_io[i + 1])].astype(np.int64)[:512].tolist()) for i in range(n_lg_tr)}
    for i, seq in enumerate(lg_ev_seqs):
        t_seq = tuple(seq)
        assert t_seq not in all4_tr_set, f"LEAK: formal_logic_eval[{i}] found in All-4 train!"
        assert t_seq not in lg_tr_set, f"LEAK: formal_logic_eval[{i}] found in Test S logic train!"

    return {
        "common_indices_in_380": common_indices,
        "common_ids_sorted": sorted(common_ids),
        "common_ids_sha256": ids_sha256,
        "n_common": len(common_indices),
        "n_world_myth_eval_380": n_ev,
        "n_stage1_held_myth": len(hm_seqs),
        "n_all4_train_checked": len(all4_tr_set),
        "n_test_s_train_checked": len(wm_tr_set),
        "disjoint_from_all4_train": True,
        "disjoint_from_test_s_train": True,
        "seqs_234": [ev_seqs_380[i] for i in common_indices],
        "pts_234": [ev_pts_380[i] for i in common_indices],
        "seqs_380": ev_seqs_380,
        "pts_380": ev_pts_380,
        "lg_ev_seqs": lg_ev_seqs,
        "lg_ev_pts": lg_ev_pts,
        "lg_ev_po": lg_ev_po,
        "n_formal_logic_eval": n_lg_ev,
        "formal_logic_disjoint_from_all4_and_logic_train": True,
    }


def _summarize_item43_stage1_slices(
    base_res: dict,
    seed_slices_cv2: dict,
    seed_slices_raw: dict,
    slice_names: list,
    seed_offset: int,
) -> dict:
    """Item 43c: For every slice, report base, all 4 trained arms, pure_jpl-pure_shuf, plain_ce-base,
    ratios, and paired share_diff vs all_tokens (for both plain_ce_norm054 and plain_ce_wt2, cv2 & raw)."""
    out = {}
    for metric_k, seed_sl, b_key in (("cv2", seed_slices_cv2, "cv2_sum"), ("raw", seed_slices_raw, "raw_sum")):
        by_sl = {}
        j_all = seed_sl["pure_jpl_all4_mega_4d__all_on"]["all_tokens"]
        s_all = seed_sl["pure_shuf_all4_mega_4d__all_on"]["all_tokens"]
        cn_all = seed_sl["plain_ce_all4_norm054_matched__all_on"]["all_tokens"]
        cw_all = seed_sl["plain_ce_all4_wt2_matched__all_on"]["all_tokens"]
        b_all = base_res["slices"]["all_tokens"][b_key]
        t_all = base_res["slices"]["all_tokens"]["tok"]

        for si, sn in enumerate(slice_names):
            b_s = base_res["slices"][sn][b_key]
            t_s = base_res["slices"][sn]["tok"]
            j_s = seed_sl["pure_jpl_all4_mega_4d__all_on"][sn]
            s_s = seed_sl["pure_shuf_all4_mega_4d__all_on"][sn]
            cn_s = seed_sl["plain_ce_all4_norm054_matched__all_on"][sn]
            cw_s = seed_sl["plain_ce_all4_wt2_matched__all_on"][sn]
            tot_t = max(1, int(t_s.sum()))
            by_sl[sn] = {
                "n_tokens": int(t_s.sum()),
                "n_groups_with_tokens": int((t_s > 0).sum()),
                "base_nll": round(float(b_s.sum() / tot_t), 6),
                "pure_jpl_minus_base": ts.paired_group_boot_nll_diff(j_s, b_s, t_s, seed=seed_offset + si * 20 + 1),
                "pure_shuf_minus_base": ts.paired_group_boot_nll_diff(s_s, b_s, t_s, seed=seed_offset + si * 20 + 2),
                "vs_plain_ce_norm054": _paired_group_boot_ratio_and_share_diff(
                    j_s, s_s, cn_s, b_s, t_s, j_all, s_all, cn_all, b_all, t_all, seed=seed_offset + si * 20 + 5
                ),
                "vs_plain_ce_wt2": _paired_group_boot_ratio_and_share_diff(
                    j_s, s_s, cw_s, b_s, t_s, j_all, s_all, cw_all, b_all, t_all, seed=seed_offset + si * 20 + 11
                ),
            }
        out[metric_k] = by_sl
    return out


def _summarize_swap_slices(rt: dict, base_r: dict, rs: dict, slice_names: list, seed: int) -> dict:
    """Summarize swap true-base, true-shuf, and shuf-base across every named Item 43 token slice."""
    out = {}
    for si, sn in enumerate(slice_names):
        bt = base_r["slices"][sn]["tok"]
        out[sn] = {
            "n_tokens": int(bt.sum()),
            "minus_no_patch_cv2": ts.paired_group_boot_nll_diff(rt["slices"][sn]["cv2_sum"], base_r["slices"][sn]["cv2_sum"], bt, seed=seed + si * 5 + 1),
            "minus_shuf_cv2": ts.paired_group_boot_nll_diff(rt["slices"][sn]["cv2_sum"], rs["slices"][sn]["cv2_sum"], bt, seed=seed + si * 5 + 2),
            "shuffled_minus_no_patch_cv2": ts.paired_group_boot_nll_diff(rs["slices"][sn]["cv2_sum"], base_r["slices"][sn]["cv2_sum"], bt, seed=seed + si * 5 + 3),
            "minus_no_patch_raw": ts.paired_group_boot_nll_diff(rt["slices"][sn]["raw_sum"], base_r["slices"][sn]["raw_sum"], bt, seed=seed + si * 5 + 4),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donors-256-npz", type=Path, default=EXP263_DIR / "cache" / "test_s_frozen_donors_22_30_50.npz")
    ap.add_argument("--test-s-report", type=Path, default=EXP263_DIR / "results_phase_a_isolation" / "exploratory_test_s_swap_ceiling_report.json")
    ap.add_argument("--donors-wide-npz", type=Path, default=None, help="Optional Spec 5b wide donor bundle (k=512, 1024) per Item 1g")
    ap.add_argument("--spec5b-report", type=Path, default=None, help="Optional committed Spec 5b report JSON per Item 1g")
    ap.add_argument("--adapters-dir", type=Path, default=EXP263_DIR / "results_phase_a_isolation" / "adapters")
    ap.add_argument("--out-json", type=Path, default=EXP263_DIR / "results_phase_a_isolation" / "exploratory_stage1_vs_test_s_234_common_report.json")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    assert args.donors_256_npz.exists(), f"Missing 256-dim Test S donor bundle: {args.donors_256_npz}"
    assert args.test_s_report.exists(), f"PRE-RUN GATE: requires committed Test S report JSON: {args.test_s_report}"
    test_s_rep = json.loads(args.test_s_report.read_text())

    needed_arms = sorted({a for a, _, _ in STAGE1_ARMS})
    for arm in needed_arms:
        for seed in SEEDS:
            ap_pt = args.adapters_dir / f"{arm}_s{seed}.pt"
            assert ap_pt.exists(), f"Missing saved Stage 1 adapter: {ap_pt}"

    dt256 = dict(np.load(args.donors_256_npz, allow_pickle=True))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    import eval_rigorous as ev  # noqa: E402
    import run_p2_jpl_5fam_4depth_showdown as base258  # noqa: E402
    paths = ev.default_paths()

    comm = _find_234_common_and_logic_passages(
        dt256, tok, EXP263_DIR / "cache", EXP263_DIR.parent / "exp258_code_lattice", paths["plato_dir"], base258.EXP257_DATA
    )
    print(
        f"[234-COMMON] Verified exact 234 shared world_myth passages (sha256={comm['common_ids_sha256'][:16]}...) "
        f"& 295 formal_logic_eval passages | 0 overlap with {comm['n_all4_train_checked']} All-4 train & Test S trains!",
        flush=True,
    )

    # Build Item 43 token slice masks BEFORE any model evaluation
    wm_slices = _build_preceding_read_slice_masks(comm["seqs_234"], comm["pts_234"])
    wm_slice_names = list(wm_slices.keys())
    lg_slices = _build_preceding_read_slice_masks(comm["lg_ev_seqs"], comm["lg_ev_pts"])
    lg_conc_slices, lg_conc_meta = _build_formal_logic_conclusion_slices(comm["lg_ev_seqs"], comm["lg_ev_pts"], tok)
    assert lg_conc_meta["conclusion_mask_sha256"] == EXPECTED_FL_CONCLUSION_MASK_SHA256, (
        f"Formal logic conclusion mask SHA mismatch: got {lg_conc_meta['conclusion_mask_sha256']} vs {EXPECTED_FL_CONCLUSION_MASK_SHA256}"
    )
    lg_slices.update(lg_conc_slices)
    lg_slice_names = list(lg_slices.keys())
    print(
        f"[ITEM43:SLICES] WM-234 bins={ {k: int(sum(m.sum() for m in v)) for k, v in wm_slices.items()} } | "
        f"FL-295 conc={lg_conc_meta['n_conclusion_tokens']}/{lg_conc_meta['n_conclusion_tokens']+lg_conc_meta['n_other_tokens']} "
        f"({lg_conc_meta['n_passages_with_conclusion_tokens']}/295 pass, sha={lg_conc_meta['conclusion_mask_sha256'][:16]}...)",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, comm["seqs_234"][:8], pad_id, dev)

    # 1. Base / no_patch on world_myth 234-common AND formal_logic_eval_295
    base_234 = _eval_with_slices_fp32(model, comm["seqs_234"], comm["pts_234"], wm_slices, pad_id, dev, batch_size=args.batch_size)
    base_lg = _eval_with_slices_fp32(model, comm["lg_ev_seqs"], comm["lg_ev_pts"], lg_slices, pad_id, dev, batch_size=args.batch_size)
    print(f"[234-COMMON] Base WM-234: cv2={base_234['cv2_nll']:.6f} raw={base_234['nll_T1']:.6f} tok={base_234['n_tokens']}", flush=True)
    print(f"[234-COMMON] Base FL-295: cv2={base_lg['cv2_nll']:.6f} raw={base_lg['nll_T1']:.6f} tok={base_lg['n_tokens']}", flush=True)
    # Exact parity check on formal_logic_eval_295 against committed Test S report
    ref_fl_base = test_s_rep["results_by_dataset"]["formal_logic_eval_295"]["control_a_no_patch"]["cv2_nll"]
    assert abs(base_lg["cv2_nll"] - ref_fl_base) < 2e-5, f"FL-295 base parity failed: {base_lg['cv2_nll']} vs {ref_fl_base}"

    # 2. Stage 1 trained adapters (5 seeds x configs) under verify_lora_toggle_guard
    stage1_by_cfg = {}
    seed_item_cv2, seed_item_raw = {}, {}
    wm_seed_sl_cv2, wm_seed_sl_raw = {}, {}
    lg_seed_sl_cv2, lg_seed_sl_raw = {}, {}
    toggle_guards = {}

    wrappers = s1.attach_lora_wrappers(model, rank=16)
    try:
        for arm, mode, label_kind in STAGE1_ARMS:
            cfg_key = f"{arm}__{mode}"
            eval_logic_here = (mode == "all_on")
            per_seed = []
            cv2_mat, raw_mat = [], []
            wm_sl_c = {sn: [] for sn in wm_slice_names}
            wm_sl_r = {sn: [] for sn in wm_slice_names}
            lg_sl_c = {sn: [] for sn in lg_slice_names}
            lg_sl_r = {sn: [] for sn in lg_slice_names}

            for seed in SEEDS:
                st = torch.load(args.adapters_dir / f"{arm}_s{seed}.pt", map_location="cpu", weights_only=True)
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                g_ok = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"234:{cfg_key}_s{seed}")
                toggle_guards[f"{cfg_key}_s{seed}"] = g_ok
                _set_group_active(wrappers, b_scales, mode)

                res = _eval_with_slices_fp32(model, comm["seqs_234"], comm["pts_234"], wm_slices, pad_id, dev, batch_size=args.batch_size)
                cv2_mat.append(res["item_cv2_sum"])
                raw_mat.append(res["item_raw_sum"])
                for sn in wm_slice_names:
                    wm_sl_c[sn].append(res["slices"][sn]["cv2_sum"])
                    wm_sl_r[sn].append(res["slices"][sn]["raw_sum"])

                if eval_logic_here:
                    res_lg = _eval_with_slices_fp32(model, comm["lg_ev_seqs"], comm["lg_ev_pts"], lg_slices, pad_id, dev, batch_size=args.batch_size)
                    for sn in lg_slice_names:
                        lg_sl_c[sn].append(res_lg["slices"][sn]["cv2_sum"])
                        lg_sl_r[sn].append(res_lg["slices"][sn]["raw_sum"])

                per_seed.append({
                    "seed": seed,
                    "cv2_nll": res["cv2_nll"],
                    "nll_T1": res["nll_T1"],
                    "delta_vs_base_cv2": round(res["cv2_nll"] - base_234["cv2_nll"], 6),
                    "delta_vs_base_raw": round(res["nll_T1"] - base_234["nll_T1"], 6),
                })

            mean_cv2_items = np.mean(cv2_mat, axis=0)
            mean_raw_items = np.mean(raw_mat, axis=0)
            seed_item_cv2[cfg_key] = mean_cv2_items
            seed_item_raw[cfg_key] = mean_raw_items
            wm_seed_sl_cv2[cfg_key] = {sn: np.mean(wm_sl_c[sn], axis=0) for sn in wm_slice_names}
            wm_seed_sl_raw[cfg_key] = {sn: np.mean(wm_sl_r[sn], axis=0) for sn in wm_slice_names}
            if eval_logic_here:
                lg_seed_sl_cv2[cfg_key] = {sn: np.mean(lg_sl_c[sn], axis=0) for sn in lg_slice_names}
                lg_seed_sl_raw[cfg_key] = {sn: np.mean(lg_sl_r[sn], axis=0) for sn in lg_slice_names}

            vs_base_cv2 = ts.paired_group_boot_nll_diff(mean_cv2_items, base_234["item_cv2_sum"], base_234["item_tok"], seed=9100 + len(stage1_by_cfg))
            vs_base_raw = ts.paired_group_boot_nll_diff(mean_raw_items, base_234["item_raw_sum"], base_234["item_tok"], seed=9200 + len(stage1_by_cfg))
            stage1_by_cfg[cfg_key] = {
                "arm": arm,
                "toggle_mode": mode,
                "kind": label_kind,
                "adapter_source": "saved_stage1_adapters_5seeds",
                "per_seed": per_seed,
                "seed_mean_cv2_nll": round(float(np.mean([p["cv2_nll"] for p in per_seed])), 6),
                "seed_mean_nll_T1": round(float(np.mean([p["nll_T1"] for p in per_seed])), 6),
                "minus_base_cv2": vs_base_cv2,
                "minus_base_raw": vs_base_raw,
            }
            print(f"  [STAGE1 {cfg_key:46s}] WM-234 vs_base_cv2={vs_base_cv2['diff']:+.6f} CI={vs_base_cv2['ci95']}", flush=True)
    finally:
        s1.detach_lora_wrappers(wrappers)

    # Item 43c Stage 1 token-sliced summaries (WM-234 & FL-295)
    item43_wm_stage1 = _summarize_item43_stage1_slices(base_234, wm_seed_sl_cv2, wm_seed_sl_raw, wm_slice_names, seed_offset=43000)
    item43_lg_stage1 = _summarize_item43_stage1_slices(base_lg, lg_seed_sl_cv2, lg_seed_sl_raw, lg_slice_names, seed_offset=44000)

    stage1_contrasts = {}
    for mode, lbl in (("all_on", "trained_all_on"), ("only_G1_L2_8", "post_hoc_switching_only_G1_L2_8")):
        k_j = f"pure_jpl_all4_mega_4d__{mode}"
        k_s = f"pure_shuf_all4_mega_4d__{mode}"
        stage1_contrasts[f"pure_jpl_minus_pure_shuf__{mode}"] = {
            "kind": lbl,
            "cv2": ts.paired_group_boot_nll_diff(seed_item_cv2[k_j], seed_item_cv2[k_s], base_234["item_tok"], seed=9500 + (0 if mode == "all_on" else 10)),
            "raw": ts.paired_group_boot_nll_diff(seed_item_raw[k_j], seed_item_raw[k_s], base_234["item_tok"], seed=9550 + (0 if mode == "all_on" else 10)),
        }

    # 3. Swap cells (Test S k=256 + optional Spec 5b k in {512, 1024}) on WM-234 AND FL-295 (with Item 43 slices!)
    idx234 = np.array(comm["common_indices_in_380"], dtype=np.int64)
    wm_ev_po = dt256["wm_ev_pts_off"]
    ev_po_234 = np.zeros(len(idx234) + 1, dtype=np.int64)
    pt_slices_234 = []
    for k_i, orig_i in enumerate(idx234):
        s0, s1_i = int(wm_ev_po[orig_i]), int(wm_ev_po[orig_i + 1])
        pt_slices_234.append((s0, s1_i))
        ev_po_234[k_i + 1] = ev_po_234[k_i] + (s1_i - s0)

    def _slice_ev_pts_234(U_380: np.ndarray) -> np.ndarray:
        return np.concatenate([U_380[s0:s1_i] for s0, s1_i in pt_slices_234], axis=0)

    dtw = dict(np.load(args.donors_wide_npz, allow_pickle=True)) if (args.donors_wide_npz and args.donors_wide_npz.exists()) else None
    spec5b_rep = json.loads(args.spec5b_report.read_text()) if (args.spec5b_report and args.spec5b_report.exists()) else None
    ks_to_run = [256] + ([512, 1024] if (dtw is not None and spec5b_rep is not None) else [])

    def _run_swap_for_dataset(ds_key_in_rep: str, pfx: str, ev_seqs: list, ev_pts: list, ev_po: np.ndarray, sl_masks: dict, sl_names: list, base_r: dict, slice_ev_fn=None, seed_base: int = 23400):
        tr_if, tr_io = dt256[f"{pfx}_tr_ids_flat"], dt256[f"{pfx}_tr_ids_off"]
        tr_pf, tr_po = dt256[f"{pfx}_tr_pts_flat"], dt256[f"{pfx}_tr_pts_off"]
        H_tr = ts.extract_student_states_fp32(model, tr_if, tr_io, tr_pf, tr_po, pad_id, dev, batch_size=args.batch_size)
        out_swaps = {}
        best_by_k = {}
        for dep in DEPTHS:
            blk = DEPTH_TO_BLOCK[dep]
            dk = f"d{dep}_L{blk}"
            mu_S, V_all, var_by_k = s5b._fit_student_pca_full_train(H_tr[dep])
            mu_S_t = torch.from_numpy(mu_S[0]).to(dev, dtype=torch.float32)
            shuf_perm = ts.make_cross_passage_derangement(ev_po, seed=seed_base * 10 + blk)
            out_swaps[dk] = {
                "block_idx": blk,
                "student_top256_train_var_explained": round(var_by_k[256], 6),
                "student_top512_train_var_explained": round(var_by_k[512], 6),
                "student_top1024_train_var_explained": round(var_by_k[1024], 6),
                "by_k": {},
            }
            for k_val in ks_to_run:
                V_k = V_all[:, :k_val]
                V_k_t = torch.from_numpy(V_k).to(dev, dtype=torch.float32)
                U_tr_k = (H_tr[dep].astype(np.float64) - mu_S) @ V_k
                if k_val == 256:
                    ref_dep = test_s_rep["results_by_dataset"][ds_key_in_rep]["by_depth"][dk]
                    src_npz = dt256
                    key_pfx = f"{pfx}_d{dep}"
                else:
                    ref_dep = spec5b_rep["results_by_dataset"][ds_key_in_rep]["by_depth"][dk]["by_k"][f"k_{k_val}"]
                    src_npz = dtw
                    key_pfx = f"{pfx}_k{k_val}_d{dep}"

                k_node = {"procrustes_primary": {}, "ridge_secondary": {}}
                for map_key in ("procrustes_primary", "ridge_secondary"):
                    sel_t = ref_dep["train_selected_best_single_teacher"][map_key]["selected_teacher"]
                    u_ev_by_t = {}
                    for tn in TEACHERS_5:
                        Zt = src_npz[f"{key_pfx}_{tn}_tr"].astype(np.float64)
                        Ze = src_npz[f"{key_pfx}_{tn}_ev"].astype(np.float64)
                        if map_key == "procrustes_primary":
                            _, ue, _ = ts.fit_procrustes_donor_to_student(Zt, U_tr_k, Ze)
                        else:
                            _, ue, _ = ts.fit_ridge_donor_to_student(Zt, U_tr_k, Ze, tr_po)
                        u_ev_by_t[tn] = ue
                    Zg_t = src_npz[f"{key_pfx}_GPA_5Fam_tr"].astype(np.float64)
                    Zg_e = src_npz[f"{key_pfx}_GPA_5Fam_ev"].astype(np.float64)
                    if map_key == "procrustes_primary":
                        _, u_gpa_full, _ = ts.fit_procrustes_donor_to_student(Zg_t, U_tr_k, Zg_e)
                    else:
                        _, u_gpa_full, _ = ts.fit_ridge_donor_to_student(Zg_t, U_tr_k, Zg_e, tr_po)
                    u_mm5_full = np.mean([u_ev_by_t[tn].astype(np.float64) for tn in TEACHERS_5], axis=0).astype(np.float32)

                    for dkey, dname, U_full in (
                        ("GPA_5Fam", "GPA_5Fam", u_gpa_full),
                        ("train_best_single", sel_t, u_ev_by_t[sel_t]),
                        ("mapped_mean_5", "mapped_mean_5", u_mm5_full),
                    ):
                        U_ev = slice_ev_fn(U_full) if slice_ev_fn is not None else U_full
                        U_shuf = U_ev[shuf_perm]
                        by_a = {}
                        for ai, a in enumerate(ALPHAS):
                            rt = _eval_with_slices_fp32(
                                model, ev_seqs, ev_pts, sl_masks, pad_id, dev, batch_size=args.batch_size,
                                block_idx=blk, ev_pts_off=ev_po, mu_S_t=mu_S_t, V_S_t=V_k_t,
                                patch_mode="donor", u_donor_ev=U_ev, alpha=a,
                            )
                            rs = _eval_with_slices_fp32(
                                model, ev_seqs, ev_pts, sl_masks, pad_id, dev, batch_size=args.batch_size,
                                block_idx=blk, ev_pts_off=ev_po, mu_S_t=mu_S_t, V_S_t=V_k_t,
                                patch_mode="donor", u_donor_ev=U_shuf, alpha=a,
                            )
                            sd_i = seed_base + k_val + blk * 10 + ai
                            m_base_cv2 = ts.paired_group_boot_nll_diff(rt["item_cv2_sum"], base_r["item_cv2_sum"], base_r["item_tok"], seed=sd_i + 1)
                            m_shuf_cv2 = ts.paired_group_boot_nll_diff(rt["item_cv2_sum"], rs["item_cv2_sum"], base_r["item_tok"], seed=sd_i + 2)
                            s_base_cv2 = ts.paired_group_boot_nll_diff(rs["item_cv2_sum"], base_r["item_cv2_sum"], base_r["item_tok"], seed=sd_i + 3)
                            m_base_raw = ts.paired_group_boot_nll_diff(rt["item_raw_sum"], base_r["item_raw_sum"], base_r["item_tok"], seed=sd_i + 4)
                            usable = bool(m_base_cv2["sig_improves_lt_0"] and m_shuf_cv2["sig_improves_lt_0"])
                            by_a[f"alpha_{a}"] = {
                                "cv2_nll": rt["cv2_nll"],
                                "nll_T1": rt["nll_T1"],
                                "minus_no_patch_cv2": m_base_cv2,
                                "minus_shuf_cv2": m_shuf_cv2,
                                "shuffled_donor_minus_no_patch_cv2": s_base_cv2,
                                "minus_no_patch_raw": m_base_raw,
                                "usable_at_alpha_cv2": usable,
                                "by_slice": _summarize_swap_slices(rt, base_r, rs, sl_names, seed=sd_i * 10),
                            }
                            if usable:
                                gain = -m_base_cv2["diff"]
                                prev = best_by_k.get(k_val)
                                if prev is None or gain > prev["swap_gain_cv2"]:
                                    best_by_k[k_val] = {
                                        "k": k_val, "depth_block": dk, "map": map_key, "donor_key": dkey,
                                        "donor_name": dname, "alpha": a,
                                        "swap_gain_cv2": round(gain, 6),
                                        "minus_no_patch_cv2": m_base_cv2,
                                        "minus_shuf_cv2": m_shuf_cv2,
                                        "shuffled_donor_minus_no_patch_cv2": s_base_cv2,
                                    }
                        k_node[map_key][dkey] = {"donor_name": dname, "by_alpha": by_a}
                out_swaps[dk]["by_k"][f"k_{k_val}"] = k_node
                print(f"  [SWAP {pfx.upper()} {dk} k={k_val}] completed Procrustes & Ridge across 3 donors x 3 alphas (with slices)", flush=True)
        return out_swaps, best_by_k

    swap_results, best_usable_swap_by_k = _run_swap_for_dataset(
        "world_myth_eval_380", "wm", comm["seqs_234"], comm["pts_234"], ev_po_234,
        wm_slices, wm_slice_names, base_234, slice_ev_fn=_slice_ev_pts_234, seed_base=23400,
    )
    swap_results_lg, best_usable_swap_by_k_lg = _run_swap_for_dataset(
        "formal_logic_eval_295", "lg", comm["lg_ev_seqs"], comm["lg_ev_pts"], comm["lg_ev_po"],
        lg_slices, lg_slice_names, base_lg, slice_ev_fn=None, seed_base=29500,
    )

    jpl_all_gain = -stage1_by_cfg["pure_jpl_all4_mega_4d__all_on"]["minus_base_cv2"]["diff"]
    jpl_g1_gain = -stage1_by_cfg["pure_jpl_all4_mega_4d__only_G1_L2_8"]["minus_base_cv2"]["diff"]
    jpl_vs_shuf_all = -stage1_contrasts["pure_jpl_minus_pure_shuf__all_on"]["cv2"]["diff"]
    jpl_vs_shuf_g1 = -stage1_contrasts["pure_jpl_minus_pure_shuf__only_G1_L2_8"]["cv2"]["diff"]

    best_any_swap = max(best_usable_swap_by_k.values(), key=lambda x: x["swap_gain_cv2"]) if best_usable_swap_by_k else None
    ratio_vs_256 = (
        round(jpl_all_gain / best_usable_swap_by_k[256]["swap_gain_cv2"], 3)
        if (256 in best_usable_swap_by_k and best_usable_swap_by_k[256]["swap_gain_cv2"] > 0)
        else None
    )
    ratio_vs_best_any = (
        round(jpl_all_gain / best_any_swap["swap_gain_cv2"], 3)
        if (best_any_swap is not None and best_any_swap["swap_gain_cv2"] > 0)
        else None
    )

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "STAGE1_VS_TEST_S_LIKE_FOR_LIKE_234_COMMON_PASSAGES_PLUS_ITEM43_SLICES",
        "reading_label": "INFORMATIVE_AND_NOT_A_BOUND",
        "reading_caveat": (
            "Informative and not a bound: training acts at many blocks and all token positions, whereas the swap acts "
            "at one block at read positions inside the top-k subspace. Item 43 token-sliced ratios are strictly "
            "descriptive (no claim rests on them; does not replace the ARN skill census as the relational measure)."
        ),
        "gpu_name": gpu_name,
        "dtype": "float32",
        "ks_evaluated": ks_to_run,
        "toggle_guards_verified_all": all(v["verified"] for v in toggle_guards.values()),
        "toggle_guards_count": len(toggle_guards),
        "common_passage_audit": {
            "n_common": comm["n_common"],
            "common_ids_sha256": comm["common_ids_sha256"],
            "common_ids_sorted": comm["common_ids_sorted"],
            "n_world_myth_eval_380": comm["n_world_myth_eval_380"],
            "n_stage1_held_myth": comm["n_stage1_held_myth"],
            "disjoint_from_all4_train": comm["disjoint_from_all4_train"],
            "disjoint_from_test_s_train": comm["disjoint_from_test_s_train"],
            "n_formal_logic_eval_295": comm["n_formal_logic_eval"],
            "formal_logic_disjoint_from_all4_and_logic_train": comm["formal_logic_disjoint_from_all4_and_logic_train"],
        },
        "base_no_patch_234": {
            "n_passages": base_234["n_passages"],
            "n_tokens_after_first_read": base_234["n_tokens"],
            "cv2_nll": base_234["cv2_nll"],
            "nll_T1": base_234["nll_T1"],
            "cv2_T_by_fold": base_234["cv2_T_by_fold"],
        },
        "base_no_patch_formal_logic_295": {
            "n_passages": base_lg["n_passages"],
            "n_tokens_after_first_read": base_lg["n_tokens"],
            "cv2_nll": base_lg["cv2_nll"],
            "nll_T1": base_lg["nll_T1"],
            "cv2_T_by_fold": base_lg["cv2_T_by_fold"],
        },
        "side_by_side_headline": {
            "stage1_pure_jpl_all_on_gain_vs_base_cv2": round(jpl_all_gain, 6),
            "stage1_pure_jpl_minus_pure_shuf_all_on_gain_cv2": round(jpl_vs_shuf_all, 6),
            "stage1_pure_jpl_posthoc_only_G1_L2_8_gain_vs_base_cv2": round(jpl_g1_gain, 6),
            "stage1_pure_jpl_minus_pure_shuf_posthoc_only_G1_L2_8_gain_cv2": round(jpl_vs_shuf_g1, 6),
            "best_usable_swap_by_k": {f"k_{k}": v for k, v in sorted(best_usable_swap_by_k.items())},
            "best_usable_swap_by_k_formal_logic_295": {f"k_{k}": v for k, v in sorted(best_usable_swap_by_k_lg.items())},
            "ratio_trained_all_on_over_best_usable_swap_k256": ratio_vs_256,
            "ratio_trained_all_on_over_best_usable_swap_any_k": ratio_vs_best_any,
        },
        "item43_token_sliced_analysis": {
            "status_note": "Descriptive, no claim rests on it; does not replace the ARN skill census as the relational measure.",
            "pre_stated_question": (
                "Is alignment's share of plain training's gain [(pure_jpl - pure_shuf) / (plain_ce - base)] larger "
                "on structure-dependent slices (formal_logic conclusion tokens, and A1 d = +1 after clause-end read) "
                "than its all-token share (about 38% on held_myth at matched norm)?"
            ),
            "item43a_preceding_read_bin_definition": "dp = target_pos - max(pt <= target_pos): d_0 (dp==0), d_plus1 (dp==1), d_plus2_to_plus4 (2<=dp<=4), d_plus5_and_beyond (dp>=5)",
            "item43b_formal_logic_conclusion_rule_meta": lg_conc_meta,
            "world_myth_234_common_stage1_by_slice": item43_wm_stage1,
            "formal_logic_295_stage1_by_slice": item43_lg_stage1,
            "formal_logic_295_swap_by_depth": swap_results_lg,
        },
        "stage1_by_config": stage1_by_cfg,
        "stage1_true_minus_shuf_contrasts": stage1_contrasts,
        "swap_by_depth": swap_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 2_500_000:
        txt = json.dumps(report, separators=(",", ":"))
    args.out_json.write_text(txt)
    print(f"\n[234-COMMON + ITEM43 DONE] ratio_vs_k256={ratio_vs_256} ratio_vs_any={ratio_vs_best_any} | saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
