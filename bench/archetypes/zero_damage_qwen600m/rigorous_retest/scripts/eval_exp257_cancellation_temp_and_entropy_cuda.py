"""Eval-Only Additions (1-4) to Exp 257 Downstream-Cancellation Diagnostic.

Zero retraining: loads the exact saved unmerged LoRA adapters from
`results_cancellation_diag/adapters/{arm}_s{seed}.pt` for both arms
(`true_stratified_r3`, `shuffle_within_domain`) and all 5 seeds (`101..105`).

Computes in exact canonical FP32 across `base`, `(a) all_on`, `(b) zero_L15_20`,
and `(c) zero_L2_14` on `held_gut` (100 passages), canonical `WikiText-2`
(62 articles, 512-tok chunks), and `dev_code` (399 Exp 258 functions):
  1. Raw NLL (T=1), 2-fold CV scalar temperature-scaled NLL (T in [0.80..1.40],
     step 0.02, per condition and per set), fitted `cv2_T` & `oracle_best_T`,
     and exact mean predictive entropy H(p) at T=1.
  2. Paired contrasts with BOTH 5-seed paired t-CI (df=4) AND 10k item-level
     paired bootstrap 95% CI, both raw (T=1) and temperature-scaled (cv2):
       - `true (b) - true (a)`          (how much was cancelled)
       - `true (b) - shuffled (b)`      (is the uncancelled gain specific to true alignment)
       - `true (c) - shuffled (c)`      (is the counter-shift generic)
       - `true/shuf (b) - base` and `true/shuf (c) - base` (does (b) survive scaling
         and does (c) return to base after scaling?)
  3. Explicit call per text set against the pre-stated readings, stating explicitly
     whether `(b) = (a) = base` is excluded, and enforcing Rule 4:
     DO NOT call it a cancelled alignment benefit unless:
       (i) same sign in >= 4 of 5 seeds,
       (ii) `true (b)` beats `shuffled (b)`, AND
       (iii) the gain survives temperature scaling.
"""
import gc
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
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
for p in (str(ROOT), str(EXP258_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev  # noqa: E402
import recipe_rigorous as rec  # noqa: E402
import run_exp257_cancellation_diagnostic_cuda as diag257  # noqa: E402

SEEDS = [101, 102, 103, 104, 105]
ARMS = ("true_stratified_r3", "shuffle_within_domain")
CONDS = ("a_all_on", "b_zero_L15_20", "c_zero_L2_14")
T_GRID = [round(0.80 + 0.02 * i, 2) for i in range(31)]  # 0.80 .. 1.40
T1_IDX = T_GRID.index(1.0)
OUT_DIR = ROOT / "results_cancellation_diag"
ADAPTER_DIR = OUT_DIR / "adapters"


def load_canonical_sets(tok, paths, d_c):
    """Exact same canonical FP32 sequences & item groups as `eval_rigorous.py`."""
    # 1. held_gut (100 passages)
    ev_rows = [json.loads(l) for l in open(paths["plato_dir"] / "eval_passages.jsonl") if l.strip()]
    gut_rows = [r for r in ev_rows if r["domain"] == "held_gut"][:100]
    gut_seqs, gut_grps = [], []
    for i, r in enumerate(gut_rows):
        ids = tok.encode(r["text"], add_special_tokens=False)
        if len(ids) >= 2:
            gut_seqs.append(ids)
            gut_grps.append(i)

    # 2. canonical WikiText-2 (62 articles, 512-tok chunks)
    lines = json.loads((paths["data_dir"] / "wikitext2_raw_test.json").read_text())
    articles, cur = [], []
    for line in lines:
        if re.match(r"^\s*=\s[^=]+=\s*$", line) and cur:
            txt = "".join(cur).strip()
            if len(txt) >= 100:
                articles.append(txt)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        txt = "".join(cur).strip()
        if len(txt) >= 100:
            articles.append(txt)
    wt_seqs, wt_grps = [], []
    for ai, art in enumerate(articles):
        ids = tok.encode(art, add_special_tokens=False)
        for st in range(0, len(ids), 512):
            ch = ids[st : st + 512]
            if len(ch) >= 2:
                wt_seqs.append(ch)
                wt_grps.append(ai)

    # 3. dev_code (399 Exp 258 held-out functions)
    ev_f, ev_o = d_c["ev_ids_flat"], d_c["ev_ids_off"]
    code_seqs, code_grps = [], []
    for i in range(len(ev_o) - 1):
        ids = ev_f[int(ev_o[i]):int(ev_o[i + 1])].astype(np.int64).tolist()
        if len(ids) >= 2:
            code_seqs.append(ids)
            code_grps.append(i)

    return {
        "held_gut": (gut_seqs, gut_grps),
        "wikitext2": (wt_seqs, wt_grps),
        "dev_code": (code_seqs, code_grps),
    }


@torch.no_grad()
def eval_set_temp_and_entropy_fp32(model, seqs, groups, pad_id, dev, batch_size=8):
    """Single FP32 forward pass per batch computing:
       - per-item NLL across all 31 temperatures T in T_GRID (exact 2-fold CV by item group)
       - per-item predictive entropy H(p) at T=1
       Returns scalar summaries + exact per-item raw/cv2 NLL sums and entropy sums for item bootstrap."""
    model.eval()
    uniq_g = sorted(set(groups))
    g_to_idx = {g: i for i, g in enumerate(uniq_g)}
    n_items = len(uniq_g)
    nT = len(T_GRID)

    item_nll = np.zeros((n_items, nT), dtype=np.float64)
    item_ent = np.zeros(n_items, dtype=np.float64)
    item_tok = np.zeros(n_items, dtype=np.int64)

    for s in range(0, len(seqs), batch_size):
        batch = seqs[s : s + batch_size]
        b_grps = groups[s : s + batch_size]
        ml = max(len(x) for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[bi, : len(ids)] = 1
        logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
        for bi, (ids, grp) in enumerate(zip(batch, b_grps)):
            L = len(ids) - 1
            gi = g_to_idx[grp]
            lg = logits[bi, :L].float()
            tgt = inp[bi, 1 : L + 1]
            # Exact predictive entropy at T=1: H = -sum p log p
            lp1 = F.log_softmax(lg, dim=-1)
            ent_sum = float((-(lp1.exp() * lp1).sum(dim=-1)).sum().item())
            item_ent[gi] += ent_sum
            item_tok[gi] += L
            # Fast temperature grid NLL using exact logsumexp(lg / T) - lg[tgt] / T
            tgt_lg = lg.gather(1, tgt.unsqueeze(1)).squeeze(1)  # (L,)
            for ti, T in enumerate(T_GRID):
                invT = 1.0 / T
                lse = torch.logsumexp(lg * invT, dim=-1)
                item_nll[gi, ti] += float((lse - tgt_lg * invT).sum().item())
        del logits, inp, attn
    torch.cuda.empty_cache()

    # Exact 2-fold CV by unique item index (even vs odd — matches run_f6_canonical_and_dose_matched.py!)
    folds = np.array([i % 2 for i in range(n_items)], dtype=np.int32)
    tot_tok = int(item_tok.sum())
    tot_nll_by_T = item_nll.sum(axis=0) / max(1, tot_tok)
    best_oracle_i = int(np.argmin(tot_nll_by_T))

    cv2_T = []
    item_cv2_nll_sum = np.zeros(n_items, dtype=np.float64)
    for f in (0, 1):
        tr_m = folds != f
        te_m = folds == f
        ti = int(np.argmin(item_nll[tr_m].sum(axis=0) / max(1, int(item_tok[tr_m].sum()))))
        cv2_T.append(T_GRID[ti])
        item_cv2_nll_sum[te_m] = item_nll[te_m, ti]

    return {
        "nll_T1": round(float(tot_nll_by_T[T1_IDX]), 6),
        "cv2_nll": round(float(item_cv2_nll_sum.sum() / max(1, tot_tok)), 6),
        "cv2_T": cv2_T,
        "oracle_best_T": T_GRID[best_oracle_i],
        "oracle_best_nll": round(float(tot_nll_by_T[best_oracle_i]), 6),
        "mean_entropy": round(float(item_ent.sum() / max(1, tot_tok)), 6),
        "n_items": int(n_items),
        "n_tokens": tot_tok,
        "item_raw_sum": [round(float(x), 6) for x in item_nll[:, T1_IDX]],
        "item_cv2_sum": [round(float(x), 6) for x in item_cv2_nll_sum],
        "item_ent_sum": [round(float(x), 6) for x in item_ent],
        "item_tok": [int(x) for x in item_tok],
    }


def make_paired_contrast(a_list, b_list, scalar_k, sum_k, tok_k):
    """Compute BOTH 5-seed paired t-CI (df=4) AND 10k item-level paired bootstrap 95% CI for (A - B)."""
    if isinstance(b_list, dict):
        b_list = [b_list for _ in a_list]
    va = [x[scalar_k] for x in a_list]
    vb = [x[scalar_k] for x in b_list]
    diffs = [x - y for x, y in zip(va, vb)]
    seed_st = diag257.sample_stats(diffs)
    n_neg = int(sum(1 for d in diffs if d < 0.0))
    n_pos = int(sum(1 for d in diffs if d > 0.0))
    seed_st["seeds_negative"] = n_neg
    seed_st["seeds_positive"] = n_pos
    ib = diag257.item_bootstrap_nll(
        [x[sum_k] for x in a_list],
        [x[sum_k] for x in b_list],
        a_list[0][tok_k],
    )
    return {
        "mean_a": round(float(np.mean(va)), 6),
        "mean_b": round(float(np.mean(vb)), 6),
        "paired_seed": seed_st,
        "item_boot": ib,
        "dual_ci95_excludes_zero": bool(seed_st["excludes_zero"] and ib["excludes_zero"]),
    }


def main():
    t0 = time.time()
    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(ev.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    sets = load_canonical_sets(tok, paths, d_c)

    # 1. Base evaluation (canonical FP32 raw NLL, 2-fold CV temp NLL, fitted T, entropy)
    base_eval = {}
    for sname, (seqs, grps) in sets.items():
        base_eval[sname] = eval_set_temp_and_entropy_fp32(model, seqs, grps, pad_id, dev, batch_size=8)
        r = base_eval[sname]
        print(f"[BASE:{sname:9s}] T1={r['nll_T1']:.6f} cv2={r['cv2_nll']:.6f} T={r['cv2_T']} H={r['mean_entropy']:.5f}", flush=True)
    assert abs(base_eval["held_gut"]["nll_T1"] - 4.042420) < 2e-4
    assert abs(base_eval["wikitext2"]["nll_T1"] - 3.291073) < 2e-4
    assert abs(base_eval["dev_code"]["nll_T1"] - 1.235318) < 2e-4

    # Attach wrappers once so we simply swap saved LoRA A/B weights per (arm, seed) with zero base drift!
    wrappers = []
    for li in rec.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mod_name, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = rec.LoRALinearWrap(getattr(parent, attr), r=24, alpha=24.0)
            setattr(parent, attr, w)
            wrappers.append((f"L{li}.{mod_name}", li, parent, attr, w))

    # 2. Evaluate all saved adapters across both arms x 5 seeds x 3 conditions
    all_runs = {arm: {cn: {sn: [] for sn in sets} for cn in CONDS} for arm in ARMS}
    cond_masks = {
        "a_all_on": lambda li: True,
        "b_zero_L15_20": lambda li: li <= 14,
        "c_zero_L2_14": lambda li: li >= 15,
    }

    try:
        for arm in ARMS:
            for sd in SEEDS:
                ap = ADAPTER_DIR / f"{arm}_s{sd}.pt"
                assert ap.exists(), f"Missing saved adapter {ap}!"
                state = torch.load(ap, map_location="cpu", weights_only=True)
                with torch.no_grad():
                    for tag, li, _, _, w in wrappers:
                        st = state[tag]
                        w.lora_A.copy_(st["lora_A"].to(dev))
                        w.lora_B.copy_(st["lora_B"].to(dev))
                        w.scale = float(st["scale"])
                for cn in CONDS:
                    keep_fn = cond_masks[cn]
                    for _, li, _, _, w in wrappers:
                        w.active = bool(keep_fn(li))
                    parts = []
                    for sname, (seqs, grps) in sets.items():
                        res = eval_set_temp_and_entropy_fp32(model, seqs, grps, pad_id, dev, batch_size=8)
                        all_runs[arm][cn][sname].append({"seed": sd, **res})
                        parts.append(f"{sname}:T1={res['nll_T1']:.5f}/cv2={res['cv2_nll']:.5f}/T={res['cv2_T'][0]:.2f}/H={res['mean_entropy']:.4f}")
                    print(f"[ADD:{arm} s={sd} {cn:13s}] " + " | ".join(parts), flush=True)
    finally:
        for _, _, parent, attr, w in wrappers:
            setattr(parent, attr, w.base)
        del wrappers; gc.collect(); torch.cuda.empty_cache()

    # 3. Build complete per-arm x condition summaries, paired contrasts (raw & temp-scaled), and Rule 4 calls
    per_arm_cond = {}
    for arm in ARMS:
        per_arm_cond[arm] = {}
        for cn in CONDS:
            per_arm_cond[arm][cn] = {}
            for sname in sets:
                rs = all_runs[arm][cn][sname]
                per_arm_cond[arm][cn][sname] = {
                    "nll_T1": diag257.sample_stats([r["nll_T1"] for r in rs]),
                    "cv2_nll": diag257.sample_stats([r["cv2_nll"] for r in rs]),
                    "cv2_T_per_seed": [r["cv2_T"] for r in rs],
                    "mean_fitted_T": round(float(np.mean([0.5 * (r["cv2_T"][0] + r["cv2_T"][1]) for r in rs])), 4),
                    "mean_entropy": diag257.sample_stats([r["mean_entropy"] for r in rs]),
                }

    contrasts_by_set = {}
    calls_by_set = {}
    for sname in sets:
        tb = all_runs["true_stratified_r3"]["b_zero_L15_20"][sname]
        ta = all_runs["true_stratified_r3"]["a_all_on"][sname]
        tc = all_runs["true_stratified_r3"]["c_zero_L2_14"][sname]
        sb = all_runs["shuffle_within_domain"]["b_zero_L15_20"][sname]
        sa = all_runs["shuffle_within_domain"]["a_all_on"][sname]
        sc_r = all_runs["shuffle_within_domain"]["c_zero_L2_14"][sname]
        bs = base_eval[sname]

        c_set = {}
        pairs = [
            ("true_b_minus_true_a", tb, ta),
            ("true_b_minus_shuf_b", tb, sb),
            ("true_c_minus_shuf_c", tc, sc_r),
            ("true_b_minus_base", tb, bs),
            ("true_c_minus_base", tc, bs),
            ("shuf_b_minus_shuf_a", sb, sa),
            ("shuf_b_minus_base", sb, bs),
            ("shuf_c_minus_base", sc_r, bs),
        ]
        for pname, la, lb in pairs:
            c_set[pname] = {
                "raw_T1": make_paired_contrast(la, lb, "nll_T1", "item_raw_sum", "item_tok"),
                "temp_scaled_cv2": make_paired_contrast(la, lb, "cv2_nll", "item_cv2_sum", "item_tok"),
                "entropy_T1": make_paired_contrast(la, lb, "mean_entropy", "item_ent_sum", "item_tok"),
            }
        contrasts_by_set[sname] = c_set

        # Enforce pre-stated reading & Rule 4 strictly!
        tb_ta_raw = c_set["true_b_minus_true_a"]["raw_T1"]
        tb_ta_cv2 = c_set["true_b_minus_true_a"]["temp_scaled_cv2"]
        tb_sb_raw = c_set["true_b_minus_shuf_b"]["raw_T1"]
        tb_sb_cv2 = c_set["true_b_minus_shuf_b"]["temp_scaled_cv2"]
        tb_bs_raw = c_set["true_b_minus_base"]["raw_T1"]
        tb_bs_cv2 = c_set["true_b_minus_base"]["temp_scaled_cv2"]
        tc_bs_cv2 = c_set["true_c_minus_base"]["temp_scaled_cv2"]

        # Is `(b) = (a) = base` excluded?
        b_eq_a_eq_base_excluded_raw = bool(tb_ta_raw["dual_ci95_excludes_zero"] or tb_bs_raw["dual_ci95_excludes_zero"])
        b_eq_a_eq_base_excluded_cv2 = bool(tb_ta_cv2["dual_ci95_excludes_zero"] or tb_bs_cv2["dual_ci95_excludes_zero"])

        # Rule 4 checklist for "cancelled alignment benefit":
        # (1) same sign (< 0, i.e. (b) better than (a) and base) in >= 4 of 5 seeds
        r4_sign_raw = bool(tb_ta_raw["paired_seed"]["seeds_negative"] >= 4 and tb_bs_raw["paired_seed"]["seeds_negative"] >= 4)
        r4_sign_cv2 = bool(tb_ta_cv2["paired_seed"]["seeds_negative"] >= 4 and tb_bs_cv2["paired_seed"]["seeds_negative"] >= 4)
        # (2) true (b) beats shuffled (b) (dual 95% CI < 0)
        r4_true_beats_shuf_raw = bool(tb_sb_raw["dual_ci95_excludes_zero"] and tb_sb_raw["paired_seed"]["mean"] < 0)
        r4_true_beats_shuf_cv2 = bool(tb_sb_cv2["dual_ci95_excludes_zero"] and tb_sb_cv2["paired_seed"]["mean"] < 0)
        # (3) gain survives temperature scaling (true (b) beats BOTH true (a), base, AND shuffled (b) after cv2 T*)
        r4_survives_temp = bool(
            r4_sign_cv2
            and r4_true_beats_shuf_cv2
            and tb_ta_cv2["dual_ci95_excludes_zero"] and tb_ta_cv2["paired_seed"]["mean"] < 0
            and tb_bs_cv2["dual_ci95_excludes_zero"] and tb_bs_cv2["paired_seed"]["mean"] < 0
        )

        # Does (c) return to base after scaling?
        c_returns_to_base_after_scaling = bool(not tc_bs_cv2["dual_ci95_excludes_zero"] or abs(tc_bs_cv2["paired_seed"]["mean"]) < 0.002)

        if r4_survives_temp:
            call = "CANCELLED_ALIGNMENT_BENEFIT_CONFIRMED_UNDER_RULE4"
        elif r4_sign_raw and tb_ta_raw["paired_seed"]["mean"] < 0 and not r4_true_beats_shuf_cv2:
            call = "NOT_ALIGNMENT_SPECIFIC_OR_TEMP_SOFTENING_RULE4_NOT_MET"
        elif tb_ta_raw["dual_ci95_excludes_zero"] and tb_ta_raw["paired_seed"]["mean"] > 0:
            call = "BLOCKS_15_20_WERE_REPAIRING_DAMAGE"
        else:
            call = "NULL_OR_MIXED_RULE4_NOT_MET"

        calls_by_set[sname] = {
            "call": call,
            "b_eq_a_eq_base_excluded_raw": b_eq_a_eq_base_excluded_raw,
            "b_eq_a_eq_base_excluded_after_temp_scaling": b_eq_a_eq_base_excluded_cv2,
            "rule4_same_sign_ge4_of_5_raw": r4_sign_raw,
            "rule4_same_sign_ge4_of_5_temp_scaled": r4_sign_cv2,
            "rule4_true_b_beats_shuf_b_raw": r4_true_beats_shuf_raw,
            "rule4_true_b_beats_shuf_b_temp_scaled": r4_true_beats_shuf_cv2,
            "rule4_passes_all_three_criteria": r4_survives_temp,
            "c_returns_to_base_after_temp_scaling": c_returns_to_base_after_scaling,
        }
        print(f"[CALL:{sname:9s}] {call} | excl_raw={b_eq_a_eq_base_excluded_raw} excl_cv2={b_eq_a_eq_base_excluded_cv2} | Rule4={r4_survives_temp}", flush=True)

    add_report = {
        "eval_only_same_saved_adapters": True,
        "evaluator_sha256": ev.evaluator_sha256(),
        "T_grid": [T_GRID[0], T_GRID[-1], len(T_GRID)],
        "base": {sn: {k: v for k, v in base_eval[sn].items() if not k.startswith("item_")} for sn in sets},
        "by_arm_condition": per_arm_cond,
        "paired_contrasts": contrasts_by_set,
        "pre_stated_calls_and_rule4": calls_by_set,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    add_p = OUT_DIR / "exp257_cancellation_temp_entropy_report.json"
    add_p.write_text(json.dumps(add_report, indent=2))

    # Merge into main diagnostic report if already present
    main_p = OUT_DIR / "exp257_cancellation_diagnostic_report.json"
    if main_p.exists():
        main_rep = json.loads(main_p.read_text())
        main_rep["additions_1_to_4_temp_entropy_and_rule4"] = add_report
        main_p.write_text(json.dumps(main_rep, indent=2))
        print(f"[ADD] Merged additions 1-4 into {main_p}", flush=True)
    print(f"[ADD] COMPLETE in {time.time()-t0:.1f}s! Saved {add_p}", flush=True)


if __name__ == "__main__":
    main()
