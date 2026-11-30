#!/usr/bin/env python3
"""
Pre-Registered Item 114 — Base vs. Chat-Tuned PRIMARY Comparison (Shape + Archetypes, CPU Scoring).

STATUS: PRIMARY PRE-REGISTERED COMPARISON (Referee Note Item 114; committed BEFORE any Wave B1/B2 GPU
states exist or are scored; forward passes ONLY, single stack & precision = PyTorch 2.15.0 + transformers
5.22.2 BF16 CUDA, raw text input, native BOS per amended Item 84f/85 gate, zero training, zero paper edits).

Protocol (Item 114a-114g):
  - Llama-3.1-8B is out (gated, not approved on local tokens; do NOT request access), so BOTH line-ups
    have THREE consensus teachers and ONE held-out target:
      * base: google/gemma-4-E4B, Qwen/Qwen3.5-9B-Base, mistralai/Mistral-7B-v0.3 -> allenai/Olmo-3-1025-7B
      * chat: google/gemma-4-E4B-it, Qwen/Qwen3.5-9B, mistralai/Mistral-7B-Instruct-v0.3 -> allenai/Olmo-3-7B-Instruct
  - Exact Sec. 4.1 passages (`passages.jsonl` 3,598 train / `eval_passages.jsonl` 1,000 eval, 400 groups),
    PUNCT clause-end read points, top-256 PCA (train-only), 10-iteration GPA (train-only), 2-fold
    domain-stratified group-aware out-of-sample Procrustes (`seed=2288`, `plato_data.py`).
  - Item 114a outcomes at 30 / 50 / 70 / 85% depth:
      * S1: consensus -> held-out R^2_frob
      * S2: consensus minus best single teacher (10k 400-group bootstrap CI)
      * S3: mean pairwise post-GPA held-out cosine among the 3 teachers
  - Item 114b Stack Gate BEFORE reading (a):
      * Chat line-up under BF16 PyTorch stack must show S2 > 0 (consensus > best single teacher on held-out
        OLMo 3 Instruct with 10k group-bootstrap 95% CI excluding 0). Reports distance from published MLX values.
        If gate fails, (a) is recorded as descriptive only.
  - Item 114c PRIMARY for shape:
      * S1 at 30% depth, `base - chat`, paired over the 400 passage groups, 10k group-bootstrap 95% CI ->
        `"base higher"` (CI > 0), `"chat higher"` (CI < 0), or `"no difference"` (CI includes 0).
  - Item 114d Same shape?:
      * `base consensus -> chat held-out`, `chat consensus -> base held-out`, and direct `base <-> chat` R^2
        for every family (`gemma4_e4b`, `qwen35_9b`, `mistral7b`, `olmo3_7b`, plus `gemma4_31b`, `qwen3_06b`).
  - Item 114e Archetypes (base minus chat for EVERY pair in Item 111a at 50 / 70 / 85%, Bonferroni-3, paired CIs):
      * Item 108 ATU tale-type accuracy in the `lexically_adversarial` stratum
      * Item 109 `Q_jung7 - PCA7_setcent` AND predicted-5-pairing cosine
      * Item 110 `(model - TF-IDF)` for Jung-inspired minus workplace (`far_vs_far` AND `far_vs_near`)
  - Item 114f Reading Rule (two-sided):
      * `"Base models carry more"` iff direction holds for `gemma-4-31B` pair AND `>= 4` of the 5 other pairs,
        each with its Bonferroni-3 paired CI excluding 0. Same rule in reverse -> `"chat tuning adds"`.
        Anything else -> `"mixed"`.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import zlib

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
REPO_ARCH = REPO_ROOT / "bench" / "archetypes"
V6_DIR = REPO_ROOT / "scripts" / "v6"

for _p in (str(REPO_ARCH), str(REPO_ARCH / "fluent"), str(V6_DIR), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import named_arch235 as NA235  # noqa: E402
import nonjung_roles237 as NJ237  # noqa: E402
import plato_data as PD  # noqa: E402
import real_myth_basis239 as R239  # noqa: E402
import run_exploratory_item107_sec444_lexical_audit_cpu as i107  # noqa: E402
import run_exploratory_item108_110_partb_cpu as i108  # noqa: E402
import run_exploratory_item109_claim_c_recheck_cpu as i109  # noqa: E402
import valence_ctrl234 as V234  # noqa: E402

DEPTHS_SHAPE = (30, 50, 70, 85)
DEPTHS_ARCH = (50, 70, 85)
BASE_TEACHERS = ("gemma4_e4b_base", "qwen35_9b_base", "mistral7b_base")
CHAT_TEACHERS = ("gemma4_e4b", "qwen35_9b", "mistral7b")
BASE_TARGET = "olmo3_7b_base"
CHAT_TARGET = "olmo3_7b"

ALL_6_PAIRS_111A = (
    ("gemma4_31b", "gemma4_31b_base", "gemma4_31b"),
    ("gemma4_e4b", "gemma4_e4b_base", "gemma4_e4b"),
    ("qwen35_9b", "qwen35_9b_base", "qwen35_9b"),
    ("qwen3_06b", "qwen3_06b_base", "qwen3_06b"),
    ("mistral7b", "mistral7b_base", "mistral7b"),
    ("olmo3_7b", "olmo3_7b_base", "olmo3_7b"),
)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _slice_pts_keep(pts: np.ndarray, cnts: np.ndarray, ok: np.ndarray, keep_mask: np.ndarray) -> np.ndarray:
    """Slice concatenated point matrix `pts` (only rows where ok[i]==True) down to `keep_mask` (subset of ok)."""
    out = []
    pos = 0
    for i in range(len(ok)):
        if ok[i]:
            c = int(cnts[i])
            if keep_mask[i]:
                out.append(pts[pos : pos + c])
            pos += c
    return np.concatenate(out, axis=0).astype(np.float64)


def _sec41_2fold_procrustes_group_errors(src_ev: np.ndarray, tgt_ev: np.ndarray, group_ids: list, domains: list):
    """Exact Sec. 4.1 2-fold domain-stratified group-aware Procrustes returning per-group (g_sse, g_sst, r2_frob)."""
    dom_groups = defaultdict(list)
    seen_g = set()
    for g, d in zip(group_ids, domains):
        if g not in seen_g:
            seen_g.add(g)
            dom_groups[d].append(g)
    g_fold = {}
    rng = random.Random(2288)
    for d in sorted(dom_groups):
        gs = list(dom_groups[d])
        rng.shuffle(gs)
        half = len(gs) // 2
        for i, g in enumerate(gs):
            g_fold[g] = 0 if i < half else 1
    folds = np.array([g_fold[g] for g in group_ids], dtype=np.int32)

    pred_full = np.empty_like(tgt_ev, dtype=np.float64)
    for test_f in (0, 1):
        m_tr, m_te = folds != test_f, folds == test_f
        params = PD.fit_procrustes_map(src_ev[m_tr], tgt_ev[m_tr])
        pred_full[m_te] = PD.apply_procrustes_map(src_ev[m_te], params)

    uniq_g = sorted(set(group_ids))
    g2i = {g: i for i, g in enumerate(uniq_g)}
    gids = np.array([g2i[g] for g in group_ids], dtype=np.int32)
    ng = len(uniq_g)
    mu_t = tgt_ev.mean(axis=0, keepdims=True)
    row_sse = np.sum((tgt_ev - pred_full) ** 2, axis=1)
    row_sst = np.sum((tgt_ev - mu_t) ** 2, axis=1)
    g_sse = np.bincount(gids, weights=row_sse, minlength=ng).astype(np.float64)
    g_sst = np.bincount(gids, weights=row_sst, minlength=ng).astype(np.float64)
    r2 = 1.0 - float(g_sse.sum()) / max(1e-12, float(g_sst.sum()))
    return g_sse, g_sst, float(r2)


def _boot_r2_diff(sse_a, sst_a, sse_b, sst_b, seed: int, n_boot: int = 10000) -> dict:
    ng = len(sse_a)
    r_a = 1.0 - float(sse_a.sum()) / max(1e-12, float(sst_a.sum()))
    r_b = 1.0 - float(sse_b.sum()) / max(1e-12, float(sst_b.sum()))
    obs = r_a - r_b
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for st in range(0, n_boot, 1000):
        m = min(1000, n_boot - st)
        idx = rng.integers(0, ng, size=(m, ng))
        W = np.zeros((m, ng), dtype=np.float64)
        np.add.at(W, (np.arange(m)[:, None], idx), 1.0)
        ra_b = 1.0 - (W @ sse_a) / np.maximum(1e-12, W @ sst_a)
        rb_b = 1.0 - (W @ sse_b) / np.maximum(1e-12, W @ sst_b)
        vals[st : st + m] = ra_b - rb_b
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "r2_a": round(r_a, 5),
        "r2_b": round(r_b, 5),
        "diff": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
    }


def _mean_pairwise_cosine(ev_aligned_list: list) -> float:
    cs = []
    for i in range(len(ev_aligned_list)):
        A = ev_aligned_list[i] / np.maximum(1e-12, np.linalg.norm(ev_aligned_list[i], axis=1, keepdims=True))
        for j in range(i + 1, len(ev_aligned_list)):
            B = ev_aligned_list[j] / np.maximum(1e-12, np.linalg.norm(ev_aligned_list[j], axis=1, keepdims=True))
            cs.append(float(np.sum(A * B, axis=1).mean()))
    return round(float(np.mean(cs)), 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states-dir", type=Path, required=True, help="Directory with BF16 sec41_states_*.npz, partb_states_*.npz, item109b_states_*.npz")
    ap.add_argument("--plato-dir", type=Path, default=SYS_ROOT / "bench/archetypes/fluent/plato")
    ap.add_argument("--folk-dir", type=Path, default=SYS_ROOT / "datasets/folklore_local_data")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "prereg_item114_base_vs_chat_report.json")
    args = ap.parse_args()
    t0 = time.time()

    # ---- PART 1: SHAPE (Items 114a - 114d) ----
    tr_rows = [json.loads(l) for l in open(args.plato_dir / "passages.jsonl", encoding="utf-8") if l.strip()]
    ev_rows = [json.loads(l) for l in open(args.plato_dir / "eval_passages.jsonl", encoding="utf-8") if l.strip()]

    shape_models = list(BASE_TEACHERS) + [BASE_TARGET] + list(CHAT_TEACHERS) + [CHAT_TARGET]
    sec41_npzs = {m: np.load(args.states_dir / f"sec41_states_{m}.npz") for m in shape_models}

    # Joint intersection mask across all 8 shape models so base & chat are paired on IDENTICAL passages & 400 groups
    tr_keep = np.ones(len(tr_rows), dtype=bool)
    ev_keep = np.ones(len(ev_rows), dtype=bool)
    for m, d in sec41_npzs.items():
        tr_keep &= d["tr_ok"].astype(bool)
        ev_keep &= d["ev_ok"].astype(bool)

    ev_gids, ev_doms = [], []
    for i, r in enumerate(ev_rows):
        if ev_keep[i]:
            ns = int(len(r["segs"]))
            ev_gids.extend([str(r["group_id"])] * ns)
            ev_doms.extend([str(r["domain"])] * ns)
    n_groups = len(set(ev_gids))

    shape_by_depth = {}
    for dep in DEPTHS_SHAPE:
        dk = f"d{dep}"
        Z_tr, Z_ev = {}, {}
        for m in shape_models:
            Xtr = _slice_pts_keep(sec41_npzs[m][f"tr_pts_{dep}"], sec41_npzs[m]["tr_cnt"], sec41_npzs[m]["tr_ok"], tr_keep)
            Xev = _slice_pts_keep(sec41_npzs[m][f"ev_pts_{dep}"], sec41_npzs[m]["ev_cnt"], sec41_npzs[m]["ev_ok"], ev_keep)
            Z_tr[m], Z_ev[m], _ = PD.pca_project(Xtr, Xev, d_out=256)

        C_base_tr, C_base_ev, _, ev_al_base, _ = PD.generalized_procrustes_consensus([Z_tr[m] for m in BASE_TEACHERS], [Z_ev[m] for m in BASE_TEACHERS], n_iters=10)
        C_chat_tr, C_chat_ev, _, ev_al_chat, _ = PD.generalized_procrustes_consensus([Z_tr[m] for m in CHAT_TEACHERS], [Z_ev[m] for m in CHAT_TEACHERS], n_iters=10)

        def _eval_lineup(C_ev, teachers, tgt_key, tag):
            sse_c, sst_t, r2_c = _sec41_2fold_procrustes_group_errors(C_ev, Z_ev[tgt_key], ev_gids, ev_doms)
            singles = {}
            for tm in teachers:
                sse_s, _, r2_s = _sec41_2fold_procrustes_group_errors(Z_ev[tm], Z_ev[tgt_key], ev_gids, ev_doms)
                singles[tm] = (sse_s, r2_s)
            best_t = max(singles, key=lambda k: singles[k][1])
            s2_boot = _boot_r2_diff(sse_c, sst_t, singles[best_t][0], sst_t, _det_seed(f"114|S2|{tag}|{dep}"))
            return {
                "S1_consensus_r2_frob": round(r2_c, 5),
                "best_single_teacher": best_t,
                "best_single_r2_frob": round(singles[best_t][1], 5),
                "all_singles_r2_frob": {k: round(v[1], 5) for k, v in singles.items()},
                "S2_consensus_minus_best_single": s2_boot,
                "_sse_c": sse_c,
                "_sst_t": sst_t,
            }

        res_b = _eval_lineup(C_base_ev, BASE_TEACHERS, BASE_TARGET, "base")
        res_c = _eval_lineup(C_chat_ev, CHAT_TEACHERS, CHAT_TARGET, "chat")
        res_b["S3_mean_pairwise_post_gpa_cosine"] = _mean_pairwise_cosine(ev_al_base)
        res_c["S3_mean_pairwise_post_gpa_cosine"] = _mean_pairwise_cosine(ev_al_chat)

        s1_diff = _boot_r2_diff(res_b.pop("_sse_c"), res_b.pop("_sst_t"), res_c.pop("_sse_c"), res_c.pop("_sst_t"), _det_seed(f"114|S1_b_minus_c|{dep}"))

        # 114d Same shape?: cross-consensus & direct per-family base <-> chat R^2
        _, _, r2_b2c = _sec41_2fold_procrustes_group_errors(C_base_ev, Z_ev[CHAT_TARGET], ev_gids, ev_doms)
        _, _, r2_c2b = _sec41_2fold_procrustes_group_errors(C_chat_ev, Z_ev[BASE_TARGET], ev_gids, ev_doms)
        fam_direct = {}
        for fam, mb, mc in (("gemma4_e4b", "gemma4_e4b_base", "gemma4_e4b"), ("qwen35_9b", "qwen35_9b_base", "qwen35_9b"), ("mistral7b", "mistral7b_base", "mistral7b"), ("olmo3_7b", "olmo3_7b_base", "olmo3_7b")):
            _, _, r_bc = _sec41_2fold_procrustes_group_errors(Z_ev[mb], Z_ev[mc], ev_gids, ev_doms)
            _, _, r_cb = _sec41_2fold_procrustes_group_errors(Z_ev[mc], Z_ev[mb], ev_gids, ev_doms)
            fam_direct[fam] = {"base_to_chat_r2": round(r_bc, 5), "chat_to_base_r2": round(r_cb, 5), "sym_r2": round(0.5 * (r_bc + r_cb), 5)}

        shape_by_depth[dk] = {
            "base_lineup": res_b,
            "chat_lineup": res_c,
            "S1_base_minus_chat": s1_diff,
            "item114d_same_shape": {
                "base_consensus_to_chat_heldout_r2": round(r2_b2c, 5),
                "chat_consensus_to_base_heldout_r2": round(r2_c2b, 5),
                "direct_family_base_vs_chat_r2": fam_direct,
            },
        }

    # 114b Stack gate at 30% + 114c PRIMARY shape reading
    chat30 = shape_by_depth["d30"]["chat_lineup"]
    stack_gate_passed = bool(chat30["S2_consensus_minus_best_single"]["sig_gt_0"])
    # Published MLX Table 1 (30%, 5-teacher C5 -> olmo3_7b Procrustes = 0.5047, C4 -> 0.5086, best single mistral7b = 0.4022)
    s1_30 = shape_by_depth["d30"]["S1_base_minus_chat"]
    if not stack_gate_passed:
        verdict_114c = "DESCRIPTIVE_ONLY_STACK_GATE_FAILED"
    elif s1_30["sig_gt_0"]:
        verdict_114c = "base higher"
    elif s1_30["sig_lt_0"]:
        verdict_114c = "chat higher"
    else:
        verdict_114c = "no difference"

    # ---- PART 2: ARCHETYPES (Items 114e - 114f) ----
    aft_all = json.loads((args.folk_dir / "aft_real_myths_500.json").read_text(encoding="utf-8"))
    manifest = json.loads((REPO_ARCH / "selfshape/aft_clean248_manifest.json").read_text(encoding="utf-8"))
    keep480 = np.array([bool(m["included"]) for m in manifest], dtype=bool)
    aft_480 = [r for r, k in zip(aft_all, keep480) if k]
    atu_ids = np.array([str(r["atu_id"]) for r in aft_480])
    prov_g = np.array([str(r["adjudicated_provenance"]) for r in aft_480])
    raw_p = np.array([str(r["provenance"]) for r in aft_480])
    divs = np.array([str(r["division"]) for r in aft_480])
    div_names = list(R239.ATU_DIVS)
    div2i = {d: i for i, d in enumerate(div_names)}
    y_a = np.array([div2i[r["division"]] for r in aft_480], dtype=int)
    S_tf_atu = i107._tfidf_cosine_matrix([str(r["text"]) for r in aft_480])

    j_rows = NA235.load_named_arch_data()
    w_rows = NJ237.load_nonjung_data()
    f_rows = json.loads((REPO_ARCH / "selfshape/family_roles239_data.json").read_text(encoding="utf-8"))
    j_s = np.array([int(r["setting_id"]) for r in j_rows], dtype=np.int32)
    j_r = np.array([NA235.ARCHETYPES.index(str(r["archetype"])) for r in j_rows], dtype=np.int32)
    w_s = np.array([int(r["setting_id"]) for r in w_rows], dtype=np.int32)
    w_r = np.array([NJ237.ROLES.index(str(r["role"])) for r in w_rows], dtype=np.int32)
    f_s = np.array([int(r["setting_id"]) for r in f_rows], dtype=np.int32)
    f_r = np.array([R239.FAM_ROLES.index(str(r["role"])) for r in f_rows], dtype=np.int32)
    Sj_tf = i107._tfidf_cosine_matrix([str(r["text"]) for r in j_rows])
    Sw_tf = i107._tfidf_cosine_matrix([str(r["text"]) for r in w_rows])

    arch_by_pair = {}
    for pname, mb, mc in ALL_6_PAIRS_111A:
        pb = args.states_dir / f"partb_states_{mb}.npz"
        pc = args.states_dir / f"partb_states_{mc}.npz"
        if not (pb.exists() and pc.exists()):
            continue
        db, dc = np.load(pb), np.load(pc)
        p109b = args.states_dir / f"item109b_states_{mb}.npz"
        p109c = args.states_dir / f"item109b_states_{mc}.npz"
        d109b = np.load(p109b) if p109b.exists() else None
        d109c = np.load(p109c) if p109c.exists() else None

        p_out = {}
        for dep in DEPTHS_ARCH:
            dk = f"d{dep}"
            # 108 lexically_adversarial: base - chat (Bonf-3 CI: [0.8333, 99.1667])
            rb = i108._score_atu_triplets_by_type(i108._cosine_sim_matrix(db[f"aft480__{dk}__mean_excl_tok0"]), S_tf_atu, atu_ids, prov_g, raw_p, divs)
            rc = i108._score_atu_triplets_by_type(i108._cosine_sim_matrix(dc[f"aft480__{dk}__mean_excl_tok0"]), S_tf_atu, atu_ids, prov_g, raw_p, divs)
            keep = rb["cnts"]["lexically_adversarial"] > 0
            hb, hc, cc = rb["hits"]["lexically_adversarial"][keep], rc["hits"]["lexically_adversarial"][keep], rb["cnts"]["lexically_adversarial"][keep]
            rng = np.random.default_rng(_det_seed(f"114e|108|{pname}|{dep}"))
            ix = rng.integers(0, len(cc), size=(10000, len(cc)))
            b108 = (hb[ix].sum(1) - hc[ix].sum(1)) / np.maximum(1.0, cc[ix].sum(1))
            lo3, hi3 = np.percentile(b108, [0.833333, 99.166667])
            m108 = {
                "base_minus_chat": round(float((hb.sum() - hc.sum()) / cc.sum()), 5),
                "ci_bonf3": [round(float(lo3), 5), round(float(hi3), 5)],
                "sig_base_gt_chat": bool(lo3 > 0.0),
                "sig_chat_gt_base": bool(hi3 < 0.0),
            }

            # 110 (model - TF-IDF) Jung - workplace on BOTH far_vs_far AND far_vs_near (base - chat, Bonf-3)
            m110 = {}
            rjb = i107._score_triplets_by_setting(i108._cosine_sim_matrix(db[f"jung__{dk}__mean_excl_tok0"]), j_s, j_r, 0.5)
            rwb = i107._score_triplets_by_setting(i108._cosine_sim_matrix(db[f"jobs__{dk}__mean_excl_tok0"]), w_s, w_r, 0.5)
            rjc = i107._score_triplets_by_setting(i108._cosine_sim_matrix(dc[f"jung__{dk}__mean_excl_tok0"]), j_s, j_r, 0.5)
            rwc = i107._score_triplets_by_setting(i108._cosine_sim_matrix(dc[f"jobs__{dk}__mean_excl_tok0"]), w_s, w_r, 0.5)
            rjt = i107._score_triplets_by_setting(Sj_tf, j_s, j_r, 0.5)
            rwt = i107._score_triplets_by_setting(Sw_tf, w_s, w_r, 0.5)
            for mode in ("far_vs_far_any_other_s", "far_vs_near"):
                gb = (rjb[mode]["acc_by_setting"] - rjt[mode]["acc_by_setting"]) - (rwb[mode]["acc_by_setting"] - rwt[mode]["acc_by_setting"])
                gc = (rjc[mode]["acc_by_setting"] - rjt[mode]["acc_by_setting"]) - (rwc[mode]["acc_by_setting"] - rwt[mode]["acc_by_setting"])
                dd = gb - gc
                rng2 = np.random.default_rng(_det_seed(f"114e|110|{pname}|{dep}|{mode}"))
                ix2 = rng2.integers(0, len(dd), size=(10000, len(dd)))
                bd = dd[ix2].mean(1)
                lo3, hi3 = np.percentile(bd, [0.833333, 99.166667])
                m110[mode] = {
                    "base_gap": round(float(gb.mean()), 5),
                    "chat_gap": round(float(gc.mean()), 5),
                    "base_minus_chat": round(float(dd.mean()), 5),
                    "ci_bonf3": [round(float(lo3), 5), round(float(hi3), 5)],
                    "sig_base_gt_chat": bool(lo3 > 0.0),
                    "sig_chat_gt_base": bool(hi3 < 0.0),
                }

            # 109 Q_jung7 - PCA7_setcent AND predicted-5-pairing cosine (base - chat, Bonf-3 paired type boot)
            m109 = None
            if d109b is not None and d109c is not None and f"jung__{dk}__mean_excl_tok0" in d109b.files:
                blkb = i109._run_claim_c_block(
                    d109b[f"jung__{dk}__mean_excl_tok0"].astype(np.float64),
                    d109b[f"jobs__{dk}__mean_excl_tok0"].astype(np.float64),
                    d109b[f"fam__{dk}__mean_excl_tok0"].astype(np.float64),
                    d109b[f"aft480__{dk}__mean_excl_tok0"].astype(np.float64),
                    j_r, j_s, w_r, w_s, f_r, f_s, y_a, atu_ids, list(NA235.ARCHETYPES), div2i, run_10k_jung_shuf=False,
                )
                blkc = i109._run_claim_c_block(
                    d109c[f"jung__{dk}__mean_excl_tok0"].astype(np.float64),
                    d109c[f"jobs__{dk}__mean_excl_tok0"].astype(np.float64),
                    d109c[f"fam__{dk}__mean_excl_tok0"].astype(np.float64),
                    d109c[f"aft480__{dk}__mean_excl_tok0"].astype(np.float64),
                    j_r, j_s, w_r, w_s, f_r, f_s, y_a, atu_ids, list(NA235.ARCHETYPES), div2i, run_10k_jung_shuf=False,
                )
                # Paired division-stratified whole-ATU-type bootstrap for base - chat on (Q_jung7 - PCA7_setcent) & 5-pair cos
                Qb_j = R239._centroid_basis_k(d109b[f"jung__{dk}__mean_excl_tok0"].astype(np.float64), j_r, 8, 7)
                Qb_p = i109.A245._setting_centered_pca_basis_k(d109b[f"jung__{dk}__mean_excl_tok0"].astype(np.float64), j_s, 7)
                Qc_j = R239._centroid_basis_k(d109c[f"jung__{dk}__mean_excl_tok0"].astype(np.float64), j_r, 8, 7)
                Qc_p = i109.A245._setting_centered_pca_basis_k(d109c[f"jung__{dk}__mean_excl_tok0"].astype(np.float64), j_s, 7)
                Zab = d109b[f"aft480__{dk}__mean_excl_tok0"].astype(np.float64)
                Zac = d109c[f"aft480__{dk}__mean_excl_tok0"].astype(np.float64)
                Ujb = NA235._ovr_dirs(d109b[f"jung__{dk}__mean_excl_tok0"].astype(np.float64) - d109b[f"jung__{dk}__mean_excl_tok0"].mean(0, keepdims=True), j_r, 8)
                Ujc = NA235._ovr_dirs(d109c[f"jung__{dk}__mean_excl_tok0"].astype(np.float64) - d109c[f"jung__{dk}__mean_excl_tok0"].mean(0, keepdims=True), j_r, 8)
                j2i = {a: i for i, a in enumerate(NA235.ARCHETYPES)}
                vp = [(j2i[ja], div2i[da]) for ja, da in i109.MAPPED_PAIRS_5]

                div_t = []
                for c in range(10):
                    ix_c = np.where(y_a == c)[0]
                    by_t = {}
                    for ii in ix_c:
                        by_t.setdefault(str(atu_ids[ii]), []).append(ii)
                    div_t.append([np.array(v, dtype=int) for v in by_t.values()])
                rng3 = np.random.default_rng(_det_seed(f"114e|109|{pname}|{dep}"))
                d_qp = np.empty(2000, dtype=np.float64)
                d_5p = np.empty(2000, dtype=np.float64)
                for bi in range(2000):
                    parts = []
                    for gs in div_t:
                        parts.extend([gs[g] for g in rng3.integers(0, len(gs), size=len(gs))])
                    ixb = np.concatenate(parts)
                    yb = y_a[ixb]
                    Uab = NA235._ovr_dirs(Zab[ixb] - Zab[ixb].mean(0, keepdims=True), yb, 10)
                    Uac = NA235._ovr_dirs(Zac[ixb] - Zac[ixb].mean(0, keepdims=True), yb, 10)
                    d_qp[bi] = (
                        (np.mean(np.sum((Uab @ Qb_j) ** 2, 1)) - np.mean(np.sum((Uab @ Qb_p) ** 2, 1)))
                        - (np.mean(np.sum((Uac @ Qc_j) ** 2, 1)) - np.mean(np.sum((Uac @ Qc_p) ** 2, 1)))
                    )
                    cb = Ujb @ Uab.T
                    cc = Ujc @ Uac.T
                    d_5p[bi] = float(np.mean([cb[ji, di] - cc[ji, di] for ji, di in vp]))
                lo_qp, hi_qp = np.percentile(d_qp, [0.833333, 99.166667])
                lo_5p, hi_5p = np.percentile(d_5p, [0.833333, 99.166667])
                obs_qp_b = blkb["v_dir_by_basis"]["Q_jung7_labeled"] - blkb["v_dir_by_basis"]["PCA7_jung_setcent"]
                obs_qp_c = blkc["v_dir_by_basis"]["Q_jung7_labeled"] - blkc["v_dir_by_basis"]["PCA7_jung_setcent"]
                obs_5p_b = blkb["predicted_5_pairings"]["mean_cos"]
                obs_5p_c = blkc["predicted_5_pairings"]["mean_cos"]
                m109 = {
                    "Q_jung7_minus_PCA7_setcent": {
                        "base": round(obs_qp_b, 5), "chat": round(obs_qp_c, 5),
                        "base_minus_chat": round(obs_qp_b - obs_qp_c, 5),
                        "ci_bonf3": [round(float(lo_qp), 5), round(float(hi_qp), 5)],
                        "sig_base_gt_chat": bool(lo_qp > 0.0), "sig_chat_gt_base": bool(hi_qp < 0.0),
                    },
                    "predicted_5_pairings_mean_cos": {
                        "base": round(obs_5p_b, 5), "chat": round(obs_5p_c, 5),
                        "base_minus_chat": round(obs_5p_b - obs_5p_c, 5),
                        "ci_bonf3": [round(float(lo_5p), 5), round(float(hi_5p), 5)],
                        "sig_base_gt_chat": bool(lo_5p > 0.0), "sig_chat_gt_base": bool(hi_5p < 0.0),
                    },
                }
            p_out[dk] = {"item108_lex_adv": m108, "item110_fair": m110, "item109_claim_c": m109}
        arch_by_pair[pname] = p_out

    # 114f two-sided reading rule per endpoint (holds for gemma4_31b pair AND >= 4/5 other pairs)
    def _eval_114f_rule(extractor_fn):
        verdicts_by_d = {}
        for dep in DEPTHS_ARCH:
            dk = f"d{dep}"
            if "gemma4_31b" not in arch_by_pair:
                verdicts_by_d[dk] = "PENDING_GEMMA4_31B"
                continue
            g_obj = extractor_fn(arch_by_pair["gemma4_31b"][dk])
            if g_obj is None:
                verdicts_by_d[dk] = "MISSING_DATA"
                continue
            others = [extractor_fn(arch_by_pair[p][dk]) for p, _, _ in ALL_6_PAIRS_111A[1:] if p in arch_by_pair]
            others = [x for x in others if x is not None]
            n_b = sum(1 for x in others if x["sig_base_gt_chat"])
            n_c = sum(1 for x in others if x["sig_chat_gt_base"])
            if g_obj["sig_base_gt_chat"] and n_b >= 4:
                v = "Base models carry more"
            elif g_obj["sig_chat_gt_base"] and n_c >= 4:
                v = "chat tuning adds"
            else:
                v = "mixed"
            verdicts_by_d[dk] = {"verdict": v, "gemma_sig_base": g_obj["sig_base_gt_chat"], "gemma_sig_chat": g_obj["sig_chat_gt_base"], "n_other_sig_base": n_b, "n_other_sig_chat": n_c, "n_other_tested": len(others)}
        return verdicts_by_d

    verdicts_114f = {
        "item108_lex_adv": _eval_114f_rule(lambda d: d["item108_lex_adv"]),
        "item110_far_vs_far": _eval_114f_rule(lambda d: d["item110_fair"]["far_vs_far_any_other_s"]),
        "item110_far_vs_near": _eval_114f_rule(lambda d: d["item110_fair"]["far_vs_near"]),
        "item109_Qjung_minus_PCA7sc": _eval_114f_rule(lambda d: d["item109_claim_c"]["Q_jung7_minus_PCA7_setcent"] if d["item109_claim_c"] else None),
        "item109_5pair_cos": _eval_114f_rule(lambda d: d["item109_claim_c"]["predicted_5_pairings_mean_cos"] if d["item109_claim_c"] else None),
    }

    findings = [
        (
            f"Item 114b Stack Gate (BF16 PyTorch chat 3-teacher lineup -> OLMo-3-Instruct at 30%, n_groups={n_groups}): "
            f"S1={chat30['S1_consensus_r2_frob']:.5f} (vs published MLX C5=0.5047 / C4=0.5086), "
            f"S2 (consensus - best single {chat30['best_single_teacher']})={chat30['S2_consensus_minus_best_single']['diff']:+.5f} "
            f"{chat30['S2_consensus_minus_best_single']['ci95']} -> gate_passed={stack_gate_passed}."
        ),
        (
            f"Item 114c PRIMARY Shape (S1 at 30%, base - chat, 10k 400-group boot): "
            f"base={s1_30['r2_a']:.5f} vs chat={s1_30['r2_b']:.5f}, diff={s1_30['diff']:+.5f} {s1_30['ci95']} -> verdict=\"{verdict_114c}\"."
        ),
    ]

    report = {
        "status": "COMPLETE",
        "primary_preregistered": True,
        "item": "Item 114 — Base vs. Chat-Tuned PRIMARY Comparison (Shape 114a-d + Archetypes 114e-f)",
        "stack_and_precision": "PyTorch 2.15.0 + transformers 5.22.2 BF16 CUDA, raw text input, native BOS (Item 84f/85)",
        "llama31_omitted_note": "meta-llama/Llama-3.1-8B is gated & not approved (not requested per 111a); both line-ups use 3 teachers -> held-out OLMo 3.",
        "n_train_passages_common": int(tr_keep.sum()),
        "n_eval_passages_common": int(ev_keep.sum()),
        "n_eval_groups": int(n_groups),
        "stack_gate_114b": {
            "passed": stack_gate_passed,
            "chat_30pct_S1": chat30["S1_consensus_r2_frob"],
            "chat_30pct_S2": chat30["S2_consensus_minus_best_single"],
            "published_mlx_reference_olmo3_30pct": {"C5_procrustes": 0.50471, "C4_procrustes": 0.50863, "best_single_mistral7b": 0.40223},
            "diff_vs_published_mlx_C5": round(chat30["S1_consensus_r2_frob"] - 0.50471, 5),
        },
        "primary_shape_verdict_114c": verdict_114c,
        "shape_by_depth_114a_114d": shape_by_depth,
        "archetypes_by_pair_114e": arch_by_pair,
        "archetypes_verdicts_114f": verdicts_114f,
        "findings_dynamic_item99": findings,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM114 DONE] gate={stack_gate_passed} verdict_114c={verdict_114c!r} saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
