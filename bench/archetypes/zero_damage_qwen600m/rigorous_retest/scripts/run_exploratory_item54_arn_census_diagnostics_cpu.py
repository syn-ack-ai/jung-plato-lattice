r"""Exploratory Item 54 — ARN Census Reporting Diagnostics: Partition CIs, Order Disagreement, Surface Slope, Prior-Corrected Score, & gemma4_31b Error Counts (CPU Only, Zero ARN Text).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 54a–54e; pre-committed strictly before any Part B census
number enters the notes; zero ARN passage text or generated reasoning is ever written to JSON or stdout).

Implements Referee Note Item 54a–54e:
  - (54a) Full Sourati et al. (TACL 2024, Table 2) zero-shot rows beside our models in exact partition order
          `near_vs_far / near_vs_near / far_vs_far / far_vs_near`:
            GPT-4.0: 94.0 / 92.5 / 57.1 / 29.1  (surface slope = +64.9 pp)
            Human:   98.6 / 97.2 / 96.8 / 91.4  (surface slope =  +7.2 pp)
          with explicit notes on prompt/scoring differences (order-averaged A/B log-prob) and 2023 public
          release of ARN (training-data exposure cannot be excluded for 2026 models).
  - (54b) Per model, condition, stratum (`all_excl_3ex` & `clean_excl_3ex` [84 / 93 / 119 / 98]), and partition:
          accuracy with 10,000-draw item-bootstrap 95% CI, `order1_acc`, `order2_acc` separately, and the
          share of items where the two orders disagree (`(m1 > 0) != (m2 > 0)`).
  - (54c) "Surface slope" per model and condition: `acc(near_vs_far) - acc(far_vs_near)` with 10k bootstrap
          95% CI, for every census model (all 8), the base student, and every Stage 1 arm (`pure_jpl`,
          `pure_shuf`, `plain_ce_norm054`, seeds 101..103) when `--student-states-dir` is supplied.
  - (54d) Prior-corrected score (EXPLICITLY LABELLED EXPLORATORY):
          `query_effect_i = margin_i(with_query) - margin_i(blanked_query)` (order-averaged margins);
          share of items with `query_effect > 0` (10k bootstrap CI) beside plain accuracy + paired diff CI.
          Pre-stated question: does `gemma4_31b`'s `near_vs_far` shortfall (~73%) shrink once the option
          prior is removed?
  - (54e) For `gemma4_31b`'s `near_vs_far` errors (`hits == 0`, compared against correct items):
          own-corpus TF-IDF choice, option length difference (words & chars), and blanked-query margin —
          strictly as counts and aggregate summary statistics (ZERO text in JSON or stdout).
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
import time
import zlib

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_test_r1_rep_arn_cuda_mlx as r1  # noqa: E402

PARTITIONS_54 = ("near_vs_far", "near_vs_near", "far_vs_far", "far_vs_near")
EX_IDS = frozenset(("2", "9", "15"))
ALL_8 = (
    "gemma4_31b",
    "qwen38_27b",
    "inkling2_mini",
    "llama31_8b",
    "mistral7b",
    "phi4_mini",
    "olmo3_7b",
    "student_qwen06b",
)
STUDENT_ARMS = ("pure_jpl", "pure_shuf", "plain_ce_norm054")
STUDENT_SEEDS = (101, 102, 103)
WORD_RE = re.compile(r"[a-z0-9]+")


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _boot_mean(vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    x = np.asarray(vals, dtype=np.float64)
    n = len(x)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": [None, None]}
    obs = float(x.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
    }


def _boot_paired_diff(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    if n == 0:
        return {"n": 0, "diff": None, "ci95": [None, None], "excludes_zero": False}
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = d[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "n": int(n),
        "diff": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _boot_surface_slope(hits_nvf: np.ndarray, hits_fvn: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    """Item 54c: acc(near_vs_far) - acc(far_vs_near) with 10k independent-partition item bootstrap."""
    a = np.asarray(hits_nvf, dtype=np.float64)
    b = np.asarray(hits_fvn, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return {"n_nvf": len(a), "n_fvn": len(b), "slope": None, "ci95": [None, None], "excludes_zero": False}
    obs = float(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    slopes = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    return {
        "n_nvf": int(len(a)),
        "n_fvn": int(len(b)),
        "acc_near_vs_far": round(float(a.mean()), 5),
        "acc_far_vs_near": round(float(b.mean()), 5),
        "slope": round(obs, 5),
        "slope_pp": round(100.0 * obs, 2),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "ci95_pp": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _compute_tfidf_and_lengths(triples: list) -> dict:
    """Own-corpus word TF-IDF cosine(query, analogy) - cosine(query, distractor) & exact length diffs.
    Returns strictly numeric per-id dict (ZERO text stored)."""
    docs = []
    for t in triples:
        docs.append(WORD_RE.findall(t["query"].lower()))
        docs.append(WORD_RE.findall(t["analogy"].lower()))
        docs.append(WORD_RE.findall(t["distractor"].lower()))
    n_docs = len(docs)
    df = Counter()
    for d in docs:
        for w in set(d):
            df[w] += 1
    idf = {w: math.log((1.0 + n_docs) / (1.0 + c)) + 1.0 for w, c in df.items()}

    def _vec(toks):
        tf = Counter(toks)
        v = {w: (1.0 + math.log(c)) * idf[w] for w, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values()))
        return v, norm

    def _cos(v1, n1, v2, n2):
        if n1 <= 1e-12 or n2 <= 1e-12:
            return 0.0
        if len(v1) > len(v2):
            v1, v2 = v2, v1
        dot = sum(val * v2.get(k, 0.0) for k, val in v1.items())
        return dot / (n1 * n2)

    out = {}
    for t in triples:
        vq, nq = _vec(WORD_RE.findall(t["query"].lower()))
        va, na = _vec(WORD_RE.findall(t["analogy"].lower()))
        vd, nd = _vec(WORD_RE.findall(t["distractor"].lower()))
        ca = _cos(vq, nq, va, na)
        cd = _cos(vq, nq, vd, nd)
        wa = len(t["analogy"].split())
        wd = len(t["distractor"].split())
        la = len(t["analogy"])
        ld = len(t["distractor"])
        out[t["id"]] = {
            "tfidf_cos_analogy": float(ca),
            "tfidf_cos_distractor": float(cd),
            "tfidf_margin": float(ca - cd),
            "word_len_analogy": int(wa),
            "word_len_distractor": int(wd),
            "word_len_diff": int(wa - wd),
            "char_len_analogy": int(la),
            "char_len_distractor": int(ld),
            "char_len_diff": int(la - ld),
        }
    return out


def _score_condition_orders(
    ids: list,
    m1: np.ndarray,
    m2: np.ndarray,
    id_cat: dict,
    id_clean: dict,
    seed_prefix: str,
    n_boot: int,
    m1_blank: np.ndarray = None,
    m2_blank: np.ndarray = None,
) -> dict:
    """Compute exact 54b (partition acc + 10k CI + o1/o2 + order disagreement), 54c (surface slope),
    and 54d (prior-corrected query effect) when blanked-query margins are supplied."""
    margins = 0.5 * (m1 + m2)
    hits = (margins > 0.0).astype(np.float64)
    h1 = (m1 > 0.0).astype(np.float64)
    h2 = (m2 > 0.0).astype(np.float64)
    disagree = (h1 != h2).astype(np.float64)

    has_blank = m1_blank is not None and m2_blank is not None
    if has_blank:
        b_margins = 0.5 * (m1_blank + m2_blank)
        q_eff = margins - b_margins
        q_hits = (q_eff > 0.0).astype(np.float64)

    out = {}
    for st_name in ("all_excl_3ex", "clean_excl_3ex"):
        by_part = {}
        part_hits = {}
        for part in PARTITIONS_54 + ("overall",):
            idxs = [
                i for i, tid in enumerate(ids)
                if tid not in EX_IDS
                and (st_name == "all_excl_3ex" or id_clean[tid])
                and (part == "overall" or id_cat[tid] == part)
            ]
            idx_arr = np.array(idxs, dtype=np.int64)
            acc_s = _boot_mean(hits[idx_arr], _det_seed(f"{seed_prefix}|{st_name}|{part}|acc"), n_boot=n_boot)
            both_ok_arr = ((h1[idx_arr] == 1) & (h2[idx_arr] == 1)).astype(np.float64) if len(idx_arr) else np.array([], dtype=np.float64)
            both_ok_s = _boot_mean(both_ok_arr, _det_seed(f"{seed_prefix}|{st_name}|{part}|bothok"), n_boot=n_boot)
            row = {
                "n": int(len(idx_arr)),
                "acc": acc_s["mean"],
                "acc_ci95": acc_s["ci95"],
                "order1_acc": round(float(h1[idx_arr].mean()), 5) if len(idx_arr) else None,
                "order2_acc": round(float(h2[idx_arr].mean()), 5) if len(idx_arr) else None,
                "order_disagree_share": round(float(disagree[idx_arr].mean()), 5) if len(idx_arr) else None,
                "both_orders_correct_share": both_ok_s["mean"],
                "both_orders_correct_ci95": both_ok_s["ci95"],
                "both_orders_wrong_share": round(float(((h1[idx_arr] == 0) & (h2[idx_arr] == 0)).mean()), 5) if len(idx_arr) else None,
                "mean_margin": round(float(margins[idx_arr].mean()), 5) if len(idx_arr) else None,
            }
            if has_blank and len(idx_arr):
                q_s = _boot_mean(q_hits[idx_arr], _det_seed(f"{seed_prefix}|{st_name}|{part}|qeff"), n_boot=n_boot)
                diff_s = _boot_paired_diff(q_hits[idx_arr], hits[idx_arr], _det_seed(f"{seed_prefix}|{st_name}|{part}|qdiff"), n_boot=n_boot)
                row["exploratory_prior_corrected_54d"] = {
                    "label": "EXPLORATORY_PRIOR_CORRECTED",
                    "blanked_query_acc": round(float((b_margins[idx_arr] > 0.0).mean()), 5),
                    "blanked_query_mean_margin": round(float(b_margins[idx_arr].mean()), 5),
                    "query_effect_gt0_share": q_s["mean"],
                    "query_effect_gt0_ci95": q_s["ci95"],
                    "delta_prior_corrected_minus_plain": diff_s["diff"],
                    "delta_ci95": diff_s["ci95"],
                    "delta_excludes_zero": diff_s["excludes_zero"],
                }
            by_part[part] = row
            if part in ("near_vs_far", "far_vs_near"):
                part_hits[part] = hits[idx_arr]

        slope_54c = _boot_surface_slope(
            part_hits["near_vs_far"],
            part_hits["far_vs_near"],
            _det_seed(f"{seed_prefix}|{st_name}|slope"),
            n_boot=n_boot,
        )
        blank_split_63a = None
        if has_blank:
            near_idx = np.array([
                i for i, tid in enumerate(ids)
                if tid not in EX_IDS and (st_name == "all_excl_3ex" or id_clean[tid])
                and id_cat[tid] in ("near_vs_far", "near_vs_near")
            ], dtype=np.int64)
            far_idx = np.array([
                i for i, tid in enumerate(ids)
                if tid not in EX_IDS and (st_name == "all_excl_3ex" or id_clean[tid])
                and id_cat[tid] in ("far_vs_far", "far_vs_near")
            ], dtype=np.int64)
            bn = (b_margins[near_idx] > 0.0).astype(np.float64)
            bf = (b_margins[far_idx] > 0.0).astype(np.float64)
            blank_split_63a = {
                "near_analogy_correct": {
                    **_boot_mean(bn, _det_seed(f"{seed_prefix}|{st_name}|blk_near"), n_boot=n_boot),
                    "mean_margin": round(float(b_margins[near_idx].mean()), 5) if len(near_idx) else None,
                },
                "far_analogy_correct": {
                    **_boot_mean(bf, _det_seed(f"{seed_prefix}|{st_name}|blk_far"), n_boot=n_boot),
                    "mean_margin": round(float(b_margins[far_idx].mean()), 5) if len(far_idx) else None,
                },
                "near_minus_far_blanked_acc": _boot_surface_slope(bn, bf, _det_seed(f"{seed_prefix}|{st_name}|blk_nf"), n_boot=n_boot),
            }
        out[st_name] = {
            "by_partition": by_part,
            "surface_slope_54c": slope_54c,
            "blanked_query_by_analogy_level_63a": blank_split_63a,
        }
    return out


def _score_condition_avg_only(
    ids: list,
    margins: np.ndarray,
    hits: np.ndarray,
    overall_o1: float,
    overall_o2: float,
    id_cat: dict,
    id_clean: dict,
    seed_prefix: str,
    n_boot: int,
) -> dict:
    """For cond2 where checkpoint stores per-item order-averaged margins/hits + overall order1_acc/order2_acc."""
    out = {}
    for st_name in ("all_excl_3ex", "clean_excl_3ex"):
        by_part = {}
        part_hits = {}
        for part in PARTITIONS_54 + ("overall",):
            idxs = [
                i for i, tid in enumerate(ids)
                if tid not in EX_IDS
                and (st_name == "all_excl_3ex" or id_clean[tid])
                and (part == "overall" or id_cat[tid] == part)
            ]
            idx_arr = np.array(idxs, dtype=np.int64)
            acc_s = _boot_mean(hits[idx_arr], _det_seed(f"{seed_prefix}|{st_name}|{part}|acc"), n_boot=n_boot)
            by_part[part] = {
                "n": int(len(idx_arr)),
                "acc": acc_s["mean"],
                "acc_ci95": acc_s["ci95"],
                "mean_margin": round(float(margins[idx_arr].mean()), 5) if len(idx_arr) else None,
                "order1_acc_overall_only": overall_o1 if (st_name == "all_excl_3ex" and part == "overall") else None,
                "order2_acc_overall_only": overall_o2 if (st_name == "all_excl_3ex" and part == "overall") else None,
                "per_item_order_disagree_note": "cond2 checkpoint saves order-averaged per-item margins and overall order1_acc/order2_acc only",
            }
            if part in ("near_vs_far", "far_vs_near"):
                part_hits[part] = hits[idx_arr]
        out[st_name] = {
            "by_partition": by_part,
            "surface_slope_54c": _boot_surface_slope(
                part_hits["near_vs_far"],
                part_hits["far_vs_near"],
                _det_seed(f"{seed_prefix}|{st_name}|slope"),
                n_boot=n_boot,
            ),
        }
    return out


def _gemma_error_diag_54e(
    ids: list,
    m1: np.ndarray,
    m2: np.ndarray,
    m1_blank: np.ndarray,
    m2_blank: np.ndarray,
    id_cat: dict,
    id_clean: dict,
    tfidf_len: dict,
) -> dict:
    """Item 54e: Counts and aggregate stats ONLY (ZERO text) on gemma4_31b near_vs_far errors vs correct."""
    margins = 0.5 * (m1 + m2)
    b_margins = 0.5 * (m1_blank + m2_blank)
    q_eff = margins - b_margins
    hits = margins > 0.0

    def _summarize_group(idxs):
        n = len(idxs)
        if n == 0:
            return {"n": 0}
        tf_m = np.array([tfidf_len[ids[i]]["tfidf_margin"] for i in idxs], dtype=np.float64)
        wd = np.array([tfidf_len[ids[i]]["word_len_diff"] for i in idxs], dtype=np.float64)
        cd = np.array([tfidf_len[ids[i]]["char_len_diff"] for i in idxs], dtype=np.float64)
        bm = b_margins[idxs]
        qe = q_eff[idxs]
        m_sub = margins[idxs]
        dis = ((m1[idxs] > 0.0) != (m2[idxs] > 0.0))
        return {
            "n": int(n),
            "tfidf_choice_counts": {
                "picks_analogy_gt0": int(np.sum(tf_m > 0.0)),
                "picks_distractor_lt0": int(np.sum(tf_m < 0.0)),
                "tie_eq0": int(np.sum(tf_m == 0.0)),
                "picks_analogy_share": round(float(np.mean(tf_m > 0.0)), 4),
                "mean_tfidf_margin": round(float(tf_m.mean()), 5),
                "median_tfidf_margin": round(float(np.median(tf_m)), 5),
            },
            "option_length_diff_analogy_minus_distractor": {
                "words_analogy_longer": int(np.sum(wd > 0)),
                "words_distractor_longer": int(np.sum(wd < 0)),
                "words_equal": int(np.sum(wd == 0)),
                "words_mean_diff": round(float(wd.mean()), 3),
                "words_median_diff": round(float(np.median(wd)), 3),
                "chars_analogy_longer": int(np.sum(cd > 0)),
                "chars_distractor_longer": int(np.sum(cd < 0)),
                "chars_equal": int(np.sum(cd == 0)),
                "chars_mean_diff": round(float(cd.mean()), 2),
                "chars_median_diff": round(float(np.median(cd)), 2),
            },
            "blanked_query_margin_option_prior": {
                "prior_favors_distractor_lt0": int(np.sum(bm < 0.0)),
                "prior_favors_analogy_gt0": int(np.sum(bm > 0.0)),
                "prior_eq0": int(np.sum(bm == 0.0)),
                "prior_favors_distractor_share": round(float(np.mean(bm < 0.0)), 4),
                "mean_blanked_margin": round(float(bm.mean()), 4),
                "median_blanked_margin": round(float(np.median(bm)), 4),
                "query_effect_gt0_count": int(np.sum(qe > 0.0)),
                "query_effect_gt0_share": round(float(np.mean(qe > 0.0)), 4),
                "mean_query_effect": round(float(qe.mean()), 4),
                "mean_with_query_margin": round(float(m_sub.mean()), 4),
                "order_disagree_count": int(np.sum(dis)),
                "order_disagree_share": round(float(np.mean(dis)), 4),
            },
        }

    out = {}
    for st_name in ("all_excl_3ex", "clean_excl_3ex"):
        nvf = [
            i for i, tid in enumerate(ids)
            if tid not in EX_IDS and id_cat[tid] == "near_vs_far" and (st_name == "all_excl_3ex" or id_clean[tid])
        ]
        err_idx = [i for i in nvf if not hits[i]]
        ok_idx = [i for i in nvf if hits[i]]
        out[st_name] = {
            "n_near_vs_far_total": int(len(nvf)),
            "errors_hits_eq_0": _summarize_group(err_idx),
            "correct_hits_eq_1": _summarize_group(ok_idx),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--leak-audit-json", type=Path, default=JPL_V4 / "exploratory_test_r1_rep_arn_leak_audit.json")
    ap.add_argument("--census-ckpt", type=Path, required=True)
    ap.add_argument("--rung1-states-dir", type=Path, required=True)
    ap.add_argument("--cond3-reasoning-jsonl", type=Path, default=None)
    ap.add_argument("--student-states-dir", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item54_arn_census_diagnostics_report.json")
    args = ap.parse_args()

    t0 = time.time()
    triples, _arn_meta = r1.load_arn_csv(args.arn_csv)
    leak = json.loads(args.leak_audit_json.read_text())
    dirty_ids = {str(r["id"]) for r in leak["dropped_triples"]}
    id_cat = {t["id"]: t["category"] for t in triples}
    id_clean = {t["id"]: (t["id"] not in dirty_ids) for t in triples}
    tfidf_len = _compute_tfidf_and_lengths(triples)

    ckpt = json.loads(args.census_ckpt.read_text())

    # Optional Condition 3 per-order diff_ab (ZERO reasoning text read or stored!)
    cond3_orders = {}  # (model, id) -> {"AB": float, "BA": float}
    if args.cond3_reasoning_jsonl is not None and args.cond3_reasoning_jsonl.exists():
        with open(args.cond3_reasoning_jsonl, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = (str(rec["model"]), str(rec["id"]))
                cond3_orders.setdefault(key, {})[str(rec["order"])] = float(rec["diff_ab"])

    census_models_out = {}
    gemma_54e = {}

    for m in ALL_8:
        npz_p = args.rung1_states_dir / f"arn_census_rung1_states_{m}.npz"
        if not npz_p.exists() or m not in ckpt:
            continue
        d_npz = np.load(npz_p, allow_pickle=True)
        ids = [str(x) for x in d_npz["ids"]]
        # Sanity check id_clean matches npz is_clean
        npz_clean = d_npz["is_clean"].astype(bool)
        for i, tid in enumerate(ids):
            assert bool(npz_clean[i]) == id_clean[tid], f"is_clean mismatch on {m} id={tid}"

        m_out = {}
        for fk, ck_name in (("cond1", "cond1_zero_shot_raw"), ("cond1b", "cond1b_zero_shot_chat")):
            if f"{fk}__diff_ab_orders" not in d_npz.files:
                continue
            raw_ab = d_npz[f"{fk}__diff_ab_orders"].astype(np.float64)
            m1 = raw_ab[:, 0]
            m2 = -raw_ab[:, 1]
            # Verify bit-exact parity with census checkpoint margins
            ck_m = np.array(ckpt[m][ck_name]["margins"], dtype=np.float64)
            assert np.max(np.abs(0.5 * (m1 + m2) - ck_m)) < 1e-4, f"Margin parity drift on {m} {fk}"

            m1_b = m2_b = None
            bk_key = f"{fk}_blanked_query__diff_ab_orders"
            if bk_key in d_npz.files:
                raw_b = d_npz[bk_key].astype(np.float64)
                m1_b = raw_b[:, 0]
                m2_b = -raw_b[:, 1]

            m_out[ck_name] = _score_condition_orders(
                ids, m1, m2, id_cat, id_clean, f"54|{m}|{fk}", args.n_boot, m1_blank=m1_b, m2_blank=m2_b
            )
            if m == "gemma4_31b" and m1_b is not None:
                gemma_54e[ck_name] = _gemma_error_diag_54e(ids, m1, m2, m1_b, m2_b, id_cat, id_clean, tfidf_len)

        # Condition 2 (from checkpoint)
        c2 = ckpt[m].get("cond2_three_demo_no_reasoning_on_test")
        if c2 is not None:
            c2_ids = [str(x) for x in c2["ids"]]
            m_out["cond2_three_demo_no_reasoning_on_test"] = _score_condition_avg_only(
                c2_ids,
                np.array(c2["margins"], dtype=np.float64),
                np.array(c2["hits"], dtype=np.float64),
                float(c2["order1_acc"]),
                float(c2["order2_acc"]),
                id_cat,
                id_clean,
                f"54|{m}|cond2",
                args.n_boot,
            )

        # Condition 3 (from checkpoint + per-order diff_ab from cond3 jsonl if available)
        c3 = ckpt[m].get("cond3_reason_then_answer")
        if c3 is not None:
            c3_ids = [str(x) for x in c3["ids"]]
            if all((m, tid) in cond3_orders and "AB" in cond3_orders[(m, tid)] and "BA" in cond3_orders[(m, tid)] for tid in c3_ids):
                m1_3 = np.array([cond3_orders[(m, tid)]["AB"] for tid in c3_ids], dtype=np.float64)
                m2_3 = np.array([-cond3_orders[(m, tid)]["BA"] for tid in c3_ids], dtype=np.float64)
                m_out["cond3_reason_then_answer"] = _score_condition_orders(
                    c3_ids, m1_3, m2_3, id_cat, id_clean, f"54|{m}|cond3", args.n_boot
                )
            else:
                m_out["cond3_reason_then_answer"] = _score_condition_avg_only(
                    c3_ids,
                    np.array(c3["margins"], dtype=np.float64),
                    np.array(c3["hits"], dtype=np.float64),
                    float(c3["order1_acc"]),
                    float(c3["order2_acc"]),
                    id_cat,
                    id_clean,
                    f"54|{m}|cond3",
                    args.n_boot,
                )

        census_models_out[m] = m_out

    # Item 73a: Latent-skill readout (Condition 2 & Condition 3 minus Condition 1 on far_vs_near, paired over common items)
    priority_order_73a = ("qwen38_27b", "inkling2_mini", "student_qwen06b", "gemma4_31b", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
    latent_73a_out = {}
    for m in priority_order_73a:
        if m not in ckpt:
            continue
        c1_rec = ckpt[m].get("cond1_zero_shot_raw")
        c2_rec = ckpt[m].get("cond2_three_demo_no_reasoning_on_test")
        c3_rec = ckpt[m].get("cond3_reason_then_answer")
        if c1_rec is None or (c2_rec is None and c3_rec is None):
            continue
        c1_hit_by_id = {str(tid): float(h) for tid, h in zip(c1_rec["ids"], c1_rec["hits"])}
        m_lat = {}
        for st_name in ("all_excl_3ex", "clean_excl_3ex"):
            st_lat = {}
            c2_is_lat = False
            c3_is_lat = False
            for cname, crec in (("cond2_minus_cond1", c2_rec), ("cond3_minus_cond1", c3_rec)):
                if crec is None:
                    st_lat[cname] = None
                    continue
                common_ids = [
                    str(tid) for tid in crec["ids"]
                    if str(tid) in c1_hit_by_id
                    and str(tid) not in EX_IDS
                    and id_cat.get(str(tid)) == "far_vs_near"
                    and (st_name == "all_excl_3ex" or id_clean.get(str(tid), False))
                ]
                crec_hit = {str(tid): float(h) for tid, h in zip(crec["ids"], crec["hits"])}
                a_arr = np.array([crec_hit[tid] for tid in common_ids], dtype=np.float64)
                b_arr = np.array([c1_hit_by_id[tid] for tid in common_ids], dtype=np.float64)
                pd = _boot_paired_diff(a_arr, b_arr, _det_seed(f"73a|{m}|{st_name}|{cname}"), n_boot=args.n_boot)
                acc_c = _boot_mean(a_arr, _det_seed(f"73a|{m}|{st_name}|{cname}|a"), n_boot=args.n_boot)
                acc_1 = _boot_mean(b_arr, _det_seed(f"73a|{m}|{st_name}|{cname}|b"), n_boot=args.n_boot)
                is_lat = bool(pd["diff"] is not None and pd["diff"] >= 0.10 and pd["ci95"][0] > 0.0)
                if cname == "cond2_minus_cond1":
                    c2_is_lat = is_lat
                else:
                    c3_is_lat = is_lat
                st_lat[cname] = {
                    "n_paired_items": int(len(common_ids)),
                    "cond_acc": acc_c["mean"],
                    "cond1_acc_same_items": acc_1["mean"],
                    "diff_paired": pd["diff"],
                    "diff_ci95": pd["ci95"],
                    "excludes_zero": pd["excludes_zero"],
                    "meets_10pp_ci_gt0": is_lat,
                }
            st_lat["recorded_label_73a"] = "latent" if (c2_is_lat or c3_is_lat) else "not_latent"
            st_lat["is_latent"] = bool(c2_is_lat or c3_is_lat)
            m_lat[st_name] = st_lat
        latent_73a_out[m] = m_lat

    # Base student + Stage 1 arms from Item 44b GPU outputs (if available)
    student_arms_out = {}
    if args.student_states_dir is not None and args.student_states_dir.exists():
        tags = ["base"] + [f"{ak}_s{sd}" for ak in STUDENT_ARMS for sd in STUDENT_SEEDS]
        per_tag = {}
        def _resolve_stu_npz(tag_name: str) -> Path:
            p1 = args.student_states_dir / f"arn_three_rungs_student_{tag_name}.npz"
            return p1 if p1.exists() else (args.student_states_dir / f"student_{tag_name}.npz")

        for tg in tags:
            p_st = _resolve_stu_npz(tg)
            if not p_st.exists():
                continue
            ds = np.load(p_st, allow_pickle=True)
            s_ids = [str(x) for x in ds["ids"]]
            t_out = {}
            for fk, ck_name in (("cond1", "cond1_zero_shot_raw"), ("cond1b", "cond1b_zero_shot_chat")):
                if f"{fk}__diff_ab_orders" not in ds.files:
                    continue
                raw_ab = ds[f"{fk}__diff_ab_orders"].astype(np.float64)
                m1, m2 = raw_ab[:, 0], -raw_ab[:, 1]
                m1_b = m2_b = None
                bk_key = f"{fk}_blanked_query__diff_ab_orders"
                if bk_key in ds.files:
                    rb = ds[bk_key].astype(np.float64)
                    m1_b, m2_b = rb[:, 0], -rb[:, 1]
                t_out[ck_name] = _score_condition_orders(
                    s_ids, m1, m2, id_cat, id_clean, f"54|stu|{tg}|{fk}", args.n_boot, m1_blank=m1_b, m2_blank=m2_b
                )
            per_tag[tg] = t_out
        student_arms_out["by_tag"] = per_tag

        # Seed-averaged surface slope & partition acc for each Stage 1 arm (mean of per-seed item hit rates)
        seed_avg = {}
        for ak in STUDENT_ARMS:
            seed_npzs = [_resolve_stu_npz(f"{ak}_s{sd}") for sd in STUDENT_SEEDS]
            if not all(p.exists() for p in seed_npzs):
                continue
            loaded = [np.load(p, allow_pickle=True) for p in seed_npzs]
            s_ids = [str(x) for x in loaded[0]["ids"]]
            ak_out = {}
            for fk, ck_name in (("cond1", "cond1_zero_shot_raw"), ("cond1b", "cond1b_zero_shot_chat")):
                m1_avg = np.mean([d[f"{fk}__diff_ab_orders"][:, 0].astype(np.float64) for d in loaded], axis=0)
                m2_avg = np.mean([-d[f"{fk}__diff_ab_orders"][:, 1].astype(np.float64) for d in loaded], axis=0)
                hits_3s = np.mean([
                    (0.5 * (d[f"{fk}__diff_ab_orders"][:, 0] - d[f"{fk}__diff_ab_orders"][:, 1]) > 0.0).astype(np.float64)
                    for d in loaded
                ], axis=0)
                st_res = {}
                for st_name in ("all_excl_3ex", "clean_excl_3ex"):
                    nvf_i = [i for i, tid in enumerate(s_ids) if tid not in EX_IDS and id_cat[tid] == "near_vs_far" and (st_name == "all_excl_3ex" or id_clean[tid])]
                    fvn_i = [i for i, tid in enumerate(s_ids) if tid not in EX_IDS and id_cat[tid] == "far_vs_near" and (st_name == "all_excl_3ex" or id_clean[tid])]
                    st_res[st_name] = {
                        "mean_seed_hits_by_partition": {
                            part: _boot_mean(
                                hits_3s[[i for i, tid in enumerate(s_ids) if tid not in EX_IDS and id_cat[tid] == part and (st_name == "all_excl_3ex" or id_clean[tid])]],
                                _det_seed(f"54|stu_avg|{ak}|{fk}|{st_name}|{part}"),
                                n_boot=args.n_boot,
                            )
                            for part in PARTITIONS_54
                        },
                        "surface_slope_54c_seed_avg": _boot_surface_slope(
                            hits_3s[nvf_i], hits_3s[fvn_i], _det_seed(f"54|stu_avg|{ak}|{fk}|{st_name}|slope"), n_boot=args.n_boot
                        ),
                    }
                ak_out[ck_name] = st_res
            seed_avg[ak] = ak_out
        student_arms_out["stage1_seed_averaged"] = seed_avg

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "zero_arn_text_stored": True,
        "test": "ITEM_54_ARN_CENSUS_DIAGNOSTICS_SURFACE_SLOPE_PRIOR_CORRECTED_AND_ERRORS",
        "model_stack_and_quantisation_78b": {
            "gemma4_31b": "MLX, 4-bit (mlx-community/gemma-4-31b-it-4bit)",
            "qwen38_27b": "MLX, 8-bit (lmstudio-community/Qwen3.8-27B-MLX-8bit)",
            "inkling2_mini": "MLX, 4-bit (mlx-community/Inkling-2-Mini-4bit)",
            "llama31_8b": "MLX, 4-bit (mlx-community/Meta-Llama-3.1-8B-Instruct-4bit)",
            "mistral7b": "MLX, 4-bit (mlx-community/Mistral-7B-Instruct-v0.3-4bit)",
            "phi4_mini": "MLX, 4-bit (mlx-community/Phi-4-mini-instruct-4bit)",
            "olmo3_7b": "MLX, 4-bit (mlx-community/Olmo-3-7B-Instruct-4bit)",
            "base_student_census": "MLX, bfloat16 (Qwen/Qwen3-0.6B)",
            "base_student_and_stage1_arms_44b": "PyTorch + Transformers CUDA, float32 (Qwen/Qwen3-0.6B + LoRA)",
        },
        "paper_reference_54a": {
            "citation": "Sourati et al., TACL 2024, Table 2 (zero-shot)",
            "partition_order": list(PARTITIONS_54),
            "gpt_4_0_zero_shot_pct": {"near_vs_far": 94.0, "near_vs_near": 92.5, "far_vs_far": 57.1, "far_vs_near": 29.1, "surface_slope_pp": 64.9},
            "human_pct": {"near_vs_far": 98.6, "near_vs_near": 97.2, "far_vs_far": 96.8, "far_vs_near": 91.4, "surface_slope_pp": 7.2},
            "mandatory_caveats_54a": [
                "Do not write 'resists the surface-distractor trap' or cite GPT-4's 29.1 alone; always show the full 4-partition zero-shot rows.",
                "Our prompt and scoring (order-averaged A/B log-prob) differ from Sourati et al. (TACL 2024).",
                "ARN has been public since 2023, so training-data exposure cannot be excluded for 2026 models.",
            ],
        },
        "clean_subset_counts_excl_3ex": {
            part: int(sum(1 for t in triples if t["id"] not in EX_IDS and t["category"] == part and id_clean[t["id"]]))
            for part in PARTITIONS_54
        },
        "all_counts_excl_3ex": {
            part: int(sum(1 for t in triples if t["id"] not in EX_IDS and t["category"] == part))
            for part in PARTITIONS_54
        },
        "census_models": census_models_out,
        "latent_skill_readout_73a": {
            "prestated_rule": "Record 'latent' for a model if either (cond2 - cond1) or (cond3 - cond1) on far_vs_near is >= +0.10 (+10 pp) with paired 10k item-bootstrap 95% CI excluding 0.",
            "reporting_priority_order": list(priority_order_73a),
            "copy_correct_rewrite_mapping_73b": {
                "latent": "copy (unlock, then store)",
                "item_66c_passes": "correct (train recipient to produce the state)",
                "neither": "rewrite (distil the procedure)",
            },
            "by_model": latent_73a_out,
        },
        "gemma4_31b_near_vs_far_error_diagnostic_54e": gemma_54e,
        "student_base_and_stage1_arms": student_arms_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[ITEM54 DONE] models={list(census_models_out.keys())} | stu_tags={len(student_arms_out.get('by_tag', {}))} | saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
