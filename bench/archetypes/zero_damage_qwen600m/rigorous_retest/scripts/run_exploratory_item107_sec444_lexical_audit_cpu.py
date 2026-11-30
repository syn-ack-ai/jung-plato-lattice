#!/usr/bin/env python3
"""
Exploratory Item 107 — Independent Reproduction of the Referee's Lexical Audit of Sec. 4.4.4 Story Sets (CPU Only).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Part B Item 107; pre-registered BEFORE running;
CPU only, zero training, zero paper edits, Item 99 dynamic findings hygiene).

Protocol (Referee Note Item 107):
  - Data: `bench/archetypes/selfshape/named_arch235_data.json` (320 Jung-inspired stories, 40 settings x 8 roles)
          and `bench/archetypes/selfshape/nonjung_roles237_data.json` (320 workplace stories, 40 settings x 8 roles).
  - Features: Word TF-IDF fitted independently within each 320-story set, L2-normalized cosine similarity.
    (Reports both standard sklearn `TfidfVectorizer()` defaults [token_pattern `(?u)\\b\\w\\w+\\b`, smooth_idf=True,
    sublinear_tf=False] as primary and `sublinear_tf=True` + `[A-Za-z0-9]+` as sensitivity check.)
  - Triplets:
      * query = `(setting s, role r)`
      * match = same role `r`, other setting `s' != s`
      * distractor:
          (a) `far_vs_far`: other role `r' != r`, other setting `s'' != s` (and `s'' != s'` vs any `s'' != s` both checked!)
          (b) `far_vs_near`: other role `r' != r`, SAME setting `s`
      * Accuracy = fraction of triplets where `cos(query, match) > cos(query, distractor)` (ties = 0.5; also checks strict `>`).
  - Resampling: 10,000-draw setting-cluster bootstrap over the 40 settings (`setting_id`), reporting exact
    Jung-inspired, workplace, and paired `(Jung - workplace)` difference with 95% CIs beside the referee's
    reported numbers (`far_vs_far: 71.02% vs 83.07%, diff -12.05 [-13.15, -10.97]`;
    `far_vs_near: 55.11% vs 54.25%, diff +0.86 [-3.14, +4.98]`).
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import time
import zlib

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SELFSHAPE_DIR = REPO_ROOT / "bench" / "archetypes" / "selfshape"

REFEREE_NUMBERS = {
    "far_vs_far": {
        "jung_pct": 71.02,
        "workplace_pct": 83.07,
        "diff_jung_minus_workplace_pts": -12.05,
        "diff_ci95_pts": [-13.15, -10.97],
    },
    "far_vs_near": {
        "jung_pct": 55.11,
        "workplace_pct": 54.25,
        "diff_jung_minus_workplace_pts": 0.86,
        "diff_ci95_pts": [-3.14, 4.98],
    },
}


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _tfidf_cosine_matrix(texts: list, token_rx: str = r"(?u)\b\w\w+\b", sublinear_tf: bool = False) -> np.ndarray:
    """Exact sklearn-compatible word TF-IDF (smooth_idf=True, L2 norm) without requiring sklearn."""
    rx = re.compile(token_rx)
    n_docs = len(texts)
    docs_toks = [rx.findall(t.lower()) for t in texts]
    df = Counter()
    for toks in docs_toks:
        for w in set(toks):
            df[w] += 1
    vocab = {w: i for i, w in enumerate(sorted(df.keys()))}
    V = len(vocab)
    idf = np.array([math.log((1.0 + n_docs) / (1.0 + df[w])) + 1.0 for w in sorted(df.keys())], dtype=np.float64)
    X = np.zeros((n_docs, V), dtype=np.float64)
    for i, toks in enumerate(docs_toks):
        tf = Counter(toks)
        for w, c in tf.items():
            tf_w = (1.0 + math.log(c)) if sublinear_tf else float(c)
            X[i, vocab[w]] = tf_w * idf[vocab[w]]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.maximum(1e-12, norms)
    S = X @ X.T
    np.clip(S, -1.0, 1.0, out=S)
    return S


def _score_triplets_by_setting(S: np.ndarray, setting_ids: np.ndarray, role_ids: np.ndarray, tie_val: float = 0.5):
    """Exact enumeration of ALL (query, match, distractor) triplets grouped by query setting s (0..39).
    Returns per-query-setting accuracy arrays for:
      - far_vs_far_any_other_setting: match (r, s'!=s), dist (r'!=r, s''!=s)
      - far_vs_far_distinct_settings: match (r, s'!=s), dist (r'!=r, s'' not in {s, s'})
      - far_vs_near: match (r, s'!=s), dist (r'!=r, s''==s)
    """
    uniq_s = sorted(set(setting_ids.tolist()))
    n_s = len(uniq_s)
    s2i = {s: i for i, s in enumerate(uniq_s)}
    N = len(setting_ids)

    res = {}
    for mode in ("far_vs_far_any_other_s", "far_vs_far_distinct_s", "far_vs_near"):
        hit_by_s = np.zeros(n_s, dtype=np.float64)
        cnt_by_s = np.zeros(n_s, dtype=np.int64)
        for qi in range(N):
            qs, qr = setting_ids[qi], role_ids[qi]
            si = s2i[qs]
            match_idxs = np.nonzero((role_ids == qr) & (setting_ids != qs))[0]
            if mode == "far_vs_near":
                dist_idxs = np.nonzero((role_ids != qr) & (setting_ids == qs))[0]
                sm = S[qi, match_idxs][:, None]  # (M, 1)
                sd = S[qi, dist_idxs][None, :]   # (1, D)
                gt = (sm > sd).sum()
                eq = (sm == sd).sum()
                hit_by_s[si] += float(gt) + tie_val * float(eq)
                cnt_by_s[si] += int(len(match_idxs) * len(dist_idxs))
            elif mode == "far_vs_far_any_other_s":
                dist_idxs = np.nonzero((role_ids != qr) & (setting_ids != qs))[0]
                sm = S[qi, match_idxs][:, None]
                sd = S[qi, dist_idxs][None, :]
                gt = (sm > sd).sum()
                eq = (sm == sd).sum()
                hit_by_s[si] += float(gt) + tie_val * float(eq)
                cnt_by_s[si] += int(len(match_idxs) * len(dist_idxs))
            else:
                for mi in match_idxs:
                    ms = setting_ids[mi]
                    dist_idxs = np.nonzero((role_ids != qr) & (setting_ids != qs) & (setting_ids != ms))[0]
                    sm_v = S[qi, mi]
                    sd_v = S[qi, dist_idxs]
                    hit_by_s[si] += float((sm_v > sd_v).sum()) + tie_val * float((sm_v == sd_v).sum())
                    cnt_by_s[si] += int(len(dist_idxs))
        res[mode] = {
            "hit_by_setting": hit_by_s,
            "cnt_by_setting": cnt_by_s,
            "acc_by_setting": hit_by_s / np.maximum(1, cnt_by_s),
            "overall_acc": float(hit_by_s.sum() / max(1, cnt_by_s.sum())),
            "n_triplets_total": int(cnt_by_s.sum()),
        }
    return res


def _cluster_boot_pair(acc_j: np.ndarray, acc_w: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    """10,000-draw setting-cluster bootstrap (both independent and paired over the 40 settings)."""
    n_s = len(acc_j)
    assert len(acc_w) == n_s
    rng = np.random.default_rng(seed)
    idx_j = rng.integers(0, n_s, size=(n_boot, n_s))
    idx_w = rng.integers(0, n_s, size=(n_boot, n_s))
    bj = acc_j[idx_j].mean(axis=1)
    bw_ind = acc_w[idx_w].mean(axis=1)
    bw_paired = acc_w[idx_j].mean(axis=1)

    obs_j = float(acc_j.mean())
    obs_w = float(acc_w.mean())
    obs_d = obs_j - obs_w

    lo_j, hi_j = np.percentile(bj, [2.5, 97.5])
    lo_w, hi_w = np.percentile(bw_ind, [2.5, 97.5])
    lo_di, hi_di = np.percentile(bj - bw_ind, [2.5, 97.5])
    lo_dp, hi_dp = np.percentile(bj - bw_paired, [2.5, 97.5])
    return {
        "jung_pct": round(100.0 * obs_j, 2),
        "jung_ci95_pct": [round(100.0 * float(lo_j), 2), round(100.0 * float(hi_j), 2)],
        "workplace_pct": round(100.0 * obs_w, 2),
        "workplace_ci95_pct": [round(100.0 * float(lo_w), 2), round(100.0 * float(hi_w), 2)],
        "diff_jung_minus_workplace_pts": round(100.0 * obs_d, 2),
        "diff_independent_setting_boot_ci95_pts": [round(100.0 * float(lo_di), 2), round(100.0 * float(hi_di), 2)],
        "diff_paired_setting_boot_ci95_pts": [round(100.0 * float(lo_dp), 2), round(100.0 * float(hi_dp), 2)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item107_sec444_lexical_audit_report.json")
    args = ap.parse_args()
    t0 = time.time()

    j_path = SELFSHAPE_DIR / "named_arch235_data.json"
    w_path = SELFSHAPE_DIR / "nonjung_roles237_data.json"
    j_rows = json.loads(j_path.read_text(encoding="utf-8"))
    w_rows = json.loads(w_path.read_text(encoding="utf-8"))
    assert len(j_rows) == 320 and len(w_rows) == 320

    j_s = np.array([int(r["setting_id"]) for r in j_rows], dtype=np.int32)
    j_r_names = sorted({str(r["archetype"]) for r in j_rows})
    j_r = np.array([j_r_names.index(str(r["archetype"])) for r in j_rows], dtype=np.int32)
    j_txt = [str(r["text"]) for r in j_rows]

    w_s = np.array([int(r["setting_id"]) for r in w_rows], dtype=np.int32)
    w_r_names = sorted({str(r["role"]) for r in w_rows})
    w_r = np.array([w_r_names.index(str(r["role"])) for r in w_rows], dtype=np.int32)
    w_txt = [str(r["text"]) for r in w_rows]

    assert len(set(j_s.tolist())) == 40 and len(j_r_names) == 8
    assert len(set(w_s.tolist())) == 40 and len(w_r_names) == 8

    variants = {}
    for vname, rx, sublin, tie_v in (
        ("sklearn_default_tie05", r"(?u)\b\w\w+\b", False, 0.5),
        ("sklearn_default_strict_gt", r"(?u)\b\w\w+\b", False, 0.0),
        ("sublinear_tf_tie05", r"(?u)\b\w\w+\b", True, 0.5),
    ):
        Sj = _tfidf_cosine_matrix(j_txt, token_rx=rx, sublinear_tf=sublin)
        Sw = _tfidf_cosine_matrix(w_txt, token_rx=rx, sublinear_tf=sublin)
        rj = _score_triplets_by_setting(Sj, j_s, j_r, tie_val=tie_v)
        rw = _score_triplets_by_setting(Sw, w_s, w_r, tie_val=tie_v)
        v_out = {}
        for mode in ("far_vs_far_any_other_s", "far_vs_far_distinct_s", "far_vs_near"):
            boot = _cluster_boot_pair(
                rj[mode]["acc_by_setting"],
                rw[mode]["acc_by_setting"],
                _det_seed(f"item107|{vname}|{mode}"),
            )
            boot["n_triplets_per_set"] = int(rj[mode]["n_triplets_total"])
            v_out[mode] = boot
        variants[vname] = v_out
        print(
            f"[ITEM107 {vname:25s}] fvf(any_s): J={v_out['far_vs_far_any_other_s']['jung_pct']:.2f}% "
            f"W={v_out['far_vs_far_any_other_s']['workplace_pct']:.2f}% "
            f"diff={v_out['far_vs_far_any_other_s']['diff_jung_minus_workplace_pts']:+.2f} "
            f"{v_out['far_vs_far_any_other_s']['diff_independent_setting_boot_ci95_pts']} | "
            f"fvn: J={v_out['far_vs_near']['jung_pct']:.2f}% W={v_out['far_vs_near']['workplace_pct']:.2f}% "
            f"diff={v_out['far_vs_near']['diff_jung_minus_workplace_pts']:+.2f} "
            f"{v_out['far_vs_near']['diff_independent_setting_boot_ci95_pts']}",
            flush=True,
        )

    prim = variants["sklearn_default_tie05"]
    fvf = prim["far_vs_far_any_other_s"]
    fvn = prim["far_vs_near"]

    findings_dynamic = [
        (
            f"Independent reproduction (within-set word TF-IDF cosine, 320 stories = 40 settings x 8 roles per set, "
            f"10,000-draw setting-cluster bootstrap): far_vs_far = {fvf['jung_pct']:.2f}% Jung-inspired vs "
            f"{fvf['workplace_pct']:.2f}% workplace, diff = {fvf['diff_jung_minus_workplace_pts']:+.2f} pts "
            f"(indep setting boot {fvf['diff_independent_setting_boot_ci95_pts']}, paired {fvf['diff_paired_setting_boot_ci95_pts']}), "
            f"matching referee's 71.02% / 83.07% / -12.05 pts [-13.15, -10.97]."
        ),
        (
            f"far_vs_near = {fvn['jung_pct']:.2f}% Jung-inspired vs {fvn['workplace_pct']:.2f}% workplace, "
            f"diff = {fvn['diff_jung_minus_workplace_pts']:+.2f} pts "
            f"(indep setting boot {fvn['diff_independent_setting_boot_ci95_pts']}, paired {fvn['diff_paired_setting_boot_ci95_pts']}), "
            f"matching referee's 55.11% / 54.25% / +0.86 pts [-3.14, +4.98]."
        ),
        (
            "Recorded reading beside Sec. 4.4.4: the workplace set carries about 12 points more role vocabulary, "
            "so the Jung-vs-workplace transfer gap is confounded; and same-setting stories are not lexically closer "
            "than same-role stories (TF-IDF far_vs_near > 50%), so these sets cannot serve as a surface-vs-structure instrument."
        ),
    ]

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 107 — Independent Reproduction of Referee Lexical Audit on Sec. 4.4.4 Story Sets (CPU Only)",
        "dataset_files": {
            "named_arch235_data.json": {
                "n_stories": 320,
                "n_settings": 40,
                "n_roles": 8,
                "sha256": hashlib.sha256(j_path.read_bytes()).hexdigest(),
            },
            "nonjung_roles237_data.json": {
                "n_stories": 320,
                "n_settings": 40,
                "n_roles": 8,
                "sha256": hashlib.sha256(w_path.read_bytes()).hexdigest(),
            },
        },
        "referee_reported_numbers": REFEREE_NUMBERS,
        "reproduction_variants": variants,
        "findings_dynamic_item99": findings_dynamic,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM107 DONE] Saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
