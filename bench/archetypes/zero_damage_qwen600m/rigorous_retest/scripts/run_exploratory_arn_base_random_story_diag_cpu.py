r"""Exploratory Item 4 + Item 17 + Item 45e (Low Priority, No Claim Rests On It) — Base Qwen3-0.6B ARN Random-Story Cosine, Role Token/Ending, & Authorship Probe Diagnostic (including `gist_read`).

STATUS: EXPLORATORY_UNREGISTERED (dated pre-run amendment committed BEFORE execution; low priority; no claim rests on it).
Zero ARN narrative text ever enters git, JSON, notes, or logs (counts, means, quantiles, and CIs only).

Protocol:
  - Base `Qwen/Qwen3-0.6B` only (plus cached teachers in Item 17 + 45e authorship probe when `--cached-5pos-dir` is supplied),
    all four ARN categories (`far_vs_near`, `far_vs_far`, `near_vs_near`, `near_vs_far`; clean and all), positions
    (`last_token`, `mean_all_tokens` [excl. token 0], `last_word_token`, plus `gist_read` and `control_read` per Item 45e),
    blocks `8, 14, 19, 23, 27`:
      * Mean centered cosine `cos(query, analogy)`, `cos(query, distractor)`, and `cos(query, random_story)` (a story
        drawn uniformly from a different triple, 1,000 draws), with 95% item-bootstrap CIs;
      * By role (`query`, `analogy`, `distractor`): token count summary (mean, median, min, p10, p90, max) and final
        character class counts (`period`, `exclamation`, `question`, `quote`, `alnum`, `other` — zero text).
      * Item 17 + 45e authorship probe: 5-fold stratified L2 logistic regression (`near-analogy` [GPT-3.5 + manual edit]
        vs. `query` [crowd-written]) across ALL positions including `gist_read` and `control_read` (base student + cached
        teachers): pre-stated question (45e) — is authorship what `gist_read` picks up?
  - Pre-stated question (Item 4):
      Are analogies farther from the query than a random story, or are distractors closer than random?
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
import zlib

import numpy as np
from scipy.optimize import minimize

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_exploratory_test_r1_rep_arn_cuda_mlx import (  # noqa: E402
    BLOCKS,
    TEACHERS_5,
    _find_last_word_token_idx,
    load_arn_csv,
)

PARTITIONS = ("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far")
POS_KEYS_BASE = ("last_token", "mean_all_tokens", "last_word_token")
POS_KEYS_5 = ("last_token", "mean_all_tokens", "last_word_token", "gist_read", "control_read")


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _char_class(s: str) -> str:
    st = s.rstrip()
    if not st:
        return "empty"
    ch = st[-1]
    if ch == ".":
        return "period"
    if ch == "!":
        return "exclamation"
    if ch == "?":
        return "question"
    if ch in ('"', "'", "\u201d", "\u2019"):
        return "quote"
    if ch.isalnum():
        return "alnum"
    return "other"


def _boot_mean(vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = v[idx].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return {
        "n": int(n),
        "mean": round(float(v.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _extract_base_qwen06b_mlx(uniq_texts: list):
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    model, tok = mlx_load("Qwen/Qwen3-0.6B")
    layers = model.model.layers
    layer_ids = {id(layers[b]): b for b in BLOCKS}
    rec = {}
    patched = {}
    for b in BLOCKS:
        blk = layers[b]
        cls = type(blk)
        if cls not in patched:
            orig = cls.__call__
            patched[cls] = orig

            def make_hk(fn):
                def hooked(self, *a, **k):
                    out = fn(self, *a, **k)
                    bi = layer_ids.get(id(self))
                    if bi is not None:
                        h = out[0] if isinstance(out, tuple) else out
                        rec[bi] = h[0]
                    return out
                return hooked

            cls.__call__ = make_hk(orig)

    out = {pk: {b: [] for b in BLOCKS} for pk in POS_KEYS_5}
    tok_lens = []
    GIST_SUFFIX = "\n\nThe moral of this story is"
    CTRL_SUFFIX = "\n\nThe first word of this story is"
    try:
        for i, txt in enumerate(uniq_texts):
            ids = tok.encode(txt)[:512]
            if len(ids) < 2:
                ids = ids + [ids[-1]]
            tok_lens.append(len(ids))
            wi = _find_last_word_token_idx(ids, tok)
            rec.clear()
            _ = model(mx.array([ids], dtype=mx.int32))
            arrs = [rec[b].astype(mx.float32) for b in BLOCKS]
            mx.eval(*arrs)
            for b, a_mx in zip(BLOCKS, arrs):
                arr = np.asarray(a_mx, dtype=np.float32)
                out["last_token"][b].append(arr[-1])
                out["mean_all_tokens"][b].append(arr[1:].mean(axis=0) if len(arr) >= 2 else arr.mean(axis=0))
                out["last_word_token"][b].append(arr[wi])
            rec.clear()
            for pk_s, suf in (("gist_read", GIST_SUFFIX), ("control_read", CTRL_SUFFIX)):
                ids_s = tok.encode(txt + suf)
                if len(ids_s) > 544:
                    ids_s = ids_s[-544:]
                if len(ids_s) < 2:
                    ids_s = ids_s + [ids_s[-1]]
                rec.clear()
                _ = model(mx.array([ids_s], dtype=mx.int32))
                arrs_s = [rec[b][-1].astype(mx.float32) for b in BLOCKS]
                mx.eval(*arrs_s)
                for b, a_mx in zip(BLOCKS, arrs_s):
                    out[pk_s][b].append(np.asarray(a_mx, dtype=np.float32))
                rec.clear()
            if (i + 1) % 300 == 0 or (i + 1) == len(uniq_texts):
                print(f"  [BASE-RAND-DIAG] {i+1}/{len(uniq_texts)}", flush=True)
    finally:
        for cls, orig in patched.items():
            cls.__call__ = orig

    for pk in POS_KEYS_5:
        for b in BLOCKS:
            out[pk][b] = np.stack(out[pk][b], axis=0).astype(np.float64)
    return out, tok_lens


def _load_base_and_teachers_from_5pos_cache(cache_dir: Path, uniq_texts: list):
    """Pure-CPU fast loader from outside-git R1-rep 5-position MLX cache (zero GPU/MLX contention)."""
    from transformers import AutoTokenizer

    stu_npz = cache_dir / "r1_rep_5pos_base_student_qwen06b.npz"
    assert stu_npz.exists(), f"Missing cached base student 5-pos NPZ: {stu_npz}"
    d_stu = np.load(stu_npz)
    out = {pk: {} for pk in POS_KEYS_5}
    for pk in POS_KEYS_5:
        for b in BLOCKS:
            arr = d_stu[f"L{b}__{pk}"].astype(np.float64)
            assert arr.shape[0] == len(uniq_texts), f"Cached text count mismatch: {arr.shape[0]} vs {len(uniq_texts)}"
            out[pk][b] = arr
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    tok_lens = [max(2, len(tok.encode(txt, add_special_tokens=False)[:512])) for txt in uniq_texts]

    teachers_cached = {}
    for tn in TEACHERS_5:
        tp = cache_dir / f"r1_rep_5pos_{tn}.npz"
        if tp.exists():
            dt = np.load(tp)
            t_map = {}
            for k_arr in dt.files:
                tg_k, pk_k = k_arr.split("__", 1)
                t_map.setdefault(pk_k, {})[tg_k] = dt[k_arr].astype(np.float64)
            teachers_cached[tn] = t_map
    return out, tok_lens, teachers_cached


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument(
        "--cached-5pos-dir",
        type=Path,
        default=None,
        help="Optional outside-git R1-rep 5-pos cache dir (pure CPU load; also enables teacher Item 17+45e authorship probes)",
    )
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_arn_base_random_story_diag_report.json")
    args = ap.parse_args()

    t0 = time.time()
    triples, arn_meta = load_arn_csv(args.arn_csv)
    audit = json.loads((JPL_V4 / "exploratory_test_r1_rep_arn_leak_audit.json").read_text())
    dropped_ids = {str(r["id"]) for r in audit["dropped_triples"]}
    for it in triples:
        it["is_clean"] = it["id"] not in dropped_ids

    uniq_texts = sorted({s for it in triples for s in (it["query"], it["analogy"], it["distractor"])})
    t2i = {s: i for i, s in enumerate(uniq_texts)}
    teachers_cached = {}
    if args.cached_5pos_dir is not None and (args.cached_5pos_dir / "r1_rep_5pos_base_student_qwen06b.npz").exists():
        print(f"[BASE-RAND-DIAG] Pure-CPU load from 5-pos cache: {args.cached_5pos_dir.name}", flush=True)
        states, tok_lens, teachers_cached = _load_base_and_teachers_from_5pos_cache(args.cached_5pos_dir, uniq_texts)
    else:
        states, tok_lens = _extract_base_qwen06b_mlx(uniq_texts)

    # Role stats (token count & final character class, zero text)
    role_stats = {}
    for st_name, pred in (("all", lambda it: True), ("clean", lambda it: bool(it["is_clean"]))):
        role_stats[st_name] = {}
        for cat in PARTITIONS:
            sub = [it for it in triples if it["category"] == cat and pred(it)]
            role_stats[st_name][cat] = {}
            for role in ("query", "analogy", "distractor"):
                lens_r = np.array([tok_lens[t2i[it[role]]] for it in sub], dtype=np.int32)
                ccls = Counter(_char_class(it[role]) for it in sub)
                role_stats[st_name][cat][role] = {
                    "n": len(sub),
                    "tok_len_mean": round(float(lens_r.mean()), 2),
                    "tok_len_median": round(float(np.median(lens_r)), 1),
                    "tok_len_min": int(lens_r.min()),
                    "tok_len_p10": round(float(np.percentile(lens_r, 10)), 1),
                    "tok_len_p90": round(float(np.percentile(lens_r, 90)), 1),
                    "tok_len_max": int(lens_r.max()),
                    "final_char_class_counts": dict(sorted(ccls.items())),
                }

    # Centered cosines: (q, analogy), (q, distractor), and (q, random_story from another triple, 1,000 draws)
    cos_results = {}
    for st_name, pred in (("all", lambda it: True), ("clean", lambda it: bool(it["is_clean"]))):
        cos_results[st_name] = {}
        for pk in POS_KEYS_5:
            cos_results[st_name][pk] = {}
            for cat in PARTITIONS:
                sub = [it for it in triples if it["category"] == cat and pred(it)]
                q_idx = np.array([t2i[it["query"]] for it in sub], dtype=np.int32)
                a_idx = np.array([t2i[it["analogy"]] for it in sub], dtype=np.int32)
                d_idx = np.array([t2i[it["distractor"]] for it in sub], dtype=np.int32)
                # Pool of candidate stories in this subset for random-story draws (analogy + distractor of other triples)
                n_sub = len(sub)
                rng = np.random.default_rng(_det_seed(f"rand|{st_name}|{pk}|{cat}"))
                # 1,000 draws per item from stories belonging to another triple (offset in 1..n_sub-1)
                off = rng.integers(1, n_sub, size=(n_sub, 1000))
                other_row = (np.arange(n_sub)[:, None] + off) % n_sub
                pick_ad = rng.integers(0, 2, size=(n_sub, 1000))
                rand_t_idx = np.where(pick_ad == 0, a_idx[other_row], d_idx[other_row])  # (n_sub, 1000)

                cos_results[st_name][pk][cat] = {}
                for b in BLOCKS:
                    X = states[pk][b]
                    # Center on all unique stories present in this subset (matching _score_triples_from_state_table)
                    u_idx = np.unique(np.concatenate([q_idx, a_idx, d_idx]))
                    mu = X[u_idx].mean(axis=0, keepdims=True)
                    Xc = X - mu
                    nrm = np.maximum(1e-12, np.linalg.norm(Xc, axis=1, keepdims=True))
                    Xn = Xc / nrm
                    vq = Xn[q_idx]
                    va = Xn[a_idx]
                    vd = Xn[d_idx]
                    cos_qa = np.sum(vq * va, axis=1)
                    cos_qd = np.sum(vq * vd, axis=1)
                    # Mean over 1,000 random other-triple stories per query
                    cos_qr = np.empty(n_sub, dtype=np.float64)
                    for ii in range(n_sub):
                        cos_qr[ii] = float((Xn[rand_t_idx[ii]] @ vq[ii]).mean())
                    cos_results[st_name][pk][cat][f"L{b}"] = {
                        "cos_query_analogy": _boot_mean(cos_qa, _det_seed(f"qa|{st_name}|{pk}|{cat}|{b}")),
                        "cos_query_distractor": _boot_mean(cos_qd, _det_seed(f"qd|{st_name}|{pk}|{cat}|{b}")),
                        "cos_query_random_1000draws": _boot_mean(cos_qr, _det_seed(f"qr|{st_name}|{pk}|{cat}|{b}")),
                        "analogy_minus_random": _boot_mean(cos_qa - cos_qr, _det_seed(f"amr|{st_name}|{pk}|{cat}|{b}")),
                        "distractor_minus_random": _boot_mean(cos_qd - cos_qr, _det_seed(f"dmr|{st_name}|{pk}|{cat}|{b}")),
                    }

    # Item 17 + Item 45e: 5-fold stratified L2-regularized logistic regression authorship probe
    #                     (near-analogy texts [GPT-3.5 + manual edit] vs. query texts [crowd-written]),
    #                     across ALL 5 positions INCLUDING `gist_read` and `control_read` (base student + cached teachers).
    def _fit_logreg_l2_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, lam: float = 10.0) -> np.ndarray:
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(1e-6, X_tr.std(axis=0, keepdims=True))
        Ztr = (X_tr - mu) / sd
        Zva = (X_va - mu) / sd
        s_y = np.where(y_tr > 0.5, 1.0, -1.0)
        p_dim = Ztr.shape[1]

        def _obj_grad(theta):
            w = theta[:p_dim]
            b = theta[p_dim]
            m = s_y * (Ztr @ w + b)
            loss = float(np.logaddexp(0.0, -m).sum() + 0.5 * lam * np.dot(w, w))
            pneg = np.where(m >= 0.0, np.exp(-m) / (1.0 + np.exp(-m)), 1.0 / (1.0 + np.exp(m)))
            coef = -s_y * pneg
            gw = Ztr.T @ coef + lam * w
            gb = float(coef.sum())
            return loss, np.concatenate([gw, [gb]])

        res = minimize(_obj_grad, np.zeros(p_dim + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-11, "gtol": 1e-7})
        return (Zva @ res.x[:p_dim] + float(res.x[p_dim])) > 0.0

    near_ana_texts = sorted({it["analogy"] for it in triples if it["category"] in ("near_vs_near", "near_vs_far")})
    query_texts_all = sorted({it["query"] for it in triples} - set(near_ana_texts))
    na_idx = np.array([t2i[s] for s in near_ana_texts], dtype=np.int32)
    qu_idx = np.array([t2i[s] for s in query_texts_all], dtype=np.int32)
    all_probe_idx = np.concatenate([na_idx, qu_idx])
    y_probe = np.concatenate([np.ones(len(na_idx), dtype=np.float64), np.zeros(len(qu_idx), dtype=np.float64)])

    # Deterministic 5-fold stratified split
    rng_p = np.random.default_rng(_det_seed("item17_authorship_5fold"))
    folds = np.zeros(len(y_probe), dtype=np.int32)
    for cls_v in (0.0, 1.0):
        pos_c = np.where(y_probe == cls_v)[0]
        perm_c = rng_p.permutation(pos_c)
        for ii, idx_p in enumerate(perm_c):
            folds[idx_p] = int(ii % 5)

    def _score_5fold_authorship(X_full: np.ndarray) -> dict:
        Xp = X_full[all_probe_idx]
        preds = np.zeros(len(y_probe), dtype=bool)
        for fv in range(5):
            mt, mv = folds != fv, folds == fv
            preds[mv] = _fit_logreg_l2_predict(Xp[mt], y_probe[mt], Xp[mv], lam=10.0)
        acc_all = float(np.mean(preds == (y_probe > 0.5)))
        bal_acc = 0.5 * (
            float(np.mean(preds[y_probe == 1.0])) + float(np.mean(~preds[y_probe == 0.0]))
        )
        return {
            "accuracy_5fold": round(acc_all, 5),
            "balanced_accuracy_5fold": round(bal_acc, 5),
        }

    authorship_probe = {
        "n_near_analogy_unique_texts": int(len(na_idx)),
        "n_query_unique_texts": int(len(qu_idx)),
        "pre_stated_reading_item17": (
            "5-fold logistic regression accuracy >= 0.90 at last_token, and lower at last_word_token, "
            "supports authorship style as the cause of the negative near-partition margins."
        ),
        "pre_stated_question_item45e": (
            "With gist_read included (alongside last_token, last_word_token, mean_all_tokens, control_read): "
            "is authorship what gist_read picks up?"
        ),
        "by_position_block": {},
        "teachers_by_model_position_depth": {},
    }
    for pk in POS_KEYS_5:
        authorship_probe["by_position_block"][pk] = {}
        for b in BLOCKS:
            authorship_probe["by_position_block"][pk][f"L{b}"] = _score_5fold_authorship(states[pk][b])
        print(
            f"  [ITEM17+45E:BASE] {pk:16s} | "
            + " ".join(f"L{b}={authorship_probe['by_position_block'][pk][f'L{b}']['balanced_accuracy_5fold']:.4f}" for b in BLOCKS),
            flush=True,
        )

    for tn, t_map in teachers_cached.items():
        authorship_probe["teachers_by_model_position_depth"][tn] = {}
        for pk in POS_KEYS_5:
            if pk not in t_map:
                continue
            authorship_probe["teachers_by_model_position_depth"][tn][pk] = {}
            for tg_k in sorted(t_map[pk].keys()):
                authorship_probe["teachers_by_model_position_depth"][tn][pk][tg_k] = _score_5fold_authorship(t_map[pk][tg_k])
        if "gist_read" in authorship_probe["teachers_by_model_position_depth"][tn]:
            gr = authorship_probe["teachers_by_model_position_depth"][tn]["gist_read"]
            print(
                f"  [ITEM45E:TEACHER] {tn:15s} gist_read bal_acc: "
                + " ".join(f"{k}={v['balanced_accuracy_5fold']:.4f}" for k, v in gr.items()),
                flush=True,
            )

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "low_priority_no_claim": True,
        "zero_arn_text_stored": True,
        "test": "ARN_BASE_STUDENT_RANDOM_STORY_ROLE_AND_AUTHORSHIP_DIAGNOSTIC",
        "arn_meta": arn_meta,
        "pre_stated_question": "Are analogies farther from the query than a random story, or are distractors closer than random?",
        "role_token_and_ending_stats": role_stats,
        "centered_cosines": cos_results,
        "item17_authorship_probe_near_analogy_vs_query": authorship_probe,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[BASE-RAND-DIAG DONE] Saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
