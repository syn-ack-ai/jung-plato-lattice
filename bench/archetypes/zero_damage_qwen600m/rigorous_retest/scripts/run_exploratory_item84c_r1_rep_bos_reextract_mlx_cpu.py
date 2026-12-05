#!/usr/bin/env python3
"""
Exploratory Item 84c + Tally #31 (Item 4) + Item 17 + 45e:
  1. Re-extracts `gemma4_31b` (bos=2) and `llama31_8b` (bos=128000) R1-rep 5-position states
     (`last_token`, `mean_all_tokens` [excl. token 0], `last_word_token`, `gist_read`, `control_read`)
     at depths 30/50/70/85% on Mac MLX WITH explicit BOS prepended on every pass (strict Item 84f
     100% BOS gate), saving into a SEPARATE cache directory (`r1_rep_teachers_mlx_v3_cache_with_bos`)
     while leaving the original BOS-less files in `r1_rep_teachers_mlx_v3_cache` untouched.
  2. Runs the Item 4 / Tally #31 base-student random-story cosine + role stats + Item 17+45e
     5-fold authorship probe (`near-analogy` vs `query`, all 5 positions) reporting BOTH the
     original BOS-less and WITH-BOS `gemma4_31b` & `llama31_8b` teacher results side by side,
     plus direct R1-rep triple-margin comparison (BOS-less vs WITH-BOS) for `gemma4_31b` & `llama31_8b`.

Privacy / hygiene: ZERO ARN narrative text stored in repo, JSON, or logs.
"""

import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[4].parent)))
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E258_DIR = SYS_ROOT / "exp258_code_lattice"

for _p in (str(SCRIPT_DIR), str(E264_DIR), str(E258_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_exploratory_test_r1_rep_arn_cuda_mlx import (  # noqa: E402
    BLOCKS,
    DEPTHS_TEACHER,
    TEACHERS_5,
    _find_last_word_token_idx,
    _score_triples_from_state_table,
    load_arn_csv,
)

POS_KEYS = ("last_token", "mean_all_tokens", "last_word_token", "gist_read", "control_read")

GIST_SUFFIX = "\n\nThe moral of this story is"
CTRL_SUFFIX = "\n\nThe first word of this story is"
PARTITIONS = ("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far")
REEXTRACT_MODELS = ("gemma4_31b", "llama31_8b")
STACK_QUANT_78B = {
    "gemma4_31b": "MLX, 4-bit (mlx-community/gemma-4-31b-it-4bit)",
    "llama31_8b": "MLX, 4-bit (mlx-community/Meta-Llama-3.1-8B-Instruct-4bit)",
    "mistral7b": "MLX, 4-bit (mlx-community/Mistral-7B-Instruct-v0.3-4bit)",
    "qwen38_27b": "MLX, 8-bit (lmstudio-community/Qwen3.8-27B-MLX-8bit)",
    "inkling2_mini": "MLX, 4-bit (mlx-community/Inkling-2-Mini-4bit)",
    "base_student_qwen06b": "MLX, bfloat16 (Qwen/Qwen3-0.6B)",
}


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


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


def _extract_teacher_5pos_with_bos(model_path: str, mname: str, uniq_texts: list, out_dir: Path) -> dict:
    import mlx.core as mx
    from mlx_lm import load as mlx_load
    import extract_and_align_code_lattice as cl  # noqa: E402

    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"r1_rep_5pos_{mname}_with_bos.npz"
    out_meta = out_dir / f"r1_rep_5pos_{mname}_with_bos_meta.json"
    if out_npz.exists() and out_meta.exists():
        meta_d = json.loads(out_meta.read_text())
        if meta_d.get("n_texts") == len(uniq_texts) and meta_d.get("bos_84f_gate_passed"):
            print(f"[84c:CACHE HIT] {mname} ({out_npz.name})", flush=True)
            return meta_d

    t0 = time.time()
    print(f"\n[84c:MLX] Loading {mname} ({model_path}) for WITH-BOS 5-pos re-extraction...", flush=True)
    model, tok = mlx_load(model_path)
    hf_tok = getattr(tok, "_tokenizer", tok)
    bos_id = getattr(hf_tok, "bos_token_id", None)
    assert bos_id is not None, f"Expected defined bos_token_id on {mname}"

    layers = cl._find_layers(model)
    n_layers = len(layers)
    layer_ids = {id(blk) for blk in layers}
    capture_tags = [f"d{d}" for d in DEPTHS_TEACHER]
    v_to_tags = {}
    for d in DEPTHS_TEACHER:
        vi = max(1, min(n_layers - 2, int(round((d / 100.0) * (n_layers - 1)))))
        v_to_tags.setdefault(vi, []).append(f"d{d}")

    rec_buf = {}
    visit_ctr = [0]
    patched = {}
    for blk in layers:
        cls = type(blk)
        if cls not in patched:
            orig = cls.__call__
            patched[cls] = orig

            def _make_hk(fn):
                def _hk(self, *a, **k):
                    out = fn(self, *a, **k)
                    if id(self) in layer_ids:
                        vi = visit_ctr[0]
                        visit_ctr[0] = vi + 1
                        tgs = v_to_tags.get(vi)
                        if tgs:
                            h = out[0] if isinstance(out, tuple) else out
                            for tg in tgs:
                                rec_buf[tg] = h[0]
                    return out
                return _hk

            cls.__call__ = _make_hk(orig)

    def _encode_with_bos(txt: str, max_len: int, keep_tail: bool = False) -> tuple:
        ids = list(hf_tok.encode(txt, add_special_tokens=True))
        if ids and int(ids[0]) == int(bos_id):
            ids_body = ids[1:]
            prepended = False
        else:
            ids_body = ids
            prepended = True
        if len(ids_body) > max_len - 1:
            ids_body = ids_body[-(max_len - 1):] if keep_tail else ids_body[: max_len - 1]
        full = [int(bos_id)] + ids_body
        if len(full) < 2:
            full = full + [int(bos_id)]
        return full, prepended

    vecs = {tg: {pk: [] for pk in POS_KEYS} for tg in capture_tags}
    n_bare_bos = n_gist_bos = n_ctrl_bos = 0
    n_bare_prep = n_gist_prep = n_ctrl_prep = 0
    n_word_differs = 0
    from bos_gate_84f_native import enforce_native_bos_gate_84f
    n_u = len(uniq_texts)
    try:
        for idx_t, txt in enumerate(uniq_texts):
            ids, prep = _encode_with_bos(txt, max_len=512, keep_tail=False)
            if int(ids[0]) == int(bos_id):
                n_bare_bos += 1
            if prep:
                n_bare_prep += 1
            wi = _find_last_word_token_idx(ids, tok)
            if wi < 1:
                wi = len(ids) - 1
            if wi != len(ids) - 1:
                n_word_differs += 1
            rec_buf.clear()
            visit_ctr[0] = 0
            _ = model(mx.array([ids], dtype=mx.int32))
            if idx_t == 0:
                assert visit_ctr[0] == n_layers, f"Visit mismatch on {mname}: {visit_ctr[0]} vs {n_layers}"
            arrs = [rec_buf[tg].astype(mx.float32) for tg in capture_tags]
            mx.eval(*arrs)
            for tg, a_mx in zip(capture_tags, arrs):
                arr = np.asarray(a_mx, dtype=np.float32)
                vecs[tg]["last_token"].append(arr[-1])
                vecs[tg]["mean_all_tokens"].append(arr[1:].mean(axis=0))  # token 0 (BOS) strictly excluded
                vecs[tg]["last_word_token"].append(arr[wi])
            rec_buf.clear()

            for pk_s, suf in (("gist_read", GIST_SUFFIX), ("control_read", CTRL_SUFFIX)):
                ids_s, prep_s = _encode_with_bos(txt + suf, max_len=544, keep_tail=True)
                if pk_s == "gist_read":
                    if int(ids_s[0]) == int(bos_id):
                        n_gist_bos += 1
                    if prep_s:
                        n_gist_prep += 1
                else:
                    if int(ids_s[0]) == int(bos_id):
                        n_ctrl_bos += 1
                    if prep_s:
                        n_ctrl_prep += 1
                rec_buf.clear()
                visit_ctr[0] = 0
                _ = model(mx.array([ids_s], dtype=mx.int32))
                arrs_s = [rec_buf[tg][-1].astype(mx.float32) for tg in capture_tags]
                mx.eval(*arrs_s)
                for tg, a_mx in zip(capture_tags, arrs_s):
                    vecs[tg][pk_s].append(np.asarray(a_mx, dtype=np.float32))
                rec_buf.clear()

            if (idx_t + 1) % 300 == 0 or (idx_t + 1) == len(uniq_texts):
                print(f"  [84c:{mname}] {idx_t+1}/{len(uniq_texts)} ({time.time()-t0:.1f}s)", flush=True)
        gate_bare = enforce_native_bos_gate_84f(f"{mname}:bare", tok, n_u, n_bare_bos)
        gate_gist = enforce_native_bos_gate_84f(f"{mname}:gist", tok, n_u, n_gist_bos)
        gate_ctrl = enforce_native_bos_gate_84f(f"{mname}:ctrl", tok, n_u, n_ctrl_bos)
    finally:
        for cls, orig in patched.items():
            cls.__call__ = orig
        del model, tok
        mx.clear_cache()
        gc.collect()

    flat = {}
    for tg in capture_tags:
        for pk in POS_KEYS:
            arr = np.stack(vecs[tg][pk], axis=0).astype(np.float32)
            assert np.isfinite(arr).all(), f"Non-finite states on {mname} {tg} {pk}"
            flat[f"{tg}__{pk}"] = arr

    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez(tmp_npz, **flat)
    tmp_npz.replace(out_npz)

    meta_d = {
        "model": mname,
        "stack_and_quantisation_78b": STACK_QUANT_78B[mname],
        "n_layers": int(n_layers),
        "tokenizer_bos_token_id": int(bos_id),
        "native_format_begins_with_bos": bool(gate_bare["native_format_begins_with_bos"]),
        "native_bos_status": str(gate_bare["native_bos_status"]),
        "n_texts": int(n_u),
        "n_texts_began_with_bos": int(n_bare_bos),
        "n_texts_began_with_bos_bare": int(n_bare_bos),
        "n_texts_began_with_bos_gist": int(n_gist_bos),
        "n_texts_began_with_bos_control": int(n_ctrl_bos),
        "n_explicitly_prepended_bare": int(n_bare_prep),
        "n_explicitly_prepended_gist": int(n_gist_prep),
        "n_explicitly_prepended_control": int(n_ctrl_prep),
        "bos_84f_gate_passed": bool(gate_bare["bos_84f_gate_passed"] and gate_gist["bos_84f_gate_passed"] and gate_ctrl["bos_84f_gate_passed"]),
        "mean_all_tokens_rule": "arr[1:].mean(axis=0) (token 0 BOS strictly excluded)",
        "n_last_word_differs_from_last_token": int(n_word_differs),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_meta.write_text(json.dumps(meta_d, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [84f BOS {mname}] tokenizer_bos_token_id={bos_id} | n_texts_began_with_bos={n_bare_bos}/{n_u} "
        f"(gist={n_gist_bos}/{n_u}, ctrl={n_ctrl_bos}/{n_u}) | saved {out_npz.name}",
        flush=True,
    )
    return meta_d


def _load_5pos_npz(npz_path: Path) -> dict:
    dt = np.load(npz_path)
    out = {}
    for k in dt.files:
        tg, pk = k.split("__", 1)
        out.setdefault(pk, {})[tg] = dt[k].astype(np.float64)
    return out


def _fit_logreg_l2_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, lam: float = 10.0) -> np.ndarray:
    from scipy.optimize import minimize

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

    res = minimize(
        _obj_grad,
        np.zeros(p_dim + 1, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400, "ftol": 1e-11, "gtol": 1e-7},
    )
    return (Zva @ res.x[:p_dim] + float(res.x[p_dim])) > 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arn-csv",
        type=Path,
        default=Path.home() / "systemone" / "datasets" / "arn_zenodo_11044026" / "arn_dataset.csv",
    )
    ap.add_argument(
        "--orig-cache-dir",
        type=Path,
        default=Path.home() / "systemone" / "datasets" / "arn_zenodo_11044026" / "r1_rep_teachers_mlx_v3_cache",
    )
    ap.add_argument(
        "--bos-cache-dir",
        type=Path,
        default=Path.home() / "systemone" / "datasets" / "arn_zenodo_11044026" / "r1_rep_teachers_mlx_v3_cache_with_bos",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=JPL_V4 / "exploratory_arn_base_random_story_diag_report.json",
    )
    args = ap.parse_args()

    t_all = time.time()
    triples, arn_meta = load_arn_csv(args.arn_csv)
    audit = json.loads((JPL_V4 / "exploratory_test_r1_rep_arn_leak_audit.json").read_text())
    dropped_ids = {str(r["id"]) for r in audit["dropped_triples"]}
    for it in triples:
        it["is_clean"] = it["id"] not in dropped_ids

    uniq_texts = sorted({s for it in triples for s in (it["query"], it["analogy"], it["distractor"])})
    t2i = {s: i for i, s in enumerate(uniq_texts)}

    import extract_world_myth_5fam_mlx as e264  # noqa: E402

    bos_reextract_meta = {}
    for mname in REEXTRACT_MODELS:
        bos_reextract_meta[mname] = _extract_teacher_5pos_with_bos(
            e264.MODEL_SPECS[mname], mname, uniq_texts, args.bos_cache_dir
        )

    # Load base student (no BOS defined; unchanged) & role stats
    stu_map = _load_5pos_npz(args.orig_cache_dir / "r1_rep_5pos_base_student_qwen06b.npz")
    from transformers import AutoTokenizer

    tok_stu = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    tok_lens = [max(2, len(tok_stu.encode(txt, add_special_tokens=False)[:512])) for txt in uniq_texts]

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

    # Tally #31 / Item 4: Base student centered cosines vs 1,000 random other-triple stories
    cos_results = {}
    for st_name, pred in (("all", lambda it: True), ("clean", lambda it: bool(it["is_clean"]))):
        cos_results[st_name] = {}
        for pk in POS_KEYS:
            cos_results[st_name][pk] = {}
            for cat in PARTITIONS:
                sub = [it for it in triples if it["category"] == cat and pred(it)]
                q_idx = np.array([t2i[it["query"]] for it in sub], dtype=np.int32)
                a_idx = np.array([t2i[it["analogy"]] for it in sub], dtype=np.int32)
                d_idx = np.array([t2i[it["distractor"]] for it in sub], dtype=np.int32)
                n_sub = len(sub)
                rng = np.random.default_rng(_det_seed(f"rand|{st_name}|{pk}|{cat}"))
                off = rng.integers(1, n_sub, size=(n_sub, 1000))
                other_row = (np.arange(n_sub)[:, None] + off) % n_sub
                pick_ad = rng.integers(0, 2, size=(n_sub, 1000))
                rand_t_idx = np.where(pick_ad == 0, a_idx[other_row], d_idx[other_row])

                cos_results[st_name][pk][cat] = {}
                for b in BLOCKS:
                    X = stu_map[pk][f"L{b}"]
                    u_idx = np.unique(np.concatenate([q_idx, a_idx, d_idx]))
                    Xc = X - X[u_idx].mean(axis=0, keepdims=True)
                    Xn = Xc / np.maximum(1e-12, np.linalg.norm(Xc, axis=1, keepdims=True))
                    vq, va, vd = Xn[q_idx], Xn[a_idx], Xn[d_idx]
                    cos_qa = np.sum(vq * va, axis=1)
                    cos_qd = np.sum(vq * vd, axis=1)
                    cos_qr = np.array([float((Xn[rand_t_idx[ii]] @ vq[ii]).mean()) for ii in range(n_sub)], dtype=np.float64)
                    cos_results[st_name][pk][cat][f"L{b}"] = {
                        "cos_query_analogy": _boot_mean(cos_qa, _det_seed(f"qa|{st_name}|{pk}|{cat}|{b}")),
                        "cos_query_distractor": _boot_mean(cos_qd, _det_seed(f"qd|{st_name}|{pk}|{cat}|{b}")),
                        "cos_query_random_1000draws": _boot_mean(cos_qr, _det_seed(f"qr|{st_name}|{pk}|{cat}|{b}")),
                        "analogy_minus_random": _boot_mean(cos_qa - cos_qr, _det_seed(f"amr|{st_name}|{pk}|{cat}|{b}")),
                        "distractor_minus_random": _boot_mean(cos_qd - cos_qr, _det_seed(f"dmr|{st_name}|{pk}|{cat}|{b}")),
                    }

    # Item 17 + 45e authorship probe (`near-analogy` vs `query`)
    near_ana_texts = sorted({it["analogy"] for it in triples if it["category"] in ("near_vs_near", "near_vs_far")})
    query_texts_all = sorted({it["query"] for it in triples} - set(near_ana_texts))
    na_idx = np.array([t2i[s] for s in near_ana_texts], dtype=np.int32)
    qu_idx = np.array([t2i[s] for s in query_texts_all], dtype=np.int32)
    all_probe_idx = np.concatenate([na_idx, qu_idx])
    y_probe = np.concatenate([np.ones(len(na_idx), dtype=np.float64), np.zeros(len(qu_idx), dtype=np.float64)])

    rng_p = np.random.default_rng(_det_seed("item17_authorship_5fold"))
    folds = np.zeros(len(y_probe), dtype=np.int32)
    for cls_v in (0.0, 1.0):
        pos_c = np.where(y_probe == cls_v)[0]
        for ii, idx_p in enumerate(rng_p.permutation(pos_c)):
            folds[idx_p] = int(ii % 5)

    def _score_5fold_authorship(X_full: np.ndarray) -> dict:
        Xp = X_full[all_probe_idx]
        preds = np.zeros(len(y_probe), dtype=bool)
        for fv in range(5):
            mt, mv = folds != fv, folds == fv
            preds[mv] = _fit_logreg_l2_predict(Xp[mt], y_probe[mt], Xp[mv], lam=10.0)
        acc_all = float(np.mean(preds == (y_probe > 0.5)))
        bal_acc = 0.5 * (float(np.mean(preds[y_probe == 1.0])) + float(np.mean(~preds[y_probe == 0.0])))
        return {"accuracy_5fold": round(acc_all, 5), "balanced_accuracy_5fold": round(bal_acc, 5)}

    base_auth = {}
    for pk in POS_KEYS:
        base_auth[pk] = {f"L{b}": _score_5fold_authorship(stu_map[pk][f"L{b}"]) for b in BLOCKS}
        print(
            f"  [17+45e BASE] {pk:16s} | "
            + " ".join(f"L{b}={base_auth[pk][f'L{b}']['balanced_accuracy_5fold']:.4f}" for b in BLOCKS),
            flush=True,
        )

    # Teachers: report BOS-less (original) AND WITH-BOS side by side for gemma4_31b & llama31_8b!
    teacher_auth = {}
    r1_rep_bos_side_by_side = {}
    for tn in TEACHERS_5:
        orig_map = _load_5pos_npz(args.orig_cache_dir / f"r1_rep_5pos_{tn}.npz")
        bos_label = "original_BOS_LESS_0_of_1325" if tn in REEXTRACT_MODELS else (
            "original_WITH_BOS_1325_of_1325" if tn == "mistral7b" else "no_bos_defined"
        )
        t_orig_auth = {}
        for pk in POS_KEYS:
            if pk not in orig_map:
                continue
            t_orig_auth[pk] = {
                tg: _score_5fold_authorship(orig_map[pk][tg])
                for tg in sorted(orig_map[pk].keys())
                if tg.startswith("d")
            }
        entry = {bos_label: t_orig_auth}

        if tn in REEXTRACT_MODELS:
            bos_map = _load_5pos_npz(args.bos_cache_dir / f"r1_rep_5pos_{tn}_with_bos.npz")
            t_bos_auth = {}
            for pk in POS_KEYS:
                t_bos_auth[pk] = {
                    tg: _score_5fold_authorship(bos_map[pk][tg])
                    for tg in sorted(bos_map[pk].keys())
                }
            entry["reextracted_WITH_BOS_1325_of_1325"] = t_bos_auth

            # Also report direct R1-rep raw_full_D triple-margin comparison (BOS-less vs WITH-BOS)
            comp_r1 = {}
            for st_name, pred in (("clean", lambda it: bool(it["is_clean"])), ("all", lambda it: True)):
                comp_r1[st_name] = {}
                for pk in POS_KEYS:
                    comp_r1[st_name][pk] = {}
                    for cat in PARTITIONS:
                        sub = [it for it in triples if it["category"] == cat and pred(it)]
                        comp_r1[st_name][pk][cat] = {}
                        for d in DEPTHS_TEACHER:
                            tg = f"d{d}"
                            s_no = _score_triples_from_state_table(orig_map[pk][tg], sub, t2i)
                            s_yes = _score_triples_from_state_table(bos_map[pk][tg], sub, t2i)
                            m_no = float(np.mean(s_no["centered_margin"]))
                            h_no = float(np.mean(s_no["centered_hits"]))
                            m_yes = float(np.mean(s_yes["centered_margin"]))
                            h_yes = float(np.mean(s_yes["centered_hits"]))
                            comp_r1[st_name][pk][cat][tg] = {
                                "bos_less_mean_margin": round(m_no, 5),
                                "bos_less_hit_rate": round(h_no, 5),
                                "with_bos_mean_margin": round(m_yes, 5),
                                "with_bos_hit_rate": round(h_yes, 5),
                                "delta_with_minus_without_margin": round(m_yes - m_no, 5),
                                "delta_with_minus_without_hit": round(h_yes - h_no, 5),
                            }
            r1_rep_bos_side_by_side[tn] = comp_r1
            print(
                f"  [84c {tn:11s}] auth gist_read d50: bos_less={t_orig_auth['gist_read']['d50']['balanced_accuracy_5fold']:.4f} "
                f"vs with_bos={t_bos_auth['gist_read']['d50']['balanced_accuracy_5fold']:.4f} | "
                f"R1 fvn_cln gist d50 hit: {comp_r1['clean']['gist_read']['far_vs_near']['d50']['bos_less_hit_rate']:.4f} "
                f"-> {comp_r1['clean']['gist_read']['far_vs_near']['d50']['with_bos_hit_rate']:.4f}",
                flush=True,
            )
        else:
            print(
                f"  [17+45e {tn:12s}] ({bos_label}) gist_read d50 bal_acc={t_orig_auth['gist_read']['d50']['balanced_accuracy_5fold']:.4f}",
                flush=True,
            )
        teacher_auth[tn] = entry

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "low_priority_no_claim": True,
        "zero_arn_text_stored": True,
        "test": "ITEM_84C_TALLY31_AND_ITEM17_45E_WITH_BOS_SIDE_BY_SIDE",
        "item84c_compliance": {
            "gemma4_31b_and_llama31_8b_reextracted_with_bos": True,
            "original_bos_less_files_kept_untouched": True,
            "both_versions_reported_side_by_side": True,
            "bos_reextract_meta_84f": bos_reextract_meta,
        },
        "model_stack_and_quantisation_78b": STACK_QUANT_78B,
        "arn_meta": arn_meta,
        "pre_stated_question_item4_tally31": "Are analogies farther from the query than a random story, or are distractors closer than random?",
        "role_token_and_ending_stats": role_stats,
        "centered_cosines_base_student": cos_results,
        "item17_45e_authorship_probe_near_analogy_vs_query": {
            "n_near_analogy_unique_texts": int(len(na_idx)),
            "n_query_unique_texts": int(len(qu_idx)),
            "base_student_by_position_block": base_auth,
            "teachers_side_by_side_bos_less_and_with_bos": teacher_auth,
        },
        "item84c_r1_rep_raw_fullD_bos_less_vs_with_bos": r1_rep_bos_side_by_side,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ITEM84C+TALLY31+17+45E DONE] Saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
