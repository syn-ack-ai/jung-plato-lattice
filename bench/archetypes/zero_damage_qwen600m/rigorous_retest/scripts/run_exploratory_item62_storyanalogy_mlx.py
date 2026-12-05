#!/usr/bin/env python3
"""
Exploratory Item 62 (Second-Dataset Check on Item 56 — StoryAnalogy MIT, Forward Passes Only):
  - Dataset: `src/data/storyanalogy_multiple_choice.json` from MIT-licensed
    `github.com/loginaway/StoryAnalogy` (EMNLP 2023; kept strictly outside git).
  - Exact 2-option extraction: for every item (n=360), pair the unique `target` choice against
    the unique `noun` (lexically similar / surface-overlap) distractor.
  - Prompting & scoring: exact Census Condition 1 (raw `R2_PROMPT_TEMPLATE`) AND blanked-query
    control (`anchor=""`), both option orders (`AB` & `BA`), scored by next-token log-prob
    difference `log P("A") - log P("B")`.
  - Models (Mac MLX, sequential single-model loading, exact Item 78b stack/quantisation recorded):
      * `gemma4_31b`: MLX, 4-bit (`mlx-community/gemma-4-31b-it-4bit`)
      * `qwen38_27b`: MLX, 8-bit (`lmstudio-community/Qwen3.8-27B-MLX-8bit`)
      * `base_student`: MLX, bfloat16 (`Qwen/Qwen3-0.6B`)
  - Item 84f BOS gate: explicitly logs `tokenizer_bos_token_id`, `n_texts_began_with_bos`, and
    `n_texts` per model and fails hard if a tokenizer defines BOS and `< 100%` of prompts start
    with it.
  - Pre-stated Item 62c question: Is `gemma4_31b` above `qwen38_27b` by a paired 10k item-bootstrap
    95% CI on these items, as it is on ARN `far_vs_near`? Descriptive only.
  - Privacy / data hygiene: ZERO StoryAnalogy text stored in repo or JSON (counts, scores, and
    SHA-256 digests only).
"""

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import zlib

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[4].parent)))
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"

for _p in (str(SCRIPT_DIR), str(E264_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_exploratory_test_r_relational_structure_cuda import R2_PROMPT_TEMPLATE  # noqa: E402


def _context_ab_token_ids(hf_tok, model_name: str) -> tuple:
    p_base = "Answer: Option"
    ids_p = hf_tok.encode(p_base, add_special_tokens=False)
    ids_pA = hf_tok.encode(p_base + " A", add_special_tokens=False)
    ids_pB = hf_tok.encode(p_base + " B", add_special_tokens=False)
    assert ids_pA[: len(ids_p)] == ids_p and len(ids_pA) == len(ids_p) + 1, f"Non-single A token on {model_name}"
    assert ids_pB[: len(ids_p)] == ids_p and len(ids_pB) == len(ids_p) + 1, f"Non-single B token on {model_name}"
    return int(ids_pA[-1]), int(ids_pB[-1])

WORD_RE = re.compile(r"[A-Za-z0-9']+")

MODELS_62 = ("gemma4_31b", "qwen38_27b", "base_student")
STACK_QUANT_78B = {
    "gemma4_31b": "MLX, 4-bit (mlx-community/gemma-4-31b-it-4bit)",
    "qwen38_27b": "MLX, 8-bit (lmstudio-community/Qwen3.8-27B-MLX-8bit)",
    "base_student": "MLX, bfloat16 (Qwen/Qwen3-0.6B)",
}


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _boot_mean_ci(vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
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
    }


def _boot_diff_ci(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    out = _boot_mean_ci(d, seed=seed, n_boot=n_boot)
    out["ci95_excludes_zero"] = bool(out["ci95"][0] > 0.0 or out["ci95"][1] < 0.0)
    out["ci95_strictly_positive"] = bool(out["ci95"][0] > 0.0)
    return out


def _load_storyanalogy_2opt(json_path: Path):
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) == 0:
        raise ValueError(f"Expected non-empty list in {json_path}")
    items = []
    for idx, row in enumerate(raw):
        choices = row["choices"]
        types = row["types"]
        ans = int(row["answer"])
        if len(choices) != len(types) or types[ans] != "target":
            raise ValueError(f"Unexpected answer type at idx={idx}: types={types}, answer={ans}")
        noun_idxs = [j for j, t in enumerate(types) if t == "noun"]
        if len(noun_idxs) != 1:
            raise ValueError(f"Expected exactly 1 'noun' distractor at idx={idx}, got {types}")
        items.append({
            "idx": idx,
            "query": str(row["source"]).strip(),
            "target": str(choices[ans]).strip(),
            "distractor": str(choices[noun_idxs[0]]).strip(),
        })
    return items


def _tfidf_surface_baseline(items: list) -> dict:
    """Unsupervised TF-IDF cosine similarity baseline: query vs. target minus query vs. noun distractor."""
    docs = []
    for it in items:
        docs.append(WORD_RE.findall(it["query"].lower()))
        docs.append(WORD_RE.findall(it["target"].lower()))
        docs.append(WORD_RE.findall(it["distractor"].lower()))
    n_docs = len(docs)
    df = Counter()
    for toks in docs:
        for w in set(toks):
            df[w] += 1
    idf = {w: math.log((1.0 + n_docs) / (1.0 + c)) + 1.0 for w, c in df.items()}

    def _vec(toks):
        tf = Counter(toks)
        v = {w: float(c) * idf[w] for w, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values()))
        if norm > 0:
            v = {w: x / norm for w, x in v.items()}
        return v

    def _cos(u, v):
        if len(u) > len(v):
            u, v = v, u
        return sum(val * v.get(k, 0.0) for k, val in u.items())

    cos_t = np.zeros(len(items), dtype=np.float64)
    cos_d = np.zeros(len(items), dtype=np.float64)
    for i, it in enumerate(items):
        vq = _vec(docs[3 * i])
        vt = _vec(docs[3 * i + 1])
        vd = _vec(docs[3 * i + 2])
        cos_t[i] = _cos(vq, vt)
        cos_d[i] = _cos(vq, vd)

    hits = (cos_t > cos_d).astype(np.float64)
    ties = (np.abs(cos_t - cos_d) <= 1e-12).astype(np.float64)
    dist_closer = (cos_d > cos_t).astype(np.float64)
    return {
        "n_items": int(len(items)),
        "target_gt_distractor_rate": _boot_mean_ci(hits, _det_seed("62|tfidf|hit")),
        "distractor_gt_target_rate": _boot_mean_ci(dist_closer, _det_seed("62|tfidf|dist")),
        "tie_rate": round(float(ties.mean()), 5),
        "mean_cos_query_target": round(float(cos_t.mean()), 5),
        "mean_cos_query_noun_distractor": round(float(cos_d.mean()), 5),
    }


def _score_model_arrays(d_ab: np.ndarray, d_ba: np.ndarray, seed_prefix: str) -> dict:
    h_ab = (d_ab > 0.0).astype(np.float64)
    h_ba = (d_ba < 0.0).astype(np.float64)
    item_acc = 0.5 * (h_ab + h_ba)
    o_hit = ((d_ab - d_ba) > 0.0).astype(np.float64)
    both_ok = ((d_ab > 0.0) & (d_ba < 0.0)).astype(np.float64)
    neither_ok = ((d_ab <= 0.0) & (d_ba >= 0.0)).astype(np.float64)
    pick_a_rate = 0.5 * ((d_ab > 0.0).astype(np.float64) + (d_ba > 0.0).astype(np.float64))
    return {
        "order_avg_accuracy": _boot_mean_ci(o_hit, _det_seed(f"{seed_prefix}|oacc")),
        "item_accuracy": _boot_mean_ci(item_acc, _det_seed(f"{seed_prefix}|acc")),
        "both_orders_correct_63a": _boot_mean_ci(both_ok, _det_seed(f"{seed_prefix}|both")),
        "neither_order_correct_rate": round(float(neither_ok.mean()), 5),
        "order_AB_acc": round(float(h_ab.mean()), 5),
        "order_BA_acc": round(float(h_ba.mean()), 5),
        "option_A_choice_rate": round(float(pick_a_rate.mean()), 5),
        "mean_margin_AB_minus_BA": round(float(np.mean(d_ab - d_ba)), 5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--storyanalogy-json",
        type=Path,
        default=Path.home() / "systemone" / "datasets" / "storyanalogy_mit" / "storyanalogy_multiple_choice.json",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=JPL_V4 / "exploratory_item62_storyanalogy_report.json",
    )
    args = ap.parse_args()

    t_all = time.time()
    items = _load_storyanalogy_2opt(args.storyanalogy_json)
    n_items = len(items)
    data_sha = _sha256_file(args.storyanalogy_json)
    lic_path = args.storyanalogy_json.parent / "LICENSE"
    lic_sha = _sha256_file(lic_path) if lic_path.exists() else None
    tfidf_ctrl = _tfidf_surface_baseline(items)
    print(
        f"[ITEM62] Loaded {n_items} StoryAnalogy 2-option (target vs. noun) items | "
        f"sha={data_sha[:16]} | TF-IDF target>noun={tfidf_ctrl['target_gt_distractor_rate']['mean']:.4f} "
        f"(noun>target={tfidf_ctrl['distractor_gt_target_rate']['mean']:.4f})",
        flush=True,
    )

    import mlx.core as mx
    from mlx_lm import load as mlx_load
    import extract_world_myth_5fam_mlx as e264  # noqa: E402

    model_paths = {
        "gemma4_31b": e264.MODEL_SPECS["gemma4_31b"],
        "qwen38_27b": e264.MODEL_SPECS["qwen38_27b"],
        "base_student": "Qwen/Qwen3-0.6B",
    }

    per_model = {}
    oacc_vecs = {}
    prior_corr_vecs = {}

    for mname in MODELS_62:
        t0 = time.time()
        mpath = model_paths[mname]
        print(f"\n[ITEM62:MLX] Loading {mname} ({mpath})...", flush=True)
        model, tok = mlx_load(mpath)
        hf_tok = getattr(tok, "_tokenizer", tok)
        bos_id = getattr(hf_tok, "bos_token_id", None)
        tok_A, tok_B = _context_ab_token_ids(hf_tok, mname)

        n_texts_total = 0
        n_texts_began_bos = 0
        n_explicit_prepended = 0

        def _score_prompt(ptxt: str) -> float:
            nonlocal n_texts_total, n_texts_began_bos, n_explicit_prepended
            ids = list(hf_tok(ptxt, add_special_tokens=True, truncation=False)["input_ids"])
            if bos_id is not None:
                if len(ids) == 0 or int(ids[0]) != int(bos_id):
                    ids = [int(bos_id)] + ids
                    n_explicit_prepended += 1
                if int(ids[0]) == int(bos_id):
                    n_texts_began_bos += 1
            n_texts_total += 1
            logits = model(mx.array([ids], dtype=mx.int32))[0, -1, :].astype(mx.float32)
            diff = logits[tok_A] - logits[tok_B]
            mx.eval(diff)
            return float(diff.item())

        raw_ab = np.zeros(n_items, dtype=np.float64)
        raw_ba = np.zeros(n_items, dtype=np.float64)
        blk_ab = np.zeros(n_items, dtype=np.float64)
        blk_ba = np.zeros(n_items, dtype=np.float64)

        for i, it in enumerate(items):
            p_raw_ab = R2_PROMPT_TEMPLATE.format(anchor=it["query"], cand_a=it["target"], cand_b=it["distractor"])
            p_raw_ba = R2_PROMPT_TEMPLATE.format(anchor=it["query"], cand_a=it["distractor"], cand_b=it["target"])
            p_blk_ab = R2_PROMPT_TEMPLATE.format(anchor="", cand_a=it["target"], cand_b=it["distractor"])
            p_blk_ba = R2_PROMPT_TEMPLATE.format(anchor="", cand_a=it["distractor"], cand_b=it["target"])
            raw_ab[i] = _score_prompt(p_raw_ab)
            raw_ba[i] = _score_prompt(p_raw_ba)
            blk_ab[i] = _score_prompt(p_blk_ab)
            blk_ba[i] = _score_prompt(p_blk_ba)
            if (i + 1) % 60 == 0 or (i + 1) == n_items:
                cur_oacc = float(np.mean((raw_ab[: i + 1] - raw_ba[: i + 1]) > 0.0))
                cur_blk = float(np.mean((blk_ab[: i + 1] - blk_ba[: i + 1]) > 0.0))
                print(
                    f"  [{mname}] {i+1}/{n_items} | raw_oacc={cur_oacc:.4f} | blank_oacc={cur_blk:.4f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        if bos_id is not None and n_texts_began_bos < n_texts_total:
            raise RuntimeError(
                f"Item 84f BOS gate FAILED on {mname}: bos_token_id={bos_id}, "
                f"n_texts_began_with_bos={n_texts_began_bos}/{n_texts_total} (<100%)"
            )
        print(
            f"  [84f BOS {mname}] tokenizer_bos_token_id={bos_id} | "
            f"n_texts_began_with_bos={n_texts_began_bos} | n_texts={n_texts_total} | "
            f"explicit_prepended={n_explicit_prepended}",
            flush=True,
        )

        # Prior-corrected query effect (Item 54d): (raw_AB - blk_AB) - (raw_BA - blk_BA) > 0
        q_eff = (raw_ab - blk_ab) - (raw_ba - blk_ba)
        q_hit = (q_eff > 0.0).astype(np.float64)
        raw_o_hit = ((raw_ab - raw_ba) > 0.0).astype(np.float64)
        oacc_vecs[mname] = raw_o_hit
        prior_corr_vecs[mname] = q_hit

        model_id_clean = (
            "/".join(Path(mpath).parts[-2:]) if Path(mpath).is_absolute() else str(mpath)
        )
        per_model[mname] = {
            "stack_and_quantisation_78b": STACK_QUANT_78B[mname],
            "model_id": model_id_clean,
            "bos_84f": {
                "tokenizer_bos_token_id": int(bos_id) if bos_id is not None else None,
                "n_texts_began_with_bos": int(n_texts_began_bos),
                "n_texts": int(n_texts_total),
                "n_explicitly_prepended": int(n_explicit_prepended),
                "bos_84f_gate_passed": True,
            },
            "cond1_raw": _score_model_arrays(raw_ab, raw_ba, f"62|{mname}|raw"),
            "cond1_blanked_query": _score_model_arrays(blk_ab, blk_ba, f"62|{mname}|blk"),
            "prior_corrected_54d": {
                "query_effect_gt_0_accuracy": _boot_mean_ci(q_hit, _det_seed(f"62|{mname}|qeff")),
                "delta_vs_plain_order_avg": _boot_diff_ci(q_hit, raw_o_hit, _det_seed(f"62|{mname}|qeff_vs_raw")),
                "mean_query_effect_margin": round(float(q_eff.mean()), 5),
            },
            "elapsed_sec": round(time.time() - t0, 1),
        }

        del model, tok
        mx.clear_cache()
        gc.collect()

    # Pre-stated Item 62c paired comparison: gemma4_31b - qwen38_27b (Cond 1 raw, order-averaged)
    g = oacc_vecs["gemma4_31b"]
    q = oacc_vecs["qwen38_27b"]
    s = oacc_vecs["base_student"]
    diff_gq = _boot_diff_ci(g, q, _det_seed("62c|gemma_minus_qwen"))
    diff_gq_pc = _boot_diff_ci(
        prior_corr_vecs["gemma4_31b"], prior_corr_vecs["qwen38_27b"], _det_seed("62c|gemma_minus_qwen_pc")
    )
    diff_gs = _boot_diff_ci(g, s, _det_seed("62c|gemma_minus_student"))
    diff_qs = _boot_diff_ci(q, s, _det_seed("62c|qwen_minus_student"))

    gr_qr = int(np.sum((g == 1) & (q == 1)))
    gr_qw = int(np.sum((g == 1) & (q == 0)))
    gw_qr = int(np.sum((g == 0) & (q == 1)))
    gw_qw = int(np.sum((g == 0) & (q == 0)))

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 62 (Second-Dataset Check on Item 56 — StoryAnalogy MIT 2-option target vs. noun distractor)",
        "licence_and_data_provenance_62a": {
            "source_repo": "github.com/loginaway/StoryAnalogy (EMNLP 2023)",
            "licence": "MIT License",
            "license_sha256": lic_sha,
            "data_file_basename": args.storyanalogy_json.name,
            "data_file_sha256": data_sha,
            "n_items": int(n_items),
            "pair_construction": "unique 'target' choice vs. unique 'noun' (lexically similar) distractor per item",
            "zero_storyanalogy_text_stored": True,
        },
        "tfidf_surface_control": tfidf_ctrl,
        "by_model": per_model,
        "prestated_62c_comparison": {
            "question": "Is gemma4_31b above qwen38_27b by a paired 10k item-bootstrap 95% CI on StoryAnalogy 2-option (Cond 1 raw, order-averaged)?",
            "gemma4_31b_minus_qwen38_27b_cond1_raw": diff_gq,
            "gemma4_above_qwen_ci_excl0": bool(diff_gq["ci95_strictly_positive"]),
            "gemma4_31b_minus_qwen38_27b_prior_corrected": diff_gq_pc,
            "gemma4_31b_minus_base_student_cond1_raw": diff_gs,
            "qwen38_27b_minus_base_student_cond1_raw": diff_qs,
            "headroom_2x2_gemma_vs_qwen_cond1_raw": {
                "gemma_right_qwen_right": gr_qr,
                "gemma_right_qwen_wrong": gr_qw,
                "gemma_wrong_qwen_right": gw_qr,
                "gemma_wrong_qwen_wrong": gw_qw,
                "n_total": int(gr_qr + gr_qw + gw_qr + gw_qw),
            },
            "note": "Descriptive only; no claim changes before the HARD STOP review.",
        },
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t_all, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[ITEM62 DONE] Saved {args.out_json} in {report['elapsed_sec']}s | "
        f"gemma={per_model['gemma4_31b']['cond1_raw']['order_avg_accuracy']['mean']:.4f} "
        f"qwen={per_model['qwen38_27b']['cond1_raw']['order_avg_accuracy']['mean']:.4f} "
        f"stu={per_model['base_student']['cond1_raw']['order_avg_accuracy']['mean']:.4f} | "
        f"gemma-qwen={diff_gq['mean']:+.4f} {diff_gq['ci95']} (above={diff_gq['ci95_strictly_positive']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
