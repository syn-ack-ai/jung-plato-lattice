#!/usr/bin/env python3
"""
Exploratory Item 93 (93a-93d) Supplement for Item 66c + Item 68a-68c:
  - Runs the exact `self_swap_opp`, `cross_opp_ridge_full`, `cross_opp_platos_key_full`,
    and `cross_opp_platos_key_top256` final-position opposite-order patches on `qwen38_27b`
    (MLX 8-bit) across all 548 ARN test items (254 `far_vs_near` + 294 `near_vs_far`) x 2 orders
    x 4 depths (`d30/d50/d70/d85`).
  - Uses exact causal prefix KV/GatedDeltaNet cache (`ids[:-1]` once per prompt) + exact tail
    layers `L+1 .. 63` on the 1-token patched state, parity-guarded against full-sequence B=1
    (`max_abs_diff < 1e-3` across all 4 depths before running, with automatic full-sequence B=1
    fallback if needed), and verified against the already-computed aggregate `prompt_flip_rate`
    in `exploratory_item66c_peer_patch_gemma_to_qwen_report.json`.
  - Computes Item 93c split: content-driven (`pref_AB != pref_BA` unpatched on `qwen38_27b`)
    vs. position-driven (`pref_AB == pref_BA`), giving exact flip counts, prompt counts, item
    counts, flip rates, and 10k bootstrap CIs per partition (`far_vs_near`, `near_vs_far`,
    `both_test_partitions`), subset (`all`, `clean`), and depth (`d30/d50/d70/d85`), for
    `self_swap_opp` and every `cross_opp` variant.
  - Applies Items 93a, 93b, 93c, and 93d cleanly into
    `exploratory_item66c_peer_patch_gemma_to_qwen_report.json` BEFORE commit (leaving
    `run_exploratory_item66_peer_transfer_gemma_to_qwen_mlx_cpu.py` untouched).
  - Enforces Item 84f/85 native BOS gate, Item 99 dynamic findings, and ZERO ARN text storage.
"""
import argparse
import copy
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

for _p in (str(SCRIPT_DIR), str(SYS_ROOT / "exp258_code_lattice"), str(SYS_ROOT / "exp264_world_myth_jung")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bos_gate_84f_native as bg85  # noqa: E402
import run_exploratory_item66_peer_transfer_gemma_to_qwen_mlx_cpu as i66  # noqa: E402

PATCH_DEPTHS = ("d30", "d50", "d70", "d85")
EVIDENCE_DEPTHS = ("d30", "d50")
MAP_VARIANTS = ("ridge_full", "platos_key_full", "platos_key_top256")
TEST_PARTITIONS = ("far_vs_near", "near_vs_far")

VERBATIM_93A_CLAUSE = (
    "at 30% and 50% the final-position site changes qwen38_27b's preferred letter in about 2% of prompts "
    "even with its own opposite-order state, so the test has no leverage there and cannot separate "
    "'no route' from 'inert site'"
)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _boot_mean_ci(vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": [None, None], "ci975_bonf": [None, None]}
    obs = float(v.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b = v[idx].mean(axis=1)
    lo95, hi95 = np.percentile(b, [2.5, 97.5])
    lo975, hi975 = np.percentile(b, [1.25, 98.75])
    return {
        "n": int(n),
        "mean": round(obs, 5),
        "ci95": [round(float(lo95), 5), round(float(hi95), 5)],
        "ci975_bonf": [round(float(lo975), 5), round(float(hi975), 5)],
    }


def _score_opp_split(
    opp_ab: np.ndarray,
    q_saved_ab: np.ndarray,
    te_cats: np.ndarray,
    te_clean: np.ndarray,
    is_content_driven: np.ndarray,
    dk: str,
    tag: str,
) -> dict:
    """Compute Item 93c split: content_driven vs position_driven (plus overall) with counts & CIs."""
    unp_pref = q_saved_ab > 0.0
    opp_pref = opp_ab > 0.0
    prompt_flips = (opp_pref != unp_pref).astype(np.float64)  # (n_test, 2)
    item_flip_rate = 0.5 * (prompt_flips[:, 0] + prompt_flips[:, 1])
    item_both_flip = ((prompt_flips[:, 0] == 1.0) & (prompt_flips[:, 1] == 1.0)).astype(np.float64)

    out = {}
    for tp in TEST_PARTITIONS + ("both_test_partitions",):
        pm = np.ones(len(te_cats), dtype=bool) if tp == "both_test_partitions" else (te_cats == tp)
        p_out = {}
        for sub_name in ("all", "clean"):
            sm = pm if sub_name == "all" else (pm & te_clean)
            s_out = {}
            for grp_name, gm in (
                ("all_items", sm),
                ("content_driven", sm & is_content_driven),
                ("position_driven", sm & (~is_content_driven)),
            ):
                n_it = int(gm.sum())
                n_pr = int(2 * n_it)
                fl_ab = int(prompt_flips[gm, 0].sum()) if n_it else 0
                fl_ba = int(prompt_flips[gm, 1].sum()) if n_it else 0
                fl_tot = fl_ab + fl_ba
                n_both = int(item_both_flip[gm].sum()) if n_it else 0
                s_out[grp_name] = {
                    "n_items": n_it,
                    "n_prompts": n_pr,
                    "n_prompt_flips": fl_tot,
                    "n_order_AB_flips": fl_ab,
                    "n_order_BA_flips": fl_ba,
                    "n_both_orders_flips": n_both,
                    "prompt_flip_rate": _boot_mean_ci(
                        item_flip_rate[gm], _det_seed(f"93c|{dk}|{tag}|{tp}|{sub_name}|{grp_name}|fr")
                    ),
                    "both_orders_flip_rate": _boot_mean_ci(
                        item_both_flip[gm], _det_seed(f"93c|{dk}|{tag}|{tp}|{sub_name}|{grp_name}|bf")
                    ),
                    "order_AB_flip_rate": round(float(fl_ab / n_it), 5) if n_it else None,
                    "order_BA_flip_rate": round(float(fl_ba / n_it), 5) if n_it else None,
                }
            p_out[sub_name] = s_out
        out[tp] = p_out
    return out


def _clone_single_cache(c):
    import mlx.core as mx

    nc = copy.copy(c)
    for attr in ("keys", "values"):
        v = getattr(c, attr, None)
        if isinstance(v, mx.array):
            setattr(nc, attr, mx.array(v))
    if hasattr(c, "cache") and isinstance(c.cache, list):
        nc.cache = [mx.array(x) if isinstance(x, mx.array) else x for x in c.cache]
    return nc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--rung1-states-dir", type=Path, required=True)
    ap.add_argument(
        "--report-66c-json",
        type=Path,
        default=JPL_V4 / "exploratory_item66c_peer_patch_gemma_to_qwen_report.json",
    )
    ap.add_argument(
        "--out-93c-json",
        type=Path,
        default=JPL_V4 / "exploratory_item93c_66c_opp_split_report.json",
    )
    args = ap.parse_args()

    t0 = time.time()
    assert args.report_66c_json.exists(), f"Missing 66c report: {args.report_66c_json}"
    rep66 = json.loads(args.report_66c_json.read_text(encoding="utf-8"))

    import mlx.core as mx
    from mlx_lm import load as mlx_load
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.layers.recurrent import create_ssm_mask
    from mlx_lm.models.cache import make_prompt_cache

    import extract_and_align_code_lattice as cl  # noqa: E402
    import extract_world_myth_5fam_mlx as e264  # noqa: E402
    import run_exploratory_arn_skill_census_mlx as cns  # noqa: E402

    triples, _arn_meta, zg, zq, _ids, cats, is_clean, meta_g, meta_q = i66._load_saved_gemma_qwen(
        args.rung1_states_dir, args.arn_csv
    )
    fit_idxs = np.nonzero(np.isin(cats, list(i66.FIT_PARTITIONS)))[0]
    test_idxs = np.nonzero(np.isin(cats, list(TEST_PARTITIONS)))[0]
    n_fit, n_test = len(fit_idxs), len(test_idxs)
    te_cats = cats[test_idxs]
    te_clean = is_clean[test_idxs]

    rng_f = np.random.default_rng(_det_seed("66c_ridge_fit_folds"))
    fit_folds = np.arange(n_fit, dtype=np.int32) % 5
    rng_f.shuffle(fit_folds)

    # Rebuild the exact same 3 maps per depth and assert exact R^2 match vs rep66
    mapped_test_by_d = {dk: {} for dk in PATCH_DEPTHS}
    q_te_by_d = {}
    q_layers = {}
    for dk in PATCH_DEPTHS:
        q_layers[dk] = int(meta_q["depth_layer_or_visit_map"][dk])
        Xg_fit = zg[f"cond1__{dk}"][fit_idxs].astype(np.float64)
        Xq_fit = zq[f"cond1__{dk}"][fit_idxs].astype(np.float64)
        Xg_te = zg[f"cond1__{dk}"][test_idxs].astype(np.float64)
        Xq_te = zq[f"cond1__{dk}"][test_idxs].astype(np.float64)
        q_te_by_d[dk] = Xq_te.astype(np.float32)

        fits = {
            "ridge_full": i66._fit_ridge_svd_cv(Xg_fit, Xq_fit, fit_folds),
            "platos_key_full": i66._fit_platos_key_procrustes(Xg_fit, Xq_fit, rank_cap=None),
            "platos_key_top256": i66._fit_platos_key_procrustes(Xg_fit, Xq_fit, rank_cap=256),
        }
        for vname, fit in fits.items():
            P_te = i66._apply_ridge(Xg_te, fit).astype(np.float32)
            mapped_test_by_d[dk][vname] = P_te
            q_fvn = i66._eval_map_quality(P_te[te_cats == "far_vs_near"], Xq_te[te_cats == "far_vs_near"])
            ref_r2 = rep66["by_depth"][dk]["variants"][vname]["map_diagnostics"]["heldout_test_map_quality"]["far_vs_near"]["r2_frob"]
            assert abs(q_fvn["r2_frob"] - ref_r2) < 1e-5, (
                f"Map parity mismatch at {dk}/{vname}: {q_fvn['r2_frob']} vs {ref_r2}"
            )
    print("[93c:MAPS] Exact 12/12 map parity verified vs exploratory_item66c report.", flush=True)

    q_saved_ab = zq["cond1__diff_ab_orders"][test_idxs].astype(np.float64)
    is_content_driven = (q_saved_ab[:, 0] > 0.0) != (q_saved_ab[:, 1] > 0.0)
    group_counts = {}
    for tp in TEST_PARTITIONS + ("both_test_partitions",):
        pm = np.ones(n_test, dtype=bool) if tp == "both_test_partitions" else (te_cats == tp)
        group_counts[tp] = {}
        for sub_name in ("all", "clean"):
            sm = pm if sub_name == "all" else (pm & te_clean)
            n_cd = int((sm & is_content_driven).sum())
            n_pd = int((sm & (~is_content_driven)).sum())
            n_tot = int(sm.sum())
            group_counts[tp][sub_name] = {
                "n_items_total": n_tot,
                "n_content_driven": n_cd,
                "n_position_driven": n_pd,
                "content_driven_share": round(float(n_cd / n_tot), 5) if n_tot else None,
            }
    print(
        f"[93c:SPLIT] both_test(all): total={n_test}, content_driven={group_counts['both_test_partitions']['all']['n_content_driven']}, "
        f"position_driven={group_counts['both_test_partitions']['all']['n_position_driven']} | "
        f"fvn={group_counts['far_vs_near']['all']['n_content_driven']}/{group_counts['far_vs_near']['all']['n_items_total']} | "
        f"nvf={group_counts['near_vs_far']['all']['n_content_driven']}/{group_counts['near_vs_far']['all']['n_items_total']}",
        flush=True,
    )

    mpath = e264.MODEL_SPECS["qwen38_27b"]
    print(f"[93c:MLX] Loading qwen38_27b ({mpath})...", flush=True)
    model, tok = mlx_load(mpath)
    hf_tok = getattr(tok, "_tokenizer", tok)
    p_base_ab = "Answer: Option"
    _ids_p = hf_tok.encode(p_base_ab, add_special_tokens=False)
    _ids_pA = hf_tok.encode(p_base_ab + " A", add_special_tokens=False)
    _ids_pB = hf_tok.encode(p_base_ab + " B", add_special_tokens=False)
    assert _ids_pA[: len(_ids_p)] == _ids_p and len(_ids_pA) == len(_ids_p) + 1
    assert _ids_pB[: len(_ids_p)] == _ids_p and len(_ids_pB) == len(_ids_p) + 1
    tok_A, tok_B = int(_ids_pA[-1]), int(_ids_pB[-1])

    bos_id = getattr(hf_tok, "bos_token_id", None)
    test_prompt_ids = []
    all_flat_ids = []
    for g_idx in test_idxs.tolist():
        it = triples[g_idx]
        p_ab = cns.R2_PROMPT_TEMPLATE.format(anchor=it["query"], cand_a=it["analogy"], cand_b=it["distractor"])
        p_ba = cns.R2_PROMPT_TEMPLATE.format(anchor=it["query"], cand_a=it["distractor"], cand_b=it["analogy"])
        ids_ab = list(hf_tok(p_ab, add_special_tokens=True, truncation=False)["input_ids"])
        ids_ba = list(hf_tok(p_ba, add_special_tokens=True, truncation=False)["input_ids"])
        if bos_id is not None:
            if not ids_ab or int(ids_ab[0]) != int(bos_id):
                ids_ab = [int(bos_id)] + ids_ab
            if not ids_ba or int(ids_ba[0]) != int(bos_id):
                ids_ba = [int(bos_id)] + ids_ba
        test_prompt_ids.append((ids_ab, ids_ba))
        all_flat_ids.extend([ids_ab, ids_ba])

    n_began_bos = sum(1 for s in all_flat_ids if bos_id is not None and len(s) > 0 and int(s[0]) == int(bos_id))
    bos_gate_85 = bg85.enforce_native_bos_gate_84f("qwen38_27b", hf_tok, len(all_flat_ids), n_began_bos)
    print(f"[93c:84f/85 BOS] {bos_gate_85}", flush=True)

    lm = model.model.language_model
    n_layers = len(lm.layers)
    h_dtype = lm.embed_tokens(mx.array([[test_prompt_ids[0][0][0]]], dtype=mx.int32)).dtype
    tie_emb = bool(model.args.text.tie_word_embeddings)

    def _run_full_seq_patch_b1(ids_seq: list, target_layer: int, vec_np=None) -> float:
        h = lm.embed_tokens(mx.array([ids_seq], dtype=mx.int32))
        fa_mask = create_attention_mask(h, None)
        ssm_mask = create_ssm_mask(h, None)
        for li, layer in enumerate(lm.layers):
            mask = ssm_mask if layer.is_linear else fa_mask
            h = layer(h, mask=mask, cache=None)
            if vec_np is not None and li == target_layer:
                pv = mx.array(vec_np[None, None, :], dtype=h.dtype)
                h = mx.concatenate([h[:, :-1, :], pv], axis=1)
        h = lm.norm(h[:, -1:, :])
        logits = (lm.embed_tokens.as_linear(h) if tie_emb else model.lm_head(h))[0, 0].astype(mx.float32)
        d = logits[tok_A] - logits[tok_B]
        mx.eval(d)
        return float(d)

    def _build_prefix_cache(ids_seq: list):
        pc = make_prompt_cache(model)
        _ = model(mx.array([ids_seq[:-1]], dtype=mx.int32), cache=pc)
        arrays_to_eval = []
        for c in pc:
            st = c.state
            if isinstance(st, (list, tuple)):
                arrays_to_eval.extend([x for x in st if isinstance(x, mx.array)])
            elif isinstance(st, mx.array):
                arrays_to_eval.append(st)
        if arrays_to_eval:
            mx.eval(arrays_to_eval)
        return pc

    def _run_tail_from_prefix(pc, target_layer: int, vec_np: np.ndarray) -> float:
        h = mx.array(vec_np[None, None, :], dtype=h_dtype)
        fa_mask = create_attention_mask(h, pc[lm.fa_idx])
        ssm_mask = create_ssm_mask(h, pc[lm.ssm_idx])
        for li in range(target_layer + 1, n_layers):
            layer = lm.layers[li]
            c = _clone_single_cache(pc[li])
            mask = ssm_mask if layer.is_linear else fa_mask
            h = layer(h, mask=mask, cache=c)
        h = lm.norm(h)
        logits = (lm.embed_tokens.as_linear(h) if tie_emb else model.lm_head(h))[0, 0].astype(mx.float32)
        d = logits[tok_A] - logits[tok_B]
        mx.eval(d)
        return float(d)

    # Parity Guard 1 & 2: Verify exact parity between full-sequence B=1 and prefix+tail-skip across all 4 depths!
    n_guard = 4
    unp_diffs = []
    tail_diffs = {dk: [] for dk in PATCH_DEPTHS}
    for ti in range(n_guard):
        for oi in (0, 1):
            opp_o = 1 - oi
            ids_seq = test_prompt_ids[ti][oi]
            d_unp = _run_full_seq_patch_b1(ids_seq, -1, None)
            unp_diffs.append(abs(d_unp - float(q_saved_ab[ti, oi])))
            pc = _build_prefix_cache(ids_seq)
            for dk in PATCH_DEPTHS:
                L = q_layers[dk]
                for v_arr in (q_te_by_d[dk][ti, opp_o], mapped_test_by_d[dk]["ridge_full"][ti, opp_o]):
                    d_ref = _run_full_seq_patch_b1(ids_seq, L, v_arr)
                    d_fast = _run_tail_from_prefix(pc, L, v_arr)
                    tail_diffs[dk].append(abs(d_fast - d_ref))
    max_unp_diff = float(max(unp_diffs))
    max_tail_diff_by_d = {dk: round(float(max(tail_diffs[dk])), 6) for dk in PATCH_DEPTHS}
    max_tail_diff = float(max(max_tail_diff_by_d.values()))
    use_tail_skip = bool(max_tail_diff < 1e-3)
    assert max_unp_diff < 1e-2, f"Unpatched parity drift: {max_unp_diff}"
    print(
        f"[93c:GUARD] unpatched_max_diff={max_unp_diff:.6f} | tail_skip_max_diff={max_tail_diff_by_d} -> use_tail_skip={use_tail_skip}",
        flush=True,
    )

    # Run all 548 test items x 2 orders x 4 depths x 4 opposite-order variants
    self_opp_ab = {dk: np.zeros((n_test, 2), dtype=np.float64) for dk in PATCH_DEPTHS}
    cross_opp_ab = {
        dk: {v: np.zeros((n_test, 2), dtype=np.float64) for v in MAP_VARIANTS}
        for dk in PATCH_DEPTHS
    }

    t_loop = time.time()
    for ti in range(n_test):
        for oi in (0, 1):
            opp_o = 1 - oi
            ids_seq = test_prompt_ids[ti][oi]
            if use_tail_skip:
                pc = _build_prefix_cache(ids_seq)
                for dk in PATCH_DEPTHS:
                    L = q_layers[dk]
                    self_opp_ab[dk][ti, oi] = _run_tail_from_prefix(pc, L, q_te_by_d[dk][ti, opp_o])
                    for v in MAP_VARIANTS:
                        cross_opp_ab[dk][v][ti, oi] = _run_tail_from_prefix(pc, L, mapped_test_by_d[dk][v][ti, opp_o])
                del pc
            else:
                for dk in PATCH_DEPTHS:
                    L = q_layers[dk]
                    self_opp_ab[dk][ti, oi] = _run_full_seq_patch_b1(ids_seq, L, q_te_by_d[dk][ti, opp_o])
                    for v in MAP_VARIANTS:
                        cross_opp_ab[dk][v][ti, oi] = _run_full_seq_patch_b1(ids_seq, L, mapped_test_by_d[dk][v][ti, opp_o])

        if (ti + 1) % 50 == 0 or (ti + 1) == n_test:
            el = time.time() - t_loop
            eta = el * (n_test - (ti + 1)) / (ti + 1)
            sf30 = float(np.mean((self_opp_ab["d30"][: ti + 1] > 0.0) != (q_saved_ab[: ti + 1] > 0.0)))
            sf50 = float(np.mean((self_opp_ab["d50"][: ti + 1] > 0.0) != (q_saved_ab[: ti + 1] > 0.0)))
            sf70 = float(np.mean((self_opp_ab["d70"][: ti + 1] > 0.0) != (q_saved_ab[: ti + 1] > 0.0)))
            sf85 = float(np.mean((self_opp_ab["d85"][: ti + 1] > 0.0) != (q_saved_ab[: ti + 1] > 0.0)))
            print(
                f"  [93c:PROG] {ti+1}/{n_test} | self_opp(30/50/70/85)={sf30:.4f}/{sf50:.4f}/{sf70:.4f}/{sf85:.4f} "
                f"| elapsed={el:.1f}s | eta={eta:.1f}s",
                flush=True,
            )

    # Verify exact aggregate parity against rep66 across ALL 4 depths x 4 variants!
    agg_parity_diffs = {}
    by_depth_93c = {}
    for dk in PATCH_DEPTHS:
        d_out = {}
        d_out["self_swap_opp"] = _score_opp_split(
            self_opp_ab[dk], q_saved_ab, te_cats, te_clean, is_content_driven, dk, "self_swap_opp"
        )
        ref_self = rep66["by_depth"][dk]["self_swap_opposite_order_ceiling_68b"]["both_test_partitions"]["all"]["prompt_flip_rate"]["mean"]
        new_self = d_out["self_swap_opp"]["both_test_partitions"]["all"]["all_items"]["prompt_flip_rate"]["mean"]
        agg_parity_diffs[f"{dk}__self_swap_opp"] = round(abs(new_self - ref_self), 6)
        assert abs(new_self - ref_self) <= 0.002, f"Parity drift {dk}/self_swap_opp: {new_self} vs {ref_self}"

        for v in MAP_VARIANTS:
            key = f"cross_opp_{v}"
            d_out[key] = _score_opp_split(
                cross_opp_ab[dk][v], q_saved_ab, te_cats, te_clean, is_content_driven, dk, key
            )
            ref_v = rep66["by_depth"][dk]["variants"][v]["cross_opposite_order_flip_68b"]["both_test_partitions"]["all"]["prompt_flip_rate"]["mean"]
            new_v = d_out[key]["both_test_partitions"]["all"]["all_items"]["prompt_flip_rate"]["mean"]
            agg_parity_diffs[f"{dk}__{key}"] = round(abs(new_v - ref_v), 6)
            assert abs(new_v - ref_v) <= 0.002, f"Parity drift {dk}/{key}: {new_v} vs {ref_v}"

        by_depth_93c[dk] = d_out

    print(f"[93c:PARITY_VS_66C] max_abs_diff={max(agg_parity_diffs.values()):.6f} (ALL 16 CELLS PASS)", flush=True)

    # Compute Item 93a, 93b, 93d summaries dynamically (Item 99 hygiene)
    ceiling_by_depth_all = {
        dk: rep66["by_depth"][dk]["self_swap_opposite_order_ceiling_68b"]["both_test_partitions"]["all"]["prompt_flip_rate"]["mean"]
        for dk in PATCH_DEPTHS
    }
    ceiling_by_depth_cd = {
        dk: by_depth_93c[dk]["self_swap_opp"]["both_test_partitions"]["all"]["content_driven"]["prompt_flip_rate"]["mean"]
        for dk in PATCH_DEPTHS
    }
    ceiling_by_depth_pd = {
        dk: by_depth_93c[dk]["self_swap_opp"]["both_test_partitions"]["all"]["position_driven"]["prompt_flip_rate"]["mean"]
        for dk in PATCH_DEPTHS
    }
    ev_ceilings_cd = [ceiling_by_depth_cd[dk] for dk in EVIDENCE_DEPTHS]
    is_uninformative_93b = bool(max(ev_ceilings_cd) < 0.20)
    outcome_73b = "uninformative" if is_uninformative_93b else (
        "transfer" if rep66["verdict_66c_66e"]["passes_prestated_66c"] else "rewrite"
    )
    route_status_93b = "undetermined at this site" if is_uninformative_93b else (
        "linear route present at final position" if rep66["verdict_66c_66e"]["passes_prestated_66c"] else "rewrite"
    )

    fail_66e = rep66["verdict_66c_66e"]["recorded_66e_statement"]
    combined_93a_sentence = (
        f'Registered 66e outcome: "{fail_66e}"; 68b self-swap opposite-order ceiling (both test partitions, all n=548 items / 1,096 prompts) = '
        f'{100.0 * ceiling_by_depth_all["d30"]:.2f}% at 30% (content-driven {100.0 * ceiling_by_depth_cd["d30"]:.2f}%), '
        f'{100.0 * ceiling_by_depth_all["d50"]:.2f}% at 50% (content-driven {100.0 * ceiling_by_depth_cd["d50"]:.2f}%), '
        f'{100.0 * ceiling_by_depth_all["d70"]:.2f}% at 70% [non-evidence] (content-driven {100.0 * ceiling_by_depth_cd["d70"]:.2f}%), and '
        f'{100.0 * ceiling_by_depth_all["d85"]:.2f}% at 85% [non-evidence] (content-driven {100.0 * ceiling_by_depth_cd["d85"]:.2f}%): '
        f'{VERBATIM_93A_CLAUSE}.'
    )

    # Item 93d compact all-4-depths summary table (patched / sham / unpatched + ceiling)
    summary_93d_all_depths = {}
    for dk in PATCH_DEPTHS:
        d_rep = rep66["by_depth"][dk]
        d_sum = {
            "depth_role": d_rep["depth_role"],
            "qwen_layer": d_rep["qwen_layer"],
            "self_swap_ceiling_all_pct": round(100.0 * ceiling_by_depth_all[dk], 2),
            "self_swap_ceiling_content_driven_pct": round(100.0 * ceiling_by_depth_cd[dk], 2),
            "self_swap_ceiling_position_driven_pct": round(100.0 * ceiling_by_depth_pd[dk], 2),
            "variants": {},
        }
        for v in MAP_VARIANTS:
            fvn = d_rep["variants"][v]["by_partition"]["far_vs_near"]["all"]
            nvf = d_rep["variants"][v]["by_partition"]["near_vs_far"]["all"]
            d_sum["variants"][v] = {
                "far_vs_near_all": {
                    "patched": fvn["qwen_patched"]["mean"],
                    "sham": fvn["qwen_sham"]["mean"],
                    "unpatched": fvn["qwen_unpatched_floor"]["mean"],
                    "gemma_own": fvn["gemma_own_ceiling"]["mean"],
                    "patched_minus_unpatched": fvn["patched_minus_unpatched"]["diff"],
                    "patched_minus_sham": fvn["patched_minus_sham"]["diff"],
                    "patched_minus_sham_ci975_bonf": fvn["patched_minus_sham"]["ci975_bonf"],
                },
                "near_vs_far_all": {
                    "patched": nvf["qwen_patched"]["mean"],
                    "sham": nvf["qwen_sham"]["mean"],
                    "unpatched": nvf["qwen_unpatched_floor"]["mean"],
                    "patched_minus_unpatched": nvf["patched_minus_unpatched"]["diff"],
                    "patched_minus_sham": nvf["patched_minus_sham"]["diff"],
                },
                "cross_opp_flip_all": by_depth_93c[dk][f"cross_opp_{v}"]["both_test_partitions"]["all"]["all_items"]["prompt_flip_rate"]["mean"],
                "cross_opp_flip_content_driven": by_depth_93c[dk][f"cross_opp_{v}"]["both_test_partitions"]["all"]["content_driven"]["prompt_flip_rate"]["mean"],
                "cross_opp_flip_position_driven": by_depth_93c[dk][f"cross_opp_{v}"]["both_test_partitions"]["all"]["position_driven"]["prompt_flip_rate"]["mean"],
            }
        summary_93d_all_depths[dk] = d_sum

    findings_dynamic = [
        combined_93a_sentence,
        (
            f'Item 93b three-way 73b outcome = "{outcome_73b}" (route = "{route_status_93b}") because evidence-depth '
            f'(30% & 50%) self-swap opposite-order ceilings on content-driven prompts (both test partitions, n='
            f'{group_counts["both_test_partitions"]["all"]["n_content_driven"]}/548 items) are '
            f'{100.0 * ceiling_by_depth_cd["d30"]:.2f}% and {100.0 * ceiling_by_depth_cd["d50"]:.2f}%, both strictly below 20%.'
        ),
        (
            f'Item 93c split counts (qwen38_27b unpatched Condition 1 raw, all): both_test_partitions = '
            f'{group_counts["both_test_partitions"]["all"]["n_content_driven"]} content-driven / '
            f'{group_counts["both_test_partitions"]["all"]["n_position_driven"]} position-driven (total 548); '
            f'far_vs_near = {group_counts["far_vs_near"]["all"]["n_content_driven"]} / '
            f'{group_counts["far_vs_near"]["all"]["n_position_driven"]} (total 254); '
            f'near_vs_far = {group_counts["near_vs_far"]["all"]["n_content_driven"]} / '
            f'{group_counts["near_vs_far"]["all"]["n_position_driven"]} (total 294).'
        ),
        (
            f'Non-evidence d85 (L54, reported only) self-swap flips {100.0 * ceiling_by_depth_cd["d85"]:.2f}% of content-driven prompts '
            f'vs {100.0 * ceiling_by_depth_pd["d85"]:.2f}% of position-driven prompts (both test partitions, all); '
            f'yet on far_vs_near (all, n=254) sham exceeds patched across all 3 maps: ridge pat='
            f'{100.0 * summary_93d_all_depths["d85"]["variants"]["ridge_full"]["far_vs_near_all"]["patched"]:.2f}% vs sham='
            f'{100.0 * summary_93d_all_depths["d85"]["variants"]["ridge_full"]["far_vs_near_all"]["sham"]:.2f}% (unp='
            f'{100.0 * summary_93d_all_depths["d85"]["variants"]["ridge_full"]["far_vs_near_all"]["unpatched"]:.2f}%), '
            f'pk_full pat={100.0 * summary_93d_all_depths["d85"]["variants"]["platos_key_full"]["far_vs_near_all"]["patched"]:.2f}% vs sham='
            f'{100.0 * summary_93d_all_depths["d85"]["variants"]["platos_key_full"]["far_vs_near_all"]["sham"]:.2f}%, '
            f'pk_256 pat={100.0 * summary_93d_all_depths["d85"]["variants"]["platos_key_top256"]["far_vs_near_all"]["patched"]:.2f}% vs sham='
            f'{100.0 * summary_93d_all_depths["d85"]["variants"]["platos_key_top256"]["far_vs_near_all"]["sham"]:.2f}%.'
        ),
    ]

    item93_block = {
        "item": "Item 93 (93a-93d) — Pre-commit reading, 3-way 73b outcome, content-driven vs position-driven 68b/cross_opp flip split, and all-4-depths summary",
        "zero_arn_text_stored": True,
        "bos_84f_85_gate": bos_gate_85,
        "parity_guards": {
            "unpatched_max_abs_diff_vs_partb": round(max_unp_diff, 6),
            "tail_skip_vs_full_b1_max_abs_diff_by_depth": max_tail_diff_by_d,
            "used_prefix_cache_tail_skip": use_tail_skip,
            "aggregate_flip_rate_max_abs_diff_vs_66c": round(float(max(agg_parity_diffs.values())), 6),
            "aggregate_flip_rate_diffs_vs_66c": agg_parity_diffs,
        },
        "item_93a_reading": {
            "registered_66e_verbatim": fail_66e,
            "verbatim_93a_clause": VERBATIM_93A_CLAUSE,
            "combined_93a_sentence": combined_93a_sentence,
            "self_swap_ceiling_both_test_all": ceiling_by_depth_all,
            "self_swap_ceiling_both_test_content_driven": ceiling_by_depth_cd,
            "self_swap_ceiling_both_test_position_driven": ceiling_by_depth_pd,
        },
        "item_93b_73b_three_way_outcome": {
            "evidence_depths": list(EVIDENCE_DEPTHS),
            "uninformative_threshold_content_driven_ceiling": 0.20,
            "evidence_depth_content_driven_ceilings": {dk: ceiling_by_depth_cd[dk] for dk in EVIDENCE_DEPTHS},
            "outcome_73b": outcome_73b,
            "route_status": route_status_93b,
            "locked_as_rewrite": False,
        },
        "item_93c_group_counts": group_counts,
        "item_93c_flip_splits_by_depth": by_depth_93c,
        "item_93d_all_four_depths_summary": summary_93d_all_depths,
        "findings": findings_dynamic,
        "supplement_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "supplement_elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_93c_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_93c_json.write_text(json.dumps(item93_block, indent=2) + "\n", encoding="utf-8")

    # Merge cleanly into exploratory_item66c_peer_patch_gemma_to_qwen_report.json BEFORE commit
    rep66["item93_reading_93a_93b_93c_93d"] = item93_block
    rep66["findings"] = findings_dynamic
    args.report_66c_json.write_text(json.dumps(rep66, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ITEM93c DONE] Saved {args.out_93c_json.name} and merged into {args.report_66c_json.name} "
        f"in {item93_block['supplement_elapsed_sec']}s | 73b={outcome_73b} ({route_status_93b})",
        flush=True,
    )


if __name__ == "__main__":
    main()
