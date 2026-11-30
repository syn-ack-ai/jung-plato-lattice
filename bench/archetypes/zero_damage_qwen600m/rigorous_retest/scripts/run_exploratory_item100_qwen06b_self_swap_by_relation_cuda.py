r"""Exploratory Item 100 — Qwen3-0.6B Per-Relation Self-Swap Breakdown on Public MIT Facts (CUDA BF16).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Items 88 & 100; forward passes only, ZERO training,
ZERO fact text stored, Item 84f/85 native-format BOS gate, Item 99 dynamic findings hygiene).

Purpose:
  Explains why Qwen3-0.6B's self-swap ceiling in Item 71 was 19.7% in `gemma4_31b -> qwen3_06b`
  (9 usable relations, val-selected rL7) versus 51.7% in `qwen38_27b -> qwen3_06b` (8 usable
  relations, val-selected rL5), without restarting Colab `g4`.
  Reuses exact tokenization, zero-pad exact-length BF16 greedy decode, and swap-hook functions from
  `run_exploratory_item71_platos_key_replication_cuda.py`.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bos_gate_84f_native as bg85
import run_exploratory_item71_platos_key_replication_cuda as it71

RELS_GEMMA_PAIR_9 = [
    "city_in_country",
    "company_hq",
    "country_capital_city",
    "person_native_language",
    "person_plays_instrument",
    "person_plays_position_in_sport",
    "person_plays_pro_sport",
    "presidents_election_year",
    "product_by_company",
]
RELS_QWEN38_PAIR_8 = [r for r in RELS_GEMMA_PAIR_9 if r != "person_plays_pro_sport"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True, help="Path to evandez/relations/data dir containing factual/")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=SCRIPT_DIR.parent / "v4_reasoning_unlock/exploratory_item100_qwen06b_self_swap_by_relation_report.json",
    )
    ap.add_argument("--layers", type=str, default="4,5,6,7,8,10")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    t0 = time.time()
    import torch

    records, ds_meta = it71.load_mit_factual_relations(args.data_dir)
    target_layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]

    model_key = "qwen3_06b"
    model, tok, layers_mod, model_info = it71._load_model_and_tok_bf16(model_key)

    ids_list, subj_pos, tok_meta = it71._tokenize_and_locate_subject(records, tok, allow_missing_bos=False)
    bos_gate_85 = bg85.enforce_native_bos_gate_84f(
        model_key, tok, tok_meta["n_texts"], tok_meta["n_texts_began_with_bos"]
    )
    print(
        f"[ITEM100 BOS] {model_key}: native_bos_status={bos_gate_85['native_bos_status']} | "
        f"bos_id={bos_gate_85['tokenizer_bos_token_id']} | began={bos_gate_85['n_texts_began_with_bos']}/{bos_gate_85['n_texts']}",
        flush=True,
    )

    valid_idxs = [i for i in range(len(records)) if int(subj_pos[i]) > 0]
    decoded = it71._batch_greedy_decode(model, tok, ids_list, valid_idxs, batch_size=args.batch_size)
    keep_idxs = np.array(
        [fi for fi, gtxt in zip(valid_idxs, decoded) if it71._greedy_matches_object(gtxt, records[fi]["object"])],
        dtype=np.int32,
    )
    print(f"[ITEM100] {model_key}: n_known_excl_tok0={len(keep_idxs)} / {len(records)} ({len(keep_idxs)/len(records):.4%})", flush=True)

    keys_f32 = it71._extract_all_layer_keys(
        model, layers_mod, tok, ids_list, subj_pos, keep_idxs, batch_size=args.batch_size
    )
    pos_map = {int(fi): idx for idx, fi in enumerate(keep_idxs.tolist())}

    # Identity self-patch guard at L8 (exact Item 71 guard)
    n_guard = min(16, len(keep_idxs))
    guard_idxs = keep_idxs[:n_guard]
    guard_vecs = keys_f32[:n_guard, 8, :]
    guard_hits = it71._batch_swapped_greedy_eval(
        model, layers_mod, tok, ids_list, subj_pos, records,
        b_fact_idxs=guard_idxs, a_fact_idxs=guard_idxs,
        layer_idx=8, patch_vecs_f32=guard_vecs, batch_size=args.batch_size
    )
    guard_acc = float(guard_hits.mean())
    print(f"[ITEM100 GUARD L8] n={n_guard} identity_self_patch_acc={guard_acc:.4f}", flush=True)
    assert guard_acc >= 0.90, f"Identity self-patch guard failed: {guard_acc}"

    # Group ALL Qwen3-0.6B known facts by relation and build 1 distinct-answer swap pair per known fact
    by_rel = defaultdict(list)
    for fi in keep_idxs.tolist():
        by_rel[records[fi]["relation"]].append(fi)

    rel_pairs = {}
    rel_meta = {}
    all_a, all_b, all_rel = [], [], []
    rng = np.random.default_rng(it71._det_seed("item100_qwen06b_self_swap_by_rel"))
    for rel in sorted(ds_meta["counts_by_relation"].keys()):
        its = list(by_rel.get(rel, []))
        objs = sorted({records[fi]["obj_norm"] for fi in its})
        rel_meta[rel] = {
            "total_facts_in_corpus": int(ds_meta["counts_by_relation"][rel]),
            "qwen06b_known_facts": int(len(its)),
            "qwen06b_distinct_known_objects": int(len(objs)),
            "in_gemma_qwen06b_9rels": rel in RELS_GEMMA_PAIR_9,
            "in_qwen38_qwen06b_8rels": rel in RELS_QWEN38_PAIR_8,
        }
        if len(its) < 2 or len(objs) < 2:
            rel_meta[rel]["n_swap_pairs"] = 0
            continue
        pa, pb = [], []
        for b_fi in its:
            b_obj = records[b_fi]["obj_norm"]
            cands = [a_fi for a_fi in its if a_fi != b_fi and records[a_fi]["obj_norm"] != b_obj]
            if not cands:
                continue
            a_fi = int(cands[int(rng.integers(0, len(cands)))])
            pa.append(a_fi)
            pb.append(b_fi)
            all_a.append(a_fi)
            all_b.append(b_fi)
            all_rel.append(rel)
        rel_pairs[rel] = (np.array(pa, dtype=np.int32), np.array(pb, dtype=np.int32))
        rel_meta[rel]["n_swap_pairs"] = int(len(pa))

    all_a_arr = np.array(all_a, dtype=np.int32)
    all_b_arr = np.array(all_b, dtype=np.int32)
    all_rel_arr = np.array(all_rel)
    a_key_pos = np.array([pos_map[int(fi)] for fi in all_a_arr.tolist()], dtype=np.int32)

    by_layer = {}
    for li in target_layers:
        vecs = keys_f32[a_key_pos, li, :]
        hits = it71._batch_swapped_greedy_eval(
            model, layers_mod, tok, ids_list, subj_pos, records,
            b_fact_idxs=all_b_arr, a_fact_idxs=all_a_arr,
            layer_idx=li, patch_vecs_f32=vecs, batch_size=args.batch_size
        )
        per_rel_out = {}
        for rel in sorted(rel_pairs.keys()):
            rm = all_rel_arr == rel
            per_rel_out[rel] = it71._boot_rate_ci(hits[rm], it71._det_seed(f"item100|L{li}|{rel}"))

        m_all = np.ones(len(hits), dtype=bool)
        m_9 = np.isin(all_rel_arr, RELS_GEMMA_PAIR_9)
        m_8 = np.isin(all_rel_arr, RELS_QWEN38_PAIR_8)
        m_extra = all_rel_arr == "person_plays_pro_sport"
        m_pos = all_rel_arr == "person_plays_position_in_sport"

        by_layer[f"L{li}"] = {
            "layer_idx": int(li),
            "depth_pct": round(100.0 * li / (len(layers_mod) - 1), 1),
            "aggregates": {
                "all_usable_relations": it71._boot_rate_ci(hits[m_all], it71._det_seed(f"item100|L{li}|all")),
                "gemma_pair_9_relations_set": it71._boot_rate_ci(hits[m_9], it71._det_seed(f"item100|L{li}|rels9")),
                "qwen38_pair_8_relations_set": it71._boot_rate_ci(hits[m_8], it71._det_seed(f"item100|L{li}|rels8")),
                "only_person_plays_pro_sport": it71._boot_rate_ci(hits[m_extra], it71._det_seed(f"item100|L{li}|pro_sport")) if m_extra.any() else None,
                "only_person_plays_position_in_sport": it71._boot_rate_ci(hits[m_pos], it71._det_seed(f"item100|L{li}|pos_sport")) if m_pos.any() else None,
            },
            "by_relation": per_rel_out,
        }
        print(
            f"[ITEM100 L{li:2d}] all={by_layer[f'L{li}']['aggregates']['all_usable_relations']['rate']:.4f} "
            f"| 9-rel={by_layer[f'L{li}']['aggregates']['gemma_pair_9_relations_set']['rate']:.4f} "
            f"| 8-rel={by_layer[f'L{li}']['aggregates']['qwen38_pair_8_relations_set']['rate']:.4f}",
            flush=True,
        )

    # Dynamic findings built strictly from computed values (Item 99 rule)
    l5_agg = by_layer["L5"]["aggregates"]
    l7_agg = by_layer["L7"]["aggregates"]
    l7_rels = by_layer["L7"]["by_relation"]
    sorted_l7 = sorted(l7_rels.items(), key=lambda kv: (-kv[1]["rate"], -kv[1]["n"]))
    top3_str = ", ".join(f"{r}={v['rate']:.3f} (n={v['n']})" for r, v in sorted_l7[:3])
    bot3_str = ", ".join(f"{r}={v['rate']:.3f} (n={v['n']})" for r, v in sorted_l7[-3:])
    n_known_tot = int(len(keep_idxs))
    n_pairs_tot = int(len(all_a_arr))

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 100 (Item 88 follow-up: Qwen3-0.6B per-relation self-swap breakdown on all known MIT facts, BF16 PyTorch+Transformers on dreamer RTX 4090; g4 NOT restarted)",
        "stack": "PyTorch + Transformers",
        "precision": "bfloat16",
        "gpu_name": str(torch.cuda.get_device_name(0)),
        "torch_version": str(torch.__version__),
        "model": {
            "model_key": model_key,
            "hf_id": model_info["hf_id"],
            "hf_revision_sha": model_info["hf_revision_sha"],
            "n_layers": int(len(layers_mod)),
            "hidden_size": int(keys_f32.shape[-1]),
            "bos_gate_84f_85": bos_gate_85,
            "n_known_facts_excl_tok0": n_known_tot,
            "n_total_facts": int(len(records)),
            "known_rate": round(float(n_known_tot / len(records)), 5),
            "identity_self_patch_guard_L8": {"n": int(n_guard), "acc": round(guard_acc, 5)},
        },
        "dataset_meta": ds_meta,
        "relation_known_counts": rel_meta,
        "n_total_self_swap_pairs": n_pairs_tot,
        "by_layer": by_layer,
        "findings_dynamic_item99": {
            "summary": (
                f"Across all {n_known_tot} Qwen3-0.6B known facts ({n_pairs_tot} distinct-answer self-swap pairs), "
                f"overall self-swap accuracy is {l5_agg['all_usable_relations']['rate']:.4f} (n={l5_agg['all_usable_relations']['n']}) at L5 "
                f"and {l7_agg['all_usable_relations']['rate']:.4f} (n={l7_agg['all_usable_relations']['n']}) at L7. "
                f"Restricting to the 9-relation set from gemma4_31b->qwen3_06b vs the 8-relation set from qwen38_27b->qwen3_06b "
                f"gives L5: {l5_agg['gemma_pair_9_relations_set']['rate']:.4f} (n={l5_agg['gemma_pair_9_relations_set']['n']}) vs "
                f"{l5_agg['qwen38_pair_8_relations_set']['rate']:.4f} (n={l5_agg['qwen38_pair_8_relations_set']['n']}); "
                f"L7: {l7_agg['gemma_pair_9_relations_set']['rate']:.4f} (n={l7_agg['gemma_pair_9_relations_set']['n']}) vs "
                f"{l7_agg['qwen38_pair_8_relations_set']['rate']:.4f} (n={l7_agg['qwen38_pair_8_relations_set']['n']}). "
                f"Highest relations at L7: {top3_str}. Lowest relations at L7: {bot3_str}."
            )
        },
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    raw = json.dumps(report, indent=2)
    for bad in ("/Users/", "/home/", "/content/"):
        assert bad not in raw, f"Hygiene violation: {bad}"

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(raw + "\n", encoding="utf-8")
    print(f"[ITEM100 DONE] Saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
