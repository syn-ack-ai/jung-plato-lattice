#!/usr/bin/env python3
"""
Exploratory Item 111 — Base vs. Chat-Tuned Concrete Pairs on Tale-Type Matching (108c) & Role Stories (110) (CPU Scoring).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Part B Item 111; pre-registered BEFORE running;
CPU analysis only, zero training, zero paper edits, zero folktale text stored, Item 99 dynamic findings hygiene).

Pairs evaluated strictly within one stack & one precision (BF16 PyTorch, raw text input, native BOS gate):
  1. `google/gemma-4-31B` vs `google/gemma-4-31B-it`
  2. `google/gemma-4-E4B` vs `google/gemma-4-E4B-it`
  3. `Qwen/Qwen3.5-9B-Base` vs `Qwen/Qwen3.5-9B`
  4. `Qwen/Qwen3-0.6B-Base` vs `Qwen/Qwen3-0.6B`
  5. `mistralai/Mistral-7B-v0.3` vs `mistralai/Mistral-7B-Instruct-v0.3`
  6. `allenai/Olmo-3-1025-7B` -> `Olmo-3-7B-Instruct-SFT` -> `Olmo-3-7B-Instruct-DPO` -> `Olmo-3-7B-Instruct`
  (Gated `meta-llama/Llama-3.1-8B` vs `-Instruct`: run ONLY if already approved; skipped cleanly otherwise without requesting access.)
  (Item 111b recorded: no base checkpoint is listed for `Qwen3.8-27B`, `Phi-4-mini`, or `Inkling-2-Mini`.)

Descriptive questions (111d):
  - Does chat tuning raise workplace-role readout relative to Jung-inspired readout (`Delta(W - J)` on `far_vs_far`)?
  - Does chat tuning move ATU tale-type matching (`all_triplets`, `lexically_adversarial`) up or down?
  - For OLMo 3, at which post-training stage (Base -> SFT -> DPO -> Instruct) do those shifts occur?
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
REPO_ARCH = REPO_ROOT / "bench" / "archetypes"

for _p in (str(REPO_ARCH), str(REPO_ARCH / "fluent"), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import named_arch235 as NA235  # noqa: E402
import nonjung_roles237 as NJ237  # noqa: E402
import run_exploratory_item107_sec444_lexical_audit_cpu as i107  # noqa: E402
import run_exploratory_item108_110_partb_cpu as i108  # noqa: E402

DEPTHS_6 = (15, 30, 50, 70, 85, 90)
PAIRS = [
    ("gemma4_31b_pair", "gemma4_31b_base", "gemma4_31b"),
    ("gemma4_e4b_pair", "gemma4_e4b_base", "gemma4_e4b"),
    ("qwen35_9b_pair", "qwen35_9b_base", "qwen35_9b"),
    ("qwen3_06b_pair", "qwen3_06b_base", "qwen3_06b"),
    ("mistral7b_pair", "mistral7b_base", "mistral7b"),
    ("olmo3_7b_base_vs_instruct", "olmo3_7b_base", "olmo3_7b"),
    ("olmo3_7b_base_vs_sft", "olmo3_7b_base", "olmo3_7b_sft"),
    ("olmo3_7b_sft_vs_dpo", "olmo3_7b_sft", "olmo3_7b_dpo"),
    ("olmo3_7b_dpo_vs_instruct", "olmo3_7b_dpo", "olmo3_7b"),
    ("llama31_8b_pair_if_approved", "llama31_8b_base", "llama31_8b"),
]


def _paired_setting_diff_boot(vec_a: np.ndarray, vec_b: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    dd = vec_a - vec_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(dd), size=(n_boot, len(dd)))
    boots = dd[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "diff": round(float(dd.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states-dir", type=Path, required=True)
    ap.add_argument("--folk-dir", type=Path, default=SYS_ROOT / "datasets/folklore_local_data")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item111_base_vs_chat_report.json")
    args = ap.parse_args()
    t0 = time.time()

    aft_all = json.loads((args.folk_dir / "aft_real_myths_500.json").read_text(encoding="utf-8"))
    manifest = json.loads((REPO_ARCH / "selfshape/aft_clean248_manifest.json").read_text(encoding="utf-8"))
    keep480 = np.array([bool(m["included"]) for m in manifest], dtype=bool)
    aft_480 = [r for r, k in zip(aft_all, keep480) if k]
    atu_ids = np.array([str(r["atu_id"]) for r in aft_480])
    prov_g = np.array([str(r["adjudicated_provenance"]) for r in aft_480])
    raw_p = np.array([str(r["provenance"]) for r in aft_480])
    divs = np.array([str(r["division"]) for r in aft_480])
    S_tfidf_atu = i107._tfidf_cosine_matrix([str(r["text"]) for r in aft_480])

    j_rows = NA235.load_named_arch_data()
    w_rows = NJ237.load_nonjung_data()
    j_s = np.array([int(r["setting_id"]) for r in j_rows], dtype=np.int32)
    j_rn = sorted({str(r["archetype"]) for r in j_rows})
    j_r = np.array([j_rn.index(str(r["archetype"])) for r in j_rows], dtype=np.int32)
    w_s = np.array([int(r["setting_id"]) for r in w_rows], dtype=np.int32)
    w_rn = sorted({str(r["role"]) for r in w_rows})
    w_r = np.array([w_rn.index(str(r["role"])) for r in w_rows], dtype=np.int32)
    Sj_tf = i107._tfidf_cosine_matrix([str(r["text"]) for r in j_rows])
    Sw_tf = i107._tfidf_cosine_matrix([str(r["text"]) for r in w_rows])

    loaded_npzs = {}
    for p in sorted(args.states_dir.glob("partb_states_*.npz")):
        mkey = p.stem.replace("partb_states_", "")
        loaded_npzs[mkey] = np.load(p)

    # Pre-score raw ATU & role-story per-setting accuracies for every available model
    raw_atu = {}
    raw_role = {}
    for mkey, dm in loaded_npzs.items():
        raw_atu[mkey] = {}
        raw_role[mkey] = {}
        for pool_k in ("mean_excl_tok0", "last_token"):
            raw_atu[mkey][pool_k] = {}
            raw_role[mkey][pool_k] = {}
            for dep in DEPTHS_6:
                dk = f"d{dep}"
                Sa = i108._cosine_sim_matrix(dm[f"aft480__{dk}__{pool_k}"])
                Sj = i108._cosine_sim_matrix(dm[f"jung__{dk}__{pool_k}"])
                Sw = i108._cosine_sim_matrix(dm[f"jobs__{dk}__{pool_k}"])
                raw_atu[mkey][pool_k][dk] = i108._score_atu_triplets_by_type(Sa, S_tfidf_atu, atu_ids, prov_g, raw_p, divs)
                rj = i107._score_triplets_by_setting(Sj, j_s, j_r, tie_val=0.5)["far_vs_far_any_other_s"]["acc_by_setting"]
                rw = i107._score_triplets_by_setting(Sw, w_s, w_r, tie_val=0.5)["far_vs_far_any_other_s"]["acc_by_setting"]
                raw_role[mkey][pool_k][dk] = {"jung": rj, "workplace": rw, "w_minus_j": rw - rj}

    pair_results = {}
    skipped_pairs = {}
    findings = []
    for pname, m_a, m_b in PAIRS:
        if m_a not in loaded_npzs or m_b not in loaded_npzs:
            skipped_pairs[pname] = {"model_a": m_a, "model_b": m_b, "reason": "missing_extracted_states_or_gated_unapproved"}
            continue
        p_out = {"model_a_base_or_prev": m_a, "model_b_tuned_or_next": m_b, "by_pool_depth": {}}
        for pool_k in ("mean_excl_tok0", "last_token"):
            p_out["by_pool_depth"][pool_k] = {}
            for dep in DEPTHS_6:
                dk = f"d{dep}"
                ra, rb = raw_atu[m_a][pool_k][dk], raw_atu[m_b][pool_k][dk]
                atu_all_d = i108._boot_type_cluster_paired_diff(
                    rb["hits"]["all_triplets"], ra["hits"]["all_triplets"], rb["cnts"]["all_triplets"],
                    i108._det_seed(f"111|{pname}|{pool_k}|{dk}|atu_all"),
                )
                atu_adv_d = i108._boot_type_cluster_paired_diff(
                    rb["hits"]["lexically_adversarial"], ra["hits"]["lexically_adversarial"], rb["cnts"]["lexically_adversarial"],
                    i108._det_seed(f"111|{pname}|{pool_k}|{dk}|atu_adv"),
                )
                rra, rrb = raw_role[m_a][pool_k][dk], raw_role[m_b][pool_k][dk]
                dj = _paired_setting_diff_boot(rrb["jung"], rra["jung"], i108._det_seed(f"111|{pname}|{pool_k}|{dk}|j"))
                dw = _paired_setting_diff_boot(rrb["workplace"], rra["workplace"], i108._det_seed(f"111|{pname}|{pool_k}|{dk}|w"))
                dwmj = _paired_setting_diff_boot(rrb["w_minus_j"], rra["w_minus_j"], i108._det_seed(f"111|{pname}|{pool_k}|{dk}|wmj"))
                p_out["by_pool_depth"][pool_k][dk] = {
                    "atu_all_base": round(float(ra["hits"]["all_triplets"].sum() / ra["cnts"]["all_triplets"].sum()), 5),
                    "atu_all_tuned": round(float(rb["hits"]["all_triplets"].sum() / rb["cnts"]["all_triplets"].sum()), 5),
                    "atu_all_tuned_minus_base": atu_all_d,
                    "atu_lex_adv_base": round(float(ra["hits"]["lexically_adversarial"].sum() / ra["cnts"]["lexically_adversarial"].sum()), 5),
                    "atu_lex_adv_tuned": round(float(rb["hits"]["lexically_adversarial"].sum() / rb["cnts"]["lexically_adversarial"].sum()), 5),
                    "atu_lex_adv_tuned_minus_base": atu_adv_d,
                    "jung_fvf_base": round(float(rra["jung"].mean()), 5),
                    "jung_fvf_tuned": round(float(rrb["jung"].mean()), 5),
                    "jung_fvf_tuned_minus_base": dj,
                    "workplace_fvf_base": round(float(rra["workplace"].mean()), 5),
                    "workplace_fvf_tuned": round(float(rrb["workplace"].mean()), 5),
                    "workplace_fvf_tuned_minus_base": dw,
                    "delta_workplace_minus_jung_tuned_minus_base": dwmj,
                }
        pair_results[pname] = p_out
        d70 = p_out["by_pool_depth"]["mean_excl_tok0"]["d70"]
        findings.append(
            f"Item 111 {pname} ({m_a} -> {m_b}, mean_excl_tok0 d70): "
            f"ATU all {d70['atu_all_base']:.4f}->{d70['atu_all_tuned']:.4f} ({d70['atu_all_tuned_minus_base']['diff']:+.4f} {d70['atu_all_tuned_minus_base']['ci95']}), "
            f"ATU lex_adv {d70['atu_lex_adv_base']:.4f}->{d70['atu_lex_adv_tuned']:.4f} ({d70['atu_lex_adv_tuned_minus_base']['diff']:+.4f} {d70['atu_lex_adv_tuned_minus_base']['ci95']}), "
            f"Delta(workplace-Jung)={d70['delta_workplace_minus_jung_tuned_minus_base']['diff']:+.4f} {d70['delta_workplace_minus_jung_tuned_minus_base']['ci95']}."
        )

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 111 — Base vs. Chat-Tuned Concrete Pairs on ATU Tale-Type Matching (108c) & Role Stories (110)",
        "item111b_no_base_checkpoint_recorded": ["Qwen3.8-27B", "Phi-4-mini", "Inkling-2-Mini"],
        "zero_folktale_text_stored": True,
        "pair_results": pair_results,
        "skipped_pairs": skipped_pairs,
        "findings_dynamic_item99": findings,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM111 DONE] pairs={len(pair_results)} skipped={len(skipped_pairs)} saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
