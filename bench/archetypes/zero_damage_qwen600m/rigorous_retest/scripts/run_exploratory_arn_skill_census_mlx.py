r"""Exploratory Part B — Teacher Skill Census on ARN (Referee Note Part B1–B2; Mac MLX, Evaluation Only, No Training).

STATUS: EXPLORATORY_UNREGISTERED (dated pre-run amendment committed BEFORE execution).
Zero ARN narrative text ever enters git, output JSON, notes, or logs (IDs, SHA-256s, accuracies, margins, and CIs only).

Protocol (Referee Note Part B1–B2):
  - All 1,095 ARN triples (Zenodo 11044026, CC-BY-4.0, loaded from external `--arn-csv` outside git) split by
    partition (`far_vs_near`, `far_vs_far`, `near_vs_near`, `near_vs_far`), keeping the exact `is_clean` flag from
    committed `exploratory_test_r1_rep_arn_leak_audit.json`.
  - Models (8 total, Mac MLX):
      * 5 teachers: `gemma4_31b`, `qwen38_27b`, `inkling2_mini`, `llama31_8b`, `mistral7b`
      * 2 held-out families: `phi4_mini`, `olmo3_7b`
      * Base student: `student_qwen06b` (`Qwen/Qwen3-0.6B`)
  - Condition 1 (ALL 8 models): Zero-shot forced choice with the locked Test R R2 prompt (`R2_PROMPT_TEMPLATE`),
    BOTH option orders (`A=analogy, B=distractor` and `A=distractor, B=analogy`), exact order-averaged log-prob
    margin and order-averaged accuracy (`margin > 0`), 10,000-draw paired item-bootstrap 95% CIs.
  - Condition 2 (5 teachers ONLY): The same locked R2 prompt preceded by 3 fixed worked examples with step-by-step
    reasoning, loaded from external `--examples-json` outside git and verified against committed SHA-256 hashes:
      * Locked example IDs (excluded from scoring; all 3 are non-clean so all 394 clean triples stay intact):
        `["9", "15", "2"]`
      * `EXAMPLE_IDS_SHA256   = 0c3e242ca409c04d9becf378dc49c8ed676e72a987843bc3f450f65108e7ff51`
      * `EXAMPLES_FILE_SHA256 = 7a7b8096a2863d366ac991049d74f3f05c72ddd14666aa872d539ff45639eb41`
  - Reports per partition (both `all_excl_3ex` [n=1,092] and `clean` [n=394], plus `all_1095` for 0-shot):
      * Each model's accuracy and order-averaged log-prob margin (with 95% CIs);
      * Paired `teacher - student` accuracy and margin (with 95% CIs).
  - Pre-stated question (B2):
      In which partitions does at least one teacher from the text-only cluster (`llama31_8b`, `mistral7b`,
      `qwen38_27b`) exceed the student by 20 points (+0.20 accuracy) or more?
"""
import argparse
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

for p in (str(SCRIPT_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_exploratory_test_r1_rep_arn_cuda_mlx import load_arn_csv  # noqa: E402
from run_exploratory_test_r_relational_structure_cuda import R2_PROMPT_TEMPLATE  # noqa: E402

TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
TEXT_CLUSTER_3 = ("llama31_8b", "mistral7b", "qwen38_27b")
BLINDS_2 = ("phi4_mini", "olmo3_7b")
ALL_8 = TEACHERS_5 + BLINDS_2 + ("student_qwen06b",)
PARTITIONS = ("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far")

LOCKED_EXAMPLE_IDS = ["9", "15", "2"]
LOCKED_EXAMPLE_IDS_SHA256 = "0c3e242ca409c04d9becf378dc49c8ed676e72a987843bc3f450f65108e7ff51"
LOCKED_EXAMPLES_FILE_SHA256 = "7a7b8096a2863d366ac991049d74f3f05c72ddd14666aa872d539ff45639eb41"


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _boot_mean(vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = v[idx].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    se = float(bm.std(ddof=1))
    return {
        "n": int(n),
        "mean": round(float(v.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "se": round(se, 5),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
    }


def _boot_paired_diff(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    assert len(va) == len(vb)
    res = _boot_mean(va - vb, seed=seed, n_boot=n_boot)
    res["mean_a"] = round(float(va.mean()), 5)
    res["mean_b"] = round(float(vb.mean()), 5)
    res["diff"] = res.pop("mean")
    return res


def _build_3shot_prefix(examples_json: Path) -> tuple:
    raw_bytes = examples_json.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    assert file_sha == LOCKED_EXAMPLES_FILE_SHA256, (
        f"Worked-examples file SHA-256 mismatch: got {file_sha}, expected {LOCKED_EXAMPLES_FILE_SHA256}"
    )
    data = json.loads(raw_bytes.decode("utf-8"))
    ex_ids = [str(x) for x in data["example_ids"]]
    ids_sha = hashlib.sha256(json.dumps(ex_ids).encode("utf-8")).hexdigest()
    assert ex_ids == LOCKED_EXAMPLE_IDS and ids_sha == LOCKED_EXAMPLE_IDS_SHA256, (
        f"Example IDs mismatch: got {ex_ids} ({ids_sha})"
    )
    blocks = []
    for ex in data["examples"]:
        q_block = (
            "Read the reference passage and the two candidate passages below. "
            "Which candidate shares the same underlying structure or pattern as the reference passage, "
            "Option A or Option B?\n\n"
            f"Reference: {ex['reference']}\n\n"
            f"Option A: {ex['option_a']}\n\n"
            f"Option B: {ex['option_b']}\n\n"
            f"Reasoning: {ex['reasoning']}\n"
            f"Answer: Option {ex['correct_letter']}"
        )
        blocks.append(q_block)
    prefix = "\n\n---\n\n".join(blocks) + "\n\n---\n\n"
    return prefix, set(ex_ids), {"example_ids": ex_ids, "example_ids_sha256": ids_sha, "examples_file_sha256": file_sha}


def _eval_model_mlx(model_name: str, model_path: str, triples: list, prefix_3shot: str, ex_id_set: set, run_3shot: bool):
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    t0 = time.time()
    print(f"[ARN-CENSUS] Loading {model_name} ({model_path})...", flush=True)
    model, tok = mlx_load(model_path)

    # Context-verified single-token IDs for " A" and " B" following "Answer: Option"
    p_base = "Answer: Option"
    ids_p = tok.encode(p_base, add_special_tokens=False)
    ids_pA = tok.encode(p_base + " A", add_special_tokens=False)
    ids_pB = tok.encode(p_base + " B", add_special_tokens=False)
    assert ids_pA[: len(ids_p)] == ids_p and len(ids_pA) == len(ids_p) + 1, f"Non-single A token on {model_name}"
    assert ids_pB[: len(ids_p)] == ids_p and len(ids_pB) == len(ids_p) + 1, f"Non-single B token on {model_name}"
    tok_A, tok_B = int(ids_pA[-1]), int(ids_pB[-1])

    def _score_list(items_subset: list, prefix: str, label: str, max_toks: int):
        n = len(items_subset)
        m1 = np.zeros(n, dtype=np.float64)
        m2 = np.zeros(n, dtype=np.float64)
        p1 = np.zeros(n, dtype=np.float64)
        p2 = np.zeros(n, dtype=np.float64)
        for i, it in enumerate(items_subset):
            p_ab = prefix + R2_PROMPT_TEMPLATE.format(anchor=it["query"], cand_a=it["analogy"], cand_b=it["distractor"])
            p_ba = prefix + R2_PROMPT_TEMPLATE.format(anchor=it["query"], cand_a=it["distractor"], cand_b=it["analogy"])
            for order_idx, ptxt in enumerate((p_ab, p_ba)):
                ids = tok.encode(ptxt)
                if len(ids) > max_toks:
                    # Preserve full trailing test item if prefix ever pushes over max_toks
                    ids = ids[-max_toks:]
                logits = model(mx.array([ids], dtype=mx.int32))[0, -1].astype(mx.float32)
                la = logits[tok_A]
                lb = logits[tok_B]
                mx.eval(la, lb)
                va, vb = float(la.item()), float(lb.item())
                diff_ab = va - vb
                if order_idx == 0:
                    # A = analogy, B = distractor
                    m1[i] = diff_ab
                    p1[i] = 1.0 / (1.0 + np.exp(-np.clip(diff_ab, -40.0, 40.0)))
                else:
                    # A = distractor, B = analogy
                    m2[i] = -diff_ab
                    p2[i] = 1.0 / (1.0 + np.exp(-np.clip(-diff_ab, -40.0, 40.0)))
            if (i + 1) % 250 == 0 or (i + 1) == n:
                avg_m = 0.5 * (m1[: i + 1] + m2[: i + 1])
                print(
                    f"  [{model_name}:{label}] {i+1}/{n} | running acc={float(np.mean(avg_m > 0)):.4f} "
                    f"margin={float(avg_m.mean()):+.4f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
        margins = 0.5 * (m1 + m2)
        hits = (margins > 0.0).astype(np.float64)
        ptrue = 0.5 * (p1 + p2)
        return {
            "ids": [it["id"] for it in items_subset],
            "margins": margins.tolist(),
            "hits": hits.tolist(),
            "ptrue": ptrue.tolist(),
            "order1_acc": round(float(np.mean(m1 > 0.0)), 5),
            "order2_acc": round(float(np.mean(m2 > 0.0)), 5),
        }

    out = {
        "model_name": model_name,
        "tok_A": tok_A,
        "tok_B": tok_B,
        "zero_shot": _score_list(triples, "", "0shot", max_toks=1024),
    }
    if run_3shot:
        non_ex = [it for it in triples if it["id"] not in ex_id_set]
        out["three_shot"] = _score_list(non_ex, prefix_3shot, "3shot", max_toks=2048)

    del model, tok
    mx.clear_cache()
    gc.collect()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--examples-json", type=Path, required=True)
    ap.add_argument("--checkpoint-json", type=Path, required=True, help="Outside-git partial checkpoint per model (IDs/scores only, zero text)")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_arn_skill_census_report.json")
    args = ap.parse_args()

    t0 = time.time()
    import extract_world_myth_5fam_mlx as e264  # noqa: E402

    model_paths = {k: e264.MODEL_SPECS[k] for k in TEACHERS_5 + BLINDS_2}
    model_paths["student_qwen06b"] = "Qwen/Qwen3-0.6B"

    prefix_3shot, ex_id_set, ex_meta = _build_3shot_prefix(args.examples_json)
    triples, arn_meta = load_arn_csv(args.arn_csv)
    audit = json.loads((JPL_V4 / "exploratory_test_r1_rep_arn_leak_audit.json").read_text())
    dropped_ids = {str(r["id"]) for r in audit["dropped_triples"]}
    for it in triples:
        it["is_clean"] = it["id"] not in dropped_ids
    assert all(eid in dropped_ids for eid in ex_id_set), "All 3 worked examples must be non-clean so clean=394 stays intact"

    # Load or initialize per-model score checkpoint (strictly outside git, zero text)
    ckpt = {}
    if args.checkpoint_json.exists():
        ckpt = json.loads(args.checkpoint_json.read_text())
    for mname in ALL_8:
        need_3 = mname in TEACHERS_5
        have = mname in ckpt and ("zero_shot" in ckpt[mname]) and ((not need_3) or ("three_shot" in ckpt[mname]))
        if not have:
            ckpt[mname] = _eval_model_mlx(mname, model_paths[mname], triples, prefix_3shot, ex_id_set, run_3shot=need_3)
            args.checkpoint_json.parent.mkdir(parents=True, exist_ok=True)
            tmp_c = args.checkpoint_json.with_suffix(".tmp.json")
            tmp_c.write_text(json.dumps(ckpt))
            tmp_c.replace(args.checkpoint_json)

    # Index arrays by triple ID
    def _to_id_map(rec):
        return {
            tid: (m, h, p)
            for tid, m, h, p in zip(rec["ids"], rec["margins"], rec["hits"], rec["ptrue"])
        }

    z0_maps = {m: _to_id_map(ckpt[m]["zero_shot"]) for m in ALL_8}
    z3_maps = {m: _to_id_map(ckpt[m]["three_shot"]) for m in TEACHERS_5}

    strata_defs = {
        "all_excl_3ex": lambda it: it["id"] not in ex_id_set,
        "clean": lambda it: bool(it["is_clean"]),
        "all_1095_zero_shot_only": lambda it: True,
    }

    by_stratum = {}
    for st_name, pred in strata_defs.items():
        st_out = {}
        for cat in PARTITIONS:
            ids_c = [it["id"] for it in triples if it["category"] == cat and pred(it)]
            stu_m = np.array([z0_maps["student_qwen06b"][tid][0] for tid in ids_c], dtype=np.float64)
            stu_h = np.array([z0_maps["student_qwen06b"][tid][1] for tid in ids_c], dtype=np.float64)
            stu_p = np.array([z0_maps["student_qwen06b"][tid][2] for tid in ids_c], dtype=np.float64)

            z0_out = {}
            for m in ALL_8:
                mm = np.array([z0_maps[m][tid][0] for tid in ids_c], dtype=np.float64)
                mh = np.array([z0_maps[m][tid][1] for tid in ids_c], dtype=np.float64)
                mp = np.array([z0_maps[m][tid][2] for tid in ids_c], dtype=np.float64)
                z0_out[m] = {
                    "accuracy": _boot_mean(mh, _det_seed(f"b|{st_name}|{cat}|0|{m}|acc")),
                    "logp_margin": _boot_mean(mm, _det_seed(f"b|{st_name}|{cat}|0|{m}|mrg")),
                    "ptrue": _boot_mean(mp, _det_seed(f"b|{st_name}|{cat}|0|{m}|pt")),
                    "minus_student_acc": _boot_paired_diff(mh, stu_h, _det_seed(f"b|{st_name}|{cat}|0|{m}|dacc")) if m != "student_qwen06b" else None,
                    "minus_student_margin": _boot_paired_diff(mm, stu_m, _det_seed(f"b|{st_name}|{cat}|0|{m}|dmrg")) if m != "student_qwen06b" else None,
                }

            z3_out = None
            if st_name != "all_1095_zero_shot_only":
                z3_out = {}
                for m in TEACHERS_5:
                    mm = np.array([z3_maps[m][tid][0] for tid in ids_c], dtype=np.float64)
                    mh = np.array([z3_maps[m][tid][1] for tid in ids_c], dtype=np.float64)
                    mp = np.array([z3_maps[m][tid][2] for tid in ids_c], dtype=np.float64)
                    m0h = np.array([z0_maps[m][tid][1] for tid in ids_c], dtype=np.float64)
                    z3_out[m] = {
                        "accuracy": _boot_mean(mh, _det_seed(f"b|{st_name}|{cat}|3|{m}|acc")),
                        "logp_margin": _boot_mean(mm, _det_seed(f"b|{st_name}|{cat}|3|{m}|mrg")),
                        "ptrue": _boot_mean(mp, _det_seed(f"b|{st_name}|{cat}|3|{m}|pt")),
                        "minus_student_0shot_acc": _boot_paired_diff(mh, stu_h, _det_seed(f"b|{st_name}|{cat}|3|{m}|dacc")),
                        "minus_student_0shot_margin": _boot_paired_diff(mm, stu_m, _det_seed(f"b|{st_name}|{cat}|3|{m}|dmrg")),
                        "minus_own_0shot_acc": _boot_paired_diff(mh, m0h, _det_seed(f"b|{st_name}|{cat}|3|{m}|d30")),
                    }

            st_out[cat] = {
                "n_items": len(ids_c),
                "zero_shot": z0_out,
                "three_shot_teachers_only": z3_out,
            }
        by_stratum[st_name] = st_out

    # Part B2 pre-stated answer: partitions where >=1 text-only cluster teacher exceeds student by >= 20 pp
    b2_answer = {}
    for st_name in ("all_excl_3ex", "clean"):
        b2_answer[st_name] = {}
        for cat in PARTITIONS:
            cell = by_stratum[st_name][cat]
            z0_gaps = {t: cell["zero_shot"][t]["minus_student_acc"]["diff"] for t in TEXT_CLUSTER_3}
            z3_gaps = {t: cell["three_shot_teachers_only"][t]["minus_student_0shot_acc"]["diff"] for t in TEXT_CLUSTER_3}
            b2_answer[st_name][cat] = {
                "zero_shot_text_cluster_gaps": z0_gaps,
                "three_shot_text_cluster_gaps": z3_gaps,
                "any_text_cluster_ge_20pp_zero_shot": bool(any(v >= 0.20 for v in z0_gaps.values())),
                "any_text_cluster_ge_20pp_three_shot": bool(any(v >= 0.20 for v in z3_gaps.values())),
                "any_text_cluster_ge_20pp_either": bool(any(v >= 0.20 for v in list(z0_gaps.values()) + list(z3_gaps.values()))),
            }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "PART_B_ARN_TEACHER_SKILL_CENSUS_MLX",
        "zero_arn_text_stored": True,
        "arn_meta": arn_meta,
        "three_shot_examples_meta": ex_meta,
        "r2_prompt_template": R2_PROMPT_TEMPLATE,
        "pre_stated_question_B2": (
            "In which ARN partitions does at least one teacher from the text-only cluster "
            "(llama31_8b, mistral7b, qwen38_27b) exceed the base student by 20 points (+0.20 accuracy) or more?"
        ),
        "pre_stated_answer_B2": b2_answer,
        "by_stratum": by_stratum,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[ARN-CENSUS DONE] Saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)
    print("B2 SUMMARY (all_excl_3ex):", json.dumps(b2_answer["all_excl_3ex"], indent=2), flush=True)


if __name__ == "__main__":
    main()
