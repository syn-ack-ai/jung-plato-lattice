#!/usr/bin/env python3
"""Hint-free scope prose check & Part C (LOOP_DISTILL) non-eval teacher selection (13:51 PT Sec 2-3).

Exploratory, forward-only (zero weight edits), stays strictly out of paper/.
Open-book scores only (never report as coding results).
ZERO raw prompt or reply text stored (counts, accuracies & SHA-256 hashes only).

Measures:
  1. Paired c67f00ed non-eval scope prose twins (500 scope_V1_A + 500 scope_V2_A):
     hinted ("..., leaving global <v> unchanged") vs hint-free (phrase removed, nothing else
     changed), reported beside committed CONSOLIDATE teacher accuracies (0.984 V1, 0.508 V2).
  2. Strictly fresh disjoint non-eval probe items (n=200/cell; zero overlap with eval OR
     BROAD_9600/c67f00ed; seeds 20261455 & 20261456):
       - fresh_scope_V1_nocmt, fresh_scope_V2_nocmt: primary, hinted_prose (ref only, NEVER
         eligible as teacher), hint_free_prose, loop_1turn, loop_qnear, loop_2turn.
       - fresh_kv_log_3a_nr, fresh_kv_log_3a_r: primary, primary_prose_twin, loop_1turn,
         loop_qnear, loop_2turn.
       - fresh_python_assign_3a_nr, fresh_python_assign_3a_r: primary, primary_prose_twin.
  3. Automatic Part C teacher routing rule per AUTHOR'S NOTE (2026-12-07 13:51 PT) Sec 3.
     NOTE: Answer keys are used ONCE here on non-eval items to choose each family's teacher,
     and NEVER anywhere in Part C training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1e_twin_agreement_cuda as g1e_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step0_loop_cuda as s0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0b_and_m2b_qnear_cuda as s0b_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_step0c_loop_forms_cuda as s0c_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as sr_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
MAX_NEW_REWRITE = s0b_mod.MAX_NEW_S0B  # 256

SEED_FRESH_LOOKUP = 20261455
SEED_FRESH_SCOPE = 20261456
N_FRESH_PER_CELL = 200
OVERSAMPLE_LOOKUP = 360
OVERSAMPLE_SCOPE = 320

EXPECTED_STEP2_REPORT_SHA = "6612d13fb86b9ba948a580fc04bd5d638ff871f401a3bfab3b60aabf6a90c753"
EXPECTED_STEP0C_REPORT_SHA = "e2207fff82e3443cffb0c2504ec3e2f61ec48672f1548a14cfba9bc6e6f54416"
LOOP_FORMS: tuple[str, ...] = ("loop_1turn", "loop_qnear", "loop_2turn")
# Deterministic tie-break priority when acc_10cand, non_digit, cutoff, and entropy match exactly
LOOP_TIE_RANK: dict[str, int] = {"loop_1turn": 3, "loop_qnear": 2, "loop_2turn": 1}


def default_report_path() -> Path:
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / "exploratory_gemma4_e2b_it_hintfree_scope_and_teacher_sel_report.json"
    )


def build_fresh_noneval_sets(
    exclude_prompts: set[str],
    n_per_cell: int = N_FRESH_PER_CELL,
) -> dict[str, list[dict[str, Any]]]:
    """Generate fresh non-eval items with ZERO overlap with eval_raw_prompts and BROAD_9600."""
    excl = set(exclude_prompts)
    out: dict[str, list[dict[str, Any]]] = {}

    # 1. Fresh comment-free scope V1 and V2
    sc_raw = fb_mod.generate_scope_v1_v2(SEED_FRESH_SCOPE, OVERSAMPLE_SCOPE, set())
    for var in ("V1", "V2"):
        kept: list[dict[str, Any]] = []
        seen_cell: set[str] = set()
        for it in sc_raw[var]["A"]:
            pr_nc = sr_mod.strip_scope_comment_py(str(it["prompt"]))
            if pr_nc in excl or pr_nc in seen_cell:
                continue
            assert "#" not in pr_nc
            tw_hint = g1e_mod.scope_py_to_prose_twin(pr_nc, var, include_cue=True)["prose"]
            tw_free = g1e_mod.scope_py_to_prose_twin(pr_nc, var, include_cue=False)["prose"]
            assert "leaving global" in tw_hint and "leaving global" not in tw_free
            # Exact diff sanity: removing only ", leaving global <qv> unchanged" yields tw_free
            qv = g1e_mod.scope_py_to_prose_twin(pr_nc, var, include_cue=True)["qv"]
            assert tw_hint.replace(f", leaving global {qv} unchanged", "") == tw_free
            seen_cell.add(pr_nc)
            kept.append(
                {
                    "prompt": pr_nc,
                    "ans_str": str(it["ans_str"]),
                    "comp_str": str(it["comp_str"]),
                    "prose_hint": tw_hint,
                    "prose_hint_free": tw_free,
                    "variant": var,
                }
            )
            if len(kept) == n_per_cell:
                break
        assert len(kept) == n_per_cell, (var, len(kept))
        out[f"fresh_scope_{var}_nocmt"] = kept

    # 2. Fresh 3-assign kv_log & python_assign (not_recent and recent)
    s3_raw = gc_mod.pa_mod.generate_three_assign_dataset(SEED_FRESH_LOOKUP, OVERSAMPLE_LOOKUP)
    buckets: dict[str, list[dict[str, Any]]] = {
        "fresh_kv_log_3a_nr": [],
        "fresh_kv_log_3a_r": [],
        "fresh_python_assign_3a_nr": [],
        "fresh_python_assign_3a_r": [],
    }
    seen_lk: set[str] = set()
    for it in s3_raw:
        lay = str(it["layout"])
        if lay not in ("kv_log", "python_assign"):
            continue
        suf = "r" if bool(it["is_recent"]) else "nr"
        key = f"fresh_{lay}_3a_{suf}"
        if len(buckets[key]) >= n_per_cell:
            continue
        pr = str(it["prompt"])
        if pr in excl or pr in seen_lk:
            continue
        tw = g1e_mod.try_any_prompt_to_prose_twin(pr)
        assert tw is not None and "unchanged" not in tw and "local" not in tw
        seen_lk.add(pr)
        buckets[key].append(
            {
                "prompt": pr,
                "ans_str": str(int(it["ans_val"])),
                "comp_str": str(int(it["rec_val"])),
                "prose_twin": tw,
            }
        )
    for k, rows in buckets.items():
        assert len(rows) == n_per_cell, (k, len(rows))
        out[k] = rows

    # Global disjointness assertion across all fresh sets and exclude_prompts
    all_fresh = [r["prompt"] for rows in out.values() for r in rows]
    assert len(all_fresh) == len(set(all_fresh)) == 6 * n_per_cell
    assert len(set(all_fresh) & excl) == 0
    return out


def _pick_best_loop(loop_stats: dict[str, dict[str, Any]]) -> dict[str, Any]:
    eligible = [
        fm
        for fm in LOOP_FORMS
        if float(loop_stats[fm]["frac_cutoff"]) <= 0.10 + 1e-12
        and float(loop_stats[fm]["non_digit_full_vocab"]) <= 0.10 + 1e-12
    ]
    if not eligible:
        raise RuntimeError(f"NO_ELIGIBLE_LOOP: {loop_stats}")

    def _key(fm: str) -> tuple[float, float, float, float, int]:
        st = loop_stats[fm]
        return (
            round(float(st["acc_10cand"]), 8),
            -round(float(st["non_digit_full_vocab"]), 8),
            -round(float(st["frac_cutoff"]), 8),
            -round(float(st["mean_entropy_nats_10cand"]), 8),
            LOOP_TIE_RANK[fm],
        )

    best = max(eligible, key=_key)
    ranked = sorted(eligible, key=_key, reverse=True)
    tied_top = [
        fm for fm in eligible if abs(float(loop_stats[fm]["acc_10cand"]) - float(loop_stats[best]["acc_10cand"])) < 1e-12
    ]
    return {
        "best_loop": best,
        "best_acc_10cand": round(float(loop_stats[best]["acc_10cand"]), 5),
        "ranked_eligible": ranked,
        "tied_at_top_acc": tied_top,
        "all_loop_accs_10cand": {fm: round(float(loop_stats[fm]["acc_10cand"]), 5) for fm in LOOP_FORMS},
    }


def select_partc_teachers_1351pt(fresh_summary: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Apply AUTHOR'S NOTE (2026-12-07 13:51 PT) Sec 3 teacher routing rule on fresh non-eval cells."""
    l1_kv_nr = fresh_summary["fresh_kv_log_3a_nr"]["loop_1turn"]
    l1_kv_r = fresh_summary["fresh_kv_log_3a_r"]["loop_1turn"]
    l1_sv1 = fresh_summary["fresh_scope_V1_nocmt"]["loop_1turn"]
    l1_sv2 = fresh_summary["fresh_scope_V2_nocmt"]["loop_1turn"]

    rule_a_checks = {
        "kv_log_nr_ge_080": float(l1_kv_nr["acc_10cand"]) >= 0.80 - 1e-12,
        "kv_log_r_ge_080": float(l1_kv_r["acc_10cand"]) >= 0.80 - 1e-12,
        "scope_V1_ge_080": float(l1_sv1["acc_10cand"]) >= 0.80 - 1e-12,
        "scope_V2_ge_080": float(l1_sv2["acc_10cand"]) >= 0.80 - 1e-12,
        "all_cut_le_010": all(float(x["frac_cutoff"]) <= 0.10 + 1e-12 for x in (l1_kv_nr, l1_kv_r, l1_sv1, l1_sv2)),
        "all_nd_le_010": all(float(x["non_digit_full_vocab"]) <= 0.10 + 1e-12 for x in (l1_kv_nr, l1_kv_r, l1_sv1, l1_sv2)),
    }
    if all(rule_a_checks.values()):
        return {
            "branch": "rule_a_single_1turn_loop",
            "rule_a_checks": rule_a_checks,
            "routes": {
                "scope_V1_A": "loop_1turn",
                "scope_V2_A": "loop_1turn",
                "kv_log": "loop_1turn",
                "python_assign": "loop_1turn",
                "table_rows": "loop_1turn",
                "cinc_A3": "primary_prose_twin",
                "anchored_4600": "untouched_chat_full_vocab_kl",
            },
            "hinted_prose_used": False,
            "two_turn_loop_on_kv_log": False,
        }

    sv2_loop_pick = _pick_best_loop({fm: fresh_summary["fresh_scope_V2_nocmt"][fm] for fm in LOOP_FORMS})
    sv1_loop_pick = _pick_best_loop({fm: fresh_summary["fresh_scope_V1_nocmt"][fm] for fm in LOOP_FORMS})
    sv1_hf = fresh_summary["fresh_scope_V1_nocmt"]["hint_free_prose_twin"]
    sv1_hf_ok = (
        float(sv1_hf["acc_10cand"]) >= 0.90 - 1e-12
        and float(sv1_hf["non_digit_full_vocab"]) <= 0.10 + 1e-12
    )
    sv1_route = "hint_free_prose_twin" if sv1_hf_ok else sv1_loop_pick["best_loop"]
    sv2_route = sv2_loop_pick["best_loop"]

    return {
        "branch": "rule_b_per_family_routed",
        "rule_a_checks": rule_a_checks,
        "scope_V1_hint_free_acc_10cand": round(float(sv1_hf["acc_10cand"]), 5),
        "scope_V1_hint_free_ge_090": sv1_hf_ok,
        "scope_V1_loop_ranking": sv1_loop_pick,
        "scope_V2_loop_ranking": sv2_loop_pick,
        "routes": {
            "scope_V1_A": sv1_route,
            "scope_V2_A": sv2_route,
            "kv_log": "primary_prose_twin_consolidate",
            "python_assign": "primary_prose_twin_consolidate",
            "table_rows": "primary_prose_twin_consolidate",
            "cinc_A3": "primary_prose_twin_consolidate",
            "anchored_4600": "untouched_chat_full_vocab_kl",
        },
        "hinted_prose_used": False,
        "two_turn_loop_on_kv_log": False,
        "note": "Answer key used ONCE on fresh non-eval items to pick each family's teacher, NEVER in training.",
    }


def score_id_lists_fp32_digits(
    lm: Any,
    W_lm: Any,
    softcap: float | None,
    id_lists: list[list[int]],
    ans_tids: list[int],
    comp_tids: list[int],
    d10_tids: list[int],
    dev: Any,
    batch_size: int = 32,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Exact fp32 readout with softcap=30.0 returning summary dict, ok_full bool vec, ok_10 bool vec."""
    import torch
    import torch.nn.functional as F

    n = len(id_lists)
    order = sorted(range(n), key=lambda k: len(id_lists[k]))
    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    d10_pos = {tid: j for j, tid in enumerate(d10_tids)}
    d10_set = set(d10_tids)
    W_d10 = W_lm[d10_t].detach()

    top1_full = np.empty(n, dtype=np.int64)
    top1_10_tid = np.empty(n, dtype=np.int64)
    ent = np.empty(n, dtype=np.float64)

    with torch.inference_mode():
        for st in range(0, n, batch_size):
            b_idx = order[st : st + batch_size]
            seqs = [id_lists[k] for k in b_idx]
            inp, att = gp_mod.make_padded_batch(seqs, PAD_ID, dev)
            lp = torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long, device=dev)
            hs = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            h_r = hs[torch.arange(len(b_idx), device=dev), lp, :]
            lg_10 = gp_mod.apply_softcap(F.linear(h_r.to(W_d10.dtype), W_d10).float(), softcap)
            pr_10 = F.softmax(lg_10, dim=-1)
            e_b = -(pr_10.clamp(min=1e-12) * pr_10.clamp(min=1e-12).log()).sum(dim=-1).cpu().numpy()
            a10_b = lg_10.argmax(dim=-1).cpu().tolist()
            lg_all = gp_mod.apply_softcap(F.linear(h_r.to(W_lm.dtype), W_lm).float(), softcap)
            af_b = lg_all.argmax(dim=-1).cpu().tolist()
            for j, orig_k in enumerate(b_idx):
                top1_full[orig_k] = int(af_b[j])
                top1_10_tid[orig_k] = int(d10_tids[a10_b[j]])
                ent[orig_k] = float(e_b[j])
            del inp, att, lp, hs, h_r, lg_10, pr_10, lg_all

    ans_a = np.asarray(ans_tids, dtype=np.int64)
    cmp_a = np.asarray(comp_tids, dtype=np.int64)
    assert all(int(x) in d10_pos for x in ans_tids)
    ok_full = top1_full == ans_a
    ok_10 = top1_10_tid == ans_a
    is_nd = np.asarray([int(t) not in d10_set for t in top1_full], dtype=bool)
    summary = {
        "n": n,
        "acc_full_vocab": round(float(ok_full.mean()), 5),
        "acc_10cand": round(float(ok_10.mean()), 5),
        "said_comp_10cand": round(float((top1_10_tid == cmp_a).mean()), 5),
        "said_other_10cand": round(float(((top1_10_tid != ans_a) & (top1_10_tid != cmp_a)).mean()), 5),
        "non_digit_full_vocab": round(float(is_nd.mean()), 5),
        "n_non_digit": int(is_nd.sum()),
        "mean_entropy_nats_10cand": round(float(ent.mean()), 5),
        "ids_sha256": v0935.sha256_id_lists(id_lists),
    }
    return summary, ok_full, ok_10


def paired_2x2(ok_a: np.ndarray, ok_b: np.ndarray) -> dict[str, int]:
    return {
        "both_right": int((ok_a & ok_b).sum()),
        "a_only_right": int((ok_a & (~ok_b)).sum()),
        "b_only_right": int(((~ok_a) & ok_b).sum()),
        "both_wrong": int(((~ok_a) & (~ok_b)).sum()),
    }


def mode_self_test() -> None:
    from transformers import AutoTokenizer

    t0 = time.time()
    assert old_s2.sha256_file(v0935.default_report_path()) == EXPECTED_STEP2_REPORT_SHA
    assert old_s2.sha256_file(s0c_mod.default_report_path()) == EXPECTED_STEP0C_REPORT_SHA

    # 1. Unit-test exact 13:51 PT Sec 3 decision logic (rule a, rule b w/ hint-free, rule b w/ loop)
    def _mk(acc: float, nd: float = 0.0, cut: float = 0.0, ent: float = 0.05) -> dict[str, float]:
        return {"acc_10cand": acc, "non_digit_full_vocab": nd, "frac_cutoff": cut, "mean_entropy_nats_10cand": ent}

    case_a = {
        "fresh_kv_log_3a_nr": {"loop_1turn": _mk(0.82), "loop_qnear": _mk(0.1), "loop_2turn": _mk(0.1)},
        "fresh_kv_log_3a_r": {"loop_1turn": _mk(0.90), "loop_qnear": _mk(0.1), "loop_2turn": _mk(0.1)},
        "fresh_scope_V1_nocmt": {"hint_free_prose_twin": _mk(0.95), "loop_1turn": _mk(0.80), "loop_qnear": _mk(0.9), "loop_2turn": _mk(0.8)},
        "fresh_scope_V2_nocmt": {"hint_free_prose_twin": _mk(0.40), "loop_1turn": _mk(0.85), "loop_qnear": _mk(0.99), "loop_2turn": _mk(0.99)},
    }
    ra = select_partc_teachers_1351pt(case_a)
    assert ra["branch"] == "rule_a_single_1turn_loop" and ra["routes"]["kv_log"] == "loop_1turn"

    case_b1 = {
        "fresh_kv_log_3a_nr": {"loop_1turn": _mk(0.01), "loop_qnear": _mk(0.0), "loop_2turn": _mk(0.1)},
        "fresh_kv_log_3a_r": {"loop_1turn": _mk(0.01), "loop_qnear": _mk(0.0), "loop_2turn": _mk(0.1)},
        "fresh_scope_V1_nocmt": {"hint_free_prose_twin": _mk(0.92), "loop_1turn": _mk(0.60), "loop_qnear": _mk(0.85), "loop_2turn": _mk(0.75)},
        "fresh_scope_V2_nocmt": {"hint_free_prose_twin": _mk(0.40), "loop_1turn": _mk(0.78), "loop_qnear": _mk(0.99, ent=0.02), "loop_2turn": _mk(0.99, ent=0.05)},
    }
    rb1 = select_partc_teachers_1351pt(case_b1)
    assert rb1["branch"] == "rule_b_per_family_routed"
    assert rb1["routes"]["scope_V1_A"] == "hint_free_prose_twin"
    assert rb1["routes"]["scope_V2_A"] == "loop_qnear"
    assert rb1["routes"]["kv_log"] == "primary_prose_twin_consolidate"

    case_b2 = dict(case_b1)
    case_b2["fresh_scope_V1_nocmt"] = {"hint_free_prose_twin": _mk(0.84), "loop_1turn": _mk(0.60), "loop_qnear": _mk(0.88), "loop_2turn": _mk(0.75)}
    rb2 = select_partc_teachers_1351pt(case_b2)
    assert rb2["routes"]["scope_V1_A"] == "loop_qnear"
    assert rb2["hinted_prose_used"] is False and rb2["two_turn_loop_on_kv_log"] is False

    # 2. Verify fresh non-eval generation, zero overlap, exact hint removal, and encoding (zero digit merges)
    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    records, _, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    eval_raw = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    mix = v0935.build_training_mixes(qtok, gtok, eval_raw)
    broad_prompts = {str(it["prompt"]) for it in mix["broad_items"]}
    excl = set(eval_raw) | broad_prompts
    fresh = build_fresh_noneval_sets(excl, N_FRESH_PER_CELL)

    # Also verify exact hint removal on all 500+500 c67f00ed scope items
    for var, ft in (("V1", "scope_V1_A"), ("V2", "scope_V2_A")):
        rows = [it for it in mix["broad_items"] if it["family_tag"] == ft]
        assert len(rows) == 500
        for it in rows:
            d_h = g1e_mod.scope_py_to_prose_twin(str(it["prompt"]), var, include_cue=True)
            d_f = g1e_mod.scope_py_to_prose_twin(str(it["prompt"]), var, include_cue=False)
            assert d_h["prose"] == str(it["prose_twin"])
            assert d_h["prose"].replace(f", leaving global {d_h['qv']} unchanged", "") == d_f["prose"]
            assert "leaving global" not in d_f["prose"]

    # Sample loop encodings on all 4 loop-tested fresh cells
    for ck in ("fresh_scope_V1_nocmt", "fresh_scope_V2_nocmt", "fresh_kv_log_3a_nr", "fresh_kv_log_3a_r"):
        for r in fresh[ck]:
            b, q = s0b_mod.split_data_and_question_line(r["prompt"])
            assert len(b) > 0 and len(q) > 0
        b0, q0 = s0b_mod.split_data_and_question_line(fresh[ck][0]["prompt"])
        _ = s0c_mod.encode_stage1_prompt(gtok, b0)
        for fn in (s0c_mod.encode_loop_1turn, s0c_mod.encode_loop_qnear, s0c_mod.encode_loop_2turn_plain):
            ids = fn(gtok, b0, "a = 1", q0)
            assert ids[0] == BOS_ID and ids[1] != BOS_ID
            # Check no digit merge after trailing "Answer: "
            d_tid = gtok.encode("5", add_special_tokens=False)
            assert len(d_tid) == 1

    # Mock atomic JSON save round-trip
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mock.json"
        old_s2.atomic_write_json(p, {"status": "OK", "decision": rb1, "zero_text_stored": True})
        assert json.loads(p.read_text())["status"] == "OK"

    hashes = {k: v0935.sha256_str_list([r["prompt"] for r in rows]) for k, rows in sorted(fresh.items())}
    print(
        json.dumps(
            {
                "status": "SELF_TEST_PASS",
                "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
                "n_fresh_per_cell": N_FRESH_PER_CELL,
                "fresh_prompt_hashes": hashes,
                "elapsed_sec": round(time.time() - t0, 2),
            },
            indent=2,
        ),
        flush=True,
    )


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t_all = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required"

    s2_sha = old_s2.sha256_file(v0935.default_report_path())
    s0c_sha = old_s2.sha256_file(s0c_mod.default_report_path())
    assert s2_sha == EXPECTED_STEP2_REPORT_SHA, s2_sha
    assert s0c_sha == EXPECTED_STEP0C_REPORT_SHA, s0c_sha

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    assert g1_mod.format_spec_hashes() == g2s1_mod.EXPECTED_SPEC_HASHES
    records, _, _, _ = g2s1_mod.build_g1_eval_records(gtok)
    eval_raw = [gtok.decode(r["ids_raw"][1:], skip_special_tokens=False) for r in records]
    mix = v0935.build_training_mixes(qtok, gtok, eval_raw)
    del qtok
    d10_tids = mix["d10_tids"]
    str_to_tid = {str(d): int(d10_tids[d]) for d in range(10)}

    broad_prompts = {str(it["prompt"]) for it in mix["broad_items"]}
    excl = set(eval_raw) | broad_prompts
    fresh = build_fresh_noneval_sets(excl, N_FRESH_PER_CELL)

    print(f"[MODEL] Loading SINGLE GPU model google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    assert softcap is not None and abs(float(softcap) - 30.0) < 1e-6

    with torch.inference_mode():
        tb, tab = gp_mod.make_padded_batch([g1_mod.encode_primary(gtok, fresh["fresh_scope_V1_nocmt"][0]["prompt"])], PAD_ID, dev)
        h_a = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
        h_b = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
        startup_diff = float((h_a - h_b).abs().max().item())
        assert startup_diff == 0.0
        del tb, tab, h_a, h_b

    # 1. Paired c67f00ed scope check (500 scope_V1_A + 500 scope_V2_A) vs CONSOLIDATE (0.984 V1, 0.508 V2)
    c67_res: dict[str, Any] = {}
    for var, ft, exp_hint in (("V1", "scope_V1_A", 0.984), ("V2", "scope_V2_A", 0.508)):
        rows = [it for it in mix["broad_items"] if it["family_tag"] == ft]
        ans_t = [int(it["ans_tid"]) for it in rows]
        comp_t = [str_to_tid[g1e_mod.scope_py_to_prose_twin(str(it["prompt"]), var, include_cue=True)["comp_str"]] for it in rows]
        ids_py = [g1_mod.encode_primary(gtok, str(it["prompt"])) for it in rows]
        ids_h = [g1_mod.encode_primary(gtok, g1e_mod.scope_py_to_prose_twin(str(it["prompt"]), var, include_cue=True)["prose"]) for it in rows]
        ids_f = [g1_mod.encode_primary(gtok, g1e_mod.scope_py_to_prose_twin(str(it["prompt"]), var, include_cue=False)["prose"]) for it in rows]
        s_py, _, _ = score_id_lists_fp32_digits(lm, W_lm, softcap, ids_py, ans_t, comp_t, d10_tids, dev)
        s_h, ok_hf, ok_h10 = score_id_lists_fp32_digits(lm, W_lm, softcap, ids_h, ans_t, comp_t, d10_tids, dev)
        s_f, ok_ff, ok_f10 = score_id_lists_fp32_digits(lm, W_lm, softcap, ids_f, ans_t, comp_t, d10_tids, dev)
        assert abs(s_h["acc_10cand"] - exp_hint) <= 0.01, (ft, s_h["acc_10cand"], exp_hint)  # allow <=1-item bf16 batch-padding tie
        c67_res[ft] = {
            "n": len(rows),
            "prompts_sha256": v0935.sha256_str_list([str(it["prompt"]) for it in rows]),
            "primary_python": s_py,
            "hinted_prose_twin_primary": s_h,
            "consolidate_ref_hinted_acc": exp_hint,
            "matches_consolidate_exact": abs(s_h["acc_10cand"] - exp_hint) < 1e-12,
            "diff_vs_consolidate_ref": round(s_h["acc_10cand"] - exp_hint, 5),
            "hint_free_prose_twin_primary": s_f,
            "delta_hint_free_minus_hinted_10cand": round(s_f["acc_10cand"] - s_h["acc_10cand"], 5),
            "paired_10cand_hinted_vs_hintfree": paired_2x2(ok_h10, ok_f10),
            "paired_fullvocab_hinted_vs_hintfree": paired_2x2(ok_hf, ok_ff),
        }
        print(
            f"[c67 {ft} n={len(rows)}] py={s_py['acc_10cand']:.3f} | hinted={s_h['acc_10cand']:.3f} (ref {exp_hint:.3f}) "
            f"| hint_free={s_f['acc_10cand']:.3f} (delta={s_f['acc_10cand']-s_h['acc_10cand']:+.3f}, nd={s_f['non_digit_full_vocab']:.3f}, comp={s_f['said_comp_10cand']:.3f})",
            flush=True,
        )

    # 2. Fresh disjoint non-eval teacher selection cells (n=200/cell)
    fresh_res: dict[str, Any] = {}
    for ck in ("fresh_scope_V1_nocmt", "fresh_scope_V2_nocmt", "fresh_kv_log_3a_nr", "fresh_kv_log_3a_r", "fresh_python_assign_3a_nr", "fresh_python_assign_3a_r"):
        rows = fresh[ck]
        ans_t = [str_to_tid[r["ans_str"]] for r in rows]
        comp_t = [str_to_tid[r["comp_str"]] for r in rows]
        cell_out: dict[str, Any] = {
            "n": len(rows),
            "prompts_sha256": v0935.sha256_str_list([r["prompt"] for r in rows]),
        }
        ids_pri = [g1_mod.encode_primary(gtok, r["prompt"]) for r in rows]
        cell_out["primary"], _, _ = score_id_lists_fp32_digits(lm, W_lm, softcap, ids_pri, ans_t, comp_t, d10_tids, dev)

        if ck.startswith("fresh_scope_"):
            ids_h = [g1_mod.encode_primary(gtok, r["prose_hint"]) for r in rows]
            ids_f = [g1_mod.encode_primary(gtok, r["prose_hint_free"]) for r in rows]
            sh, _, ok_h10 = score_id_lists_fp32_digits(lm, W_lm, softcap, ids_h, ans_t, comp_t, d10_tids, dev)
            sf, _, ok_f10 = score_id_lists_fp32_digits(lm, W_lm, softcap, ids_f, ans_t, comp_t, d10_tids, dev)
            cell_out["hinted_prose_twin_ref_only"] = sh
            cell_out["hint_free_prose_twin"] = sf
            cell_out["paired_10cand_hinted_vs_hintfree"] = paired_2x2(ok_h10, ok_f10)
        else:
            ids_tw = [g1_mod.encode_primary(gtok, r["prose_twin"]) for r in rows]
            cell_out["primary_prose_twin"], _, _ = score_id_lists_fp32_digits(lm, W_lm, softcap, ids_tw, ans_t, comp_t, d10_tids, dev)

        if ck in ("fresh_scope_V1_nocmt", "fresh_scope_V2_nocmt", "fresh_kv_log_3a_nr", "fresh_kv_log_3a_r"):
            bqs = [s0b_mod.split_data_and_question_line(r["prompt"]) for r in rows]
            s1_ids = [s0c_mod.encode_stage1_prompt(gtok, b) for b, _ in bqs]
            tks, txts, cuts = s0_mod.batch_greedy_with_cutoff(model, gtok, s1_ids, MAX_NEW_REWRITE, 64, dev)
            hr = hashlib.sha256()
            for tx in txts:
                hr.update(tx.encode("utf-8", errors="replace") + b"\x00")
            rw_sha = hr.hexdigest()
            cut_rate = float(sum(cuts) / len(rows))
            mean_len = round(float(np.mean([len(x) for x in tks])), 2)
            max_len = int(max(len(x) for x in tks))
            cell_out["stage1_rewrites_meta"] = {
                "rewrites_sha256": rw_sha,
                "n_cutoffs": int(sum(cuts)),
                "frac_cutoff": round(cut_rate, 5),
                "mean_len_toks": mean_len,
                "max_len_toks": max_len,
            }
            for fm, enc_fn in (
                ("loop_1turn", s0c_mod.encode_loop_1turn),
                ("loop_qnear", s0c_mod.encode_loop_qnear),
                ("loop_2turn", s0c_mod.encode_loop_2turn_plain),
            ):
                l_ids = [enc_fn(gtok, b, tx, q) for (b, q), tx in zip(bqs, txts)]
                sl, _, _ = score_id_lists_fp32_digits(lm, W_lm, softcap, l_ids, ans_t, comp_t, d10_tids, dev)
                sl["frac_cutoff"] = round(cut_rate, 5)
                sl["n_cutoffs"] = int(sum(cuts))
                cell_out[fm] = sl
            del txts  # zero raw text retained

        fresh_res[ck] = cell_out
        if ck.startswith("fresh_scope_"):
            print(
                f"[{ck}] pri={cell_out['primary']['acc_10cand']:.3f} hint={cell_out['hinted_prose_twin_ref_only']['acc_10cand']:.3f} "
                f"hfree={cell_out['hint_free_prose_twin']['acc_10cand']:.3f} | "
                f"L1T={cell_out['loop_1turn']['acc_10cand']:.3f} LQN={cell_out['loop_qnear']['acc_10cand']:.3f} L2T={cell_out['loop_2turn']['acc_10cand']:.3f} "
                f"(cut={cell_out['stage1_rewrites_meta']['n_cutoffs']}/{len(rows)})",
                flush=True,
            )
        elif ck.startswith("fresh_kv_log_"):
            print(
                f"[{ck}] pri={cell_out['primary']['acc_10cand']:.3f} prose={cell_out['primary_prose_twin']['acc_10cand']:.3f} | "
                f"L1T={cell_out['loop_1turn']['acc_10cand']:.3f} LQN={cell_out['loop_qnear']['acc_10cand']:.3f} L2T={cell_out['loop_2turn']['acc_10cand']:.3f} "
                f"(cut={cell_out['stage1_rewrites_meta']['n_cutoffs']}/{len(rows)})",
                flush=True,
            )
        else:
            print(
                f"[{ck}] pri={cell_out['primary']['acc_10cand']:.3f} prose={cell_out['primary_prose_twin']['acc_10cand']:.3f}",
                flush=True,
            )

    decision = select_partc_teachers_1351pt(fresh_res)
    rep = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_HINTFREE_SCOPE_AND_PARTC_TEACHER_SELECTION",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 13:51 PT) Sec 2 & Sec 3",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "step2_ref_commit": "93b4b8b87ec28cbd5fb27e1473407f81ad13202e",
        "step2_ref_report_sha256": s2_sha,
        "step0c_ref_commit": "03c183418356c6a26d7bf3de08865b41c40162cb",
        "step0c_ref_report_sha256": s0c_sha,
        "seeds": {"fresh_lookup_3a": SEED_FRESH_LOOKUP, "fresh_scope_v1_v2": SEED_FRESH_SCOPE},
        "n_fresh_per_cell": N_FRESH_PER_CELL,
        "overlap_with_eval_or_broad9600": 0,
        "exact_hint_removed": ", leaving global <qv> unchanged",
        "startup_bf16_parity_max_abs_diff": round(startup_diff, 8),
        "zero_text_stored": True,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
        "fp32_readout_note": "fp32 readout with final_logit_softcapping=30.0 (bs=32).",
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY: exploratory Gemma-4-E2B-it check, stays out of paper/. Never report as coding results.",
        "c67f00ed_paired_scope_prose_check": c67_res,
        "fresh_noneval_probe_cells": fresh_res,
        "partc_teacher_decision_1351pt": decision,
        "elapsed_sec": round(time.time() - t_all, 2),
    }
    rp = Path(args.report_path)
    old_s2.atomic_write_json(rp, rep)
    rsha = old_s2.sha256_file(rp)
    print(f"\n[DECISION] {json.dumps(decision)}", flush=True)
    print(f"[DONE] Saved {rp} ({rp.stat().st_size} B, SHA={rsha}) in {rep['elapsed_sec']:.1f}s", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), default="self_test")
    ap.add_argument("--report-path", default=str(default_report_path()))
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    if a.mode == "self_test":
        mode_self_test()
    else:
        mode_run(a)
