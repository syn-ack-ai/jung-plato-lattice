#!/usr/bin/env python3
"""
Exploratory GPU Forward-Only Study — AUTHOR'S NOTE 2026-12-06 ~11:00 PT, Items 3, 4 & 5:
  - Item 3: WHICH DISTRACTOR exact uniform-9-wrong-digit baseline & RANDOM_DIGIT relabel
      Reads committed exploratory_delta_dropout_and_distractor_report.json (39ff290b) and computes
      exact item-set uniform-9-wrong-digit expectation weighted by each subset's exact (n_5stmt, n_6stmt)
      counts (5-stmt: not_in_prompt=5/9, before=2/9, stale=1/9, last=1/9, right_after=0/9;
              6-stmt: not_in_prompt=4/9, before=2/9, stale=1/9, last=1/9, right_after=1/9).
      Relabels RANDOM_DIGIT iff EVERY category is within 0.05 of the uniform baseline.

  - Item 4: REWORD CHECK (forward-only, fresh disjoint seed = 20261266, N=160/family):
      Three families whose Form A ends in "{name} = ": lookup_2assign, lookup_3assign, compute_inc.
      Paired Form A (ending "{name} = ") vs Form A2 (identical body, ending "assert {name} == ").
      Models (loaded ONE at a time, bf16, TF32 OFF, exact chunked fp32 lm_head, offline):
        Qwen3-0.6B-Base: untouched, TASK s101-s103 (+ 3-seed mean), S2_L19_KV2_s101, AIM_s101, CONTROL s101-s103.
        Qwen3-1.7B-Base: untouched.
        Qwen3-8B-Base:   untouched.
      Reports: said (any-token AND restricted; plus 10-digit on compute_inc), state-L22 lead
      (L28 on 8B), lost-late counts (RR, RW, WR, WW), replacement (competitor vs other), and
      exact distractor + RANDOM_DIGIT check on lookup_2assign.
      Reading: ENDING_ARTEFACT iff untouched 8B Form A2 >= 0.90 on BOTH lookup_2assign & lookup_3assign
      AND untouched 0.6B lookup_2assign Form A2 lost-late share < 0.15; else NOT_ENDING.

  - Item 5: DROP-OUT ON TWO DRAFTS (forward-only, diagnostic; OPEN-BOOK ONLY — NEVER standard HE/MBPP!):
      Exact R2 2d forced choice at first diverging token on the 455 verified single-AST-mutation items
      (148 HumanEval + 307 MBPP, matching c70ffde7), all 4 conditions (primary focus: labelled_fixed_first
      and both unlabelled orders), across:
        untouched, S2_L19_KV2_s101, AIM_s101, CONTROL x3, TASK_full x3,
        TASK_minus_L20H14 x3, TASK_minus_L21H8 x3, TASK_L19_only x3.
      Mandatory label: "diagnostic; jointly trained rows may depend on each other".
      Registered prediction (~11:00 PT): the second-draft preference needs L20H14 or L21H8 (S2 shows none).

Zero prompt/completion text stored. Zero PII. Offline local_files_only=True. bf16, TF32 OFF.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_delta_dropout_and_distractor_cuda as ddd_mod  # noqa: E402
import run_exploratory_first_readable_and_late_loss_cuda as fr_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_open_book_cuda as ob_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
REV_Q17 = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
REV_Q8B = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
SEED_REWORD = 20261266
SEED_BOOT = 20261267
N_BOOT = 2000

REWORD_FAMS = ("lookup_2assign", "lookup_3assign", "compute_inc")
EXCL_KEYS = ("last_stmt", "right_after_target", "before_target", "stale", "not_in_prompt")
DIAG_LABEL = "diagnostic; jointly trained rows may depend on each other"

HYBRID_SPECS = (
    ("TASK_full", set()),
    ("TASK_minus_L20H14", {"L20H14", "L20KV7"}),
    ("TASK_minus_L21H8", {"L21H8", "L21KV4"}),
    ("TASK_L19_only", {"L20H14", "L20KV7", "L21H8", "L21KV4"}),
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def uniform_9wrong_baseline(n5: int, n6: int) -> dict[str, float]:
    """Exact expected category shares under a uniform draw from the 9 wrong digits on lookup_2assign."""
    tot = n5 + n6
    if tot == 0:
        return {k: 0.0 for k in EXCL_KEYS}
    p5, p6 = n5 / float(tot), n6 / float(tot)
    return {
        "last_stmt": round(1.0 / 9.0, 5),
        "right_after_target": round(p6 * (1.0 / 9.0), 5),
        "before_target": round(2.0 / 9.0, 5),
        "stale": round(1.0 / 9.0, 5),
        "not_in_prompt": round(p5 * (5.0 / 9.0) + p6 * (4.0 / 9.0), 5),
    }


def apply_random_digit_relabel(dist_rec: dict[str, Any]) -> dict[str, Any]:
    """Attach uniform-9-wrong-digit baseline & relabel RANDOM_DIGIT if every category is within 0.05."""
    n = int(dist_rec.get("n", 0))
    if n == 0:
        return {**dist_rec, "uniform_9wrong_baseline": None, "max_abs_diff_vs_uniform": None, "relabelled_reading": "NO_WRONG_ITEMS"}
    sb = dist_rec["split_by_n_stmts"]
    n5 = int(sb["5_stmt_last_eq_after"]["n"])
    n6 = int(sb["6_stmt_last_neq_after"]["n"])
    base = uniform_9wrong_baseline(n5, n6)
    obs = dist_rec["shares_exclusive"]
    diffs = {k: round(float(obs[k]) - base[k], 5) for k in EXCL_KEYS}
    mx = max(abs(v) for v in diffs.values())
    if mx <= 0.05:
        lbl = "RANDOM_DIGIT"
    elif float(obs["last_stmt"]) >= 0.60:
        lbl = "MOST_RECENT_CAPTURE"
    else:
        lbl = dist_rec["reading"]
    return {
        "n": n,
        "n_5stmt": n5,
        "n_6stmt": n6,
        "observed_shares": obs,
        "uniform_9wrong_baseline": base,
        "obs_minus_uniform": diffs,
        "max_abs_diff_vs_uniform": round(mx, 5),
        "original_reading": dist_rec["reading"],
        "relabelled_reading": lbl,
    }


def make_form_a2(prompt: str) -> str:
    """Replace exact final line `{name} = ` with `assert {name} == ` keeping body identical."""
    idx = prompt.rfind("\n")
    assert idx != -1, f"No newline in prompt: {prompt!r}"
    last = prompt[idx + 1 :]
    m = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s=\s$", last)
    assert m, f"Unexpected Form A ending: {last!r}"
    return prompt[: idx + 1] + f"assert {m.group(1)} == "


def mode_self_test() -> None:
    t0 = time.time()
    b = uniform_9wrong_baseline(83, 77)
    assert abs(sum(b.values()) - 1.0) < 1e-4
    assert abs(b["not_in_prompt"] - (83 * 5 + 77 * 4) / (160 * 9)) < 1e-4
    fake = {
        "n": 130,
        "reading": "LARGEST_NOT_IN_PROMPT",
        "shares_exclusive": {"last_stmt": 0.10, "right_after_target": 0.046, "before_target": 0.231, "stale": 0.123, "not_in_prompt": 0.500},
        "split_by_n_stmts": {"5_stmt_last_eq_after": {"n": 68}, "6_stmt_last_neq_after": {"n": 62}},
    }
    rl = apply_random_digit_relabel(fake)
    assert rl["relabelled_reading"] == "RANDOM_DIGIT" and rl["max_abs_diff_vs_uniform"] <= 0.05
    p = "# state update\nalpha = 1\nbeta = 2\n# final value of alpha\nalpha = "
    assert make_form_a2(p).endswith("\nassert alpha == ")
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "baseline_83_77": b,
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()

    hf_hub = Path(args.hf_hub_dir)
    delta_dir = Path(args.delta_dir)
    data_dir = Path(args.data_dir)
    v4_dir = Path(args.v4_dir)
    out_p = Path(args.out_json)

    # =========================================================================
    # ITEM 3: Exact uniform-9-wrong-digit baseline & RANDOM_DIGIT relabel (39ff290b)
    # =========================================================================
    print("==================== [ITEM 3] RANDOM_DIGIT RELABEL (from 39ff290b) ====================", flush=True)
    ddd_p = v4_dir / "exploratory_delta_dropout_and_distractor_report.json"
    ddd_rep = json.loads(ddd_p.read_text())
    item3_relabel: dict[str, Any] = {}
    for mk, mrec in ddd_rep["item3_which_distractor_by_model"].items():
        item3_relabel[mk] = {}
        for fm in ("form_A", "form_B"):
            fr = mrec[fm]
            wf_r = apply_random_digit_relabel(fr["wrong_final_restricted"])
            ll_key = "lost_late_L22_to_L28_restricted" if "lost_late_L22_to_L28_restricted" in fr else "lost_late_restricted"
            ll_r = apply_random_digit_relabel(fr[ll_key])
            item3_relabel[mk][fm] = {"wrong_final_restricted": wf_r, "lost_late_restricted": ll_r}
            if mk in ("qwen06b_untouched", "qwen06b_S2_L19_KV2_s101", "qwen06b_CONTROL_s101", "qwen17b_untouched", "qwen8b_untouched"):
                print(
                    f"  {mk:23s} {fm} | WRONG(n={wf_r['n']:3d}) maxDiff={wf_r['max_abs_diff_vs_uniform']} -> [{wf_r['relabelled_reading']}] | "
                    f"RW(n={ll_r['n']:2d}) maxDiff={ll_r['max_abs_diff_vs_uniform']} -> [{ll_r['relabelled_reading']}]",
                    flush=True,
                )

    # =========================================================================
    # INIT: Tokenizer + Fresh disjoint REWORD split (20261266) + R2 455 filter
    # =========================================================================
    snap_06 = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_Q06
    snap_17 = hf_hub / "models--Qwen--Qwen3-1.7B-Base" / "snapshots" / REV_Q17
    snap_8b = hf_hub / "models--Qwen--Qwen3-8B-Base" / "snapshots" / REV_Q8B
    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    prior_disc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    prior_conf = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    prior_set = {it["prompt"] for sp in (prior_disc, prior_conf) for f in REWORD_FAMS for fm in ("A", "B") for it in sp[f][fm]}
    rw_ds = gc_mod.generate_census_dataset(seed=SEED_REWORD, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    # Build paired A ("{name} = ") and A2 ("assert {name} == ") verifying strict disjointness
    rw_items: dict[tuple[str, str], list[dict[str, Any]]] = {}
    all_rw_prompts = []
    for fam in REWORD_FAMS:
        a_list = rw_ds[fam]["A"]
        a2_list = []
        for it in a_list:
            assert it["prompt"] not in prior_set, f"Overlap with prior split in {fam}!"
            p2 = make_form_a2(it["prompt"])
            assert p2 not in prior_set
            it2 = dict(it)
            it2["prompt"] = p2
            a2_list.append(it2)
        rw_items[(fam, "A")] = a_list
        rw_items[(fam, "A2")] = a2_list
        all_rw_prompts.extend(x["prompt"] for x in a_list)
        all_rw_prompts.extend(x["prompt"] for x in a2_list)
    assert len(set(all_rw_prompts)) == len(all_rw_prompts) == 3 * 2 * 160
    rw_sha = gc_mod.prompts_sha256(all_rw_prompts)
    roles_l2_rw = [ddd_mod.parse_lookup2_statement_roles(it["prompt"], "A", it["ans_str"], it["comp_str"]) for it in rw_items[("lookup_2assign", "A")]]
    print(f"\n[REWORD INIT] 3 fams x 2 endings x 160 = 960 unique prompts, 0 prior overlap (sha={rw_sha[:16]})", flush=True)

    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    tid_to_digit = {int(d10_tids[d]): str(d) for d in range(10)}
    all_class_tids = sorted({int(t) for t in d10_tids.tolist()})
    tid_to_cpos = {tid: i for i, tid in enumerate(all_class_tids)}

    rw_ids: list[list[int]] = []
    rw_sl: dict[tuple[str, str], tuple[int, int]] = {}
    for fam in REWORD_FAMS:
        for end in ("A", "A2"):
            s0 = len(rw_ids)
            for it in rw_items[(fam, end)]:
                rw_ids.append(tok.encode(it["prompt"], add_special_tokens=True))
            rw_sl[(fam, end)] = (s0, len(rw_ids))

    # Build exact 455 verified R2 problems (CPU before GPU load!)
    print("[R2 INIT] Rebuilding exact 455 verified R2 forced-choice items (matching c70ffde7) ...", flush=True)
    he_rows = json.loads((data_dir / "humaneval_164.json").read_text())
    mb_rows = json.loads((data_dir / "sanitized-mbpp.json").read_text())
    r2_probs, r2_meta = ob_mod.prepare_r2_r3_problems(he_rows, mb_rows, tok)
    n_p = len(r2_probs)
    assert n_p == 455, f"Expected 455 verified R2 items, got {n_p}"
    r2_fc_ids, r2_fc_tids, r2_fc_pos = [], [], []
    for cn in ob_mod.R2_CONDS:
        for pr in r2_probs:
            fc = pr["forced_choice"][cn]
            r2_fc_ids.append(fc["prefix_ids"])
            r2_fc_tids.append((fc["tid_fix"], fc["tid_bug"]))
            r2_fc_pos.append((fc["pos_fix_div"], fc["pos_bug_div"]))

    def _score_reword_model(m: Any, start_st: int, n_l: int, bs: int) -> dict[str, Any]:
        sts = list(range(start_st, n_l + 1))
        clg, ft1 = fr_mod.extract_logit_lens_states(m, rw_ids, pad_id, bs, sts, all_class_tids, want_full_vocab=True)
        out_m: dict[str, Any] = {"start_state": start_st, "end_state": n_l, "by_family": {}}
        for fam in REWORD_FAMS:
            cls_tids = np.array([int(tok.encode(cs, add_special_tokens=False)[0]) for cs in rw_items[(fam, "A")][0]["classes_str"]], dtype=np.int32)
            cls_cpos = np.array([tid_to_cpos[int(t)] for t in cls_tids], dtype=np.int64)
            f_out = {}
            for end in ("A", "A2"):
                i0, i1 = rw_sl[(fam, end)]
                its = rw_items[(fam, end)]
                ans_t = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in its], dtype=np.int32)
                comp_t = np.array([int(tok.encode(it["comp_str"], add_special_tokens=False)[0]) for it in its], dtype=np.int32)
                pk = cls_tids[np.argmax(clg[:, i0:i1, :][:, :, cls_cpos], axis=2)]
                pfv = ft1[-1, i0:i1]
                ll_rec = fr_mod.summarize_late_loss_slice(pk, ans_t, comp_t, start_state=start_st)
                rec: dict[str, Any] = {
                    "said_any_token": round(float((pfv == ans_t).mean()), 5),
                    "comp_any_token": round(float((pfv == comp_t).mean()), 5),
                    "said_restricted": ll_rec["acc_end"],
                    "start_state_lead_restricted": ll_rec["acc_start"],
                    "start_state_lead_any_token": round(float((ft1[0, i0:i1] == ans_t).mean()), 5),
                    "late_loss_restricted": ll_rec,
                }
                if fam == "compute_inc":
                    d10_cpos = np.array([tid_to_cpos[int(t)] for t in d10_tids], dtype=np.int64)
                    p10 = d10_tids[np.argmax(clg[:, i0:i1, :][:, :, d10_cpos], axis=2)]
                    rec["late_loss_10digits_incl_init1"] = fr_mod.summarize_late_loss_slice(p10, ans_t, comp_t, start_state=start_st)
                if fam == "lookup_2assign":
                    wd = ddd_mod.summarize_distractors(pk[-1], pk[-1] != ans_t, roles_l2_rw, tid_to_digit)
                    rw_d = ddd_mod.summarize_distractors(pk[-1], (pk[0] == ans_t) & (pk[-1] != ans_t), roles_l2_rw, tid_to_digit)
                    rec["distractor_wrong_relabelled"] = apply_random_digit_relabel(wd)
                    rec["distractor_rw_relabelled"] = apply_random_digit_relabel(rw_d)
                f_out[end] = rec
            out_m["by_family"][fam] = f_out
        return out_m

    # =========================================================================
    # GPU PASS 1: Qwen3-0.6B-Base (Item 4 reword + Item 5 R2 drop-out forced choice)
    # =========================================================================
    print("\n[GPU 0.6B] Loading Qwen3-0.6B-Base ...", flush=True)
    m06 = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in m06.state_dict().items()}

    reword_by_model: dict[str, Any] = {}
    fc_raw: dict[str, dict[str, np.ndarray]] = {}

    def _run_fc(tag: str) -> None:
        lf, lb, af, ab = ob_mod.capture_4head_attn_and_pair_logits(m06, r2_fc_ids, r2_fc_tids, r2_fc_pos, pad_id, batch_size=32)
        fc_raw[tag] = {"lg_fix": lf, "lg_bug": lb, "att_fix": af, "att_bug": ab}

    reword_by_model["qwen06b_untouched"] = _score_reword_model(m06, 22, 28, 64)
    _run_fc("untouched")

    for rname, dfn in [
        ("S2_L19_KV2_s101", "delta_S2_L19_KV2_s101.pt"),
        ("AIM_s101", "delta_AIM_s101.pt"),
        ("CONTROL_s101", "delta_CONTROL_s101.pt"),
        ("CONTROL_s102", "delta_CONTROL_s102.pt"),
        ("CONTROL_s103", "delta_CONTROL_s103.pt"),
    ]:
        rt_mod.apply_saved_delta(m06, base_sd, delta_dir / dfn)
        reword_by_model[f"qwen06b_{rname}"] = _score_reword_model(m06, 22, 28, 64)
        _run_fc(rname)

    for sd in (101, 102, 103):
        dd = torch.load(delta_dir / f"delta_TASK_s{sd}.pt", map_location="cpu", weights_only=False)
        for hname, zkeys in HYBRID_SPECS:
            ddd_mod.apply_masked_task_delta(m06, base_sd, dd, zkeys)
            if hname == "TASK_full":
                reword_by_model[f"qwen06b_TASK_s{sd}"] = _score_reword_model(m06, 22, 28, 64)
            _run_fc(f"{hname}_s{sd}")
            print(f"  [0.6B FC] {hname}_s{sd} done", flush=True)

    del m06, base_sd
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # GPU PASS 2 & 3: Qwen3-1.7B-Base & Qwen3-8B-Base (Item 4 reword)
    # =========================================================================
    for mtag, snap_p, st_st, nl, bs in [
        ("qwen17b_untouched", snap_17, 22, 28, 32),
        ("qwen8b_untouched", snap_8b, 28, 36, 16),
    ]:
        print(f"\n[GPU {mtag}] Loading & scoring REWORD (960 prompts) ...", flush=True)
        mm = AutoModelForCausalLM.from_pretrained(str(snap_p), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
        reword_by_model[mtag] = _score_reword_model(mm, st_st, nl, bs)
        del mm
        gc.collect()
        torch.cuda.empty_cache()

    # Aggregate 3-seed means for 0.6B TASK and CONTROL on REWORD
    reword_means: dict[str, Any] = {}
    for pref in ("TASK", "CONTROL"):
        pm: dict[str, Any] = {}
        for fam in REWORD_FAMS:
            pm[fam] = {}
            for end in ("A", "A2"):
                rs = [reword_by_model[f"qwen06b_{pref}_s{s}"]["by_family"][fam][end] for s in (101, 102, 103)]
                pm[fam][end] = {
                    "mean_said_any_token": round(float(np.mean([x["said_any_token"] for x in rs])), 5),
                    "mean_said_restricted": round(float(np.mean([x["said_restricted"] for x in rs])), 5),
                    "mean_start_lead_restricted": round(float(np.mean([x["start_state_lead_restricted"] for x in rs])), 5),
                    "mean_RW_lost_late": round(float(np.mean([x["late_loss_restricted"]["shares"]["RW_lost_late"] for x in rs])), 5),
                }
        reword_means[pref] = pm

    # Locked REWORD reading (~11:00 PT Item 4)
    q8_l2_a2 = reword_by_model["qwen8b_untouched"]["by_family"]["lookup_2assign"]["A2"]["said_any_token"]
    q8_l3_a2 = reword_by_model["qwen8b_untouched"]["by_family"]["lookup_3assign"]["A2"]["said_any_token"]
    q06_l2_a2_rw = reword_by_model["qwen06b_untouched"]["by_family"]["lookup_2assign"]["A2"]["late_loss_restricted"]["shares"]["RW_lost_late"]
    reword_reading = "ENDING_ARTEFACT" if (q8_l2_a2 >= 0.90 and q8_l3_a2 >= 0.90 and q06_l2_a2_rw < 0.15) else "NOT_ENDING"

    print("\n==================== [ITEM 4] REWORD CHECK (A: '{v} = ' vs A2: 'assert {v} == ') ====================", flush=True)
    print(f"  HEADLINE READING: [{reword_reading}] (8B A2 l2={q8_l2_a2:.3f}, l3={q8_l3_a2:.3f}; 0.6B A2 l2 RW={q06_l2_a2_rw:.3f})", flush=True)
    for fam in REWORD_FAMS:
        for mk in ("qwen06b_untouched", "qwen06b_S2_L19_KV2_s101", "qwen17b_untouched", "qwen8b_untouched"):
            ra = reword_by_model[mk]["by_family"][fam]["A"]
            rb = reword_by_model[mk]["by_family"][fam]["A2"]
            da = f" dist={ra['distractor_wrong_relabelled']['relabelled_reading']}" if fam == "lookup_2assign" else ""
            db = f" dist={rb['distractor_wrong_relabelled']['relabelled_reading']}" if fam == "lookup_2assign" else ""
            print(
                f"  {fam:15s} {mk:23s} | A: any={ra['said_any_token']:.3f} rst={ra['said_restricted']:.3f} L22={ra['start_state_lead_restricted']:.3f} RW={ra['late_loss_restricted']['shares']['RW_lost_late']:.3f}{da} "
                f"| A2: any={rb['said_any_token']:.3f} rst={rb['said_restricted']:.3f} L22={rb['start_state_lead_restricted']:.3f} RW={rb['late_loss_restricted']['shares']['RW_lost_late']:.3f}{db}",
                flush=True,
            )
        ta, tb = reword_means["TASK"][fam]["A"], reword_means["TASK"][fam]["A2"]
        ca, cb = reword_means["CONTROL"][fam]["A"], reword_means["CONTROL"][fam]["A2"]
        print(
            f"  {fam:15s} {'qwen06b_TASK_mean3':23s} | A: any={ta['mean_said_any_token']:.3f} rst={ta['mean_said_restricted']:.3f} L22={ta['mean_start_lead_restricted']:.3f} RW={ta['mean_RW_lost_late']:.3f} "
            f"| A2: any={tb['mean_said_any_token']:.3f} rst={tb['mean_said_restricted']:.3f} L22={tb['mean_start_lead_restricted']:.3f} RW={tb['mean_RW_lost_late']:.3f}",
            flush=True,
        )
        print(
            f"  {fam:15s} {'qwen06b_CTRL_mean3':23s} | A: any={ca['mean_said_any_token']:.3f} rst={ca['mean_said_restricted']:.3f} L22={ca['mean_start_lead_restricted']:.3f} RW={ca['mean_RW_lost_late']:.3f} "
            f"| A2: any={cb['mean_said_any_token']:.3f} rst={cb['mean_said_restricted']:.3f} L22={cb['mean_start_lead_restricted']:.3f} RW={cb['mean_RW_lost_late']:.3f}",
            flush=True,
        )

    # =========================================================================
    # ITEM 5: DROP-OUT ON TWO DRAFTS (forced choice, diagnostic, OPEN-BOOK ONLY)
    # =========================================================================
    groups_5 = {
        "untouched": ["untouched"],
        "S2_L19_KV2_s101": ["S2_L19_KV2_s101"],
        "AIM_s101": ["AIM_s101"],
        "CONTROL_3s": ["CONTROL_s101", "CONTROL_s102", "CONTROL_s103"],
        "TASK_full_3s": ["TASK_full_s101", "TASK_full_s102", "TASK_full_s103"],
        "TASK_minus_L20H14_3s": ["TASK_minus_L20H14_s101", "TASK_minus_L20H14_s102", "TASK_minus_L20H14_s103"],
        "TASK_minus_L21H8_3s": ["TASK_minus_L21H8_s101", "TASK_minus_L21H8_s102", "TASK_minus_L21H8_s103"],
        "TASK_L19_only_3s": ["TASK_L19_only_s101", "TASK_L19_only_s102", "TASK_L19_only_s103"],
    }

    def _cond_vecs(arm_list: list[str], ci: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s, e = ci * n_p, (ci + 1) * n_p
        ok = sum((fc_raw[a]["lg_fix"][s:e] > fc_raw[a]["lg_bug"][s:e]).astype(np.float64) for a in arm_list) / float(len(arm_list))
        mg = sum((fc_raw[a]["lg_fix"][s:e] - fc_raw[a]["lg_bug"][s:e]).astype(np.float64) for a in arm_list) / float(len(arm_list))
        af = sum(fc_raw[a]["att_fix"][s:e].mean(axis=1).astype(np.float64) for a in arm_list) / float(len(arm_list))
        ab = sum(fc_raw[a]["att_bug"][s:e].mean(axis=1).astype(np.float64) for a in arm_list) / float(len(arm_list))
        return ok, mg, af, ab

    item5_by_cond: dict[str, Any] = {}
    for ci, cn in enumerate(ob_mod.R2_CONDS):
        u_ok, u_mg, _, _ = _cond_vecs(["untouched"], ci)
        rec_c = {}
        for gname, alist in groups_5.items():
            ok, mg, af, ab = _cond_vecs(alist, ci)
            rec_c[gname] = {
                "note": DIAG_LABEL,
                "outrank_acc": round(float(ok.mean()), 5),
                "outrank_minus_unt": ob_mod.paired_cluster_boot_ci(ok - u_ok, n_boot=N_BOOT, seed=SEED_BOOT + ci * 20),
                "margin_mean": round(float(mg.mean()), 5),
                "margin_minus_unt": ob_mod.paired_cluster_boot_ci(mg - u_mg, n_boot=N_BOOT, seed=SEED_BOOT + ci * 20 + 1),
                "attn4_on_fix": round(float(af.mean()), 5),
                "attn4_on_bug": round(float(ab.mean()), 5),
                "per_seed_outrank": [round(float((fc_raw[a]["lg_fix"][ci*n_p:(ci+1)*n_p] > fc_raw[a]["lg_bug"][ci*n_p:(ci+1)*n_p]).mean()), 5) for a in alist],
            }
        item5_by_cond[cn] = rec_c

    # Unlabelled ORDER (2nd - 1st) across all groups!
    def _ord_vec_g(alist: list[str]) -> np.ndarray:
        def _one(a: str) -> np.ndarray:
            s2 = (fc_raw[a]["lg_fix"][2*n_p:3*n_p] > fc_raw[a]["lg_bug"][2*n_p:3*n_p]).astype(np.float64)
            s3 = (fc_raw[a]["lg_bug"][3*n_p:4*n_p] > fc_raw[a]["lg_fix"][3*n_p:4*n_p]).astype(np.float64)
            return 0.5 * ((2.0 * s2 - 1.0) + (2.0 * s3 - 1.0))
        return sum(_one(a) for a in alist) / float(len(alist))

    u_ord = _ord_vec_g(["untouched"])
    item5_order: dict[str, Any] = {}
    for gname, alist in groups_5.items():
        ov = _ord_vec_g(alist)
        du = ob_mod.paired_cluster_boot_ci(ov - u_ord, n_boot=N_BOOT, seed=SEED_BOOT + 200)
        item5_order[gname] = {
            "note": DIAG_LABEL,
            "second_minus_first": round(float(ov.mean()), 5),
            "minus_untouched": du,
            "reading": ob_mod.decide_order_reading(du) if gname != "untouched" else "REFERENCE",
        }

    print("\n==================== [ITEM 5] DROP-OUT ON TWO DRAFTS (OPEN-BOOK ONLY; diagnostic) ====================", flush=True)
    for gname in groups_5:
        lbf = item5_by_cond["labelled_buggy_first"][gname]["outrank_acc"]
        lff = item5_by_cond["labelled_fixed_first"][gname]
        ubf = item5_by_cond["unlabelled_buggy_first"][gname]["outrank_acc"]
        uff = item5_by_cond["unlabelled_fixed_first"][gname]["outrank_acc"]
        od = item5_order[gname]
        print(
            f"  {gname:22s} | lbf={lbf:.4f} lff={lff['outrank_acc']:.4f} (dUnt={lff['outrank_minus_unt']['mean']:+.4f} {lff['outrank_minus_unt']['ci975']}) "
            f"| ubf={ubf:.4f} uff={uff:.4f} | ORDER(2nd-1st)={od['second_minus_first']:+.4f} (dUnt={od['minus_untouched']['mean']:+.4f} {od['minus_untouched']['ci975']}) [{od['reading']}]",
            flush=True,
        )

    rep = {
        "status": "OK",
        "open_book_disclaimer": "Item 5 scores are OPEN-BOOK FORCED-CHOICE ONLY — NEVER reported as standard HumanEval/MBPP results.",
        "diagnostic_label_item5": DIAG_LABEL,
        "authority_ref": "AUTHOR'S NOTE 2026-12-06 ~11:00 PT, Items 3 (RANDOM_DIGIT), 4 (REWORD CHECK), 5 (DROP-OUT ON TWO DRAFTS)",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "ref_ddd_report_sha256": sha256_file(ddd_p),
        "item3_random_digit_relabel_39ff290b": item3_relabel,
        "item4_reword_check": {
            "seed": SEED_REWORD,
            "n_per_family": 160,
            "prompts_sha256": rw_sha,
            "headline_reading": reword_reading,
            "qwen8b_A2_lookup2_any": q8_l2_a2,
            "qwen8b_A2_lookup3_any": q8_l3_a2,
            "qwen06b_A2_lookup2_RW_share": q06_l2_a2_rw,
            "qwen06b_3seed_means": reword_means,
            "by_model": reword_by_model,
        },
        "item5_dropout_on_two_drafts_forced_choice": {
            "n_problems": n_p,
            "r2_filter_meta": r2_meta,
            "registered_prediction": "the second-draft preference needs L20H14 or L21H8 (S2 shows none).",
            "by_cond": item5_by_cond,
            "unlabelled_ORDER_second_minus_first": item5_order,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={sha256_file(out_p)[:12]}) in {rep['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--delta-dir", default="")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--v4-dir", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        for k in ("hf_hub_dir", "delta_dir", "data_dir", "v4_dir", "out_json"):
            assert getattr(args, k), f"Missing --{k.replace('_','-')}"
        mode_run(args)


if __name__ == "__main__":
    main()
