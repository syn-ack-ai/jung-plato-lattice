#!/usr/bin/env python3
"""
Exploratory GPU Forward-Only Study — AUTHOR'S NOTE 2026-12-06 ~10:20 PT, Items 2 & 3:
  - Item 2: DELTA DROP-OUT (zero training, forward-only preview of BOUNDARY):
      From the saved 3-seed TASK deltas (s101, s102, s103), build 3 hybrids by zeroing disjoint rows:
        * TASK_minus_L20H14: zero dq['L20H14'] & dk['L20KV7']
        * TASK_minus_L21H8:  zero dq['L21H8']  & dk['L21KV4']
        * TASK_L19_only:     zero dq['L20H14'], dk['L20KV7'], dq['L21H8'], dk['L21KV4'] (keep L19H4, L19H5, L19KV2)
      Also include reference rows: untouched, full TASK x3, S2_L19_KV2_s101, AIM_s101, CONTROL x3.
      Score on census_conf (20261248) per form (A, B, pooled) using exact chunked fp32 lm_head:
        state-L22 accuracy, final (state-L28) accuracy, and lost-late share (RW) for:
        lookup_2assign, instruction_override, compute_inc (+ 10-digit restricted), var_shadowing
        (plus pronoun_reference & dict_lookup as bonus context).
      MANDATORY LABEL: "diagnostic; jointly trained rows may depend on each other".
      Registered predictions (~10:20 PT): with both heads dropped (TASK_L19_only),
        lookup_2assign Form A lost-late >= 0.20, compute_inc Form A state-L22 >= 0.51,
        and var_shadowing stays < 0.05 in every hybrid.

  - Item 3: WHICH DISTRACTOR (forward-only, census_conf 20261248 lookup_2assign Form A & Form B):
      Classify EVERY wrong final answer (and separately every lost-late RW item!) by where the digit
      comes from in the prompt:
        * last_stmt (and explicitly separate 5-stmt overlap where d3 is BOTH last_stmt & right_after_target!)
        * right_after_target
        * before_target
        * stale
        * not_in_prompt (split into other_digit_not_in_prompt vs non_digit_token for full-vocab)
      Models (loaded ONE at a time, bf16, TF32 OFF, offline):
        untouched Qwen3-0.6B-Base, S2_L19_KV2_s101, CONTROL s101-s103, untouched Qwen3-1.7B-Base, untouched Qwen3-8B-Base.
      Reading: MOST_RECENT_CAPTURE if >= 60% of wrong answers equal the last statement's value;
      else report the largest source.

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

import run_exploratory_first_readable_and_late_loss_cuda as fr_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
REV_Q17 = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
REV_Q8B = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
EXPECTED_CONF_SHA = "07c3add06e68ab54"

DIAG_LABEL = "diagnostic; jointly trained rows may depend on each other"
DROP_FAMS = ("lookup_2assign", "instruction_override", "compute_inc", "var_shadowing", "pronoun_reference", "dict_lookup")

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


def parse_lookup2_statement_roles(prompt: str, form: str, ans_str: str, stale_str: str) -> dict[str, Any]:
    """Parse exact pairwise-distinct digit roles in census lookup_2assign Form A or B."""
    stmts: list[tuple[str, str]] = []
    for ln in prompt.splitlines():
        if form == "A":
            m = re.match(r"^([a-z]+)\s*=\s*([0-9])$", ln.strip())
        else:
            m = re.match(r"^SET\s+([a-z]+)\s*=\s*([0-9])$", ln.strip())
        if m:
            stmts.append((m.group(1), m.group(2)))
    assert len(stmts) in (5, 6), f"Unexpected lookup_2assign stmt count {len(stmts)}"
    vals = [v for _, v in stmts]
    assert len(set(vals)) == len(vals), f"Non-distinct statement digits: {vals}"
    t_idx = vals.index(ans_str)
    s_idx = vals.index(stale_str)
    assert s_idx < t_idx < len(stmts) - 1
    last_val = vals[-1]
    after_val = vals[t_idx + 1]
    before_vals = {vals[i] for i in range(t_idx) if i != s_idx}
    return {
        "n_stmts": len(stmts),
        "ans": ans_str,
        "stale": stale_str,
        "last_stmt": last_val,
        "right_after_target": after_val,
        "last_equals_after": bool(last_val == after_val),
        "before_target": sorted(before_vals),
        "all_in_prompt": sorted(vals),
    }


def classify_distractor_digit(pred_str: str | None, roles: dict[str, Any], is_digit: bool) -> dict[str, str]:
    """
    Classify a WRONG prediction under:
      - exclusive_last_first: last_stmt > right_after_target > before_target > stale > not_in_prompt
      - fine_disjoint: separates `both_last_and_right_after` (5-stmt items) from pure `last_stmt_only` & `right_after_only`!
    """
    if not is_digit or pred_str is None:
        return {"exclusive": "not_in_prompt", "fine": "not_in_prompt_non_digit"}
    if pred_str == roles["stale"]:
        return {"exclusive": "stale", "fine": "stale"}
    if pred_str in roles["before_target"]:
        return {"exclusive": "before_target", "fine": "before_target"}
    is_last = (pred_str == roles["last_stmt"])
    is_after = (pred_str == roles["right_after_target"])
    if is_last and is_after:
        return {"exclusive": "last_stmt", "fine": "both_last_and_right_after"}
    if is_last:
        return {"exclusive": "last_stmt", "fine": "last_stmt_only"}
    if is_after:
        return {"exclusive": "right_after_target", "fine": "right_after_only"}
    assert pred_str != roles["ans"], "Called on correct answer!"
    return {"exclusive": "not_in_prompt", "fine": "not_in_prompt_other_digit"}


def summarize_distractors(
    pred_tids: np.ndarray,
    mask: np.ndarray,
    roles_list: list[dict[str, Any]],
    tid_to_digit: dict[int, str],
) -> dict[str, Any]:
    """Summarize distractor sources over items where `mask` is True (all wrong or lost-late RW)."""
    idxs = np.where(mask)[0].tolist()
    n = len(idxs)
    excl_keys = ("last_stmt", "right_after_target", "before_target", "stale", "not_in_prompt")
    fine_keys = ("last_stmt_only", "both_last_and_right_after", "right_after_only", "before_target", "stale", "not_in_prompt_other_digit", "not_in_prompt_non_digit")
    ec = {k: 0 for k in excl_keys}
    fc = {k: 0 for k in fine_keys}
    by_nstmt = {5: {k: 0 for k in excl_keys}, 6: {k: 0 for k in excl_keys}}
    n_by_st = {5: 0, 6: 0}
    for i in idxs:
        t = int(pred_tids[i])
        d_s = tid_to_digit.get(t)
        r = roles_list[i]
        c = classify_distractor_digit(d_s, r, is_digit=(d_s is not None))
        ec[c["exclusive"]] += 1
        fc[c["fine"]] += 1
        ns = r["n_stmts"]
        by_nstmt[ns][c["exclusive"]] += 1
        n_by_st[ns] += 1
    if n == 0:
        return {"n": 0, "reading": "NO_WRONG_ITEMS", "largest_source": None, "last_stmt_share": 0.0, "counts_exclusive": ec, "shares_exclusive": {k: 0.0 for k in excl_keys}}
    es = {k: round(ec[k] / float(n), 5) for k in excl_keys}
    fs = {k: round(fc[k] / float(n), 5) for k in fine_keys}
    largest = max(excl_keys, key=lambda k: ec[k])
    reading = "MOST_RECENT_CAPTURE" if es["last_stmt"] >= 0.60 else f"LARGEST_{largest.upper()}"
    return {
        "n": n,
        "reading": reading,
        "largest_source": largest,
        "last_stmt_share": es["last_stmt"],
        "counts_exclusive": ec,
        "shares_exclusive": es,
        "counts_fine": fc,
        "shares_fine": fs,
        "split_by_n_stmts": {
            "5_stmt_last_eq_after": {"n": n_by_st[5], "counts": by_nstmt[5], "shares": {k: round(by_nstmt[5][k] / max(1, n_by_st[5]), 5) for k in excl_keys}},
            "6_stmt_last_neq_after": {"n": n_by_st[6], "counts": by_nstmt[6], "shares": {k: round(by_nstmt[6][k] / max(1, n_by_st[6]), 5) for k in excl_keys}},
        },
    }


def apply_masked_task_delta(
    model: Any, base_sd_cpu: dict[str, Any], delta_dict: dict[str, Any], zero_keys: set[str]
) -> dict[str, float]:
    """Load base weights, apply TASK dq_fp32/dk_fp32 EXCEPT keys in `zero_keys` (verified exact 0.0!)."""
    import torch

    model.load_state_dict(base_sd_cpu, strict=True)
    hd = int(model.config.head_dim)
    kept_l2 = 0.0
    dropped_l2 = 0.0
    with torch.no_grad():
        for hkey, dq in delta_dict["dq_fp32"].items():
            m = re.match(r"^L(\d+)H(\d+)$", hkey)
            assert m, hkey
            li, hi = int(m.group(1)), int(m.group(2))
            if hkey in zero_keys:
                dropped_l2 += float(dq.float().pow(2).sum().item())
                continue
            kept_l2 += float(dq.float().pow(2).sum().item())
            w = model.model.layers[li].self_attn.q_proj.weight
            r0, r1 = hi * hd, (hi + 1) * hd
            w[r0:r1].copy_((w[r0:r1].float() + dq.to(w.device, dtype=torch.float32)).to(w.dtype))
        for kkey, dk in delta_dict["dk_fp32"].items():
            m = re.match(r"^L(\d+)KV(\d+)$", kkey)
            assert m, kkey
            li, kvi = int(m.group(1)), int(m.group(2))
            if kkey in zero_keys:
                dropped_l2 += float(dk.float().pow(2).sum().item())
                continue
            kept_l2 += float(dk.float().pow(2).sum().item())
            w = model.model.layers[li].self_attn.k_proj.weight
            r0, r1 = kvi * hd, (kvi + 1) * hd
            w[r0:r1].copy_((w[r0:r1].float() + dk.to(w.device, dtype=torch.float32)).to(w.dtype))
    return {"kept_delta_l2": round(kept_l2 ** 0.5, 5), "dropped_delta_l2": round(dropped_l2 ** 0.5, 5)}


def mode_self_test() -> None:
    t0 = time.time()
    p6 = "# state update\nalpha = 1\nbeta = 2\ngamma = 3\nalpha = 4\ndelta = 5\nbeta = 6\n# final value of alpha\nalpha = "
    r6 = parse_lookup2_statement_roles(p6, "A", "4", "1")
    assert r6["n_stmts"] == 6 and r6["last_stmt"] == "6" and r6["right_after_target"] == "5" and not r6["last_equals_after"]
    assert classify_distractor_digit("6", r6, True)["fine"] == "last_stmt_only"
    assert classify_distractor_digit("5", r6, True)["fine"] == "right_after_only"
    assert classify_distractor_digit("2", r6, True)["fine"] == "before_target"
    assert classify_distractor_digit("1", r6, True)["fine"] == "stale"
    assert classify_distractor_digit("9", r6, True)["fine"] == "not_in_prompt_other_digit"

    p5 = "LOG START\nSET beta = 2\nSET alpha = 1\nSET gamma = 3\nSET alpha = 4\nSET delta = 5\nQUERY alpha -> "
    r5 = parse_lookup2_statement_roles(p5, "B", "4", "1")
    assert r5["n_stmts"] == 5 and r5["last_equals_after"] and r5["last_stmt"] == "5"
    assert classify_distractor_digit("5", r5, True) == {"exclusive": "last_stmt", "fine": "both_last_and_right_after"}

    print(json.dumps({
        "status": "SELF_TEST_PASS",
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
    out_p = Path(args.out_json)

    snap_06 = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_Q06
    snap_17 = hf_hub / "models--Qwen--Qwen3-1.7B-Base" / "snapshots" / REV_Q17
    snap_8b = hf_hub / "models--Qwen--Qwen3-8B-Base" / "snapshots" / REV_Q8B
    for sp in (snap_06, snap_17, snap_8b):
        assert sp.is_dir(), f"Missing {sp}"

    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    sha_c = gc_mod.prompts_sha256([it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in cc[f][fm]])
    assert sha_c.startswith(EXPECTED_CONF_SHA)
    print(f"[SHA OK] census_conf={sha_c[:16]}", flush=True)

    # Parse lookup_2assign exact roles for Form A & Form B
    roles_l2 = {
        fm: [parse_lookup2_statement_roles(it["prompt"], fm, it["ans_str"], it["comp_str"]) for it in cc["lookup_2assign"][fm]]
        for fm in ("A", "B")
    }
    print(
        f"  lookup_2assign n_stmts counts: A(5={sum(r['n_stmts']==5 for r in roles_l2['A'])}, 6={sum(r['n_stmts']==6 for r in roles_l2['A'])}) "
        f"B(5={sum(r['n_stmts']==5 for r in roles_l2['B'])}, 6={sum(r['n_stmts']==6 for r in roles_l2['B'])})",
        flush=True,
    )

    all_cls_strs = set(gc_mod.DIGITS_10)
    for fam in DROP_FAMS:
        all_cls_strs.update(cc[fam]["A"][0]["classes_str"])
    all_class_tids = sorted({int(tok.encode(cs, add_special_tokens=False)[0]) for cs in all_cls_strs})
    tid_to_cpos = {tid: i for i, tid in enumerate(all_class_tids)}
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    d10_cpos = np.array([tid_to_cpos[int(t)] for t in d10_tids], dtype=np.int64)
    tid_to_digit = {int(tok.encode(str(d), add_special_tokens=False)[0]): str(d) for d in range(10)}

    ids_6: list[list[int]] = []
    sl_6: dict[tuple[str, str], tuple[int, int]] = {}
    for fam in DROP_FAMS:
        for fm in ("A", "B"):
            s0 = len(ids_6)
            for it in cc[fam][fm]:
                ids_6.append(tok.encode(it["prompt"], add_special_tokens=True))
            sl_6[(fam, fm)] = (s0, len(ids_6))

    # =========================================================================
    # Qwen3-0.6B-Base: Item 2 (DELTA DROP-OUT) + Item 3 (0.6B arms)
    # =========================================================================
    print("\n[GPU 0.6B] Loading Qwen3-0.6B-Base ...", flush=True)
    m06 = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in m06.state_dict().items()}
    st_22_28 = list(range(22, 29))

    def _score_06_arm(label: str, need_full_l28: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
        clg, ft1 = fr_mod.extract_logit_lens_states(m06, ids_6, pad_id, 64, st_22_28, all_class_tids, want_full_vocab=need_full_l28)
        fam_res = {}
        for fam in DROP_FAMS:
            cls_tids = np.array([int(tok.encode(cs, add_special_tokens=False)[0]) for cs in cc[fam]["A"][0]["classes_str"]], dtype=np.int32)
            cls_cpos = np.array([tid_to_cpos[int(t)] for t in cls_tids], dtype=np.int64)
            a0, a1 = sl_6[(fam, "A")]; b0, b1 = sl_6[(fam, "B")]
            fr = {}
            for tag, idxs_l, items_l in [
                ("form_A", list(range(a0, a1)), cc[fam]["A"]),
                ("form_B", list(range(b0, b1)), cc[fam]["B"]),
                ("pooled", list(range(a0, a1)) + list(range(b0, b1)), cc[fam]["A"] + cc[fam]["B"]),
            ]:
                ia = np.array(idxs_l, dtype=np.int64)
                ans_t = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in items_l], dtype=np.int32)
                comp_t = np.array([int(tok.encode(it["comp_str"], add_special_tokens=False)[0]) for it in items_l], dtype=np.int32)
                pk = cls_tids[np.argmax(clg[:, ia, :][:, :, cls_cpos], axis=2)]
                rec = fr_mod.summarize_late_loss_slice(pk, ans_t, comp_t, start_state=22)
                rec["note"] = DIAG_LABEL
                if ft1 is not None:
                    rec["final_fullvocab_acc"] = round(float((ft1[-1, ia] == ans_t).mean()), 5)
                if fam == "compute_inc":
                    p10 = d10_tids[np.argmax(clg[:, ia, :][:, :, d10_cpos], axis=2)]
                    rec["restricted_10digits_incl_init1"] = fr_mod.summarize_late_loss_slice(p10, ans_t, comp_t, start_state=22)
                fr[tag] = rec
            fam_res[fam] = fr

        # Distractor analysis on lookup_2assign Form A & Form B
        dist_res = {}
        for fm in ("A", "B"):
            i0, i1 = sl_6[("lookup_2assign", fm)]
            items_l = cc["lookup_2assign"][fm]
            ans_t = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in items_l], dtype=np.int32)
            p_k = d10_tids[np.argmax(clg[:, i0:i1, :][:, :, d10_cpos], axis=2)]  # [7, 160]
            wrong_k = (p_k[-1] != ans_t)
            rw_k = (p_k[0] == ans_t) & (p_k[-1] != ans_t)
            dr = {
                "n_items": len(items_l),
                "acc_L22_restricted": round(float((p_k[0] == ans_t).mean()), 5),
                "acc_L28_restricted": round(float((p_k[-1] == ans_t).mean()), 5),
                "wrong_final_restricted": summarize_distractors(p_k[-1], wrong_k, roles_l2[fm], tid_to_digit),
                "lost_late_L22_to_L28_restricted": summarize_distractors(p_k[-1], rw_k, roles_l2[fm], tid_to_digit),
            }
            if ft1 is not None:
                pfv = ft1[-1, i0:i1]
                dr["acc_L28_fullvocab"] = round(float((pfv == ans_t).mean()), 5)
                dr["wrong_final_fullvocab"] = summarize_distractors(pfv, pfv != ans_t, roles_l2[fm], tid_to_digit)
            dist_res[f"form_{fm}"] = dr
        return fam_res, dist_res

    dropout_per_arm: dict[str, Any] = {}
    distractor_by_model: dict[str, Any] = {}

    # References: untouched, S2, AIM, CONTROL x3
    fr_u, dr_u = _score_06_arm("untouched", need_full_l28=True)
    dropout_per_arm["untouched"] = {"families": fr_u}
    distractor_by_model["qwen06b_untouched"] = dr_u

    for ref_name, dfn, want_dist in [
        ("S2_L19_KV2_s101", "delta_S2_L19_KV2_s101.pt", True),
        ("AIM_s101", "delta_AIM_s101.pt", False),
        ("CONTROL_s101", "delta_CONTROL_s101.pt", True),
        ("CONTROL_s102", "delta_CONTROL_s102.pt", True),
        ("CONTROL_s103", "delta_CONTROL_s103.pt", True),
    ]:
        rt_mod.apply_saved_delta(m06, base_sd, delta_dir / dfn)
        fr_r, dr_r = _score_06_arm(ref_name, need_full_l28=want_dist)
        dropout_per_arm[ref_name] = {"families": fr_r}
        if want_dist:
            distractor_by_model[f"qwen06b_{ref_name}"] = dr_r

    # Parity check: apply_masked_task_delta(zero_keys=set()) vs rt_mod.apply_saved_delta == exact 0.0!
    d101 = torch.load(delta_dir / "delta_TASK_s101.pt", map_location="cpu", weights_only=False)
    rt_mod.apply_saved_delta(m06, base_sd, delta_dir / "delta_TASK_s101.pt")
    ref_q19 = m06.model.layers[19].self_attn.q_proj.weight.detach().clone()
    apply_masked_task_delta(m06, base_sd, d101, set())
    assert float((m06.model.layers[19].self_attn.q_proj.weight - ref_q19).abs().max().item()) == 0.0, "Masked delta parity failed!"
    del ref_q19

    # 3 seeds x 4 hybrid configs (TASK_full, TASK_minus_L20H14, TASK_minus_L21H8, TASK_L19_only)
    for sd in (101, 102, 103):
        dd = torch.load(delta_dir / f"delta_TASK_s{sd}.pt", map_location="cpu", weights_only=False)
        for hname, zkeys in HYBRID_SPECS:
            norms = apply_masked_task_delta(m06, base_sd, dd, zkeys)
            fr_h, _ = _score_06_arm(f"{hname}_s{sd}", need_full_l28=True)
            dropout_per_arm[f"{hname}_s{sd}"] = {"zeroed_keys": sorted(zkeys), "norms": norms, "note": DIAG_LABEL, "families": fr_h}

    # 3-seed means per hybrid + CONTROL
    dropout_means: dict[str, Any] = {}
    for prefix in ("TASK_full", "TASK_minus_L20H14", "TASK_minus_L21H8", "TASK_L19_only", "CONTROL"):
        pm: dict[str, Any] = {"note": DIAG_LABEL}
        for fam in DROP_FAMS:
            pm[fam] = {}
            for tag in ("form_A", "form_B", "pooled"):
                recs = [dropout_per_arm[f"{prefix}_s{sd}"]["families"][fam][tag] for sd in (101, 102, 103)]
                entry = {
                    "mean_acc_L22": round(float(np.mean([r["acc_start"] for r in recs])), 5),
                    "mean_acc_L28": round(float(np.mean([r["acc_end"] for r in recs])), 5),
                    "mean_acc_L28_fullvocab": round(float(np.mean([r["final_fullvocab_acc"] for r in recs])), 5),
                    "mean_RW_lost_late": round(float(np.mean([r["shares"]["RW_lost_late"] for r in recs])), 5),
                    "mean_WR_rescued_late": round(float(np.mean([r["shares"]["WR_rescued_late"] for r in recs])), 5),
                    "per_seed_acc_L22": [r["acc_start"] for r in recs],
                    "per_seed_acc_L28": [r["acc_end"] for r in recs],
                    "per_seed_RW": [r["shares"]["RW_lost_late"] for r in recs],
                }
                if fam == "compute_inc":
                    r10 = [r["restricted_10digits_incl_init1"] for r in recs]
                    entry["mean_10d_acc_L22"] = round(float(np.mean([x["acc_start"] for x in r10])), 5)
                    entry["mean_10d_acc_L28"] = round(float(np.mean([x["acc_end"] for x in r10])), 5)
                    entry["mean_10d_RW"] = round(float(np.mean([x["shares"]["RW_lost_late"] for x in r10])), 5)
                pm[fam][tag] = entry
        dropout_means[prefix] = pm

    del m06, base_sd
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # Qwen3-1.7B-Base & Qwen3-8B-Base: Item 3 (WHICH DISTRACTOR on lookup_2assign)
    # =========================================================================
    ids_l2 = [tok.encode(it["prompt"], add_special_tokens=True) for it in cc["lookup_2assign"]["A"] + cc["lookup_2assign"]["B"]]
    for mtag, snap_p, bs_m, start_st_hint in [
        ("qwen17b_untouched", snap_17, 32, 22),  # 28L: 22/28=0.786
        ("qwen8b_untouched", snap_8b, 16, 28),   # 36L: 28/36=0.778
    ]:
        print(f"\n[GPU {mtag}] Loading & scoring lookup_2assign (N=320) ...", flush=True)
        mm = AutoModelForCausalLM.from_pretrained(str(snap_p), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
        n_l = len(mm.model.layers)
        sts = list(range(start_st_hint, n_l + 1))
        clg_m, ft1_m = fr_mod.extract_logit_lens_states(mm, ids_l2, pad_id, bs_m, sts, all_class_tids, want_full_vocab=True)
        dr_m = {"start_state_used": start_st_hint, "end_state": n_l}
        for fi_s, fm in enumerate(("A", "B")):
            i0, i1 = fi_s * 160, (fi_s + 1) * 160
            items_l = cc["lookup_2assign"][fm]
            ans_t = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in items_l], dtype=np.int32)
            pk = d10_tids[np.argmax(clg_m[:, i0:i1, :][:, :, d10_cpos], axis=2)]
            pfv = ft1_m[-1, i0:i1]
            dr_m[f"form_{fm}"] = {
                "n_items": len(items_l),
                "acc_start_restricted": round(float((pk[0] == ans_t).mean()), 5),
                "acc_final_restricted": round(float((pk[-1] == ans_t).mean()), 5),
                "acc_final_fullvocab": round(float((pfv == ans_t).mean()), 5),
                "wrong_final_restricted": summarize_distractors(pk[-1], pk[-1] != ans_t, roles_l2[fm], tid_to_digit),
                "wrong_final_fullvocab": summarize_distractors(pfv, pfv != ans_t, roles_l2[fm], tid_to_digit),
                "lost_late_restricted": summarize_distractors(pk[-1], (pk[0] == ans_t) & (pk[-1] != ans_t), roles_l2[fm], tid_to_digit),
            }
        distractor_by_model[mtag] = dr_m
        del mm
        gc.collect()
        torch.cuda.empty_cache()

    # Print crisp summaries!
    print("\n==================== ITEM 2: DELTA DROP-OUT (diagnostic; jointly trained rows may depend on each other) ====================", flush=True)
    for fam in ("lookup_2assign", "instruction_override", "compute_inc", "var_shadowing", "pronoun_reference"):
        for tag in ("form_A", "form_B"):
            u = dropout_per_arm["untouched"]["families"][fam][tag]
            s2 = dropout_per_arm["S2_L19_KV2_s101"]["families"][fam][tag]
            tf = dropout_means["TASK_full"][fam][tag]
            m20 = dropout_means["TASK_minus_L20H14"][fam][tag]
            m21 = dropout_means["TASK_minus_L21H8"][fam][tag]
            l19 = dropout_means["TASK_L19_only"][fam][tag]
            print(
                f"  {fam:20s} {tag} | "
                f"UNT {u['acc_start']:.3f}->{u['acc_end']:.3f}(RW={u['shares']['RW_lost_late']:.3f}) | "
                f"S2 {s2['acc_start']:.3f}->{s2['acc_end']:.3f}(RW={s2['shares']['RW_lost_late']:.3f}) | "
                f"TASK {tf['mean_acc_L22']:.3f}->{tf['mean_acc_L28']:.3f}(RW={tf['mean_RW_lost_late']:.3f}) | "
                f"-L20 {m20['mean_acc_L22']:.3f}->{m20['mean_acc_L28']:.3f}(RW={m20['mean_RW_lost_late']:.3f}) | "
                f"-L21 {m21['mean_acc_L22']:.3f}->{m21['mean_acc_L28']:.3f}(RW={m21['mean_RW_lost_late']:.3f}) | "
                f"L19 {l19['mean_acc_L22']:.3f}->{l19['mean_acc_L28']:.3f}(RW={l19['mean_RW_lost_late']:.3f})",
                flush=True,
            )

    print("\n==================== ITEM 3: WHICH DISTRACTOR (lookup_2assign, census_conf) ====================", flush=True)
    for mk in ("qwen06b_untouched", "qwen06b_S2_L19_KV2_s101", "qwen06b_CONTROL_s101", "qwen17b_untouched", "qwen8b_untouched"):
        for fm in ("form_A", "form_B"):
            d = distractor_by_model[mk][fm]
            wf = d["wrong_final_restricted"]
            ll = d["lost_late_L22_to_L28_restricted"] if "lost_late_L22_to_L28_restricted" in d else d["lost_late_restricted"]
            print(
                f"  {mk:23s} {fm} | acc={d.get('acc_L28_restricted', d.get('acc_final_restricted')):.3f} | "
                f"WRONG(n={wf['n']:3d}): {wf['shares_exclusive']} [{wf['reading']}] | "
                f"RW(n={ll['n']:2d}): {ll['shares_exclusive'] if ll['n']>0 else '{}'}",
                flush=True,
            )

    pred_chk = {
        "text": "TASK_L19_only: lookup_2assign Form A RW >= 0.20, compute_inc Form A state-L22 >= 0.51; var_shadowing < 0.05 in every hybrid.",
        "note": DIAG_LABEL,
        "L19_only_lookup2_A_RW_mean3": dropout_means["TASK_L19_only"]["lookup_2assign"]["form_A"]["mean_RW_lost_late"],
        "L19_only_lookup2_A_RW_ge_020": bool(dropout_means["TASK_L19_only"]["lookup_2assign"]["form_A"]["mean_RW_lost_late"] >= 0.20),
        "L19_only_compute_inc_A_L22_mean3": dropout_means["TASK_L19_only"]["compute_inc"]["form_A"]["mean_acc_L22"],
        "L19_only_compute_inc_A_L22_ge_051": bool(dropout_means["TASK_L19_only"]["compute_inc"]["form_A"]["mean_acc_L22"] >= 0.51),
        "var_shadowing_pooled_L28_by_hybrid": {
            hn: dropout_means[hn]["var_shadowing"]["pooled"]["mean_acc_L28"]
            for hn in ("TASK_full", "TASK_minus_L20H14", "TASK_minus_L21H8", "TASK_L19_only")
        },
        "all_hybrids_var_shadowing_lt_005": all(
            dropout_means[hn]["var_shadowing"]["pooled"]["mean_acc_L28"] < 0.05
            for hn in ("TASK_minus_L20H14", "TASK_minus_L21H8", "TASK_L19_only")
        ),
    }

    rep = {
        "status": "OK",
        "authority_ref": "AUTHOR'S NOTE 2026-12-06 ~10:20 PT, Items 2 (DELTA DROP-OUT) & 3 (WHICH DISTRACTOR)",
        "zero_text_stored": True,
        "diagnostic_label_item2": DIAG_LABEL,
        "script_sha256": sha256_file(Path(__file__)),
        "census_conf_sha256": sha_c,
        "dtype": "bfloat16",
        "lm_head_precision": "exact_chunked_fp32",
        "tf32_enabled": False,
        "qwen06b_gqa_disjoint_kv_groups": {"L19H4_L19H5": "L19KV2", "L20H14": "L20KV7", "L21H8": "L21KV4"},
        "item2_registered_prediction_check": pred_chk,
        "item2_delta_dropout_3seed_means": dropout_means,
        "item2_delta_dropout_per_arm": dropout_per_arm,
        "item3_which_distractor_by_model": distractor_by_model,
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
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        for k in ("hf_hub_dir", "delta_dir", "out_json"):
            assert getattr(args, k), f"Missing --{k.replace('_','-')}"
        mode_run(args)


if __name__ == "__main__":
    main()
