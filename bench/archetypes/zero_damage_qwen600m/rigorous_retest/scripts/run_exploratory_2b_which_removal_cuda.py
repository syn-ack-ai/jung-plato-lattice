#!/usr/bin/env python3
"""Item 2B: WHICH REMOVAL DID IT (Author Note 2026-12-07 ~06:15 PT, Qwen3-0.6B-Base).

Isolates whether R2_LOOK's +0.4438 mean zero-shot gain on the 4 lk2_fresh
kv_log/table_rows cells (f5c7b28 vs Part 2 R2 d0b1217) came from removing the
117 kv_log/table_rows items or from removing the other ~733 items (net: 855
removed minus 5 gained = 850 = 117 + 733).

Uses exact pre-cached Qwen3-8B-Base teacher attention distributions already on disk
(zero 8B reload, bit-identical distributions, mix SHA 5f5641d5...):
  - teacher_8b_attn_cache_20261280.pt         : Part 2 kept set (N = 5,839)
  - teacher_8b_attn_cache_look050_20261280.pt : R2_LOOK kept set (N = 4,989)

Two 3-seed arms (s101, s102, s103), exact R2_LOOK recipe (p2_mod.train_p2_arm,
mode_kind="TEACHER_KL", zero answer labels, CHOOSER_4, LR_AIM, same 500 steps;
TEACHER_KL uses fp32 attention while forward pass is bf16, parity verified on all 6 arms):
  - ONLY_117 : Part 2 kept set minus the 117 kv_log & table_rows items (N = 5,722)
  - BACK_117 : R2_LOOK kept set plus those exact 117 items with their cached
               Part 2 teacher probs_fp16 (N = 5,106)

Registered scoring (3-seed mean on lk2_fresh kv_log_nr, kv_log_r, table_rows_nr, table_rows_r):
  REF Part 2 R2 (d0b1217) mean4 = (0.14167 + 0.07917 + 0.07292 + 0.03125) / 4 = 0.0812525
  Share(arm) = (mean4(arm) - mean4(Part 2 R2)) / 0.4438
  Verdict (incl. explicit WORSE):
    - WORSE   : both arms drop below Part 2 R2 mean4 by > 0.05 (share < -0.1127)
                OR mean dWT2 > +0.01 on either arm
    - THE_117 : ONLY_117 share >= 0.60 AND BACK_117 share <= 0.40
    - THE_733 : BACK_117 share >= 0.60 AND ONLY_117 share <= 0.40
    - MIXED   : otherwise
Referee prediction logged before running: THE_117.

Exploratory, zero paper/ edits, zero raw text stored in JSON.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as p1_mod  # noqa: E402
import run_exploratory_selective_repair_part2_cuda as p2_mod  # noqa: E402
import run_exploratory_teacher_look_filter_cuda as tlf_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
SEEDS_3 = (101, 102, 103)
KV_TBL_CELLS = ("kv_log_nr", "kv_log_r", "table_rows_nr", "table_rows_r")
ALL_LK2_CELLS = (
    "kv_log_nr", "kv_log_r",
    "prose_ledger_nr", "prose_ledger_r",
    "python_assign_nr", "python_assign_r",
    "table_rows_nr", "table_rows_r",
)

# Exact Part 2 R2 (d0b1217) 3-seed baseline & registered denominator 0.4438 (~06:15 PT)
REF_P2_R2_LK2 = dict(tlf_mod.REF_P2_R2_LK2)
REF_P2_R2_MEAN4 = float(np.mean([REF_P2_R2_LK2[c] for c in KV_TBL_CELLS]))  # 0.0812525
DENOM_REGISTERED = 0.4438
DENOM_EXACT_F5C7B28 = 0.44375  # co-reported companion

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_JSON = V4_DIR / "exploratory_2b_which_removal_report.json"

FP32_NOTE = (
    "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; "
    "the bf16 read-out matches on 379 (bs=32)."
)
TKL_NOTE = (
    "The TEACHER_KL loss uses fp32 attention while the forward pass is bf16 "
    "(exact same p2_mod.train_p2_arm path as Part 2 d0b1217 and R2_LOOK f5c7b28)."
)


def default_hf_hub() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"


def default_ckpt_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "selective_repair"


def default_data_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "dreamer_data_backup" / "data"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def decide_2b_verdict(
    mean4_only: float,
    mean4_back: float,
    dwt2_only: float,
    dwt2_back: float,
    ref_mean4: float = REF_P2_R2_MEAN4,
    denom: float = DENOM_REGISTERED,
) -> dict[str, Any]:
    sh_only = (mean4_only - ref_mean4) / denom
    sh_back = (mean4_back - ref_mean4) / denom
    if (mean4_only < ref_mean4 - 0.05 and mean4_back < ref_mean4 - 0.05) or max(dwt2_only, dwt2_back) > 0.01 + 1e-12:
        lbl = "WORSE"
    elif sh_only >= 0.60 - 1e-12 and sh_back <= 0.40 + 1e-12:
        lbl = "THE_117"
    elif sh_back >= 0.60 - 1e-12 and sh_only <= 0.40 + 1e-12:
        lbl = "THE_733"
    else:
        lbl = "MIXED"
    return {
        "label": lbl,
        "prediction": "THE_117",
        "ref_p2_r2_mean4": round(ref_mean4, 6),
        "denom_used": denom,
        "only_117_mean4": round(mean4_only, 5),
        "only_117_delta": round(mean4_only - ref_mean4, 5),
        "only_117_share": round(sh_only, 4),
        "only_117_dwt2_mean": round(dwt2_only, 6),
        "back_117_mean4": round(mean4_back, 5),
        "back_117_delta": round(mean4_back - ref_mean4, 5),
        "back_117_share": round(sh_back, 4),
        "back_117_dwt2_mean": round(dwt2_back, 6),
    }


def make_right_padded(batch_ids: list[list[int]], pad_id: int, device: Any) -> tuple[Any, Any, Any]:
    import torch

    bs = len(batch_ids)
    ml = max(len(x) for x in batch_ids)
    inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
    am = torch.zeros((bs, ml), dtype=torch.long, device=device)
    last = torch.empty(bs, dtype=torch.long, device=device)
    for i, seq in enumerate(batch_ids):
        n = len(seq)
        inp[i, :n] = torch.tensor(seq, dtype=torch.long, device=device)
        am[i, :n] = 1
        last[i] = n - 1
    return inp, am, last


def mode_self_test() -> None:
    r = REF_P2_R2_MEAN4
    assert abs(r - 0.0812525) < 1e-7
    assert decide_2b_verdict(r + 0.35, r + 0.10, 0.0005, 0.0005)["label"] == "THE_117"
    assert decide_2b_verdict(r + 0.10, r + 0.35, 0.0005, 0.0005)["label"] == "THE_733"
    assert decide_2b_verdict(r + 0.25, r + 0.25, 0.0005, 0.0005)["label"] == "MIXED"
    assert decide_2b_verdict(r - 0.06, r - 0.06, 0.0005, 0.0005)["label"] == "WORSE"
    assert decide_2b_verdict(r + 0.35, r + 0.10, 0.015, 0.0005)["label"] == "WORSE"
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "p2_mod_sha256": sha256_file(Path(p2_mod.__file__).resolve()),
        "ref_p2_r2_mean4": round(r, 7),
    }))


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    p2_sha = sha256_file(Path(p2_mod.__file__).resolve())
    hub = Path(args.hf_hub)
    ckpt_dir = Path(args.ckpt_dir)
    data_dir = Path(args.data_dir)
    out_ckpt_dir = ckpt_dir / "item_2b_which_removal"
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta_sidecar = out_ckpt_dir / "train_meta_2b.json"

    snap = hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_Q06
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = [int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]

    excl, ev = p1_mod.collect_all_eval_prompts()
    train_items, mix_meta = p1_mod.build_guarded_train_mix_20261280(tok, excl)
    assert mix_meta["mix_prompts_sha256"] == p2_mod.EXPECTED_MIX_SHA

    # Load exact pre-cached 8B teacher distributions (NO 8B reload!)
    p_c_p2 = ckpt_dir / "teacher_8b_attn_cache_20261280.pt"
    p_c_lf = ckpt_dir / "teacher_8b_attn_cache_look050_20261280.pt"
    assert p_c_p2.exists() and p_c_lf.exists()
    c_p2_sha = sha256_file(p_c_p2)
    c_lf_sha = sha256_file(p_c_lf)
    c_p2 = torch.load(p_c_p2, map_location="cpu", weights_only=False)
    c_lf = torch.load(p_c_lf, map_location="cpu", weights_only=False)
    assert c_p2["mix_sha256"] == p2_mod.EXPECTED_MIX_SHA
    assert c_lf["mix_sha256"] == p2_mod.EXPECTED_MIX_SHA

    p2_map = {int(idx): pr.numpy() for idx, pr in zip(c_p2["kept_indices"], c_p2["probs_fp16"])}
    lf_map = {int(idx): pr.numpy() for idx, pr in zip(c_lf["kept_indices"], c_lf["probs_fp16"])}
    s_p2, s_lf = set(p2_map.keys()), set(lf_map.keys())
    assert len(s_p2) == 5839 and len(s_lf) == 4989

    # Verify cached probabilities match closely on shared indices
    shared_sample = sorted(s_p2 & s_lf)[:50]
    max_cache_diff = max(float(np.max(np.abs(p2_map[i].astype(np.float32) - lf_map[i].astype(np.float32)))) for i in shared_sample)
    assert max_cache_diff < 1e-3, f"Cache mismatch: {max_cache_diff}"

    kv_tbl_117 = sorted(i for i in s_p2 if ("kv_log" in train_items[i]["family_tag"] or "table_rows" in train_items[i]["family_tag"]))
    assert len(kv_tbl_117) == 117, len(kv_tbl_117)
    assert set(kv_tbl_117).isdisjoint(s_lf), "Expected 0 kv/tbl in look-filtered set!"

    idx_only_117 = sorted(s_p2 - set(kv_tbl_117))
    idx_back_117 = sorted(s_lf | set(kv_tbl_117))
    assert len(idx_only_117) == 5722 and len(idx_back_117) == 5106

    items_only = [train_items[i] for i in idx_only_117]
    probs_only = [p2_map[i] for i in idx_only_117]
    items_back = [train_items[i] for i in idx_back_117]
    probs_back = [lf_map[i] if i in lf_map else p2_map[i] for i in idx_back_117]

    set_counts = {
        "part2_total": len(s_p2),
        "r2_look_total": len(s_lf),
        "net_diff_p2_minus_lf": len(s_p2) - len(s_lf),
        "removed_p2_minus_lf": len(s_p2 - s_lf),
        "added_lf_minus_p2": len(s_lf - s_p2),
        "kv_tbl_117_count": len(kv_tbl_117),
        "kv_tbl_117_by_family": dict(sorted(Counter(train_items[i]["family_tag"] for i in kv_tbl_117).items())),
        "other_removed_count": len((s_p2 - s_lf) - set(kv_tbl_117)),
        "only_117_kept": len(idx_only_117),
        "only_117_by_family": dict(sorted(Counter(train_items[i]["family_tag"] for i in idx_only_117).items())),
        "back_117_kept": len(idx_back_117),
        "back_117_by_family": dict(sorted(Counter(train_items[i]["family_tag"] for i in idx_back_117).items())),
        "cache_overlap_max_abs_diff_50": round(max_cache_diff, 6),
        "cache_p2_sha256": c_p2_sha,
        "cache_lf_sha256": c_lf_sha,
    }
    print(f"[CACHE OK] p2={len(s_p2)}, lf={len(s_lf)}, kv_tbl={len(kv_tbl_117)}, ONLY_117={len(idx_only_117)}, BACK_117={len(idx_back_117)}, ov_diff={max_cache_diff:.6f}", flush=True)

    pack = rt_mod.load_frames_pack_ids(str(data_dir / "live_sync_frames_pack.npz"))
    wt2_lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text())

    device = torch.device("cuda")
    stu = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    stu.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in stu.state_dict().items()}

    # Startup exact bf16 parity
    with torch.inference_mode():
        pi, pa, pl = make_right_padded([train_items[0]["input_ids"], train_items[1]["input_ids"]], pad_id, device)
        rl = stu(input_ids=pi, attention_mask=pa, use_cache=False).logits[torch.arange(2, device=device), pl, :]
        hl = stu.model(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[torch.arange(2, device=device), pl, :]
        par_bf16 = float((F.linear(hl, stu.lm_head.weight).float() - rl.float()).abs().max().item())
        assert par_bf16 < 1e-3, f"Parity fail: {par_bf16}"
    print(f"[STARTUP PARITY OK] bf16_max={par_bf16:.6f}", flush=True)

    ref = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    saved_meta: dict[str, Any] = json.loads(meta_sidecar.read_text()) if meta_sidecar.exists() else {}
    arm_jobs = []
    for gn, src_it, src_pr in (("ONLY_117", items_only, probs_only), ("BACK_117", items_back, probs_back)):
        for sd in SEEDS_3:
            arm_jobs.append({
                "arm": f"{gn}_s{sd}", "group": gn, "seed": sd,
                "items": src_it, "probs": src_pr,
                "dp": out_ckpt_dir / f"delta_{gn}_s{sd}.pt",
            })

    print(f"\n=== [STAGE 1] TRAINING 6 TEACHER_KL ARMS (ONLY_117 x3, BACK_117 x3; exact R2_LOOK recipe) ===", flush=True)
    delta_shas: dict[str, str] = {}
    for ji, jb in enumerate(arm_jobs, 1):
        an, dp = jb["arm"], jb["dp"]
        if dp.exists() and an in saved_meta:
            print(f"  [SKIP {ji}/6] {an} exists", flush=True)
        else:
            tm = p2_mod.train_p2_arm(
                stu, ref, base_sd_cpu, "TEACHER_KL", jb["items"], jb["probs"],
                pack, pad_id, device, p2_mod.CHOOSER_4, p2_mod.LR_AIM, jb["seed"], dp,
                verify_parity=True,
            )
            saved_meta[an] = tm
            meta_sidecar.write_text(json.dumps(saved_meta, indent=2))
            print(f"  [TRAIN {ji}/6] {an:14s} {tm.get('train_elapsed_sec', 0):.1f}s | par_err={tm.get('parity_max_abs_diff')} | fin={tm.get('final_step_metrics')}", flush=True)
        delta_shas[an] = sha256_file(dp)

    del ref
    gc.collect()
    torch.cuda.empty_cache()

    # STAGE 2: Eval all 7 arms (untouched + 6 trained) with exact fp32 read-out + WT2 NLL
    print("\n=== [STAGE 2] EVALUATING 7 ARMS (exact fp32 read-out, bs=32) ===", flush=True)
    ev_items: list[tuple[list[int], int]] = []
    ev_sl: dict[str, list[int]] = {}
    def _add(names: list[str], seq: list[int], at: int) -> None:
        i = len(ev_items); ev_items.append((seq, at))
        for nm in names:
            ev_sl.setdefault(nm, []).append(i)

    for x in ev["lk2_fresh"]:
        rc = "r" if x["is_recent"] else "nr"
        _add([f"lk2:{x['layout']}_{rc}", "lk2:all"], tok.encode(x["prompt"], add_special_tokens=True), d10_tids[int(x["ans_val"])])
    for x in ev["lk3_fresh"]:
        rc = "r" if x["is_recent"] else "nr"
        _add([f"lk3:{x['layout']}_{rc}", "lk3:all"], tok.encode(x["prompt"], add_special_tokens=True), d10_tids[int(x["ans_val"])])
    for fm, sfm, xf in (("A3", "A", cw_mod.to_form_a3), ("A2", "A", cw_mod.to_form_a2), ("B", "B", lambda s: s)):
        for x in ev["c2"]["compute_inc"][sfm]:
            _add([f"cinc:{fm}"], tok.encode(xf(x["prompt"]), add_special_tokens=True), d10_tids[int(x["ans_str"])])
    for v in ("V1", "V2"):
        for x in ev["scope_eval"][v]["A"]:
            at = d10_tids[int(x["ans_str"])]
            _add([f"scope:{v}:py_cmt"], tok.encode(x["prompt"], add_special_tokens=True), at)
            _add([f"scope:{v}:py_nocmt"], tok.encode(p1_mod.strip_scope_comment_py(x["prompt"]), add_special_tokens=True), at)
        for x in ev["scope_eval"][v]["B"]:
            _add([f"scope:{v}:prose"], tok.encode(x["prompt"], add_special_tokens=True), d10_tids[int(x["ans_str"])])
    for fam in ("lookup_2assign", "lookup_3assign", "dict_lookup", "instruction_override", "latest_status", "var_shadowing", "pronoun_reference"):
        if fam in p1_mod.FAMS_3:
            for x in ev["c2"][fam]["A"]:
                _add([f"c2:{fam}:A3"], tok.encode(cw_mod.to_form_a3(x["prompt"]), add_special_tokens=True), d10_tids[int(x["ans_str"])])
        else:
            for x in ev["c2"][fam]["A"]:
                _add([f"c2:{fam}:A"], tok.encode(x["prompt"], add_special_tokens=True), int(tok.encode(str(x["ans_str"]), add_special_tokens=False)[0]))
        for x in ev["c2"][fam]["B"]:
            _add([f"c2:{fam}:B"], tok.encode(x["prompt"], add_special_tokens=True), int(tok.encode(str(x["ans_str"]), add_special_tokens=False)[0]))

    order = sorted(range(len(ev_items)), key=lambda i: len(ev_items[i][0]))
    ans_arr = np.array([a for _, a in ev_items], dtype=np.int64)
    W_lm_f = stu.lm_head.weight.detach().float()

    per_arm = {}
    wt2_base = None
    eval_jobs: list[tuple[str, Path | None]] = [("untouched", None)] + [(j["arm"], j["dp"]) for j in arm_jobs]
    for an, dp in eval_jobs:
        if dp is None:
            stu.load_state_dict(base_sd_cpu, strict=True)
        else:
            rt_mod.apply_saved_delta(stu, base_sd_cpu, dp)
        stu.eval()
        preds = np.empty(len(ev_items), dtype=np.int64)
        with torch.inference_mode():
            for b0 in range(0, len(order), 32):
                bidxs = order[b0:b0+32]
                inp, am, last = make_right_padded([ev_items[i][0] for i in bidxs], pad_id, device)
                hr = stu.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(len(bidxs), device=device), last, :].float()
                top1 = (hr @ W_lm_f.T).argmax(dim=-1).cpu().numpy()
                for bi, ii in enumerate(bidxs):
                    preds[ii] = int(top1[bi])
        accs = {sn: round(float((preds[idxs] == ans_arr[idxs]).mean()), 5) for sn, idxs in sorted(ev_sl.items())}
        m4 = float(np.mean([accs[f"lk2:{c}"] for c in KV_TBL_CELLS]))
        h5 = float(np.mean([
            0.5 * (accs["c2:lookup_2assign:A3"] + accs["c2:lookup_2assign:B"]),
            0.5 * (accs["c2:lookup_3assign:A3"] + accs["c2:lookup_3assign:B"]),
            0.5 * (accs["c2:dict_lookup:A"] + accs["c2:dict_lookup:B"]),
            0.5 * (accs["c2:instruction_override:A"] + accs["c2:instruction_override:B"]),
            0.5 * (accs["c2:latest_status:A"] + accs["c2:latest_status:B"]),
        ]))
        wt2, _ = rt_mod.sync_mod._eval_wikitext2_nll(stu, tok, wt2_lines)
        if wt2_base is None:
            wt2_base = float(wt2)
        dwt2 = float(wt2) - wt2_base
        per_arm[an] = {
            "kv_tbl_mean4": round(m4, 5),
            "share_vs_p2_denom04438": round((m4 - REF_P2_R2_MEAN4) / DENOM_REGISTERED, 4),
            "help5_A3_mean": round(h5, 5),
            "wt2_nll": round(float(wt2), 6),
            "d_wt2_nll": round(dwt2, 6),
            "cells": accs,
        }
        print(
            f"  [{an:13s}] kv={accs['lk2:kv_log_nr']:.3f}/{accs['lk2:kv_log_r']:.3f} "
            f"tbl={accs['lk2:table_rows_nr']:.3f}/{accs['lk2:table_rows_r']:.3f} "
            f"mean4={m4:.4f} (sh={(m4-REF_P2_R2_MEAN4)/DENOM_REGISTERED:+.3f}) | "
            f"pr={accs['lk2:prose_ledger_nr']:.3f}/{accs['lk2:prose_ledger_r']:.3f} "
            f"py={accs['lk2:python_assign_nr']:.3f}/{accs['lk2:python_assign_r']:.3f} | "
            f"scNC={accs['scope:V1:py_nocmt']:.3f}/{accs['scope:V2:py_nocmt']:.3f} "
            f"cIncA3={accs['cinc:A3']:.3f} h5={h5:.3f} dWT2={dwt2:+.5f}",
            flush=True,
        )

    stu.load_state_dict(base_sd_cpu, strict=True)
    del stu, base_sd_cpu, W_lm_f
    gc.collect()
    torch.cuda.empty_cache()

    grp_summary = {}
    for gn in ("ONLY_117", "BACK_117"):
        ms = [per_arm[f"{gn}_s{s}"] for s in SEEDS_3]
        cells_mean = {ck: round(float(np.mean([m["cells"][ck] for m in ms])), 5) for ck in sorted(ev_sl.keys())}
        m4_m = float(np.mean([m["kv_tbl_mean4"] for m in ms]))
        dwt2_m = float(np.mean([m["d_wt2_nll"] for m in ms]))
        grp_summary[gn] = {
            "seeds": list(SEEDS_3),
            "kept_count": set_counts[f"{gn.lower()}_kept"],
            "kv_tbl_mean4_mean": round(m4_m, 5),
            "kv_tbl_mean4_per_seed": [m["kv_tbl_mean4"] for m in ms],
            "share_denom04438_mean": round((m4_m - REF_P2_R2_MEAN4) / DENOM_REGISTERED, 4),
            "share_denom04438_per_seed": [m["share_vs_p2_denom04438"] for m in ms],
            "kv_tbl_deltas_vs_p2_r2": {c: round(cells_mean[f"lk2:{c}"] - REF_P2_R2_LK2[c], 5) for c in KV_TBL_CELLS},
            "lk2_all_8_cells_mean": {c: cells_mean[f"lk2:{c}"] for c in ALL_LK2_CELLS},
            "help5_A3_mean": round(float(np.mean([m["help5_A3_mean"] for m in ms])), 5),
            "d_wt2_mean": round(dwt2_m, 6),
            "d_wt2_per_seed": [m["d_wt2_nll"] for m in ms],
            "cells_mean": cells_mean,
            "par_err_per_seed": {f"s{s}": saved_meta[f"{gn}_s{s}"].get("parity_max_abs_diff") for s in SEEDS_3},
        }

    v_reg = decide_2b_verdict(
        grp_summary["ONLY_117"]["kv_tbl_mean4_mean"],
        grp_summary["BACK_117"]["kv_tbl_mean4_mean"],
        grp_summary["ONLY_117"]["d_wt2_mean"],
        grp_summary["BACK_117"]["d_wt2_mean"],
        REF_P2_R2_MEAN4, DENOM_REGISTERED,
    )
    v_exact = decide_2b_verdict(
        grp_summary["ONLY_117"]["kv_tbl_mean4_mean"],
        grp_summary["BACK_117"]["kv_tbl_mean4_mean"],
        grp_summary["ONLY_117"]["d_wt2_mean"],
        grp_summary["BACK_117"]["d_wt2_mean"],
        REF_P2_R2_MEAN4, DENOM_EXACT_F5C7B28,
    )
    print(f"\n  >>> [2B VERDICT]: {v_reg['label']} | ONLY_117={v_reg['only_117_mean4']:.4f} (sh={v_reg['only_117_share']:+.4f}) | BACK_117={v_reg['back_117_mean4']:.4f} (sh={v_reg['back_117_share']:+.4f})", flush=True)

    rep = {
        "status": "OK",
        "experiment": "ITEM_2B_WHICH_REMOVAL_DID_IT",
        "authority_ref": "Author Note 2026-12-07 ~06:15 PT Item 2B (WHICH REMOVAL DID IT).",
        "model": f"Qwen/Qwen3-0.6B-Base@{REV_Q06}",
        "fp32_readout_note": FP32_NOTE,
        "teacher_kl_precision_note": TKL_NOTE,
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY. Exploratory, zero paper/ edits.",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "p2_mod_script_sha256": p2_sha,
        "startup_bf16_parity_max_abs_diff": round(par_bf16, 6),
        "mix_sha256": mix_meta["mix_prompts_sha256"],
        "set_counts": set_counts,
        "ref_part2_r2_d0b1217": {"lk2_cells": REF_P2_R2_LK2, "kv_tbl_mean4": round(REF_P2_R2_MEAN4, 7)},
        "primary_verdict": v_reg,
        "companion_verdict_exact_denom_044375": v_exact,
        "delta_sha256s": delta_shas,
        "group_3seed_summary": grp_summary,
        "per_arm": per_arm,
        "train_meta": saved_meta,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    Path(args.out).write_text(json.dumps(rep, indent=2) + "\n")
    print(f"[WROTE] {Path(args.out).name} sha={sha256_file(Path(args.out))} ({rep['elapsed_sec']}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", type=str, default=str(default_hf_hub()))
    ap.add_argument("--ckpt-dir", type=str, default=str(default_ckpt_dir()))
    ap.add_argument("--data-dir", type=str, default=str(default_data_dir()))
    ap.add_argument("--out", type=str, default=str(OUT_JSON))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
