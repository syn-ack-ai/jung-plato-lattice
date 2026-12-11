#!/usr/bin/env python3
"""TRAIN THE DAMPERS — Step 5: TRAINING PILOT (1 seed s101, Qwen3-0.6B-Base, ~21:25 PT).

Q+K rows only, exact S2g_NC comment-stripped guarded mix (c67f00ed...) and exact
S2g_NC hyperparameters (FULL_STEPS=500, warmup=30, lr=3e-4, lambda_kl from cor_mod):
  - D_ONLY : train D={L22H7, L22H8} from untouched (524,288 params: 2 Q + 2 KV [KV3,KV4])
  - JOINT  : train L19H4, L19H5 + D={L22H7, L22H8} from untouched (917,504 params)
  - CTRL   : train L19H4, L19H5 + 2 random L22 heads from 2 DISTINCT GQA KV groups
             excl. KV3={L22H6,L22H7} and KV4={L22H8,L22H9} (exact 917,504 params,
             ZERO Q or shared-K overlap with D or L22H9!) [SEED_CTRL_S5 = 20261317]

Evaluates untouched, S2g_NC_s101 (stored delta from d0efb0f), D_ONLY_s101, JOINT_s101,
and CTRL_s101 on all registered cells:
  - s2a/s3a py_nr & pr_nr, lk2_fresh (all 8 cells + by layout + pooled), lk3_fresh,
    compute_inc A3/A2/B, scope V1/V2 comment-free (+ cmt, prose), all 9 held-out c2
    families (A & B), help5, dWT2, and D head attention (newest/first/init_x/other)
    + linear c10 on right & wrong!

Primary cell locked BEFORE training from stored S2g_NC_s101 (d0efb0f) lowest cell
among prose_ledger_nr 3a, lk2_fresh layouts, and held-out families.

Exploratory, zero paper/ edits, zero raw text stored in JSON.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_cue_or_rule_cuda as cor_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as p1_mod  # noqa: E402
import run_exploratory_suppressors_cuda as sup_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
EXPECTED_BASE_MIX_SHA = "5f5641d5a10877c6150b9b6de07faec3ff51109da172980eb8ea5b557ff8c0c0"
EXPECTED_NC_MIX_SHA = "c67f00ed8b893bb26db4964b9e5f5c6b4004a139139049db58997ad9063e66c3"
S2_HEADS: tuple[tuple[int, int], ...] = ((19, 4), (19, 5))
D_HEADS: tuple[tuple[int, int], ...] = ((22, 7), (22, 8))
SEED_TRAIN = 101
SEED_CTRL_S5 = 20261317  # disjoint new seed
HEAD_DIM = 128

# Locked pre-training from stored S2g_NC_s101 (d0efb0f / exploratory_cue_or_rule_report.json):
# Lowest among prose_ledger_nr 3a, lk2_fresh layouts, and held-out c2 families!
PRIMARY_CELL_LOCKED = "heldout:alias_chain:B"
COMPANION_PRIMARY_CELLS = (
    "heldout:alias_chain:A",
    "heldout:latest_status:B",
    "heldout:latest_status:A",
    "heldout:entity_in_box:B",
    "heldout:pronoun_reference:B",
    "s3a:pr_nr",
    "lk2_fresh:prose_ledger:not_recent",
    "lk2_fresh:kv_log:not_recent",
    "lk2_fresh:table_rows:not_recent",
    "lk2_fresh:table_rows:recent",
    "lk2_fresh:table_rows",
)
TRAINED_CELLS_CHECK = (
    "s2a:py_nr",
    "s2a:pr_nr",
    "s3a:py_nr",
    "s3a:pr_nr",
    "lk2_fresh:python_assign:not_recent",
    "lk2_fresh:prose_ledger:not_recent",
    "lk2_fresh:kv_log:not_recent",
    "lk2_fresh:table_rows:not_recent",
    "cinc:A3",
    "scope:V1:py_nc",
    "scope:V2:py_nc",
)
HELD_OUT_FAMS = (
    "dict_lookup",
    "list_indexing",
    "func_arg_binding",
    "var_shadowing",
    "entity_in_box",
    "latest_status",
    "instruction_override",
    "pronoun_reference",
    "alias_chain",
)

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_JSON = V4_DIR / "exploratory_damper_train_pilot_report.json"

FP32_NOTE = (
    "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; "
    "the bf16 read-out matches on 379 (bs=32)."
)
SELF_REPAIR_NOTE = (
    "Later heads can compensate (self-repair, McDougall et al. 2023), "
    "so zeroing effects are lower bounds."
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


def fmt_h(hs: tuple[tuple[int, int], ...]) -> list[str]:
    return [f"L{li}H{hi}" for li, hi in hs]


def pick_ctrl_l22_pair() -> tuple[tuple[int, int], ...]:
    """2 random L22 heads from 2 DISTINCT KV groups excl. KV3={6,7} and KV4={8,9}."""
    rng = random.Random(SEED_CTRL_S5)
    kv_pool = [0, 1, 2, 5, 6, 7]  # zero overlap with KV3 (L22H7) or KV4 (L22H8, L22H9)!
    kvs = sorted(rng.sample(kv_pool, 2))
    h0 = 2 * kvs[0] + rng.randrange(2)
    h1 = 2 * kvs[1] + rng.randrange(2)
    return ((22, h0), (22, h1))


def count_qk_params(heads: tuple[tuple[int, int], ...]) -> int:
    sp = rt_mod.head_kv_spec(heads)
    nq = sum(len(v) for v in sp["q_by_layer"].values())
    nkv = sum(len(v) for v in sp["kv_by_layer"].values())
    return (nq + nkv) * rt_mod.HEAD_DIM * rt_mod.D_MODEL


def decide_joint_acc_verdict(
    s2g_prim: float,
    joint_prim: float,
    ctrl_prim: float,
    s2g_cinc_a3: float,
    joint_cinc_a3: float,
    joint_dwt2: float,
    trained_drops: dict[str, float],
    all_candidates_ge_095: bool = False,
) -> dict[str, Any]:
    """Registered Step 5 accuracy verdict (~21:25 PT) for JOINT vs S2g_NC s101."""
    worst_drop_cell = min(trained_drops.items(), key=lambda kv: kv[1])
    gain_vs_s2g = joint_prim - s2g_prim
    gain_vs_ctrl = joint_prim - ctrl_prim
    cinc_diff = joint_cinc_a3 - s2g_cinc_a3
    if all_candidates_ge_095:
        lbl = "UNTESTABLE_AT_CEILING"
    elif worst_drop_cell[1] < -0.05 - 1e-12 or joint_dwt2 > 0.01 + 1e-12:
        lbl = "WORSE"
    elif gain_vs_s2g >= 0.05 - 1e-12 and gain_vs_ctrl >= 0.05 - 1e-12 and abs(cinc_diff) <= 0.03 + 1e-12 and joint_dwt2 <= 0.002 + 1e-12:
        lbl = "HELPS"
    else:
        lbl = "NO_GAIN"
    return {
        "label": lbl,
        "prediction": "NO_GAIN",
        "triggers_3seed": bool(lbl == "HELPS"),
        "s2g_nc_s101_prim": round(s2g_prim, 5),
        "joint_prim": round(joint_prim, 5),
        "ctrl_prim": round(ctrl_prim, 5),
        "gain_vs_s2g": round(gain_vs_s2g, 5),
        "gain_vs_ctrl": round(gain_vs_ctrl, 5),
        "cinc_a3_diff_vs_s2g": round(cinc_diff, 5),
        "joint_dwt2": round(joint_dwt2, 6),
        "worst_trained_cell_delta": [worst_drop_cell[0], round(worst_drop_cell[1], 5)],
    }


def decide_aim_verdict(att_right: float, att_wrong: float) -> dict[str, Any]:
    """Registered Step 5 aim verdict (~21:25 PT) on python_assign_nr for D mean."""
    if att_right < 0.05 and att_wrong < 0.05:
        lbl = "BRAKE_PARKED"
    elif att_wrong > att_right:
        lbl = "BRAKE_RE_AIMED"
    else:
        lbl = "BRAKE_UNCHANGED"
    return {
        "label": lbl,
        "prediction": "BRAKE_RE_AIMED",
        "D_mean_att_right": round(att_right, 5),
        "D_mean_att_wrong": round(att_wrong, 5),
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
    cp = pick_ctrl_l22_pair()
    assert cp[0][1] // 2 != cp[1][1] // 2
    for _, h in cp:
        assert h not in (6, 7, 8, 9)
    pj = count_qk_params(S2_HEADS + D_HEADS)
    pc = count_qk_params(S2_HEADS + cp)
    pd = count_qk_params(D_HEADS)
    assert pj == pc == 917504 and pd == 524288
    assert decide_joint_acc_verdict(0.25, 0.35, 0.27, 0.96, 0.95, 0.001, {"a": 0.0})["label"] == "HELPS"
    assert decide_joint_acc_verdict(0.25, 0.35, 0.27, 0.96, 0.95, 0.001, {"a": -0.08})["label"] == "WORSE"
    assert decide_joint_acc_verdict(0.25, 0.28, 0.27, 0.96, 0.95, 0.001, {"a": 0.0})["label"] == "NO_GAIN"
    assert decide_aim_verdict(0.02, 0.45)["label"] == "BRAKE_RE_AIMED"
    assert decide_aim_verdict(0.01, 0.02)["label"] == "BRAKE_PARKED"
    assert decide_aim_verdict(0.30, 0.10)["label"] == "BRAKE_UNCHANGED"
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "ctrl_l22_pair": fmt_h(cp),
        "params": {"D_ONLY": pd, "JOINT": pj, "CTRL": pc},
        "primary_cell_locked": PRIMARY_CELL_LOCKED,
    }))


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    hub = Path(args.hf_hub)
    ckpt_dir = Path(args.ckpt_dir)
    data_dir = Path(args.data_dir)
    out_ckpt_dir = ckpt_dir / "damper_train_pilot"
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)

    snap = hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_Q06
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = [int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)

    ctrl_pair = pick_ctrl_l22_pair()
    arm_heads = {
        "D_ONLY": D_HEADS,
        "JOINT": S2_HEADS + D_HEADS,
        "CTRL": S2_HEADS + ctrl_pair,
    }
    print(f"[HEADS] D_ONLY={fmt_h(arm_heads['D_ONLY'])} ({count_qk_params(arm_heads['D_ONLY'])}) | JOINT={fmt_h(arm_heads['JOINT'])} ({count_qk_params(arm_heads['JOINT'])}) | CTRL={fmt_h(arm_heads['CTRL'])} ({count_qk_params(arm_heads['CTRL'])})", flush=True)

    # Exact S2g_NC comment-stripped training mix (c67f00ed...)
    excl, ev = p1_mod.collect_all_eval_prompts()
    base_items, base_meta = p1_mod.build_guarded_train_mix_20261280(tok, excl)
    assert base_meta["mix_prompts_sha256"] == EXPECTED_BASE_MIX_SHA, base_meta["mix_prompts_sha256"]
    nc_items, nc_meta = cor_mod.build_nc_mix_from_base(tok, base_items, excl)
    assert nc_meta["mix_prompts_sha256_nc"] == EXPECTED_NC_MIX_SHA, nc_meta["mix_prompts_sha256_nc"]
    assert nc_meta["n_eval_overlap_cmt_and_stripped"] == 0
    print(f"[NC MIX OK] sha={nc_meta['mix_prompts_sha256_nc']} N={len(nc_items)}", flush=True)

    pack = rt_mod.load_frames_pack_ids(str(data_dir / "live_sync_frames_pack.npz"))
    wt2_lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text())

    # Load base model + frozen ref (both 0.6B bf16 -> ~2.4 GB total VRAM)
    device = torch.device("cuda")
    stu = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    stu.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in stu.state_dict().items()}

    # Startup exact bf16 parity
    with torch.inference_mode():
        pi, pa, pl = make_right_padded([nc_items[0]["input_ids"], nc_items[1]["input_ids"]], pad_id, device)
        rl = stu(input_ids=pi, attention_mask=pa, use_cache=False).logits[torch.arange(2, device=device), pl, :]
        hl = stu.model(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[torch.arange(2, device=device), pl, :]
        par_bf16 = float((F.linear(hl, stu.lm_head.weight).float() - rl.float()).abs().max().item())
        assert par_bf16 < 1e-3, f"Parity fail: {par_bf16}"
    print(f"[STARTUP PARITY OK] bf16_max={par_bf16:.6f}", flush=True)

    ref = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    # STAGE 1: Train D_ONLY, JOINT, CTRL (s101) with exact S2g_NC recipe (NC_CE, lr=3e-4, 500 steps)
    train_meta = {}
    delta_paths: dict[str, Path] = {}
    delta_shas: dict[str, str] = {}
    s2g_dp = ckpt_dir / f"delta_S2g_NC_s{SEED_TRAIN}.pt"
    assert s2g_dp.exists(), f"Missing {s2g_dp}"
    delta_paths[f"S2g_NC_s{SEED_TRAIN}"] = s2g_dp
    delta_shas[f"S2g_NC_s{SEED_TRAIN}"] = sha256_file(s2g_dp)

    print("\n=== [STAGE 1] TRAINING 3 PILOT ARMS (s101, NC mix c67f00ed, lr=3e-4, 500 steps) ===", flush=True)
    for anm in ("D_ONLY", "JOINT", "CTRL"):
        dp = out_ckpt_dir / f"delta_{anm}_s{SEED_TRAIN}.pt"
        delta_paths[f"{anm}_s{SEED_TRAIN}"] = dp
        if dp.exists():
            print(f"  [SKIP] {anm}_s{SEED_TRAIN} exists", flush=True)
            train_meta[f"{anm}_s{SEED_TRAIN}"] = {"skipped_existing": True}
        else:
            tm = cor_mod.train_arm(
                stu, ref, base_sd_cpu, "NC_CE", nc_items, pack, pad_id, device,
                arm_heads[anm], cor_mod.LR_TASK, SEED_TRAIN, dp, verify_parity=False,
            )
            train_meta[f"{anm}_s{SEED_TRAIN}"] = tm
            print(
                f"  [TRAINED] {anm}_s{SEED_TRAIN:3d} {tm['train_elapsed_sec']:.1f}s | "
                f"fin={tm['final_step_metrics']} | sha={tm['merge_audit']['delta_sha256'][:12]}",
                flush=True,
            )
        delta_shas[f"{anm}_s{SEED_TRAIN}"] = sha256_file(dp)

    del ref
    gc.collect()
    torch.cuda.empty_cache()

    # STAGE 2: Comprehensive evaluation (untouched, S2g_NC_s101, D_ONLY_s101, JOINT_s101, CTRL_s101)
    print("\n=== [STAGE 2] EVALUATING 5 ARMS (fp32 readout, dWT2, D head attn & c10) ===", flush=True)
    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)

    ev_items: list[dict[str, Any]] = []
    ev_sl: dict[str, list[int]] = {}
    def _add(names: list[str], rec: dict[str, Any]) -> None:
        i = len(ev_items); ev_items.append(rec)
        for nm in names:
            ev_sl.setdefault(nm, []).append(i)

    for lay, tag in (("python_assign", "py_nr"), ("prose_ledger", "pr_nr")):
        for x in s2a:
            if x["layout"] == lay and not x["is_recent"]:
                p = x["prompt"]; seq = tok.encode(p, add_special_tokens=True)
                sn = x["spans"][x["k_ans"]]; sf = x["spans"][x["stale_stmt_idxs"][0]]
                _add([f"s2a:{tag}"], {
                    "ids": seq, "ans_tid": d10_tids[int(x["ans_val"])], "comp_tid": d10_tids[int(x["stale_vals"][0])],
                    "val_r": int(x["ans_val"]), "val_w": int(x["stale_vals"][0]),
                    "pos_r": sup_mod.locate_span_tok(tok, p, sn["val_s"], sn["val_e"], True),
                    "pos_w": sup_mod.locate_span_tok(tok, p, sf["val_s"], sf["val_e"], True),
                    "is_dig": True,
                })
        for x in s3a:
            if x["layout"] == lay and not x["is_recent"]:
                p = x["prompt"]; seq = tok.encode(p, add_special_tokens=True)
                sn = x["spans"][x["k_ans"]]; sf = x["spans"][x["k_first"]]
                _add([f"s3a:{tag}"], {
                    "ids": seq, "ans_tid": d10_tids[int(x["ans_val"])], "comp_tid": d10_tids[int(x["val_first"])],
                    "val_r": int(x["ans_val"]), "val_w": int(x["val_first"]),
                    "pos_r": sup_mod.locate_span_tok(tok, p, sn["val_s"], sn["val_e"], True),
                    "pos_w": sup_mod.locate_span_tok(tok, p, sf["val_s"], sf["val_e"], True),
                    "is_dig": True,
                })
    for x in ev["lk2_fresh"]:
        rc = "recent" if x["is_recent"] else "not_recent"
        _add([f"lk2_fresh:{x['layout']}:{rc}", f"lk2_fresh:{x['layout']}", "lk2_fresh:all"], {
            "ids": tok.encode(x["prompt"], add_special_tokens=True),
            "ans_tid": d10_tids[int(x["ans_val"])], "comp_tid": d10_tids[int(x["stale_vals"][0])],
            "is_dig": True,
        })
    for x in ev["lk3_fresh"]:
        rc = "recent" if x["is_recent"] else "not_recent"
        _add([f"lk3_fresh:{x['layout']}:{rc}", "lk3_fresh:all"], {
            "ids": tok.encode(x["prompt"], add_special_tokens=True),
            "ans_tid": d10_tids[int(x["ans_val"])], "comp_tid": d10_tids[int(x["val_first"])],
            "is_dig": True,
        })
    for fm, sfm, xf in (("A3", "A", cw_mod.to_form_a3), ("A2", "A", cw_mod.to_form_a2), ("B", "B", lambda s: s)):
        for x in ev["c2"]["compute_inc"][sfm]:
            p = xf(x["prompt"]); seq = tok.encode(p, add_special_tokens=True)
            an, aw = int(x["ans_str"]), int(x["comp_str"])
            px = next(k for k, t in enumerate(seq) if t == d10_tids[aw])
            _add([f"cinc:{fm}"], {"ids": seq, "ans_tid": d10_tids[an], "comp_tid": d10_tids[aw], "val_r": an, "val_w": aw, "pos_r": -1, "pos_w": px, "is_dig": True})
    for v in ("V1", "V2"):
        for x in ev["scope_eval"][v]["A"]:
            an, aw = int(x["ans_str"]), int(x["comp_str"])
            _add([f"scope:{v}:py_cmt"], {"ids": tok.encode(x["prompt"], add_special_tokens=True), "ans_tid": d10_tids[an], "comp_tid": d10_tids[aw], "is_dig": True})
            _add([f"scope:{v}:py_nc"], {"ids": tok.encode(p1_mod.strip_scope_comment_py(x["prompt"]), add_special_tokens=True), "ans_tid": d10_tids[an], "comp_tid": d10_tids[aw], "is_dig": True})
        for x in ev["scope_eval"][v]["B"]:
            an, aw = int(x["ans_str"]), int(x["comp_str"])
            _add([f"scope:{v}:prose"], {"ids": tok.encode(x["prompt"], add_special_tokens=True), "ans_tid": d10_tids[an], "comp_tid": d10_tids[aw], "is_dig": True})
    for fam in ("lookup_2assign", "lookup_3assign"):
        for fm, xf in (("A3", cw_mod.to_form_a3), ("A2", cw_mod.to_form_a2)):
            for x in ev["c2"][fam]["A"]:
                _add([f"c2:{fam}:{fm}"], {"ids": tok.encode(xf(x["prompt"]), add_special_tokens=True), "ans_tid": d10_tids[int(x["ans_str"])], "comp_tid": d10_tids[int(x["comp_str"])], "is_dig": True})
        for x in ev["c2"][fam]["B"]:
            _add([f"c2:{fam}:B"], {"ids": tok.encode(x["prompt"], add_special_tokens=True), "ans_tid": d10_tids[int(x["ans_str"])], "comp_tid": d10_tids[int(x["comp_str"])], "is_dig": True})
    for fam in HELD_OUT_FAMS:
        for fm in ("A", "B"):
            for x in ev["c2"][fam][fm]:
                at = int(tok.encode(str(x["ans_str"]), add_special_tokens=False)[0])
                wt = int(tok.encode(str(x["comp_str"]), add_special_tokens=False)[0])
                _add([f"heldout:{fam}:{fm}"], {"ids": tok.encode(x["prompt"], add_special_tokens=True), "ans_tid": at, "comp_tid": wt, "is_dig": (at in d10_set and wt in d10_set)})

    order = sorted(range(len(ev_items)), key=lambda i: len(ev_items[i]["ids"]))
    W_lm_f = stu.lm_head.weight.detach().float()
    W_d10_f = W_lm_f[d10_tids]
    fn_w = stu.model.norm.weight.detach().float()
    fn_eps = float(getattr(stu.model.norm, "eps", getattr(stu.model.norm, "variance_epsilon", 1e-6)))
    wo22 = stu.model.layers[22].self_attn.o_proj.weight.detach().float()

    def measure_d_attn_and_c10(sl_name: str, is_cinc: bool = False) -> dict[str, Any]:
        idxs = ev_sl[sl_name]; N = len(idxs)
        sa22 = stu.model.layers[22].self_attn
        sa22.config._attn_implementation = "eager"
        att_s = {hh: {"right": 0.0, "wrong": 0.0, "other": 0.0} for hh in (7, 8)}
        c10_s = {hh: {"right": 0.0, "wrong": 0.0} for hh in (7, 8)}
        z_l: list[Any] = []; fn_l: list[Any] = []
        cur_l: Any = None; cur_sub: list[int] = []
        def _att(_m, _a, ret):
            aw = ret[1]; B = aw.shape[0]; bar = torch.arange(B, device=aw.device)
            pr = aw[bar, :, cur_l, :].float()
            pw = torch.tensor([ev_items[i]["pos_w"] for i in cur_sub], dtype=torch.long, device=aw.device)
            pr_t = None if is_cinc else torch.tensor([ev_items[i]["pos_r"] for i in cur_sub], dtype=torch.long, device=aw.device)
            for hh in (7, 8):
                vw = float(pr[bar, hh, pw].sum().item())
                vr = 0.0 if is_cinc else float(pr[bar, hh, pr_t].sum().item())
                att_s[hh]["right"] += vr
                att_s[hh]["wrong"] += vw
                att_s[hh]["other"] += (B - vr - vw)
        def _zhk(_m, args):
            z = args[0]; bar = torch.arange(z.shape[0], device=z.device)
            z_l.append(z[bar, cur_l, :].view(z.shape[0], 16, HEAD_DIM).float())
        def _fnhk(_m, args, _out):
            xt = args[0][torch.arange(args[0].shape[0], device=args[0].device), cur_l, :].float()
            fn_l.append(torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + fn_eps) * fn_w.view(1, -1))
        hks = [sa22.register_forward_hook(_att), sa22.o_proj.register_forward_pre_hook(_zhk), stu.model.norm.register_forward_hook(_fnhk)]
        try:
            with torch.inference_mode():
                for b0 in range(0, N, 32):
                    cur_sub = idxs[b0:b0+32]
                    inp, am, last = make_right_padded([ev_items[i]["ids"] for i in cur_sub], pad_id, device)
                    cur_l = last; z_l.clear(); fn_l.clear()
                    _ = stu.model(input_ids=inp, attention_mask=am, use_cache=False)
                    for hh in (7, 8):
                        oh = (z_l[0][:, hh, :] @ wo22[:, hh * HEAD_DIM : (hh + 1) * HEAD_DIM].T) * fn_l[0]
                        lg = oh @ W_d10_f.T
                        cc = (lg - lg.mean(dim=-1, keepdim=True)).cpu().numpy()
                        for bi, ii in enumerate(cur_sub):
                            c10_s[hh]["right"] += float(cc[bi, ev_items[ii]["val_r"]])
                            c10_s[hh]["wrong"] += float(cc[bi, ev_items[ii]["val_w"]])
        finally:
            for hk in hks:
                hk.remove()
            sa22.config._attn_implementation = "sdpa"
        out = {}
        for hh in (7, 8):
            out[f"L22H{hh}"] = {
                "att": {k: round(v / N, 5) for k, v in att_s[hh].items()},
                "c10_right": round(c10_s[hh]["right"] / N, 5),
                "c10_wrong": round(c10_s[hh]["wrong"] / N, 5),
            }
        out["D_mean_att"] = {k: round(0.5 * (att_s[7][k] + att_s[8][k]) / N, 5) for k in ("right", "wrong", "other")}
        out["D_sum_c10_right"] = round((c10_s[7]["right"] + c10_s[8]["right"]) / N, 5)
        out["D_sum_c10_wrong"] = round((c10_s[7]["wrong"] + c10_s[8]["wrong"]) / N, 5)
        return out

    arms_eval: list[tuple[str, Path | None]] = [
        ("untouched", None),
        (f"S2g_NC_s{SEED_TRAIN}", delta_paths[f"S2g_NC_s{SEED_TRAIN}"]),
        (f"D_ONLY_s{SEED_TRAIN}", delta_paths[f"D_ONLY_s{SEED_TRAIN}"]),
        (f"JOINT_s{SEED_TRAIN}", delta_paths[f"JOINT_s{SEED_TRAIN}"]),
        (f"CTRL_s{SEED_TRAIN}", delta_paths[f"CTRL_s{SEED_TRAIN}"]),
    ]
    results = {}
    wt2_base = None
    for an, dp in arms_eval:
        if dp is None:
            stu.load_state_dict(base_sd_cpu, strict=True)
        else:
            rt_mod.apply_saved_delta(stu, base_sd_cpu, dp)
        stu.eval()
        for lay in stu.model.layers:
            lay.self_attn.config._attn_implementation = "sdpa"
        preds = np.empty(len(ev_items), dtype=np.int64)
        with torch.inference_mode():
            for b0 in range(0, len(order), 32):
                bidxs = order[b0:b0+32]
                inp, am, last = make_right_padded([ev_items[i]["ids"] for i in bidxs], pad_id, device)
                hr = stu.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(len(bidxs), device=device), last, :].float()
                top1 = (hr @ W_lm_f.T).argmax(dim=-1).cpu().numpy()
                for bi, ii in enumerate(bidxs):
                    preds[ii] = int(top1[bi])
        accs = {}
        for sn, idxs in sorted(ev_sl.items()):
            n = len(idxs)
            na = sum(1 for i in idxs if preds[i] == ev_items[i]["ans_tid"])
            nc = sum(1 for i in idxs if preds[i] == ev_items[i]["comp_tid"])
            accs[sn] = {"acc": round(na / n, 5), "said_comp": round(nc / n, 5), "said_other": round((n - na - nc) / n, 5)}
        # Help5 A3 mean
        h5_vals = [
            0.5 * (accs["c2:lookup_2assign:A3"]["acc"] + accs["c2:lookup_2assign:B"]["acc"]),
            0.5 * (accs["c2:lookup_3assign:A3"]["acc"] + accs["c2:lookup_3assign:B"]["acc"]),
            0.5 * (accs["heldout:dict_lookup:A"]["acc"] + accs["heldout:dict_lookup:B"]["acc"]),
            0.5 * (accs["heldout:instruction_override:A"]["acc"] + accs["heldout:instruction_override:B"]["acc"]),
            0.5 * (accs["heldout:latest_status:A"]["acc"] + accs["heldout:latest_status:B"]["acc"]),
        ]
        wt2_val, _ = rt_mod.sync_mod._eval_wikitext2_nll(stu, tok, wt2_lines)
        if wt2_base is None:
            wt2_base = float(wt2_val)
        dwt2 = float(wt2_val) - wt2_base
        d_probe = {
            "s2a:py_nr": measure_d_attn_and_c10("s2a:py_nr", False),
            "s2a:pr_nr": measure_d_attn_and_c10("s2a:pr_nr", False),
            "s3a:py_nr": measure_d_attn_and_c10("s3a:py_nr", False),
            "s3a:pr_nr": measure_d_attn_and_c10("s3a:pr_nr", False),
            "cinc:A3": measure_d_attn_and_c10("cinc:A3", True),
        }
        results[an] = {
            "wt2_nll": round(float(wt2_val), 6),
            "d_wt2_nll": round(dwt2, 6),
            "help5_A3_mean": round(float(np.mean(h5_vals)), 5),
            "cells": accs,
            "D_attn_and_c10": d_probe,
        }
        print(
            f"  [{an:12s}] lk2={accs['lk2_fresh:all']['acc']:.4f} 2a_py={accs['s2a:py_nr']['acc']:.4f} "
            f"2a_pr={accs['s2a:pr_nr']['acc']:.4f} 3a_pr={accs['s3a:pr_nr']['acc']:.4f} "
            f"cIncA3={accs['cinc:A3']['acc']:.4f} scNC={accs['scope:V1:py_nc']['acc']:.3f}/{accs['scope:V2:py_nc']['acc']:.3f} "
            f"help5={results[an]['help5_A3_mean']:.4f} dWT2={dwt2:+.5f} | "
            f"D_2apy att={d_probe['s2a:py_nr']['D_mean_att']['right']:.3f}/{d_probe['s2a:py_nr']['D_mean_att']['wrong']:.3f}",
            flush=True,
        )

    stu.load_state_dict(base_sd_cpu, strict=True)
    del stu, base_sd_cpu, W_lm_f, W_d10_f
    gc.collect()
    torch.cuda.empty_cache()

    # Check primary & companion accuracy verdicts + aim verdicts
    r_unt = results["untouched"]
    r_s2g = results[f"S2g_NC_s{SEED_TRAIN}"]
    r_don = results[f"D_ONLY_s{SEED_TRAIN}"]
    r_jnt = results[f"JOINT_s{SEED_TRAIN}"]
    r_ctl = results[f"CTRL_s{SEED_TRAIN}"]

    cand_cells = (
        ["s3a:pr_nr"]
        + [f"lk2_fresh:{lay}" for lay in ("python_assign", "prose_ledger", "kv_log", "table_rows")]
        + [f"lk2_fresh:{lay}:{rc}" for lay in ("python_assign", "prose_ledger", "kv_log", "table_rows") for rc in ("not_recent", "recent")]
        + [f"heldout:{fam}:{fm}" for fam in HELD_OUT_FAMS for fm in ("A", "B")]
    )
    all_ge_095 = all(r_s2g["cells"][c]["acc"] >= 0.95 for c in cand_cells)
    observed_lowest = min(((c, r_s2g["cells"][c]["acc"]) for c in cand_cells), key=lambda kv: kv[1])
    trained_drops = {c: r_jnt["cells"][c]["acc"] - r_s2g["cells"][c]["acc"] for c in TRAINED_CELLS_CHECK}

    v_joint_prim = decide_joint_acc_verdict(
        r_s2g["cells"][PRIMARY_CELL_LOCKED]["acc"],
        r_jnt["cells"][PRIMARY_CELL_LOCKED]["acc"],
        r_ctl["cells"][PRIMARY_CELL_LOCKED]["acc"],
        r_s2g["cells"]["cinc:A3"]["acc"],
        r_jnt["cells"]["cinc:A3"]["acc"],
        r_jnt["d_wt2_nll"],
        trained_drops,
        all_ge_095,
    )
    v_joint_companions = {
        ck: decide_joint_acc_verdict(
            r_s2g["cells"][ck]["acc"], r_jnt["cells"][ck]["acc"], r_ctl["cells"][ck]["acc"],
            r_s2g["cells"]["cinc:A3"]["acc"], r_jnt["cells"]["cinc:A3"]["acc"],
            r_jnt["d_wt2_nll"], trained_drops, False,
        )
        for ck in COMPANION_PRIMARY_CELLS
    }
    v_aim = {
        an: {
            ck: decide_aim_verdict(results[an]["D_attn_and_c10"][ck]["D_mean_att"]["right"], results[an]["D_attn_and_c10"][ck]["D_mean_att"]["wrong"])
            for ck in ("s2a:py_nr", "s3a:py_nr", "s2a:pr_nr", "s3a:pr_nr")
        }
        for an in (f"D_ONLY_s{SEED_TRAIN}", f"JOINT_s{SEED_TRAIN}", f"CTRL_s{SEED_TRAIN}", f"S2g_NC_s{SEED_TRAIN}")
    }
    d_only_read = {
        "lk2_fresh_all_untouched": r_unt["cells"]["lk2_fresh:all"]["acc"],
        "lk2_fresh_all_D_ONLY": r_don["cells"]["lk2_fresh:all"]["acc"],
        "delta_vs_untouched": round(r_don["cells"]["lk2_fresh:all"]["acc"] - r_unt["cells"]["lk2_fresh:all"]["acc"], 5),
        "prediction_under_050_matched": bool(r_don["cells"]["lk2_fresh:all"]["acc"] < 0.50),
        "s2a_py_nr_D_ONLY": r_don["cells"]["s2a:py_nr"]["acc"],
        "s2a_pr_nr_D_ONLY": r_don["cells"]["s2a:pr_nr"]["acc"],
        "s3a_py_nr_D_ONLY": r_don["cells"]["s3a:py_nr"]["acc"],
        "cinc_A3_D_ONLY": r_don["cells"]["cinc:A3"]["acc"],
        "d_wt2_D_ONLY": r_don["d_wt2_nll"],
    }

    print(f"\n  >>> [JOINT ACC ({PRIMARY_CELL_LOCKED})]: {v_joint_prim['label']} | observed_lowest={observed_lowest}", flush=True)
    print(f"  >>> [JOINT AIM 2a_py]: {v_aim[f'JOINT_s{SEED_TRAIN}']['s2a:py_nr']['label']} | [D_ONLY lk2]: {d_only_read['lk2_fresh_all_D_ONLY']:.4f} (pred <0.50: {d_only_read['prediction_under_050_matched']})", flush=True)

    rep = {
        "status": "OK",
        "experiment": "TRAIN_THE_DAMPERS_STEP5_TRAINING_PILOT_S101",
        "authority_ref": "Author Note 2026-12-06 ~21:25 PT Step 5 (1-seed pilot s101).",
        "model": f"Qwen/Qwen3-0.6B-Base@{REV_Q06}",
        "default_guarded_mix_note": f"Uses comment-stripped mix {EXPECTED_NC_MIX_SHA} (per ~20:20 PT lock 1d).",
        "fp32_readout_note": FP32_NOTE,
        "self_repair_note": SELF_REPAIR_NOTE,
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY. Exploratory, zero paper/ edits.",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "startup_bf16_parity_max_abs_diff": round(par_bf16, 6),
        "seed_train": SEED_TRAIN,
        "seed_ctrl_l22": SEED_CTRL_S5,
        "heads": {k: fmt_h(v) for k, v in arm_heads.items()},
        "param_counts": {k: count_qk_params(v) for k, v in arm_heads.items()},
        "delta_sha256s": delta_shas,
        "primary_cell_locked": PRIMARY_CELL_LOCKED,
        "observed_lowest_s2g_nc_s101_cell": [observed_lowest[0], observed_lowest[1]],
        "joint_acc_verdict_primary": v_joint_prim,
        "joint_acc_verdicts_companion_cells": v_joint_companions,
        "aim_verdicts": v_aim,
        "d_only_vs_untouched": d_only_read,
        "train_meta": train_meta,
        "results": results,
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
