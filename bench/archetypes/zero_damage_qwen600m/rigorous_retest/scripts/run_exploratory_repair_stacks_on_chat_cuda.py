#!/usr/bin/env python3
"""Item 2 (2026-12-07 ~07:50 PT) — DOES THE REPAIR STACK ON CHAT.

Adds each saved S2g_NC delta (s101, s102, s103; trained on Qwen3-0.6B-Base with c67f00ed)
and each CTRL_S2g_NC delta (s101, s102, s103) directly onto Qwen/Qwen3-0.6B (chat @ c1899de2),
using raw prompts with NO chat template. Strictly forward-only, zero training, zero downloads.

Evaluates 7 arms (chat_alone, chat+S2g_NC s101..103, chat+CTRL_S2g_NC s101..103):
  - Two-value (s2a & lk2_fresh, all 4 layouts x nr/r) and three-value (s3a & lk3_fresh, all 4 layouts x nr/r) separately.
  - Five helped families (HELP_5_FAMS: lookup_2assign, lookup_3assign, dict_lookup, instruction_override, latest_status).
  - Three guard families (GUARD_3_FAMS: var_shadowing, compute_inc, pronoun_reference; A/A2/A3/B).
  - Scope V1 / V2 (py_cmt, py_nocmt, prose) as additional selectivity check.
  - Standard bf16 WikiText-2 NLL (dWT2 vs chat_alone; fp32 NLL remains held).
  - L19H5 / L19H4 attention readout on s2a:py_nr & s3a:py_nr (companion mechanistic check).

Registered readings (primary two-value Python = s2a:py_nr; companion lk2_fresh:python_assign_nr co-reported):
  - STACKS:    2-val Python rises by >= +0.10 on all 3 seeds, guard families stay within 0.05 of chat alone
               (both no_drop_gt_005 [drop <= 0.05] and strict |diff| <= 0.05 reported), AND control deltas
               give under half the mean S2g_NC gain.
  - CLASHES:   2-val Python falls below chat alone on >= 2 of 3 seeds.
  - NO_CHANGE: otherwise.

Wording lock: OPEN-BOOK LOOK-UP SCORES ONLY. Never write "the repair improves chat models".
Raw prompts, no chat template. Zero paper/ edits, zero raw text stored in JSON.
Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items on 0.6B;
the bf16 read-out matches on 379 (bs=32).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as p1_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_CHAT = "c1899de289a04d12100db370d81485cdf75e47ca"
SEEDS_3 = (101, 102, 103)
BATCH_SIZE = 32
HELP_5_FAMS = p1_mod.HELP_5_FAMS
GUARD_3_FAMS = p1_mod.GUARD_3_FAMS
GUARD_PRIMARY_KEYS = ("c2:var_shadowing:A", "c2:compute_inc:A3", "c2:pronoun_reference:A")
GUARD_ALL_AB_KEYS = (
    "c2:var_shadowing:A", "c2:var_shadowing:B",
    "c2:compute_inc:A3", "c2:compute_inc:B",
    "c2:pronoun_reference:A", "c2:pronoun_reference:B",
)
HELP_5_PRIMARY_KEYS = (
    "c2:lookup_2assign:A3", "c2:lookup_3assign:A3",
    "c2:dict_lookup:A", "c2:instruction_override:A", "c2:latest_status:A",
)

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_JSON = V4_DIR / "exploratory_repair_stacks_on_chat_report.json"

FP32_NOTE = (
    "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items on 0.6B; "
    "the bf16 read-out matches on 379 (bs=32)."
)
OPEN_BOOK_NOTE = (
    "OPEN-BOOK LOOK-UP SCORES ONLY (raw prompts, no chat template). "
    "Never write 'the repair improves chat models'."
)
REFEREE_PRED = "STACKS, and three-value Python rises by more than two-value."


def default_hf_hub() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"


def default_ckpt_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "selective_repair"


def default_data_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "dreamer_data_backup" / "data"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def decide_stacks_verdict(
    base_2a: float,
    s2g_2a: list[float],
    ctrl_2a: list[float],
    base_3a: float,
    s2g_3a: list[float],
    base_guards: dict[str, float],
    s2g_guards_per_seed: list[dict[str, float]],
    guard_mode: str = "no_drop_gt_005",
) -> dict[str, Any]:
    d_s2g = [x - base_2a for x in s2g_2a]
    d_ctrl = [x - base_2a for x in ctrl_2a]
    mean_d_s2g = float(np.mean(d_s2g))
    mean_d_ctrl = float(np.mean(d_ctrl))
    mean_d_3a = float(np.mean([x - base_3a for x in s2g_3a]))

    all_ge_010 = all(d >= 0.10 - 1e-12 for d in d_s2g)
    n_below = sum(1 for d in d_s2g if d < -1e-12)
    ctrl_under_half = bool(mean_d_s2g > 0 and mean_d_ctrl < 0.5 * mean_d_s2g)

    max_drop = 0.0
    max_abs = 0.0
    worst_drop_key = None
    worst_abs_key = None
    for gk, bv in base_guards.items():
        mv = float(np.mean([sg[gk] for sg in s2g_guards_per_seed]))
        for sg in s2g_guards_per_seed:
            dr = bv - sg[gk]
            ab = abs(sg[gk] - bv)
            if dr > max_drop:
                max_drop = dr
                worst_drop_key = gk
            if ab > max_abs:
                max_abs = ab
                worst_abs_key = gk
        _ = mv

    # Also check mean-based guard drift
    mean_max_drop = max(base_guards[gk] - float(np.mean([sg[gk] for sg in s2g_guards_per_seed])) for gk in base_guards)
    mean_max_abs = max(abs(float(np.mean([sg[gk] for sg in s2g_guards_per_seed])) - base_guards[gk]) for gk in base_guards)

    if guard_mode == "no_drop_gt_005":
        guards_ok = (max_drop <= 0.05 + 1e-12)
    elif guard_mode == "abs_within_005":
        guards_ok = (max_abs <= 0.05 + 1e-12)
    elif guard_mode == "mean_no_drop_gt_005":
        guards_ok = (mean_max_drop <= 0.05 + 1e-12)
    else:
        raise ValueError(guard_mode)

    if n_below >= 2:
        label = "CLASHES"
    elif all_ge_010 and guards_ok and ctrl_under_half:
        label = "STACKS"
    else:
        label = "NO_CHANGE"

    return {
        "label": label,
        "guard_mode": guard_mode,
        "base_2a_py": round(base_2a, 5),
        "s2g_2a_py_per_seed": [round(x, 5) for x in s2g_2a],
        "s2g_2a_d_per_seed": [round(x, 5) for x in d_s2g],
        "s2g_2a_d_mean": round(mean_d_s2g, 5),
        "ctrl_2a_py_per_seed": [round(x, 5) for x in ctrl_2a],
        "ctrl_2a_d_mean": round(mean_d_ctrl, 5),
        "base_3a_py": round(base_3a, 5),
        "s2g_3a_py_per_seed": [round(x, 5) for x in s2g_3a],
        "s2g_3a_d_mean": round(mean_d_3a, 5),
        "clauses": {
            "all_3_seeds_ge_010": all_ge_010,
            "guards_ok": guards_ok,
            "ctrl_under_half_s2g_gain": ctrl_under_half,
            "n_seeds_below_chat": n_below,
        },
        "guard_stats": {
            "per_seed_max_drop": round(float(max_drop), 5),
            "per_seed_worst_drop_key": worst_drop_key,
            "per_seed_max_abs_diff": round(float(max_abs), 5),
            "per_seed_worst_abs_key": worst_abs_key,
            "mean_max_drop": round(float(mean_max_drop), 5),
            "mean_max_abs_diff": round(float(mean_max_abs), 5),
        },
        "referee_prediction": REFEREE_PRED,
        "referee_prediction_checks": {
            "stacks": bool(label == "STACKS"),
            "three_val_rises_more_than_two_val": bool(mean_d_3a > mean_d_s2g),
        },
    }


def mode_self_test() -> None:
    bg = {"g1": 0.90, "g2": 0.80, "g3": 0.70}
    sg_ok = [{"g1": 0.88, "g2": 0.95, "g3": 0.68}] * 3  # g2 IMPROVED by +0.15!
    v1 = decide_stacks_verdict(0.75, [0.90, 0.92, 0.91], [0.78, 0.79, 0.77], 0.55, [0.85, 0.86, 0.84], bg, sg_ok, "no_drop_gt_005")
    assert v1["label"] == "STACKS" and all(v1["referee_prediction_checks"].values())
    v1_abs = decide_stacks_verdict(0.75, [0.90, 0.92, 0.91], [0.78, 0.79, 0.77], 0.55, [0.85, 0.86, 0.84], bg, sg_ok, "abs_within_005")
    assert v1_abs["label"] == "NO_CHANGE"
    sg_bad = [{"g1": 0.80, "g2": 0.80, "g3": 0.70}] * 3
    v2 = decide_stacks_verdict(0.75, [0.90, 0.92, 0.91], [0.76, 0.76, 0.76], 0.55, [0.85, 0.85, 0.85], bg, sg_bad, "no_drop_gt_005")
    assert v2["label"] == "NO_CHANGE"
    v3 = decide_stacks_verdict(0.75, [0.70, 0.72, 0.76], [0.75, 0.75, 0.75], 0.55, [0.50, 0.50, 0.50], bg, sg_ok)
    assert v3["label"] == "CLASHES"
    v4 = decide_stacks_verdict(0.75, [0.85, 0.86, 0.87], [0.82, 0.83, 0.82], 0.55, [0.70, 0.70, 0.70], bg, sg_ok)
    assert v4["label"] == "NO_CHANGE"
    print("SELF_TEST_PASS")


def make_right_padded(seqs: list[list[int]], pad_id: int, device: Any):
    import torch
    B = len(seqs)
    L = max(len(s) for s in seqs)
    inp = torch.full((B, L), pad_id, dtype=torch.long, device=device)
    am = torch.zeros((B, L), dtype=torch.long, device=device)
    last = torch.empty((B,), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        n = len(s)
        inp[i, :n] = torch.tensor(s, dtype=torch.long, device=device)
        am[i, :n] = 1
        last[i] = n - 1
    return inp, am, last


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    hf_hub = Path(args.hf_hub)
    ckpt_dir = Path(args.ckpt_dir)
    data_dir = Path(args.data_dir)
    snap_chat = hf_hub / "models--Qwen--Qwen3-0.6B" / "snapshots" / REV_CHAT
    assert snap_chat.exists()

    tok = AutoTokenizer.from_pretrained(str(snap_chat), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = [int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)

    # Build exact shared evaluation sets (raw prompts, NO chat template!)
    _, ev = p1_mod.collect_all_eval_prompts()
    c2 = ev["c2"]
    scope_eval = ev["scope_eval"]
    lk2_fresh = ev["lk2_fresh"]
    lk3_fresh = ev["lk3_fresh"]
    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    wt2_lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text())

    items: list[dict[str, Any]] = []
    slices: dict[str, list[int]] = {}

    def _add(sl_keys: list[str], prompt: str, ans_str: str, comp_str: str, mid_str: str | None = None):
        idx = len(items)
        ids = tok.encode(prompt, add_special_tokens=True)
        at_l = tok.encode(str(ans_str), add_special_tokens=False)
        wt_l = tok.encode(str(comp_str), add_special_tokens=False)
        assert len(at_l) == 1 and len(wt_l) == 1, (ans_str, comp_str)
        mt = int(tok.encode(str(mid_str), add_special_tokens=False)[0]) if mid_str is not None else -1
        items.append({
            "ids": ids, "ans_tid": int(at_l[0]), "comp_tid": int(wt_l[0]), "mid_tid": mt,
            "is_dig": (int(at_l[0]) in d10_set and int(wt_l[0]) in d10_set),
        })
        for sk in sl_keys:
            slices.setdefault(sk, []).append(idx)

    for tag, rows, is_3a in (("s2a", s2a, False), ("s3a", s3a, True), ("lk2", lk2_fresh, False), ("lk3", lk3_fresh, True)):
        for x in rows:
            lay = x["layout"]
            rc = "r" if x["is_recent"] else "nr"
            comp = str(x["val_first"] if is_3a else x["stale_vals"][0])
            mid = str(x["val_mid"]) if is_3a else None
            short_lay = {"python_assign": "py", "prose_ledger": "pr", "kv_log": "kv", "table_rows": "tbl"}[lay]
            keys = [f"{tag}:all", f"{tag}:{lay}_{rc}"]
            if tag in ("s2a", "s3a") and lay in ("python_assign", "prose_ledger"):
                keys.append(f"{tag}:{short_lay}_{rc}")
            _add(keys, x["prompt"], str(x["ans_val"]), comp, mid)

    for fam in sorted(c2.keys()):
        for fm in ("A", "B"):
            for x in c2[fam][fm]:
                _add([f"c2:{fam}:{fm}"], x["prompt"], str(x["ans_str"]), str(x["comp_str"]))
        if fam in p1_mod.FAMS_3:
            for x in c2[fam]["A"]:
                _add([f"c2:{fam}:A2"], cw_mod.to_form_a2(x["prompt"]), str(x["ans_str"]), str(x["comp_str"]))
                _add([f"c2:{fam}:A3"], cw_mod.to_form_a3(x["prompt"]), str(x["ans_str"]), str(x["comp_str"]))

    for var in ("V1", "V2"):
        for x in scope_eval[var]["A"]:
            _add([f"scope:{var}:py_cmt"], x["prompt"], str(x["ans_str"]), str(x["comp_str"]))
            _add([f"scope:{var}:py_nocmt"], p1_mod.strip_scope_comment_py(x["prompt"]), str(x["ans_str"]), str(x["comp_str"]))
        for x in scope_eval[var]["B"]:
            _add([f"scope:{var}:prose"], x["prompt"], str(x["ans_str"]), str(x["comp_str"]))

    # Locate single-char digit positions for companion L19H5/L19H4 attn on s2a:py_nr & s3a:py_nr
    attn_packs: dict[str, dict[str, Any]] = {}
    import run_exploratory_5model_forward_bundle_cuda as fb_mod
    for tag, rows, is_3a in (("s2a:py_nr", s2a, False), ("s3a:py_nr", s3a, True)):
        sub = [x for x in rows if x["layout"] == "python_assign" and not x["is_recent"]]
        ids_l, pn, pf = [], [], []
        for x in sub:
            ids_l.append(tok.encode(x["prompt"], add_special_tokens=True))
            sn = x["spans"][x["k_ans"]]
            sf = x["spans"][x["k_first"] if is_3a else x["stale_stmt_idxs"][0]]
            pn.append(fb_mod.locate_single_char_tok(tok, x["prompt"], sn["val_s"], sn["val_e"], str(x["ans_val"])))
            pf.append(fb_mod.locate_single_char_tok(tok, x["prompt"], sf["val_s"], sf["val_e"], str(x["val_first"] if is_3a else x["stale_vals"][0])))
        attn_packs[tag] = {"ids": ids_l, "pn": np.array(pn, dtype=np.int64), "pf": np.array(pf, dtype=np.int64)}

    all_order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    ph = hashlib.sha256()
    for it in items:
        ph.update(f"{it['ids']}|{it['ans_tid']}|{it['comp_tid']}\n".encode("utf-8"))
    prompts_sha = ph.hexdigest()
    print(f"[DATA OK] total_items={len(items)} slices={len(slices)} sha={prompts_sha[:16]}...", flush=True)

    # Check delta paths
    arm_specs: list[tuple[str, Path | None, tuple[int, int] | None, int | None]] = [("chat_alone", None, None, None)]
    delta_shas: dict[str, str] = {}
    for s in SEEDS_3:
        dp = ckpt_dir / f"delta_S2g_NC_s{s}.pt"
        assert dp.exists(), dp
        delta_shas[f"S2g_NC_s{s}"] = sha256_file(dp)
        arm_specs.append((f"chat+S2g_NC_s{s}", dp, (4, 5), 2))
    for s in SEEDS_3:
        dp = ckpt_dir / f"delta_CTRL_S2g_NC_s{s}.pt"
        assert dp.exists(), dp
        delta_shas[f"CTRL_S2g_NC_s{s}"] = sha256_file(dp)
        arm_specs.append((f"chat+CTRL_S2g_NC_s{s}", dp, (0, 1), 0))

    # Load Qwen3-0.6B (chat) ONCE
    model, lm, layers, norm, lm_head, _ = gc_mod.load_base_model(snap_chat, "qwen3")
    del norm
    model.eval()
    model.config._attn_implementation = "sdpa"
    lm.config._attn_implementation = "sdpa"
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    W_lm_f = W_lm.float()

    # Exact bf16 startup parity
    with torch.inference_mode():
        pi, pa, pl = make_right_padded([items[0]["ids"], items[1]["ids"]], pad_id, dev)
        b2 = torch.arange(2, device=dev)
        rl = model(input_ids=pi, attention_mask=pa, use_cache=False).logits[b2, pl, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[b2, pl, :]
        bf16_max = float((rl - hl @ W_lm.T).abs().max().item())
        assert bf16_max < 1e-3, bf16_max
    print(f"[STARTUP PARITY OK] chat bf16_max={bf16_max:.6f}", flush=True)

    chat_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def capture_l19_attn(pack: dict[str, Any]) -> dict[str, dict[str, float]]:
        ids_l, pn, pf = pack["ids"], pack["pn"], pack["pf"]
        N = len(ids_l)
        h5n = np.empty(N); h5f = np.empty(N)
        h4n = np.empty(N); h4f = np.empty(N)
        model.config._attn_implementation = "eager"
        lm.config._attn_implementation = "eager"
        cur_last = [None]
        b_sl = [0, 0]
        def _hk(_m, _a, ret):
            aw = ret[1]
            B = aw.shape[0]
            bar = torch.arange(B, device=aw.device)
            ar_row = aw[bar, :, cur_last[0], :].float().cpu().numpy()
            b0, b1 = b_sl
            for bi in range(B):
                ii = b0 + bi
                h5n[ii] = ar_row[bi, 5, pn[ii]]; h5f[ii] = ar_row[bi, 5, pf[ii]]
                h4n[ii] = ar_row[bi, 4, pn[ii]]; h4f[ii] = ar_row[bi, 4, pf[ii]]
        hk = layers[19].self_attn.register_forward_hook(_hk)
        try:
            with torch.inference_mode():
                for b0 in range(0, N, BATCH_SIZE):
                    b1 = min(b0 + BATCH_SIZE, N)
                    b_sl[0], b_sl[1] = b0, b1
                    inp, am, last = make_right_padded(ids_l[b0:b1], pad_id, dev)
                    cur_last[0] = last
                    _ = lm(input_ids=inp, attention_mask=am, use_cache=False, output_attentions=True)
        finally:
            hk.remove()
            model.config._attn_implementation = "sdpa"
            lm.config._attn_implementation = "sdpa"
        return {
            "L19H5": {"newest": round(float(h5n.mean()), 5), "first": round(float(h5f.mean()), 5), "other": round(max(0.0, 1.0 - float(h5n.mean() + h5f.mean())), 5)},
            "L19H4": {"newest": round(float(h4n.mean()), 5), "first": round(float(h4f.mean()), 5), "other": round(max(0.0, 1.0 - float(h4n.mean() + h4f.mean())), 5)},
        }

    per_arm: dict[str, Any] = {}
    wt2_chat_alone: float | None = None

    for an, dp, q_pair, kv_idx in arm_specs:
        ta = time.time()
        if dp is None:
            model.load_state_dict(chat_sd_cpu, strict=True)
            row_check = {"n_changed_params": 0}
        else:
            rt_mod.apply_saved_delta(model, chat_sd_cpu, dp)
            # Verify ONLY target L19 Q rows & K rows changed vs chat_sd_cpu
            q_cur = layers[19].self_attn.q_proj.weight.detach().cpu()
            q_ref = chat_sd_cpu["model.layers.19.self_attn.q_proj.weight"]
            k_cur = layers[19].self_attn.k_proj.weight.detach().cpu()
            k_ref = chat_sd_cpu["model.layers.19.self_attn.k_proj.weight"]
            q_mask = torch.zeros(q_cur.shape[0], dtype=torch.bool)
            for hh in q_pair:
                q_mask[hh * 128 : (hh + 1) * 128] = True
            k_mask = torch.zeros(k_cur.shape[0], dtype=torch.bool)
            k_mask[kv_idx * 128 : (kv_idx + 1) * 128] = True
            assert (q_cur[~q_mask] == q_ref[~q_mask]).all().item(), "Untargeted Q row modified!"
            assert (k_cur[~k_mask] == k_ref[~k_mask]).all().item(), "Untargeted K row modified!"
            dq_l2 = float((q_cur[q_mask].float() - q_ref[q_mask].float()).norm().item())
            dk_l2 = float((k_cur[k_mask].float() - k_ref[k_mask].float()).norm().item())
            assert dq_l2 > 0.1 and dk_l2 > 0.1, (dq_l2, dk_l2)
            row_check = {
                "target_q_heads": list(q_pair), "target_kv": kv_idx,
                "untargeted_rows_exact_match": True,
                "applied_bf16_dq_l2": round(dq_l2, 5), "applied_bf16_dk_l2": round(dk_l2, 5),
            }
        model.eval()
        model.config._attn_implementation = "sdpa"
        lm.config._attn_implementation = "sdpa"

        preds = np.full(len(items), -1, dtype=np.int64)
        with torch.inference_mode():
            for b0 in range(0, len(all_order), BATCH_SIZE):
                bidxs = all_order[b0 : b0 + BATCH_SIZE]
                inp, am, last = make_right_padded([items[i]["ids"] for i in bidxs], pad_id, dev)
                hout = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
                hr = hout[torch.arange(len(bidxs), device=dev), last, :].float()
                t1 = (hr @ W_lm_f.T).argmax(dim=-1).cpu().numpy()
                for bi, ii in enumerate(bidxs):
                    preds[ii] = int(t1[bi])

        # Also score s2a:py_nr unbucketed (to note batching sensitivity explicitly per lock 2f)
        s2_unb_idxs = slices["s2a:py_nr"]
        p_unb = np.empty(len(s2_unb_idxs), dtype=np.int64)
        with torch.inference_mode():
            for b0 in range(0, len(s2_unb_idxs), BATCH_SIZE):
                bidxs = s2_unb_idxs[b0 : b0 + BATCH_SIZE]
                inp, am, last = make_right_padded([items[i]["ids"] for i in bidxs], pad_id, dev)
                hout = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
                hr = hout[torch.arange(len(bidxs), device=dev), last, :].float()
                p_unb[b0 : b0 + len(bidxs)] = (hr @ W_lm_f.T).argmax(dim=-1).cpu().numpy()
        s2_py_nr_unbucketed = round(float(np.mean([1.0 if p_unb[j] == items[ii]["ans_tid"] else 0.0 for j, ii in enumerate(s2_unb_idxs)])), 5)

        cells: dict[str, dict[str, float]] = {}
        accs: dict[str, float] = {}
        for sk in sorted(slices.keys()):
            idxs = slices[sk]
            n = len(idxs)
            na = nc = nm = nnd = 0
            is_d = items[idxs[0]]["is_dig"]
            for ii in idxs:
                pt = int(preds[ii]); it = items[ii]
                if pt == it["ans_tid"]:
                    na += 1
                elif pt == it["comp_tid"]:
                    nc += 1
                elif it["mid_tid"] >= 0 and pt == it["mid_tid"]:
                    nm += 1
                elif is_d and pt not in d10_set:
                    nnd += 1
            rec = {"acc": round(na / n, 5), "said_comp": round(nc / n, 5), "said_other": round((n - na - nc - nnd) / n, 5)}
            if is_d:
                rec["non_digit"] = round(nnd / n, 5)
            if items[idxs[0]]["mid_tid"] >= 0:
                rec["said_mid"] = round(nm / n, 5)
            cells[sk] = rec
            accs[sk] = rec["acc"]

        h5_mean = round(float(np.mean([accs[k] for k in HELP_5_PRIMARY_KEYS])), 5)
        g3_mean = round(float(np.mean([accs[k] for k in GUARD_PRIMARY_KEYS])), 5)
        attn_res = {tk: capture_l19_attn(pk) for tk, pk in attn_packs.items()}
        wt2, _ = rt_mod.sync_mod._eval_wikitext2_nll(model, tok, wt2_lines)
        wt2_f = float(wt2)
        if wt2_chat_alone is None:
            wt2_chat_alone = wt2_f
        dwt2 = wt2_f - wt2_chat_alone

        per_arm[an] = {
            "row_check": row_check,
            "s2a_py_nr_unbucketed_note": s2_py_nr_unbucketed,
            "help5_A3_mean": h5_mean,
            "guard3_primary_mean": g3_mean,
            "wt2_nll": round(wt2_f, 6),
            "d_wt2_nll": round(dwt2, 6),
            "l19_attn": attn_res,
            "accs": accs,
            "cells": cells,
        }
        print(
            f"  [{an:20s}] {time.time()-ta:4.1f}s | s2a_py={accs['s2a:py_nr']:.4f}(unb={s2_py_nr_unbucketed:.4f}) "
            f"s3a_py={accs['s3a:py_nr']:.4f} s2a_pr={accs['s2a:pr_nr']:.4f} s3a_pr={accs['s3a:pr_nr']:.4f} | "
            f"lk2_py={accs['lk2:python_assign_nr']:.4f} lk3_py={accs['lk3:python_assign_nr']:.4f} | "
            f"h5={h5_mean:.4f} g3(vs/ci/pr)={accs['c2:var_shadowing:A']:.3f}/{accs['c2:compute_inc:A3']:.3f}/{accs['c2:pronoun_reference:A']:.3f} | "
            f"scNC={accs['scope:V1:py_nocmt']:.3f}/{accs['scope:V2:py_nocmt']:.3f} dWT2={dwt2:+.5f} "
            f"H5_2a={attn_res['s2a:py_nr']['L19H5']['newest']:.3f}/{attn_res['s2a:py_nr']['L19H5']['first']:.3f}",
            flush=True,
        )

    model.load_state_dict(chat_sd_cpu, strict=True)
    del model, lm, layers, lm_head, W_lm, W_lm_f, chat_sd_cpu
    gc.collect(); torch.cuda.empty_cache()

    base_a = per_arm["chat_alone"]["accs"]
    s2g_arms = [f"chat+S2g_NC_s{s}" for s in SEEDS_3]
    ctrl_arms = [f"chat+CTRL_S2g_NC_s{s}" for s in SEEDS_3]

    # Verdicts (primary: s2a:py_nr & GUARD_PRIMARY_KEYS no_drop_gt_005; companions co-reported!)
    verdicts = {
        "primary_s2a_guard3A_nodrop": decide_stacks_verdict(
            base_a["s2a:py_nr"], [per_arm[m]["accs"]["s2a:py_nr"] for m in s2g_arms], [per_arm[m]["accs"]["s2a:py_nr"] for m in ctrl_arms],
            base_a["s3a:py_nr"], [per_arm[m]["accs"]["s3a:py_nr"] for m in s2g_arms],
            {k: base_a[k] for k in GUARD_PRIMARY_KEYS}, [{k: per_arm[m]["accs"][k] for k in GUARD_PRIMARY_KEYS} for m in s2g_arms],
            "no_drop_gt_005",
        ),
        "s2a_guard3AB_nodrop": decide_stacks_verdict(
            base_a["s2a:py_nr"], [per_arm[m]["accs"]["s2a:py_nr"] for m in s2g_arms], [per_arm[m]["accs"]["s2a:py_nr"] for m in ctrl_arms],
            base_a["s3a:py_nr"], [per_arm[m]["accs"]["s3a:py_nr"] for m in s2g_arms],
            {k: base_a[k] for k in GUARD_ALL_AB_KEYS}, [{k: per_arm[m]["accs"][k] for k in GUARD_ALL_AB_KEYS} for m in s2g_arms],
            "no_drop_gt_005",
        ),
        "s2a_guard3A_abs005": decide_stacks_verdict(
            base_a["s2a:py_nr"], [per_arm[m]["accs"]["s2a:py_nr"] for m in s2g_arms], [per_arm[m]["accs"]["s2a:py_nr"] for m in ctrl_arms],
            base_a["s3a:py_nr"], [per_arm[m]["accs"]["s3a:py_nr"] for m in s2g_arms],
            {k: base_a[k] for k in GUARD_PRIMARY_KEYS}, [{k: per_arm[m]["accs"][k] for k in GUARD_PRIMARY_KEYS} for m in s2g_arms],
            "abs_within_005",
        ),
        "companion_lk2fresh_guard3A_nodrop": decide_stacks_verdict(
            base_a["lk2:python_assign_nr"], [per_arm[m]["accs"]["lk2:python_assign_nr"] for m in s2g_arms], [per_arm[m]["accs"]["lk2:python_assign_nr"] for m in ctrl_arms],
            base_a["lk3:python_assign_nr"], [per_arm[m]["accs"]["lk3:python_assign_nr"] for m in s2g_arms],
            {k: base_a[k] for k in GUARD_PRIMARY_KEYS}, [{k: per_arm[m]["accs"][k] for k in GUARD_PRIMARY_KEYS} for m in s2g_arms],
            "no_drop_gt_005",
        ),
    }

    grp_summary = {}
    for gnm, mlist in (("chat+S2g_NC", s2g_arms), ("chat+CTRL_S2g_NC", ctrl_arms)):
        grp_summary[gnm] = {
            "seeds": list(SEEDS_3),
            "help5_A3_mean": round(float(np.mean([per_arm[m]["help5_A3_mean"] for m in mlist])), 5),
            "guard3_primary_mean": round(float(np.mean([per_arm[m]["guard3_primary_mean"] for m in mlist])), 5),
            "d_wt2_mean": round(float(np.mean([per_arm[m]["d_wt2_nll"] for m in mlist])), 6),
            "d_wt2_per_seed": [per_arm[m]["d_wt2_nll"] for m in mlist],
            "accs_mean": {k: round(float(np.mean([per_arm[m]["accs"][k] for m in mlist])), 5) for k in sorted(base_a)},
            "delta_vs_chat_mean": {k: round(float(np.mean([per_arm[m]["accs"][k] for m in mlist])) - base_a[k], 5) for k in sorted(base_a)},
            "l19_attn_mean": {
                tk: {
                    hn: {ak: round(float(np.mean([per_arm[m]["l19_attn"][tk][hn][ak] for m in mlist])), 5) for ak in ("newest", "first", "other")}
                    for hn in ("L19H5", "L19H4")
                }
                for tk in ("s2a:py_nr", "s3a:py_nr")
            },
        }

    pv = verdicts["primary_s2a_guard3A_nodrop"]
    print(f"\n>>> [ITEM 2 VERDICT]: {pv['label']} | s2a_d={pv['s2g_2a_d_mean']:+.4f} (ctrl {pv['ctrl_2a_d_mean']:+.4f}) s3a_d={pv['s2g_3a_d_mean']:+.4f} | max_guard_drop={pv['guard_stats']['per_seed_max_drop']:+.4f} | lk2={verdicts['companion_lk2fresh_guard3A_nodrop']['label']} | abs005={verdicts['s2a_guard3A_abs005']['label']}", flush=True)

    report = {
        "status": "OK",
        "experiment": "DOES_THE_REPAIR_STACK_ON_CHAT",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~07:50 PT) Item 2",
        "model": f"Qwen/Qwen3-0.6B@{REV_CHAT}",
        "wording_lock": OPEN_BOOK_NOTE,
        "fp32_readout_note": FP32_NOTE,
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "prompts_sha256": prompts_sha,
        "n_total_items": len(items),
        "n_slices": len(slices),
        "startup_bf16_parity_max_abs_diff": bf16_max,
        "delta_sha256s": delta_shas,
        "primary_verdict": pv,
        "all_verdicts": verdicts,
        "group_3seed_summary": grp_summary,
        "per_arm": per_arm,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    osha = sha256_file(out_p)
    print(f"[WROTE] {out_p.name} bytes={out_p.stat().st_size} sha256={osha} elapsed={report['elapsed_sec']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="DOES THE REPAIR STACK ON CHAT (Qwen3-0.6B)")
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", default=str(default_hf_hub()))
    ap.add_argument("--ckpt-dir", default=str(default_ckpt_dir()))
    ap.add_argument("--data-dir", default=str(default_data_dir()))
    ap.add_argument("--out-json", default=str(OUT_JSON))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
